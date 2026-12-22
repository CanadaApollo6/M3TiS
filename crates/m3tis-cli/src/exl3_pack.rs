//! Builds routed-expert packs (`experts.m3tis`) from safetensors shards with `m3tis pack` and
//! automatically for supported checkpoints that ship without one.
//!
//! EXL3 output matches `tools/m3tis_pack.py` byte for byte: `M3TISPK1` for uniform 3-bit experts,
//! `M3TISPK2` for mixed whole-bit widths and `M3TISPK3` for half-bit widths. ERNIE-5.5 uses
//! `M3TISPK4` for native MXFP4 weights and scales, including its bundled DSpark experts. Packs are written
//! to `<pack>.partial` and renamed into place only once it is complete and synced. The loader
//! accepts only `*.m3tis` files, so an interrupted build never leaves a pack it would read.
//!
//! A build holds the model-directory lock that `m3tis pull` and `m3tis rm` take, refuses a
//! checkpoint with missing or short shards or shards that change while it reads them, and
//! records the shards it read in `<pack>.src`. [`ensure_pack`] builds a pack only where none
//! exists. It never deletes, truncates or replaces a `*.m3tis` file: a pack that m3tis built
//! from shards that changed since, or one that does not open, is refused with the `m3tis pack
//! --force` command that rebuilds it. A bundle whose shards hold no routed experts (the slim
//! Flash-Next bundle ships them only in its pack) uses any compatible pack that opens.

use m3tis_format::safetensors::{SafetensorsIndex, TensorLoc};
use m3tis_format::{MAGIC_V1, MAGIC_V2, MAGIC_V3, MAGIC_V4, MAGIC_V5, PackCatalog, PackVersion};
use m3tis_models::engine::{ModelArch, detect_model_arch};
use m3tis_models::glm53::Glm53Config;
use rustix::fs::statvfs;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub const DSPARK_PACK_NAME: &str = "dspark_experts.m3tis";
pub const PACK_NAME: &str = "experts.m3tis";
/// Default UE8M0 biased-exponent threshold for `--prune-dead` (`112`: prunes `w1` rows whose
/// maximum UE8M0 block scale is `< 2^-15`, so every element magnitude is `<= 6 * 2^-16 ~= 9.2e-5`).
pub const DEFAULT_PRUNE_DEAD_EXP: u8 = 112;
const INDEX_NAME: &str = "model.safetensors.index.json";
const CONSOLIDATED_INDEX_NAME: &str = "consolidated.safetensors.index.json";
const PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const ERNIE_PROJS: [&str; 3] = ["w1", "w3", "w2"];
/// Free space a build keeps beyond the pack itself. Download fit checks count it too.
pub const DISK_MARGIN: u64 = 1 << 30;
const TOC_RECORD: usize = 64;
const SOURCES_VERSION: u64 = 2;
/// The tensor prefix the GLM-5.3 loader reads.
const GLM_PREFIX: &str = "model.language_model.";

fn align4k(n: u64) -> u64 {
    (n + 4095) & !4095
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

fn partial_path(pack: &Path) -> PathBuf {
    with_suffix(pack, ".partial")
}

/// The record of the shards a CLI-built pack was read from.
fn sources_path(pack: &Path) -> PathBuf {
    with_suffix(pack, ".src")
}

/// One tensor's byte range inside its safetensors shard.
struct ShardSpan {
    name: String,
    shard: usize,
    offset: u64,
    bytes: u64,
}

impl ShardSpan {
    fn new(name: String, loc: &TensorLoc) -> Self {
        Self {
            name,
            shard: loc.shard_idx,
            offset: loc.file_offset,
            bytes: loc.nbytes as u64,
        }
    }
}

struct Projection {
    data: ShardSpan,
    scales: Option<ShardSpan>,
    k2: u8,
}

impl Projection {
    fn len(&self) -> u64 {
        self.data.bytes + self.scales.as_ref().map_or(0, |s| s.bytes)
    }
}

/// Raw unpruned Mistral 5 expert tensor spans (`w1` and `w2`, weights + UE8M0 scales)
/// used when `--prune-dead` compacts an expert with `keep_rows.len() < expert_hidden`.
struct Mistral5RawSpans {
    w1_w: ShardSpan,
    w1_s: ShardSpan,
    w2_w: ShardSpan,
    w2_s: ShardSpan,
}

struct Mistral5PrunePlan {
    prune_exp: u8,
    expert_hidden: usize,
    expert_latent: usize,
    /// Per-expert hole-filled neuron permutation (multiple of 32, `32..=expert_hidden`),
    /// or empty when the expert has no compactable dead rows (zero-copy verbatim path).
    keep_rows: Vec<Vec<u32>>,
    /// Parallel to `keep_rows`: `Some(raw)` iff `!keep_rows[k].is_empty()`.
    raw_spans: Vec<Option<Mistral5RawSpans>>,
}

/// Where every routed expert's projections are, and the pack layout they get.
struct Plan {
    index: SafetensorsIndex,
    sources: Vec<PathBuf>,
    layers: usize,
    experts: usize,
    /// One entry per expert, layer-major: gate, up and down.
    tensors: Vec<[Projection; 3]>,
    max_lens: [u64; 3],
    version: PackVersion,
    mistral5_prune: Option<Mistral5PrunePlan>,
}

fn read_json(path: &Path) -> Result<Value> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(serde_json::from_str(&text).map_err(|e| format!("cannot parse {}: {e}", path.display()))?)
}

fn open_index(dir: &Path) -> Result<SafetensorsIndex> {
    SafetensorsIndex::open_dir(dir).map_err(|e| {
        format!(
            "cannot read the safetensors shards in {}: {e}",
            dir.display()
        )
        .into()
    })
}

/// Decoder prefixes for Qwen, GLM-5.3, and Inkling-2.
const EXPERT_PREFIXES: [&str; 3] = [GLM_PREFIX, "model.llm.", "model."];

/// A routed expert's trellis in a decoder layer, `<prefix>layers.N.mlp.experts.*.trellis`: what
/// a pack holds. The MTP head's experts (`mtp.layers.N.mlp.experts.*`) stay in the shards.
fn is_routed_trellis(name: &str) -> bool {
    name.ends_with(".trellis")
        && EXPERT_PREFIXES
            .iter()
            .any(|p| expert_layer(name, p).is_some())
}

/// The layer number of `<prefix>layers.<n>.mlp.experts...`.
fn expert_layer(name: &str, prefix: &str) -> Option<usize> {
    let rest = name.strip_prefix(prefix)?.strip_prefix("layers.")?;
    let (layer, rest) = rest.split_once('.')?;
    rest.starts_with("mlp.experts.")
        .then(|| layer.parse().ok())?
}

fn is_deepseek_expert(name: &str) -> bool {
    name.starts_with("layers.") && is_deepseek_component(name)
}

fn is_dspark_expert(name: &str) -> bool {
    name.starts_with("mtp.") && is_deepseek_component(name)
}

fn is_deepseek_component(name: &str) -> bool {
    name.contains(".ffn.experts.")
        && [".trellis", ".weight", ".scale", ".weight_scale"]
            .iter()
            .any(|s| name.ends_with(s))
}

/// The shards holding routed expert tensors, in index order.
fn expert_shards(index: &SafetensorsIndex, routed: fn(&str) -> bool) -> Vec<PathBuf> {
    let used: BTreeSet<usize> = index
        .tensors
        .iter()
        .filter(|(name, _)| routed(name))
        .map(|(_, loc)| loc.shard_idx)
        .collect();
    used.into_iter().map(|i| index.shards[i].clone()).collect()
}

/// The named layer of an ERNIE routed expert weight or scale tensor.
fn ernie_expert_layer(name: &str) -> Option<(&str, usize)> {
    let (stack, rest) = name.strip_prefix("model.")?.split_once('.')?;
    let (layer, rest) = rest.split_once(".block_sparse_moe.experts.")?;
    let (expert, rest) = rest.split_once('.')?;
    let (proj, field) = rest.split_once('.')?;
    if matches!(stack, "layers" | "mtp")
        && expert.parse::<usize>().is_ok()
        && ERNIE_PROJS.contains(&proj)
        && matches!(field, "weight" | "weight_scale_inv")
    {
        Some((stack, layer.parse().ok()?))
    } else {
        None
    }
}

fn is_ernie_expert(name: &str) -> bool {
    ernie_expert_layer(name).is_some()
}

/// Match a Mistral 5 (`NemoChonk`) MXFP4 routed expert weight or scale tensor in trunk (`layers.N`)
/// or MTP (`mtp_layers.N`).
fn is_mistral5_expert(name: &str) -> bool {
    let rest = if let Some(r) = name.strip_prefix("layers.") {
        r
    } else if let Some(r) = name.strip_prefix("mtp_layers.") {
        r
    } else {
        return false;
    };
    let Some((layer, rest)) = rest.split_once(".experts.") else {
        return false;
    };
    if layer.parse::<usize>().is_err() {
        return false;
    }
    let Some((expert, rest)) = rest.split_once('.') else {
        return false;
    };
    if expert.parse::<usize>().is_err() {
        return false;
    }
    let Some((proj, field)) = rest.split_once('.') else {
        return false;
    };
    matches!(proj, "w1" | "w2") && matches!(field, "weight" | "weight_scale")
}

/// Check that a shard is as long as its header says. A download cut short keeps its header but
/// loses the tail, and the experts read from it would be garbage.
fn check_shard(path: &Path) -> Result<()> {
    let damaged = |what: String| -> Box<dyn Error> {
        format!(
            "{} is incomplete or damaged: {what}. Download it again, then retry.",
            path.display()
        )
        .into()
    };
    let mut f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let len = f.metadata()?.len();
    if len < 8 {
        return Err(damaged(format!("it has only {len} bytes")));
    }
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let header_len = u64::from_le_bytes(n);
    if header_len > 256 << 20 || 8 + header_len > len {
        return Err(damaged(format!(
            "it has {len} bytes, but its header alone claims {header_len}"
        )));
    }
    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header)
        .map_err(|e| format!("cannot read the header of {}: {e}", path.display()))?;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&header)
        .map_err(|e| damaged(format!("its header does not parse ({e})")))?;
    let end = header
        .iter()
        .filter(|(name, _)| *name != "__metadata__")
        .filter_map(|(_, t)| t["data_offsets"][1].as_u64())
        .max()
        .unwrap_or(0);
    let need = (8 + header_len)
        .checked_add(end)
        .ok_or_else(|| damaged("its tensor offsets overflow".to_owned()))?;
    if len < need {
        return Err(damaged(format!(
            "it has {len} bytes, but its header needs {need}"
        )));
    }
    Ok(())
}

/// Read the shard map and whether the index advertises a bundled pack.
fn checkpoint_index(dir: &Path) -> Result<(BTreeMap<String, String>, bool)> {
    let index = {
        let primary = dir.join(INDEX_NAME);
        if primary.is_file() {
            primary
        } else {
            let consolidated = dir.join(CONSOLIDATED_INDEX_NAME);
            if consolidated.is_file() {
                consolidated
            } else {
                return Ok((BTreeMap::new(), false));
            }
        }
    };
    let map = read_json(&index)?;
    let weights = map["weight_map"]
        .as_object()
        .ok_or_else(|| format!("{} has no weight_map", index.display()))?
        .iter()
        .filter_map(|(t, s)| Some((t.clone(), s.as_str()?.to_owned())))
        .collect();
    Ok((weights, map["metadata"]["m3tis_pack_file"].is_string()))
}

/// Refuse a partly downloaded checkpoint: every shard `model.safetensors.index.json` lists must
/// be present, and every shard must be as long as its header says. Returns the index's
/// tensor-to-shard map, which still names the tensors of missing shards.
fn check_shards(dir: &Path) -> Result<BTreeMap<String, String>> {
    let (listed, _) = checkpoint_index(dir)?;
    check_listed(dir, &listed)?;
    let mut present: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot list {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    present.sort();
    for shard in &present {
        check_shard(shard)?;
    }
    Ok(listed)
}

/// Refuse a checkpoint missing a shard its index lists.
fn check_listed(dir: &Path, listed: &BTreeMap<String, String>) -> Result<()> {
    let shards: BTreeSet<&String> = listed.values().collect();
    let missing: Vec<&str> = shards
        .iter()
        .filter(|s| !dir.join(s).is_file())
        .map(|s| s.as_str())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{} is incomplete: {} of the {} shards that {INDEX_NAME} lists are missing ({}). \
             Finish the download (for example 'm3tis pull'), then retry.",
            dir.display(),
            missing.len(),
            shards.len(),
            missing.join(", ")
        )
        .into());
    }
    Ok(())
}

impl Plan {
    fn open(dir: &Path, force_indexed: bool, prune_dead_exp: Option<u8>) -> Result<Self> {
        if let Some(exp) = prune_dead_exp
            && !(1..=254).contains(&exp)
        {
            return Err(format!(
                "invalid --prune-dead-exp {exp}: expected a UE8M0 biased exponent in 1..=254 (default {DEFAULT_PRUNE_DEAD_EXP} = 2^-15)"
            )
            .into());
        }
        let arch = detect_model_arch(dir).ok();
        if matches!(arch, Some(ModelArch::Mistral5)) {
            let _listed = check_shards(dir)?;
            let index = open_index(dir)?;
            return Self::open_mistral5(dir, index, prune_dead_exp);
        }
        if prune_dead_exp.is_some() {
            return Err(
                "--prune-dead / --prune-dead-exp is only supported for Mistral 5 (NemoChonk) MXFP4 checkpoints"
                    .into(),
            );
        }
        let config = dir.join("config.json");
        let cfg = read_json(&config)?;
        let text = cfg.get("text_config").unwrap_or(&cfg);
        let n_layers = text["num_hidden_layers"]
            .as_u64()
            .ok_or_else(|| format!("{} has no num_hidden_layers", config.display()))?
            as usize;
        let experts = text
            .get("n_routed_experts")
            .or_else(|| text.get("num_experts"))
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                format!(
                    "{} has no num_experts or n_routed_experts",
                    config.display()
                )
            })? as usize;
        // The GLM-5.3 loader has its geometry and tensor prefix built in (`Glm53Config`), and
        // `detect_model_arch` maps GLM-4.x (`glm4_moe`) to it too: refuse anything else before
        // writing tens of GB the loader cannot use.
        let glm = matches!(arch, Some(ModelArch::Glm5Next)).then(Glm53Config::default);
        if let Some(g) = &glm {
            let model_type = text["model_type"]
                .as_str()
                .or(cfg["model_type"].as_str())
                .unwrap_or("unknown");
            if !matches!(model_type, "glm5_next" | "glm5_next_text")
                || (n_layers, experts) != (g.num_layers, g.num_experts)
            {
                return Err(format!(
                    "{} is a {model_type} checkpoint with {n_layers} layers x {experts} experts, but the \
                     GLM loader runs only GLM-5.3 (glm5_next, {} layers x {} experts), so m3tis builds no \
                     expert pack for it.",
                    dir.display(),
                    g.num_layers,
                    g.num_experts
                )
                .into());
            }
        }
        let listed = check_shards(dir)?;
        let index = open_index(dir)?;
        if matches!(arch, Some(ModelArch::Ernie55)) {
            return Self::open_ernie(index, &listed, text, n_layers, experts);
        }
        if arch == Some(ModelArch::DeepseekV4) {
            return Self::open_deepseek(index, &cfg, false, force_indexed);
        }
        let prefix = EXPERT_PREFIXES
            .into_iter()
            .find(|p| {
                index
                    .tensors
                    .keys()
                    .any(|n| n.ends_with(".trellis") && expert_layer(n, p).is_some())
            })
            .ok_or_else(|| {
                format!(
                    "no routed-expert .trellis tensors in {}; is this an EXL3 MoE checkpoint?",
                    dir.display()
                )
            })?;
        if glm.is_some() && prefix != GLM_PREFIX {
            return Err(format!(
                "{}: the GLM-5.3 loader reads experts under {GLM_PREFIX}, but this checkpoint has them under {prefix}",
                dir.display()
            )
            .into());
        }
        // Every layer the loader reads experts for: all of them for Flash-Next and Qwen3.5-MoE
        // (bar any `mlp_only_layers`), GLM-5.3's sparse layers, and any layer the shard index
        // lists experts for.
        let dense: BTreeSet<u64> = text["mlp_only_layers"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        let moe: BTreeSet<usize> = (0..n_layers)
            .filter(|&l| match &glm {
                Some(g) => g.is_moe(l),
                None => !dense.contains(&(l as u64)),
            })
            .chain(
                listed
                    .keys()
                    .chain(index.tensors.keys())
                    .filter(|n| is_routed_trellis(n))
                    .filter_map(|n| expert_layer(n, prefix)),
            )
            .collect();
        let name = |layer: usize, expert: usize, proj: &str| {
            format!("{prefix}layers.{layer}.mlp.experts.{expert}.{proj}.trellis")
        };
        let missing: Vec<String> = moe
            .iter()
            .flat_map(|&l| (0..experts).flat_map(move |e| PROJS.map(|p| name(l, e, p))))
            .filter(|n| !index.tensors.contains_key(n))
            .collect();
        if !missing.is_empty() {
            let shards: BTreeSet<&str> = missing
                .iter()
                .filter_map(|n| listed.get(n).map(String::as_str))
                .collect();
            let held = if shards.is_empty() {
                "no shard has them".to_owned()
            } else {
                format!(
                    "{INDEX_NAME} puts them in {}",
                    shards.into_iter().collect::<Vec<_>>().join(", ")
                )
            };
            return Err(format!(
                "{} is incomplete: {} of the {} routed-expert trellises for {} MoE layers x {experts} \
                 experts are missing, for example {} ({held}).",
                dir.display(),
                missing.len(),
                moe.len() * experts * 3,
                moe.len(),
                missing[0],
            )
            .into());
        }
        let mut tensors = Vec::with_capacity(moe.len() * experts);
        let (mut max_lens, mut min_lens) = ([0u64; 3], [u64::MAX; 3]);
        let mut widths = BTreeSet::new();
        for &layer in &moe {
            for expert in 0..experts {
                let mut trellis = |p: usize| -> Result<Projection> {
                    let n = name(layer, expert, PROJS[p]);
                    let loc = &index.tensors[&n];
                    let s = &loc.shape;
                    if s.len() != 3 || s[2] % 8 != 0 || !(16..=128).contains(&s[2]) {
                        return Err(format!("invalid EXL3 trellis shape for {n}: {s:?}").into());
                    }
                    let (bytes, k2) = (loc.nbytes as u64, (s[2] / 8) as u8);
                    max_lens[p] = max_lens[p].max(bytes);
                    min_lens[p] = min_lens[p].min(bytes);
                    widths.insert(k2);
                    Ok(Projection {
                        data: ShardSpan::new(n, loc),
                        scales: None,
                        k2,
                    })
                };
                tensors.push([trellis(0)?, trellis(1)?, trellis(2)?]);
            }
        }
        let version = if max_lens == min_lens && widths == BTreeSet::from([6]) && !force_indexed {
            PackVersion::V1Uniform
        } else if widths.iter().any(|k2| k2 % 2 == 1) {
            PackVersion::V3HalfBit
        } else {
            PackVersion::V2MixedZipf
        };
        Ok(Self {
            sources: expert_shards(&index, is_routed_trellis),
            index,
            layers: moe.len(),
            experts,
            tensors,
            max_lens,
            version,
            mistral5_prune: None,
        })
    }

    fn open_deepseek(
        index: SafetensorsIndex,
        config: &Value,
        dspark: bool,
        force_indexed: bool,
    ) -> Result<Self> {
        let cfg = m3tis_models::deepseek_v4::DeepseekV4Config::parse(&serde_json::to_vec(config)?)?;
        let (h, i) = (cfg.h, cfg.inter);
        let (prefix, layers, experts) = if dspark {
            let ds = cfg.dspark.as_ref().ok_or("missing DSpark config")?;
            ("mtp", ds.layers, ds.experts)
        } else {
            ("layers", cfg.layers, cfg.experts)
        };
        let exl = index
            .tensors
            .contains_key(&format!("{prefix}.0.ffn.experts.0.w1.trellis"));
        let mx8 = index
            .tensors
            .contains_key(&format!("{prefix}.0.ffn.experts.0.w1.weight_scale"));
        use m3tis_models::deepseek_v4::config::ExpertKind;
        if exl != (cfg.kind == ExpertKind::Exl3) || mx8 != (cfg.kind == ExpertKind::Mxfp8) {
            return Err("DeepSeek expert tensors disagree with quantization_config".into());
        }
        let mut tensors = Vec::new();
        let mut max_lens = [0; 3];
        let mut widths = BTreeSet::new();
        for l in 0..layers {
            for e in 0..experts {
                let mut projection = |p: usize| -> Result<Projection> {
                    let base = format!("{prefix}.{l}.ffn.experts.{e}.{}", ERNIE_PROJS[p]);
                    let (n, k) = if p == 2 { (h, i) } else { (i, h) };
                    let proj = if exl {
                        let key = format!("{base}.trellis");
                        let tr = index.get(&key)?;
                        let shape = &tr.shape;
                        if k % 128 != 0
                            || n % 128 != 0
                            || shape.len() != 3
                            || shape[..2] != [k / 16, n / 16]
                            || !(16..=128).contains(&shape[2])
                            || shape[2] % 8 != 0
                            || tr.nbytes != shape.iter().product::<usize>() * 2
                            || !index.tensors.contains_key(&format!("{base}.mul1"))
                            || index.tensors.contains_key(&format!("{base}.out_scales"))
                        {
                            return Err(format!("invalid MUL1 trellis {key}").into());
                        }
                        for (suffix, len) in [("suh", k), ("svh", n)] {
                            let scale = index.get(&format!("{base}.{suffix}"))?;
                            if scale.dtype != "F16"
                                || scale.shape != [len]
                                || scale.nbytes != len * 2
                            {
                                return Err(format!("invalid {base}.{suffix}").into());
                            }
                        }
                        let k2 = (shape[2] / 8) as u8;
                        widths.insert(k2);
                        Projection {
                            data: ShardSpan::new(key, tr),
                            scales: None,
                            k2,
                        }
                    } else {
                        let key = format!("{base}.weight");
                        let sk = format!("{base}.{}", if mx8 { "weight_scale" } else { "scale" });
                        let w = index.get(&key)?;
                        let sc = index.get(&sk)?;
                        let cols = if mx8 { k } else { k / 2 };
                        let valid = if mx8 {
                            matches!(w.dtype.as_str(), "F8_E4M3" | "F8_E4M3FN") && sc.dtype == "U8"
                        } else {
                            matches!(w.dtype.as_str(), "I8" | "U8")
                                && matches!(sc.dtype.as_str(), "F8_E8M0" | "U8")
                        };
                        if !valid
                            || w.shape != [n, cols]
                            || w.nbytes != n * cols
                            || sc.shape != [n, k / 32]
                            || sc.nbytes != n * k / 32
                        {
                            return Err(format!("invalid DeepSeek native expert {base}").into());
                        }
                        Projection {
                            data: ShardSpan::new(key, w),
                            scales: Some(ShardSpan::new(sk, sc)),
                            k2: if mx8 { 16 } else { 8 },
                        }
                    };
                    if proj.len() > u32::MAX as u64 - 4095 {
                        return Err(format!("oversized {base}").into());
                    }
                    max_lens[p] = max_lens[p].max(proj.len());
                    Ok(proj)
                };
                tensors.push([projection(0)?, projection(1)?, projection(2)?]);
            }
        }
        let version = if !exl {
            if mx8 {
                PackVersion::V5Mxfp8
            } else {
                PackVersion::V4Mxfp4
            }
        } else if !force_indexed && widths == BTreeSet::from([6]) {
            PackVersion::V1Uniform
        } else if widths.iter().any(|k| k % 2 != 0) {
            PackVersion::V3HalfBit
        } else {
            PackVersion::V2MixedZipf
        };
        Ok(Self {
            sources: expert_shards(
                &index,
                if dspark {
                    is_dspark_expert
                } else {
                    is_deepseek_expert
                },
            ),
            index,
            layers,
            experts,
            tensors,
            max_lens,
            version,
            mistral5_prune: None,
        })
    }

    fn open_ernie(
        index: SafetensorsIndex,
        listed: &BTreeMap<String, String>,
        config: &Value,
        n_layers: usize,
        experts: usize,
    ) -> Result<Self> {
        let first = config["first_k_dense_replace"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= n_layers)
            .ok_or("invalid first_k_dense_replace for ERNIE-5.5")?;
        let mtp: BTreeSet<usize> = listed
            .keys()
            .chain(index.tensors.keys())
            .filter_map(|name| match ernie_expert_layer(name) {
                Some(("mtp", l)) => Some(l),
                _ => None,
            })
            .collect();
        if mtp.iter().copied().ne(0..mtp.len()) {
            return Err(
                "ERNIE-5.5 DSpark routed expert layers must be contiguous from model.mtp.0".into(),
            );
        }
        let max_dimension = u16::MAX as usize + 1;
        let layers = (n_layers - first)
            .checked_add(mtp.len())
            .filter(|n| (1..=max_dimension).contains(n))
            .ok_or("invalid routed layer count for ERNIE-5.5")?;
        if !(1..=max_dimension).contains(&experts)
            || (layers as u64) * (experts as u64) > u32::MAX as u64
        {
            return Err("invalid routed expert count for ERNIE-5.5".into());
        }

        let mut tensors = Vec::new();
        let mut max_lens = [0; 3];
        let layer_names = (first..n_layers)
            .map(|l| format!("model.layers.{l}"))
            .chain(mtp.into_iter().map(|l| format!("model.mtp.{l}")));
        for layer in layer_names {
            for expert in 0..experts {
                let mut projection = |p: usize| -> Result<Projection> {
                    let name = format!(
                        "{layer}.block_sparse_moe.experts.{expert}.{}",
                        ERNIE_PROJS[p]
                    );
                    let parsed = ernie_projection(&index, &name)?;
                    max_lens[p] = max_lens[p].max(parsed.len());
                    Ok(parsed)
                };
                tensors.push([projection(0)?, projection(1)?, projection(2)?]);
            }
        }
        Ok(Self {
            sources: expert_shards(&index, is_ernie_expert),
            index,
            layers,
            experts,
            tensors,
            max_lens,
            version: PackVersion::V4Mxfp4,
            mistral5_prune: None,
        })
    }

    fn open_mistral5(
        dir: &Path,
        index: SafetensorsIndex,
        prune_dead_exp: Option<u8>,
    ) -> Result<Self> {
        use m3tis_models::mistral5::config::{FfnKind, Mistral5Config};
        let cfg = Mistral5Config::from_ckpt_dir(dir)?;
        let experts = cfg.num_experts;
        let mut layer_prefixes: Vec<String> = Vec::with_capacity(cfg.total_pack_layers_with_mtp());
        for block in &cfg.blocks {
            if let FfnKind::Moe { ffn_slot, .. } = block.ffn {
                let mp = format!("layers.{}", block.mixer_slot);
                let pref = if index
                    .tensors
                    .contains_key(&format!("{mp}.experts.0.w1.weight"))
                {
                    mp
                } else {
                    format!("layers.{ffn_slot}")
                };
                layer_prefixes.push(pref);
            }
        }
        if let Some(mc) = &cfg.mtp
            && mc.is_moe
        {
            for i in 0..mc.n_layers {
                let p = format!("mtp_layers.{i}");
                if index
                    .tensors
                    .contains_key(&format!("{p}.experts.0.w1.weight"))
                {
                    layer_prefixes.push(p);
                }
            }
        }
        if layer_prefixes.len() < cfg.num_moe_layers {
            return Err(format!(
                "Mistral 5 checkpoint missing routed expert layers: found {}, expected at least {}",
                layer_prefixes.len(),
                cfg.num_moe_layers
            )
            .into());
        }
        let total_experts = layer_prefixes.len() * experts;
        let mut tensors = Vec::with_capacity(total_experts);
        let mut all_raw: Vec<Mistral5RawSpans> = if prune_dead_exp.is_some() {
            Vec::with_capacity(total_experts)
        } else {
            Vec::new()
        };
        let mut max_lens = [0u64; 3];
        for pref in &layer_prefixes {
            for expert in 0..experts {
                let ep = format!("{pref}.experts.{expert}");
                let ([w1_lo, w1_hi, w2], raw) = mistral5_projections(
                    &index,
                    &ep,
                    cfg.expert_hidden_dim,
                    cfg.expert_latent_dim,
                )?;
                max_lens[0] = max_lens[0].max(w1_lo.len());
                max_lens[1] = max_lens[1].max(w1_hi.len());
                max_lens[2] = max_lens[2].max(w2.len());
                tensors.push([w1_lo, w1_hi, w2]);
                if prune_dead_exp.is_some() {
                    all_raw.push(raw);
                }
            }
        }

        let mistral5_prune = if let Some(prune_exp) = prune_dead_exp {
            if cfg.expert_hidden_dim < 32
                || cfg.expert_hidden_dim % 32 != 0
                || cfg.expert_latent_dim == 0
                || cfg.expert_latent_dim % 32 != 0
            {
                return Err(format!(
                    "unsupported Mistral 5 MoE dims for --prune-dead: hidden={}, latent={}",
                    cfg.expert_hidden_dim, cfg.expert_latent_dim
                )
                .into());
            }
            let scan_t0 = Instant::now();
            // Scan w1.weight_scale in shard-offset order so even spinning HDDs stream sequentially.
            let mut order: Vec<usize> = (0..total_experts).collect();
            order.sort_unstable_by_key(|&k| (all_raw[k].w1_s.shard, all_raw[k].w1_s.offset));
            let mut keep_rows = vec![Vec::<u32>::new(); total_experts];
            let mut scale_buf = vec![0u8; cfg.expert_hidden_dim * (cfg.expert_latent_dim / 32)];
            let mut pruned_cnt = 0usize;
            let mut total_kept_rows = 0u64;
            for key in order {
                let span = &all_raw[key].w1_s;
                index
                    .shard_file(span.shard)?
                    .read_exact_at(&mut scale_buf, span.offset)
                    .map_err(|e| {
                        format!(
                            "cannot read {} ({} bytes at offset {}) from {}: {e}",
                            span.name,
                            span.bytes,
                            span.offset,
                            index.shards[span.shard].display()
                        )
                    })?;
                let kept = select_live_mxfp4_rows(
                    &scale_buf,
                    cfg.expert_hidden_dim,
                    cfg.expert_latent_dim / 32,
                    prune_exp,
                );
                if kept.len() < cfg.expert_hidden_dim {
                    pruned_cnt += 1;
                    total_kept_rows += kept.len() as u64;
                    keep_rows[key] = kept;
                } else {
                    total_kept_rows += cfg.expert_hidden_dim as u64;
                }
            }

            // Update planned component lengths and max_lens to exact pruned sizes.
            let lat = cfg.expert_latent_dim as u64;
            let full_bytes: u64 = tensors
                .iter()
                .flatten()
                .map(|p| align4k(p.len()))
                .sum();
            max_lens = [0u64; 3];
            let mut raw_spans: Vec<Option<Mistral5RawSpans>> = Vec::with_capacity(total_experts);
            for (key, raw) in all_raw.into_iter().enumerate() {
                if !keep_rows[key].is_empty() {
                    let e_h = keep_rows[key].len() as u64;
                    let e_half = e_h / 2;
                    let w1_w_bytes = e_half * (lat / 2);
                    let w1_s_bytes = e_half * (lat / 32);
                    let w2_w_bytes = lat * e_half;
                    let w2_s_bytes = lat * (e_h / 32);
                    tensors[key][0].data.bytes = w1_w_bytes;
                    tensors[key][0].scales.as_mut().unwrap().bytes = w1_s_bytes;
                    tensors[key][1].data.bytes = w1_w_bytes;
                    tensors[key][1].scales.as_mut().unwrap().bytes = w1_s_bytes;
                    tensors[key][2].data.bytes = w2_w_bytes;
                    tensors[key][2].scales.as_mut().unwrap().bytes = w2_s_bytes;
                    raw_spans.push(Some(raw));
                } else {
                    raw_spans.push(None);
                }
                for p in 0..3 {
                    max_lens[p] = max_lens[p].max(tensors[key][p].len());
                }
            }
            let pruned_bytes: u64 = tensors
                .iter()
                .flatten()
                .map(|p| align4k(p.len()))
                .sum();
            let mean_pct = 100.0 * total_kept_rows as f64
                / (total_experts as f64 * cfg.expert_hidden_dim as f64);
            println!(
                "[m3tis pack] dead-neuron scan (exp<{prune_exp}) in {:.1}s: {pruned_cnt}/{total_experts} experts compacted, mean width {mean_pct:.1}% ({:.2} vs {:.2} GB, -{:.2} GB)",
                scan_t0.elapsed().as_secs_f64(),
                pruned_bytes as f64 / 1e9,
                full_bytes as f64 / 1e9,
                full_bytes.saturating_sub(pruned_bytes) as f64 / 1e9,
            );
            Some(Mistral5PrunePlan {
                prune_exp,
                expert_hidden: cfg.expert_hidden_dim,
                expert_latent: cfg.expert_latent_dim,
                keep_rows,
                raw_spans,
            })
        } else {
            None
        };

        Ok(Self {
            sources: expert_shards(&index, is_mistral5_expert),
            index,
            layers: layer_prefixes.len(),
            experts,
            tensors,
            max_lens,
            version: PackVersion::V4Mxfp4,
            mistral5_prune,
        })
    }

    fn magic(&self) -> &'static [u8; 8] {
        match self.version {
            PackVersion::V1Uniform => MAGIC_V1,
            PackVersion::V2MixedZipf => MAGIC_V2,
            PackVersion::V3HalfBit => MAGIC_V3,
            PackVersion::V4Mxfp4 => MAGIC_V4,
            PackVersion::V5Mxfp8 => MAGIC_V5,
        }
    }

    fn total_bytes(&self) -> u64 {
        if self.version == PackVersion::V1Uniform {
            4096 + self.tensors.len() as u64 * self.max_lens.map(align4k).iter().sum::<u64>()
        } else {
            let slabs: u64 = self
                .tensors
                .iter()
                .flatten()
                .map(|p| align4k(p.len()))
                .sum();
            4096 + slabs + (self.tensors.len() * TOC_RECORD) as u64
        }
    }

    /// Write the pack to `out` from offset 0 and return its length.
    fn write(&self, out: &File, started: Instant) -> Result<u64> {
        let uniform = self.version == PackVersion::V1Uniform;
        let mut w = BufWriter::with_capacity(16 << 20, out);
        let strides = self.max_lens.map(align4k);
        let zeros = [0u8; 4096];
        let mut header = [0u8; 4096];
        header[..8].copy_from_slice(self.magic());
        header[8..12].copy_from_slice(&(self.layers as u32).to_le_bytes());
        header[12..16].copy_from_slice(&(self.experts as u32).to_le_bytes());
        if uniform {
            for (i, v) in strides.iter().chain(&self.max_lens).enumerate() {
                header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
            }
            w.write_all(&header)?;
        } else {
            // The indexed header needs the TOC offset: it goes in after the slabs.
            w.write_all(&zeros)?;
        }
        let mut written = 4096u64;
        let mut toc = Vec::with_capacity(if uniform {
            0
        } else {
            self.tensors.len() * TOC_RECORD
        });
        let mut buf = Vec::new();
        let read_span = |span: &ShardSpan, dst: &mut Vec<u8>| -> Result<()> {
            dst.resize(span.bytes as usize, 0);
            self.index
                .shard_file(span.shard)?
                .read_exact_at(dst, span.offset)
                .map_err(|e| {
                    format!(
                        "cannot read {} ({} bytes at offset {}) from {}: {e}",
                        span.name,
                        span.bytes,
                        span.offset,
                        self.index.shards[span.shard].display()
                    )
                    .into()
                })
        };

        if let Some(prune) = &self.mistral5_prune {
            // Process experts in small batches: sequential disk read + parallel multi-core OCP MXFP4
            // hole-filled w2 repack + sequential buffered write. Verbatim experts bypass repack.
            let batch_size = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 16))
                .unwrap_or(4);
            let mut total_stats = RepackStats::default();
            let mut key = 0usize;
            while key < self.tensors.len() {
                let batch_end = (key + batch_size).min(self.tensors.len());
                struct RepackJob<'a> {
                    key: usize,
                    w1_w: Vec<u8>,
                    w1_s: Vec<u8>,
                    w2_w: Vec<u8>,
                    w2_s: Vec<u8>,
                    keep: &'a [u32],
                }
                let mut jobs: Vec<RepackJob<'_>> = Vec::new();
                for k in key..batch_end {
                    if let Some(raw) = &prune.raw_spans[k] {
                        let mut w1_w = Vec::new();
                        let mut w1_s = Vec::new();
                        let mut w2_w = Vec::new();
                        let mut w2_s = Vec::new();
                        read_span(&raw.w1_w, &mut w1_w)?;
                        read_span(&raw.w1_s, &mut w1_s)?;
                        read_span(&raw.w2_w, &mut w2_w)?;
                        read_span(&raw.w2_s, &mut w2_s)?;
                        jobs.push(RepackJob {
                            key: k,
                            w1_w,
                            w1_s,
                            w2_w,
                            w2_s,
                            keep: &prune.keep_rows[k],
                        });
                    }
                }
                let mut repacked_map: Vec<Option<[Vec<u8>; 3]>> = vec![None; batch_end - key];
                if !jobs.is_empty() {
                    let results: Vec<(usize, std::result::Result<([Vec<u8>; 3], RepackStats), String>)> =
                        std::thread::scope(|sc| {
                            let handles: Vec<_> = jobs
                                .iter()
                                .map(|job| {
                                    let k = job.key;
                                    let eh = prune.expert_hidden;
                                    let lat = prune.expert_latent;
                                    sc.spawn(move || {
                                        (
                                            k,
                                            prune_mistral5_expert(
                                                &job.w1_w, &job.w1_s, &job.w2_w, &job.w2_s, eh, lat,
                                                job.keep,
                                            ),
                                        )
                                    })
                                })
                                .collect();
                            handles
                                .into_iter()
                                .map(|h| h.join().expect("MXFP4 repack worker panicked"))
                                .collect()
                        });
                    for (k, res) in results {
                        let (comps, st) = res?;
                        total_stats.add(&st);
                        repacked_map[k - key] = Some(comps);
                    }
                }

                for k in key..batch_end {
                    let expert = &self.tensors[k];
                    let mut record = [0u8; TOC_RECORD];
                    if let Some(comps) = repacked_map[k - key].take() {
                        for (p, proj) in expert.iter().enumerate() {
                            let bytes = &comps[p];
                            let len = proj.len();
                            if bytes.len() as u64 != len {
                                return Err(format!(
                                    "pruned expert {k} component {p} length {} != planned {len}",
                                    bytes.len()
                                )
                                .into());
                            }
                            w.write_all(bytes)?;
                            let stride = align4k(len);
                            w.write_all(&zeros[..(stride - len) as usize])?;
                            record[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
                            record[24 + 4 * p..28 + 4 * p]
                                .copy_from_slice(&(len as u32).to_le_bytes());
                            record[36 + 4 * p..40 + 4 * p]
                                .copy_from_slice(&(stride as u32).to_le_bytes());
                            record[52 + p] = proj.k2;
                            written += stride;
                        }
                    } else {
                        for (p, proj) in expert.iter().enumerate() {
                            for t in std::iter::once(&proj.data).chain(proj.scales.iter()) {
                                read_span(t, &mut buf)?;
                                w.write_all(&buf)?;
                            }
                            let len = proj.len();
                            let stride = align4k(len);
                            w.write_all(&zeros[..(stride - len) as usize])?;
                            record[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
                            record[24 + 4 * p..28 + 4 * p]
                                .copy_from_slice(&(len as u32).to_le_bytes());
                            record[36 + 4 * p..40 + 4 * p]
                                .copy_from_slice(&(stride as u32).to_le_bytes());
                            record[52 + p] = proj.k2;
                            written += stride;
                        }
                    }
                    record[48..52].copy_from_slice(&(k as u32).to_le_bytes());
                    toc.extend_from_slice(&record);
                    let layer = (k + 1) / self.experts;
                    if (k + 1) % self.experts == 0 && (layer % 6 == 0 || layer == self.layers) {
                        let (gb, secs) = (written as f64 / 1e9, started.elapsed().as_secs_f64());
                        println!(
                            "[m3tis pack]   layer {layer}/{} | {gb:.1} of {:.1} GB written in {secs:.1}s ({:.2} GB/s)",
                            self.layers,
                            self.total_bytes() as f64 / 1e9,
                            gb / secs.max(1e-6)
                        );
                    }
                }
                key = batch_end;
            }
            if total_stats.total_elems > 0 {
                let total_blks = total_stats.verbatim_blocks + total_stats.repacked_blocks;
                let verb_pct = 100.0 * total_stats.verbatim_blocks as f64 / total_blks.max(1) as f64;
                let chg_pct = 100.0 * total_stats.changed_elems as f64
                    / total_stats.total_elems.max(1) as f64;
                let rel_rms = if total_stats.ref_sq > 0.0 {
                    (total_stats.err_sq / total_stats.ref_sq).sqrt()
                } else {
                    0.0
                };
                println!(
                    "[m3tis pack] w2 repack summary (compacted experts): {verb_pct:.1}% blocks verbatim, {chg_pct:.2}% live w2 elems changed, repacked-block rms rel err {rel_rms:.4}"
                );
            }
        } else {
            for (key, expert) in self.tensors.iter().enumerate() {
                let mut record = [0u8; TOC_RECORD];
                for (p, proj) in expert.iter().enumerate() {
                    for t in std::iter::once(&proj.data).chain(proj.scales.iter()) {
                        read_span(t, &mut buf)?;
                        w.write_all(&buf)?;
                    }
                    let len = proj.len();
                    let stride = if uniform { strides[p] } else { align4k(len) };
                    w.write_all(&zeros[..(stride - len) as usize])?;
                    // "<QQQIIIIIIIBBB9x": offsets, lengths, aligned lengths, Zipf rank (the key), widths.
                    record[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
                    record[24 + 4 * p..28 + 4 * p].copy_from_slice(&(len as u32).to_le_bytes());
                    record[36 + 4 * p..40 + 4 * p].copy_from_slice(&(stride as u32).to_le_bytes());
                    record[52 + p] = if self.version == PackVersion::V2MixedZipf {
                        proj.k2 / 2
                    } else {
                        proj.k2
                    };
                    written += stride;
                }
                record[48..52].copy_from_slice(&(key as u32).to_le_bytes());
                if !uniform {
                    toc.extend_from_slice(&record);
                }
                let layer = (key + 1) / self.experts;
                if (key + 1) % self.experts == 0 && (layer % 6 == 0 || layer == self.layers) {
                    let (gb, secs) = (written as f64 / 1e9, started.elapsed().as_secs_f64());
                    println!(
                        "[m3tis pack]   layer {layer}/{} | {gb:.1} of {:.1} GB written in {secs:.1}s ({:.2} GB/s)",
                        self.layers,
                        self.total_bytes() as f64 / 1e9,
                        gb / secs.max(1e-6)
                    );
                }
            }
        }
        if !uniform {
            let toc_offset = written;
            w.write_all(&toc)?;
            written += toc.len() as u64;
            for (i, v) in [toc_offset, toc.len() as u64]
                .iter()
                .chain(&strides)
                .enumerate()
            {
                header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
            }
            w.seek(SeekFrom::Start(0))?;
            w.write_all(&header[..56])?;
        }
        w.flush()?;
        Ok(written)
    }
}

fn ernie_projection(index: &SafetensorsIndex, prefix: &str) -> Result<Projection> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.weight_scale_inv");
    let weight = index.get(&weight_name)?;
    let [rows, cols] = weight.shape.as_slice() else {
        return Err(format!(
            "{weight_name} must have two dimensions, got {:?}",
            weight.shape
        )
        .into());
    };
    // Each weight byte holds two FP4 values. One E8M0 scale covers 32 values.
    if !matches!(weight.dtype.as_str(), "I8" | "U8")
        || *rows == 0
        || *cols == 0
        || cols % 16 != 0
        || rows.checked_mul(*cols) != Some(weight.nbytes)
    {
        return Err(format!(
            "{weight_name} must have I8 or U8 dtype and a nonempty shape with columns divisible by 16, matching its byte count. Got {} {:?} ({} bytes)",
            weight.dtype, weight.shape, weight.nbytes
        ).into());
    }
    let scales = index.get(&scale_name)?;
    let expected = [*rows, cols / 16];
    if !matches!(scales.dtype.as_str(), "F8_E8M0" | "U8")
        || scales.shape != expected
        || rows.checked_mul(expected[1]) != Some(scales.nbytes)
    {
        return Err(format!(
            "{scale_name} must have F8_E8M0 or U8 dtype and shape {expected:?}, matching its byte count. Got {} {:?} ({} bytes)",
            scales.dtype, scales.shape, scales.nbytes
        ).into());
    }
    if weight
        .nbytes
        .checked_add(scales.nbytes)
        .is_none_or(|len| len > u32::MAX as usize - 4095)
    {
        return Err(format!("{prefix} is too large for an indexed pack projection").into());
    }
    Ok(Projection {
        data: ShardSpan::new(weight_name, weight),
        scales: Some(ShardSpan::new(scale_name, scales)),
        k2: 8,
    })
}

/// Split Mistral 5's 2-matrix MXFP4 expert (`w1 [E_h, E_lat/2]`, `w2 [E_lat, E_h/2]`) into
/// `[w1_lo, w1_hi, w2]` zero-copy shard spans matching M3TISPK4's 3-component slab catalog,
/// plus the raw spans needed if `--prune-dead` compacts this expert.
fn mistral5_projections(
    index: &SafetensorsIndex,
    prefix: &str,
    expert_hidden: usize,
    expert_latent: usize,
) -> Result<([Projection; 3], Mistral5RawSpans)> {
    let half_h = expert_hidden / 2;
    let w1_w_name = format!("{prefix}.w1.weight");
    let w1_s_name = format!("{prefix}.w1.weight_scale");
    let w2_w_name = format!("{prefix}.w2.weight");
    let w2_s_name = format!("{prefix}.w2.weight_scale");

    let w1_w = index.get(&w1_w_name)?;
    let w1_s = index.get(&w1_s_name)?;
    let w2_w = index.get(&w2_w_name)?;
    let w2_s = index.get(&w2_s_name)?;

    let w1_w_exp = [expert_hidden, expert_latent / 2];
    let w1_s_exp = [expert_hidden, expert_latent / 32];
    let w2_w_exp = [expert_latent, expert_hidden / 2];
    let w2_s_exp = [expert_latent, expert_hidden / 32];

    let check = |name: &str, loc: &TensorLoc, exp: [usize; 2]| -> Result<()> {
        if !matches!(loc.dtype.as_str(), "U8" | "I8" | "F8_E8M0")
            || loc.shape != exp
            || exp[0].checked_mul(exp[1]) != Some(loc.nbytes)
        {
            return Err(format!(
                "invalid Mistral 5 MXFP4 tensor {name}: expected U8/F8_E8M0 {exp:?}, got {} {:?} ({} bytes)",
                loc.dtype, loc.shape, loc.nbytes
            )
            .into());
        }
        Ok(())
    };
    check(&w1_w_name, w1_w, w1_w_exp)?;
    check(&w1_s_name, w1_s, w1_s_exp)?;
    check(&w2_w_name, w2_w, w2_w_exp)?;
    check(&w2_s_name, w2_s, w2_s_exp)?;

    let w1_half_w_bytes = (half_h * (expert_latent / 2)) as u64;
    let w1_half_s_bytes = (half_h * (expert_latent / 32)) as u64;

    let raw = Mistral5RawSpans {
        w1_w: ShardSpan::new(w1_w_name.clone(), w1_w),
        w1_s: ShardSpan::new(w1_s_name.clone(), w1_s),
        w2_w: ShardSpan::new(w2_w_name.clone(), w2_w),
        w2_s: ShardSpan::new(w2_s_name.clone(), w2_s),
    };

    let w1_lo = Projection {
        data: ShardSpan {
            name: format!("{w1_w_name}[lo]"),
            shard: w1_w.shard_idx,
            offset: w1_w.file_offset,
            bytes: w1_half_w_bytes,
        },
        scales: Some(ShardSpan {
            name: format!("{w1_s_name}[lo]"),
            shard: w1_s.shard_idx,
            offset: w1_s.file_offset,
            bytes: w1_half_s_bytes,
        }),
        k2: 8,
    };
    let w1_hi = Projection {
        data: ShardSpan {
            name: format!("{w1_w_name}[hi]"),
            shard: w1_w.shard_idx,
            offset: w1_w.file_offset + w1_half_w_bytes,
            bytes: w1_half_w_bytes,
        },
        scales: Some(ShardSpan {
            name: format!("{w1_s_name}[hi]"),
            shard: w1_s.shard_idx,
            offset: w1_s.file_offset + w1_half_s_bytes,
            bytes: w1_half_s_bytes,
        }),
        k2: 8,
    };
    let w2 = Projection {
        data: ShardSpan::new(w2_w_name, w2_w),
        scales: Some(ShardSpan::new(w2_s_name, w2_s)),
        k2: 8,
    };
    Ok(([w1_lo, w1_hi, w2], raw))
}

const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Select live rows of a Mistral 5 MXFP4 `w1.weight_scale` (`[expert_hidden, n_groups]`) whose
/// maximum UE8M0 block scale is `>= prune_exp`, padded up to a multiple of `32` (`32..=expert_hidden`)
/// with the largest-scale dead rows, and arrange them via **densest-block hole-filling**:
/// keep the `target_h / 32` densest original 32-column blocks in place so intact 32/32 blocks
/// stay untouched (zero `w2` re-quantization), and fill only dead holes in partial host blocks
/// using live donor neurons from the discarded sparsest blocks.
fn select_live_mxfp4_rows(
    w1_scales: &[u8],
    expert_hidden: usize,
    n_groups: usize,
    prune_exp: u8,
) -> Vec<u32> {
    debug_assert_eq!(w1_scales.len(), expert_hidden * n_groups);
    debug_assert_eq!(expert_hidden % 32, 0);
    let mut kept = vec![false; expert_hidden];
    let mut live_cnt = 0usize;
    let mut dead: Vec<(u8, u32)> = Vec::new();
    for r in 0..expert_hidden {
        let row = &w1_scales[r * n_groups..(r + 1) * n_groups];
        let max_exp = row.iter().copied().max().unwrap_or(0);
        if max_exp >= prune_exp {
            kept[r] = true;
            live_cnt += 1;
        } else {
            dead.push((max_exp, r as u32));
        }
    }
    let target_h = live_cnt.next_multiple_of(32).clamp(32, expert_hidden);
    if target_h >= expert_hidden {
        return (0..expert_hidden as u32).collect();
    }
    let pad = target_h - live_cnt;
    if pad > 0 {
        dead.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, r) in dead.iter().take(pad) {
            kept[r as usize] = true;
        }
    }

    let n_blocks = expert_hidden / 32;
    let t_blocks = target_h / 32;
    let mut block_order: Vec<(usize, usize)> = (0..n_blocks)
        .map(|b| {
            let cnt = kept[b * 32..(b + 1) * 32].iter().filter(|&&x| x).count();
            (cnt, b)
        })
        .collect();
    // Pick the `t_blocks` densest blocks as in-place hosts (tie-break: lowest block index).
    block_order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut is_host = vec![false; n_blocks];
    for &(_, b) in block_order.iter().take(t_blocks) {
        is_host[b] = true;
    }

    let mut donors = Vec::new();
    for b in 0..n_blocks {
        if !is_host[b] {
            for j in 0..32 {
                let r = b * 32 + j;
                if kept[r] {
                    donors.push(r as u32);
                }
            }
        }
    }

    let mut perm = Vec::with_capacity(target_h);
    let mut d_idx = 0usize;
    for b in 0..n_blocks {
        if is_host[b] {
            for j in 0..32 {
                let r = b * 32 + j;
                if kept[r] {
                    perm.push(r as u32);
                } else {
                    perm.push(donors[d_idx]);
                    d_idx += 1;
                }
            }
        }
    }
    debug_assert_eq!(d_idx, donors.len());
    debug_assert_eq!(perm.len(), target_h);
    perm
}

/// Round-to-nearest-even FP4 E2M1 encoding (`0..=15`) of a pre-scaled float `v`.
#[inline]
fn quantize_e2m1_rne(v: f32) -> u8 {
    let a = v.abs();
    let code: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if v < 0.0 && code != 0 {
        code | 8
    } else {
        code
    }
}

/// Quantize a 32-element block of dequantized FP4 values into OCP MXFP4 (`16` nibble bytes + `1`
/// UE8M0 shared scale byte) using OCP `floor(log2(amax)) - 2`. Because every input is an FP4 E2M1
/// value scaled by a power of two, `amax / 2^(floor(log2(amax)) - 2)` is always in `[4.0, 6.0]`.
fn quantize_mxfp4_block(vals: &[f32; 32]) -> std::result::Result<([u8; 16], u8), String> {
    let mut amax = 0.0f32;
    for &v in vals {
        if !v.is_finite() {
            return Err("non-finite value encountered during MXFP4 block repack".to_owned());
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return Ok(([0u8; 16], 0u8));
    }
    let exp_unbiased: i32 = {
        let bits = amax.to_bits();
        let raw_exp = ((bits >> 23) & 0xFF) as i32;
        if raw_exp > 0 {
            raw_exp - 127
        } else {
            let mant = bits & 0x7F_FFFF;
            let lz = mant.leading_zeros() as i32;
            (31 - lz) - 149
        }
    };
    let s_exp = (exp_unbiased - 2 + 127).clamp(1, 254) as u8;
    let sc = f32::from_bits(u32::from(s_exp) << 23);
    let mut out = [0u8; 16];
    for i in 0..16 {
        let q0 = quantize_e2m1_rne(vals[2 * i] / sc);
        let q1 = quantize_e2m1_rne(vals[2 * i + 1] / sc);
        out[i] = q0 | (q1 << 4);
    }
    if out.iter().all(|&b| b == 0) {
        return Ok(([0u8; 16], 0u8));
    }
    Ok((out, s_exp))
}

#[derive(Default, Clone, Copy)]
struct RepackStats {
    verbatim_blocks: u64,
    repacked_blocks: u64,
    changed_elems: u64,
    total_elems: u64,
    err_sq: f64,
    ref_sq: f64,
}

impl RepackStats {
    fn add(&mut self, other: &Self) {
        self.verbatim_blocks += other.verbatim_blocks;
        self.repacked_blocks += other.repacked_blocks;
        self.changed_elems += other.changed_elems;
        self.total_elems += other.total_elems;
        self.err_sq += other.err_sq;
        self.ref_sq += other.ref_sq;
    }
}

/// Compact one Mistral 5 MXFP4 expert to the neuron permutation `keep_rows`
/// (`keep_rows.len() % 32 == 0`):
/// - `w1_lo`, `w1_hi`: zero-requant bit-exact row gather split evenly into `[0..half]` and `[half..kept]`.
/// - `w2`: column-sliced OCP MXFP4 repack (`[lat, kept/2]` nibbles + `[lat, kept/32]` UE8M0 scales),
///   copying intact aligned 32-column blocks verbatim and re-quantizing only hole-filled blocks.
fn prune_mistral5_expert(
    w1_w: &[u8],
    w1_s: &[u8],
    w2_w: &[u8],
    w2_s: &[u8],
    expert_hidden: usize,
    expert_latent: usize,
    keep_rows: &[u32],
) -> std::result::Result<([Vec<u8>; 3], RepackStats), String> {
    let kept_h = keep_rows.len();
    debug_assert!(kept_h >= 32 && kept_h <= expert_hidden && kept_h % 32 == 0);
    let e_half = kept_h / 2;
    let w1_row_nib = expert_latent / 2;
    let w1_row_sc = expert_latent / 32;

    // 1. w1_lo and w1_hi: zero re-quantization (exact row copy).
    let gather_w1_half = |rows: &[u32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows.len() * (w1_row_nib + w1_row_sc));
        for &r in rows {
            let r = r as usize;
            out.extend_from_slice(&w1_w[r * w1_row_nib..(r + 1) * w1_row_nib]);
        }
        for &r in rows {
            let r = r as usize;
            out.extend_from_slice(&w1_s[r * w1_row_sc..(r + 1) * w1_row_sc]);
        }
        out
    };
    let w1_lo = gather_w1_half(&keep_rows[..e_half]);
    let w1_hi = gather_w1_half(&keep_rows[e_half..]);

    // 2. w2: column-slice `[expert_latent, expert_hidden] -> [expert_latent, kept_h]`.
    let orig_w2_row_nib = expert_hidden / 2;
    let orig_w2_row_sc = expert_hidden / 32;
    let new_w2_row_nib = kept_h / 2;
    let new_w2_row_sc = kept_h / 32;
    let total_w2_nib = expert_latent * new_w2_row_nib;
    let mut w2_out = vec![0u8; total_w2_nib + expert_latent * new_w2_row_sc];
    let (dst_nibs, dst_scs) = w2_out.split_at_mut(total_w2_nib);

    // Every 32-column group whose indices are exact `[og*32 .. og*32+32]` copies verbatim.
    let aligned_orig_group: Vec<Option<usize>> = (0..new_w2_row_sc)
        .map(|g| {
            let first = keep_rows[g * 32] as usize;
            (first % 32 == 0
                && (1..32).all(|j| keep_rows[g * 32 + j] as usize == first + j))
                .then_some(first / 32)
        })
        .collect();

    let mut stats = RepackStats::default();
    let mut vals = [0.0f32; 32];
    for row in 0..expert_latent {
        let src_nib_row = &w2_w[row * orig_w2_row_nib..(row + 1) * orig_w2_row_nib];
        let src_sc_row = &w2_s[row * orig_w2_row_sc..(row + 1) * orig_w2_row_sc];
        let dst_nib_row = &mut dst_nibs[row * new_w2_row_nib..(row + 1) * new_w2_row_nib];
        let dst_sc_row = &mut dst_scs[row * new_w2_row_sc..(row + 1) * new_w2_row_sc];

        for g in 0..new_w2_row_sc {
            stats.total_elems += 32;
            if let Some(og) = aligned_orig_group[g] {
                dst_nib_row[g * 16..(g + 1) * 16]
                    .copy_from_slice(&src_nib_row[og * 16..(og + 1) * 16]);
                dst_sc_row[g] = src_sc_row[og];
                stats.verbatim_blocks += 1;
            } else {
                for j in 0..32 {
                    let c = keep_rows[g * 32 + j] as usize;
                    let sc_b = src_sc_row[c >> 5];
                    if sc_b == 255 {
                        return Err(
                            "non-finite E8M0 scale 255 encountered in Mistral 5 w2".to_owned(),
                        );
                    }
                    let sc = f32::from_bits(u32::from(sc_b) << 23);
                    let byte = src_nib_row[c >> 1];
                    let nib = if c & 1 == 0 { byte & 0xF } else { byte >> 4 };
                    vals[j] = E2M1_TABLE[nib as usize] * sc;
                }
                let (packed, sc_out) = quantize_mxfp4_block(&vals)?;
                dst_nib_row[g * 16..(g + 1) * 16].copy_from_slice(&packed);
                dst_sc_row[g] = sc_out;
                stats.repacked_blocks += 1;
                let out_sc = f32::from_bits(u32::from(sc_out) << 23);
                for i in 0..16 {
                    let q0 = packed[i] & 0xF;
                    let q1 = packed[i] >> 4;
                    let r0 = E2M1_TABLE[q0 as usize] * out_sc;
                    let r1 = E2M1_TABLE[q1 as usize] * out_sc;
                    let v0 = vals[2 * i];
                    let v1 = vals[2 * i + 1];
                    if r0 != v0 {
                        stats.changed_elems += 1;
                    }
                    if r1 != v1 {
                        stats.changed_elems += 1;
                    }
                    let d0 = (v0 - r0) as f64;
                    let d1 = (v1 - r1) as f64;
                    stats.err_sq += d0 * d0 + d1 * d1;
                    stats.ref_sq += (v0 as f64) * (v0 as f64) + (v1 as f64) * (v1 as f64);
                }
            }
        }
    }

    Ok(([w1_lo, w1_hi, w2_out], stats))
}

/// A shard changed between the stamps taken before a build read it and those taken after.
fn shards_changed(dir: &Path) -> Box<dyn Error> {
    format!(
        "a shard in {} changed while the pack was read from it. Rerun once whatever is writing \
         the shards (a download or copy) has finished",
        dir.display()
    )
    .into()
}

/// Size, modification time and symlink target (a blob id in a Hugging Face cache) of each shard.
fn shard_stamps(shards: &[PathBuf]) -> Result<Value> {
    let mut stamps = Vec::with_capacity(shards.len());
    for shard in shards {
        let m = fs::metadata(shard).map_err(|e| format!("cannot stat {}: {e}", shard.display()))?;
        stamps.push(json!({
            "name": shard.file_name().map(|n| n.to_string_lossy()),
            "bytes": m.len(),
            "mtime_ns": mtime_ns(&m).to_string(),
            "link": fs::read_link(shard).ok().map(|l| l.to_string_lossy().into_owned()),
        }));
    }
    Ok(Value::Array(stamps))
}

/// The creation time, where the filesystem keeps one: with the inode it names one file object,
/// which a write keeps and a replacement does not.
fn btime_ns(m: &fs::Metadata) -> Option<String> {
    let t = m
        .created()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    Some(t.as_nanos().to_string())
}

fn mtime_ns(m: &fs::Metadata) -> i128 {
    m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128
}

/// What a pack's source record is keyed to. A replacement changes the inode or the creation
/// time; a copy over the pack, or any write to it, changes its size or modification time.
fn pack_identity(m: &fs::Metadata) -> Value {
    json!({
        "inode": m.ino(),
        "btime_ns": btime_ns(m),
        "bytes": m.len(),
        "mtime_ns": mtime_ns(m).to_string(),
    })
}

/// The source record of `pack` when m3tis built it and nothing has written to it since: the
/// record names the pack file's own identity.
fn read_sources(pack: &Path) -> Option<Value> {
    let record: Value = serde_json::from_str(&fs::read_to_string(sources_path(pack)).ok()?).ok()?;
    let m = fs::metadata(pack).ok()?;
    (record["m3tis_pack_sources"] == SOURCES_VERSION && record["pack"] == pack_identity(&m))
        .then_some(record)
}

fn canonical_dir(dir: &Path) -> Option<String> {
    fs::canonicalize(dir)
        .ok()
        .map(|d| d.to_string_lossy().into_owned())
}

fn write_sources(pack: &Path, record: &Value) -> Result<()> {
    let path = sources_path(pack);
    let tmp = with_suffix(&path, ".tmp");
    let result = (|| -> io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(serde_json::to_string_pretty(record)?.as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, &path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(|e| format!("cannot write {}: {e}", path.display()).into())
}

/// Take the exclusive lock that `m3tis pull` and `m3tis rm` hold on a model directory, so no
/// download or removal runs under a build. Waits up to two seconds for a short holder.
fn lock_dir(dir: &Path) -> Result<File> {
    let lock = File::open(dir).map_err(|e| format!("cannot open {}: {e}", dir.display()))?;
    for _ in 0..20 {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(100)),
            Err(TryLockError::Error(e)) => {
                return Err(format!("cannot lock {}: {e}", dir.display()).into());
            }
        }
    }
    Err(format!(
        "{} is busy: another m3tis pull, rm or pack is using it. Retry when it finishes.",
        dir.display()
    )
    .into())
}

/// Open and lock `<pack>.partial`. A build that finishes renames its partial onto the pack, so a
/// lock taken through a descriptor opened just before that rename would sit on the published
/// pack: check that the path still names the locked file, and reopen if it does not.
fn lock_partial(partial: &Path, pack: &Path) -> Result<File> {
    for _ in 0..10 {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(partial)
            .map_err(|e| format!("cannot write {}: {e}", partial.display()))?;
        file.try_lock().map_err(|_| {
            format!(
                "another m3tis process is already building {}",
                pack.display()
            )
        })?;
        let held = file.metadata()?;
        match fs::symlink_metadata(partial) {
            // A partial that is also another file's name (a hard link to a pack, left by a crash
            // in `publish`'s link fallback) would be truncated with that file: drop the name and
            // start a fresh file.
            Ok(now) if (now.dev(), now.ino()) == (held.dev(), held.ino()) && held.nlink() > 1 => {
                fs::remove_file(partial)
                    .map_err(|e| format!("cannot remove {}: {e}", partial.display()))?;
            }
            Ok(now) if (now.dev(), now.ino()) == (held.dev(), held.ino()) => return Ok(file),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot stat {}: {e}", partial.display()).into()),
        }
    }
    Err(format!(
        "{} keeps being replaced; is another build running?",
        partial.display()
    )
    .into())
}

/// Where `m3tis pack <dir> [out]` writes: `out`, or `experts.m3tis` inside it when `out` is a
/// directory (or ends in `/`), or next to the shards without `out`.
pub fn pack_path(dir: &Path, out: Option<&str>) -> PathBuf {
    match out {
        None => dir.join(PACK_NAME),
        Some(o) if o.ends_with('/') || Path::new(o).is_dir() => Path::new(o).join(PACK_NAME),
        Some(o) => PathBuf::from(o),
    }
}

/// Build the routed-expert pack of the checkpoint in `dir` at `pack` (`m3tis pack`). A
/// file already at `pack` is replaced only with `force`, and only once the new pack is complete.
/// For EXL3, `force_indexed` writes `M3TISPK2` even for uniform 3-bit experts.
#[cfg(test)]
pub fn build(dir: &Path, pack: &Path, force_indexed: bool, force: bool) -> Result<PathBuf> {
    build_with_options(dir, pack, force_indexed, force, None)
}

/// [`build`] with optional Mistral 5 MXFP4 per-expert dead-neuron pruning (`prune_dead_exp`).
pub fn build_with_options(
    dir: &Path,
    pack: &Path,
    force_indexed: bool,
    force: bool,
    prune_dead_exp: Option<u8>,
) -> Result<PathBuf> {
    let _lock = lock_dir(dir)?;
    if is_companion(pack) {
        return Err("dspark_experts.m3tis is reserved for the DSpark companion".into());
    }
    if !force && fs::symlink_metadata(pack).is_ok() {
        if prune_dead_exp.is_none() && detect_model_arch(dir).ok() == Some(ModelArch::DeepseekV4) {
            let shards = Shards::scan(dir);
            require_usable(dir, pack, &shards.sources)?;
            companion(dir, false, true)?;
            return Ok(pack.to_owned());
        }
        return Err(format!(
            "{} already exists. Pass --force to replace it once the new pack is built, or delete it first.",
            pack.display()
        )
        .into());
    }
    let path = build_locked(
        dir,
        pack,
        force_indexed,
        force,
        prune_dead_exp,
        None,
        &mut || {},
    )?;
    companion(dir, force, true)?;
    Ok(path)
}

fn is_companion(pack: &Path) -> bool {
    pack.file_name().is_some_and(|n| n == DSPARK_PACK_NAME)
}

fn require_usable(dir: &Path, pack: &Path, sources: &[PathBuf]) -> Result<()> {
    match pack_state(dir, pack, Some(sources), false)? {
        PackState::Verified | PackState::Unverified => Ok(()),
        PackState::Broken(e) => Err(format!("invalid {}: {e}", pack.display()).into()),
        PackState::Stale => Err(if is_companion(pack) {
            format!(
                "{} is stale. Delete {} and rerun to rebuild only the DSpark companion.",
                pack.display(),
                pack.display()
            )
        } else {
            format!(
                "{} is stale. Rebuild with 'm3tis pack {} --force'",
                pack.display(),
                dir.display()
            )
        }
        .into()),
    }
}

fn companion(dir: &Path, force: bool, locked: bool) -> Result<()> {
    if detect_model_arch(dir).ok() != Some(ModelArch::DeepseekV4) {
        return Ok(());
    }
    let cfg =
        m3tis_models::deepseek_v4::DeepseekV4Config::parse(&fs::read(dir.join("config.json"))?)?;
    if cfg.dspark.is_none() {
        return Ok(());
    }
    let index = open_index(dir)?;
    if !index
        .tensors
        .keys()
        .any(|n| n.starts_with("mtp.0.ffn.experts.0."))
    {
        return Ok(());
    }
    let pack = dir.join(DSPARK_PACK_NAME);
    let sources = expert_shards(&index, is_dspark_expert);
    if !force && pack.try_exists()? {
        return require_usable(dir, &pack, &sources);
    }
    let _lock = if locked {
        None
    } else {
        match lock_dir(dir) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!(
                    "[m3tis pack] warning: skipping DSpark companion {}: {e}",
                    pack.display()
                );
                return Ok(());
            }
        }
    };
    if !force && pack.try_exists()? {
        return require_usable(dir, &pack, &sources);
    }
    if let Err(e) = build_locked(dir, &pack, true, force, None, None, &mut || {}) {
        eprintln!(
            "[m3tis pack] warning: skipping DSpark companion {}: {e}",
            pack.display()
        );
    }
    Ok(())
}

/// Move the finished partial onto `pack`. Without `replace`, a file that appeared at `pack`
/// while the build ran (another `m3tis pack` into this directory) stays, and this fails.
fn publish(partial: &Path, pack: &Path, replace: bool) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    if replace {
        return fs::rename(partial, pack);
    }
    match renameat_with(CWD, partial, CWD, pack, RenameFlags::NOREPLACE) {
        Ok(()) => Ok(()),
        // A filesystem without RENAME_NOREPLACE: a hard link never replaces a file either.
        Err(rustix::io::Errno::INVAL | rustix::io::Errno::NOSYS) => {
            fs::hard_link(partial, pack)?;
            fs::remove_file(partial)
        }
        Err(e) => Err(e.into()),
    }
}

/// [`build`] under the model-directory lock. Only `replace` lets the new pack take the place of
/// a file at `pack`. `why` is printed once the shards check out. `mid_build` runs after the
/// shards are stamped and before their headers are read.
fn build_locked(
    dir: &Path,
    pack: &Path,
    force_indexed: bool,
    replace: bool,
    prune_dead_exp: Option<u8>,
    why: Option<String>,
    mid_build: &mut dyn FnMut(),
) -> Result<PathBuf> {
    let started = Instant::now();
    // A shard replaced while the pack is planned or written (a `pull --force` in another
    // terminal) would leave a pack that mixes old and new experts, or reads them at offsets from
    // the old header: stamp the shards before their headers are read, and compare once written.
    let sources = if is_companion(pack) {
        expert_shards(&open_index(dir)?, is_dspark_expert)
    } else {
        Shards::scan(dir).sources
    };
    let stamps = shard_stamps(&sources)?;
    mid_build();
    let plan = if is_companion(pack) {
        check_shards(dir)?;
        Plan::open_deepseek(
            open_index(dir)?,
            &read_json(&dir.join("config.json"))?,
            true,
            true,
        )?
    } else {
        Plan::open(dir, force_indexed, prune_dead_exp)?
    };
    if plan.sources != sources {
        return Err(shards_changed(dir));
    }
    let need = plan.total_bytes();
    if let Some(why) = why {
        println!("[m3tis pack] {why}");
    }
    let parent = pack
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    let partial = partial_path(pack);
    let file = lock_partial(&partial, pack)?;
    // A stale partial from an interrupted build is dead space: drop it before measuring.
    file.set_len(0)?;
    let stat = statvfs(parent).map_err(|e| format!("cannot stat {}: {e}", parent.display()))?;
    let free = stat.f_bavail * stat.f_frsize;
    if free < need + DISK_MARGIN {
        // Remove the partial while it is still locked, so no other build's file goes with it.
        let _ = fs::remove_file(&partial);
        drop(file);
        return Err(format!(
            "building {} needs {:.1} GB of free disk ({:.1} GB pack + 1 GiB headroom), but {} has {:.1} GB free. \
             Free some space and rerun, or build it on another disk with 'm3tis pack {} <dir>/' and pass the pack path after the model.",
            pack.display(),
            (need + DISK_MARGIN) as f64 / 1e9,
            need as f64 / 1e9,
            parent.display(),
            free as f64 / 1e9,
            dir.display(),
        )
        .into());
    }
    // Packs are read with O_DIRECT: keep btrfs copy-on-write off, as m3tis_pack.py does.
    let _ = std::process::Command::new("chattr")
        .arg("+C")
        .arg(&partial)
        .stderr(std::process::Stdio::null())
        .status();
    println!(
        "[m3tis pack] building {} from safetensors shards: {} MoE layers x {} experts, {}, {:.1} GB",
        pack.display(),
        plan.layers,
        plan.experts,
        std::str::from_utf8(plan.magic()).unwrap(),
        need as f64 / 1e9
    );
    let result = plan.write(&file, started).and_then(|written| {
        if written != need {
            return Err(format!("wrote {written} bytes, planned {need}").into());
        }
        file.sync_all()?;
        if shard_stamps(&plan.sources)? != stamps {
            return Err(shards_changed(dir));
        }
        // The record names this file, which the rename makes the pack: a record from before,
        // or from a pack another build put at this path, names another file and does not count.
        let identity = pack_identity(&file.metadata()?);
        publish(&partial, pack, replace).map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists {
                format!(
                    "{} appeared while this build ran, and was kept",
                    pack.display()
                )
            } else {
                e.to_string()
            }
        })?;
        if let Ok(d) = File::open(parent) {
            let _ = d.sync_all();
        }
        // Record the sources once the pack is in place, so a pack kept over this build keeps its
        // own record. A crash before this leaves the pack without one: used as it is, never
        // checked against the shards.
        let record = json!({
            "m3tis_pack_sources": SOURCES_VERSION,
            "pack": identity,
            "source_dir": canonical_dir(dir),
            "force_indexed": force_indexed && !matches!(plan.version, PackVersion::V4Mxfp4 | PackVersion::V5Mxfp8),
            "prune_dead_exp": plan.mistral5_prune.as_ref().map(|p| p.prune_exp),
            "shards": stamps,
        });
        if let Err(e) = write_sources(pack, &record) {
            eprintln!(
                "[m3tis pack] warning: {e}. m3tis cannot tell when the shards of {} change.",
                pack.display()
            );
        }
        Ok(written)
    });
    match result {
        Ok(written) => {
            let secs = started.elapsed().as_secs_f64();
            println!(
                "[m3tis pack] done: {} ({:.1} GB in {secs:.1}s, {:.2} GB/s)",
                pack.display(),
                written as f64 / 1e9,
                written as f64 / 1e9 / secs.max(1e-6)
            );
            Ok(pack.to_path_buf())
        }
        Err(e) => {
            let _ = fs::remove_file(&partial);
            Err(format!("building {} failed: {e}", pack.display()).into())
        }
    }
}

/// Check whether to manage routed expert packs for this model family.
fn loads_pack(dir: &Path) -> bool {
    // Architecture detection defaults to GLM for directories without a config.
    if !dir.join("config.json").is_file() && !dir.join("params.json").is_file() {
        return false;
    }
    matches!(
        detect_model_arch(dir),
        Ok(ModelArch::Qwen4Exp
            | ModelArch::Qwen4Moe
            | ModelArch::Qwen35Moe
            | ModelArch::Glm5Next
            | ModelArch::Inkling2
            | ModelArch::Ernie55
            | ModelArch::DeepseekV4
            | ModelArch::Mistral5)
    )
}

/// What the shards of a checkpoint hold, read from the shards present and from the shard index,
/// which also names the tensors of shards not downloaded yet.
struct Shards {
    /// The shards holding routed expert tensors: what a pack is built from.
    sources: Vec<PathBuf>,
    /// Some tensor belongs in a routed expert pack.
    routed: bool,
    /// Some tensor is an EXL3 trellis.
    exl3: bool,
    /// ERNIE-5.5 uses native MXFP4 packs.
    mxfp4: bool,
    /// Why the checkpoint is incomplete, when shards its index lists are missing.
    incomplete: Option<String>,
}

impl Shards {
    fn scan(dir: &Path) -> Self {
        let arch = detect_model_arch(dir).ok();
        let mxfp4 = matches!(arch, Some(ModelArch::Ernie55 | ModelArch::Mistral5));
        let routed: fn(&str) -> bool = match arch {
            Some(ModelArch::Ernie55) => is_ernie_expert,
            Some(ModelArch::DeepseekV4) => is_deepseek_expert,
            Some(ModelArch::Mistral5) => is_mistral5_expert,
            _ => is_routed_trellis,
        };
        let index = SafetensorsIndex::open_dir(dir);
        // A partial download of a full checkpoint may have no routed experts in the shards it
        // has, but its index still lists them: it is not a slim bundle.
        let checkpoint = checkpoint_index(dir);
        let mut incomplete = if mxfp4 || arch == Some(ModelArch::DeepseekV4) {
            checkpoint
                .as_ref()
                .err()
                .map(|e| e.to_string())
                .or_else(|| {
                    index
                        .as_ref()
                        .err()
                        .filter(|e| e.kind() != io::ErrorKind::NotFound)
                        .map(|e| {
                            format!(
                                "cannot read the safetensors shards in {}: {e}",
                                dir.display()
                            )
                        })
                })
        } else {
            None
        };
        let (listed, has_bundled_pack) = checkpoint.unwrap_or_default();
        incomplete = incomplete.or_else(|| check_listed(dir, &listed).err().map(|e| e.to_string()));
        let names: Vec<&String> = index
            .iter()
            .flat_map(|i| i.tensors.keys())
            .chain(listed.keys())
            .collect();
        Self {
            sources: index
                .as_ref()
                .map(|i| expert_shards(i, routed))
                .unwrap_or_default(),
            routed: names.iter().any(|n| routed(n)),
            exl3: has_bundled_pack || names.iter().any(|n| n.ends_with(".trellis")),
            mxfp4: mxfp4
                || (arch == Some(ModelArch::DeepseekV4)
                    && !names.iter().any(|n| n.ends_with(".trellis"))),
            incomplete,
        }
    }

    /// A bundle whose routed experts ship only in its pack, such as slim Flash-Next:
    /// there is nothing to build a pack from, or to check one against.
    fn slim(&self) -> bool {
        (self.exl3 || self.mxfp4) && !self.routed
    }
}

/// How to name `dir` to `m3tis pull`: its catalog id, else the repository it was downloaded from.
fn pull_name(dir: &Path) -> String {
    let repo = [".m3tis-download.json", ".m3tis-download.pending.json"]
        .iter()
        .find_map(|n| Some(read_json(&dir.join(n)).ok()?["repo"].as_str()?.to_owned()));
    match repo {
        Some(r) => crate::registry::lookup_catalog(&r).map_or(r, |e| e.id.to_owned()),
        None => "<model>".to_owned(),
    }
}

fn packs_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut packs: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot list {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| !is_companion(p) && p.extension().and_then(|s| s.to_str()) == Some("m3tis"))
        .collect();
    packs.sort();
    Ok(packs)
}

/// What a `*.m3tis` file next to the shards is good for.
enum PackState {
    /// m3tis built it from these shards as they are now.
    Verified,
    /// It opens, but m3tis has no record of building it from these shards: it was built in
    /// another directory, copied in, or written to since. Used as it is.
    Unverified,
    /// m3tis built it from these shards, and they changed since.
    Stale,
    /// It does not open as an expert pack.
    Broken(String),
}

/// The state of `pack` against `sources`, the shards it would be built from; with no shards to
/// check against (`None`), any compatible pack that opens.
fn pack_state(
    dir: &Path,
    pack: &Path,
    sources: Option<&[PathBuf]>,
    mxfp4: bool,
) -> Result<PackState> {
    let deepseek = detect_model_arch(dir).ok() == Some(ModelArch::DeepseekV4);
    let catalog = if deepseek || mxfp4 {
        PackCatalog::open(pack)
    } else {
        PackCatalog::open_exl3(pack)
    };
    match catalog {
        Ok(catalog) if deepseek => {
            let cfg = m3tis_models::deepseek_v4::DeepseekV4Config::parse(&fs::read(
                dir.join("config.json"),
            )?)?;
            let check = if is_companion(pack) {
                cfg.check_dspark_pack(&catalog)
            } else {
                cfg.check_pack(&catalog)
            };
            if let Err(err) = check {
                return Ok(PackState::Broken(err.to_string()));
            }
        }
        Ok(catalog) if mxfp4 && catalog.version != PackVersion::V4Mxfp4 => {
            return Ok(PackState::Broken(
                "ERNIE-5.5 requires a native MXFP4 (M3TISPK4) pack".into(),
            ));
        }
        Err(e) => return Ok(PackState::Broken(e.to_string())),
        Ok(_) => {}
    }
    let Some(sources) = sources else {
        return Ok(PackState::Verified);
    };
    let Some(record) = read_sources(pack) else {
        return Ok(PackState::Unverified);
    };
    let now = shard_stamps(sources)?;
    let same = match record["source_dir"].as_str() {
        Some(built) if Some(built) == canonical_dir(dir).as_deref() => record["shards"] == now,
        // The folder was moved or renamed with its pack: the record still names this file, but
        // the shards it was built from are gone from there. Compare what a move keeps.
        Some(built) if !Path::new(built).exists() => {
            let kept = |stamps: &Value| -> Vec<(Value, Value)> {
                let stamps = stamps.as_array().map_or(&[][..], Vec::as_slice);
                stamps
                    .iter()
                    .map(|s| (s["name"].clone(), s["bytes"].clone()))
                    .collect()
            };
            kept(&record["shards"]) == kept(&now)
        }
        // Built in another directory that is still there: used as it is.
        _ => return Ok(PackState::Unverified),
    };
    Ok(if same {
        PackState::Verified
    } else {
        PackState::Stale
    })
}

/// How many of `sources` were modified after `pack`.
fn newer_shards(pack: &Path, sources: &[PathBuf]) -> Result<usize> {
    let built = fs::metadata(pack).map(|m| mtime_ns(&m))?;
    Ok(sources
        .iter()
        .filter(|s| fs::metadata(s).is_ok_and(|m| mtime_ns(&m) > built))
        .count())
}

/// The command that rebuilds `pack` from the shards in `dir` over the file there, in the same
/// format: `--v2` keeps an indexed pack indexed even when the experts are uniform.
fn rebuild_command(dir: &Path, pack: &Path) -> String {
    let sources = read_sources(pack);
    let indexed = match PackCatalog::open(pack) {
        Ok(c) => matches!(c.version, PackVersion::V2MixedZipf | PackVersion::V3HalfBit),
        Err(_) => sources.as_ref().is_some_and(|r| r["force_indexed"] == true),
    };
    let v2 = if indexed { " --v2" } else { "" };
    let prune = match sources
        .as_ref()
        .and_then(|r| r["prune_dead_exp"].as_u64())
    {
        Some(exp) if exp == DEFAULT_PRUNE_DEAD_EXP as u64 => " --prune-dead".to_owned(),
        Some(exp) => format!(" --prune-dead-exp {exp}"),
        None => String::new(),
    };
    if pack == dir.join(PACK_NAME) {
        format!("m3tis pack {}{v2}{prune} --force", dir.display())
    } else {
        format!(
            "m3tis pack {} {}{v2}{prune} --force",
            dir.display(),
            pack.display()
        )
    }
}

/// Make sure a supported MoE checkpoint has an expert pack the loader can use:
/// - no `*.m3tis` file: build `experts.m3tis` next to the shards, under the model-directory
///   lock;
/// - a pack m3tis built here from shards that changed since: refuse;
/// - packs that do not open: refuse when no other pack opens, otherwise warn and skip them;
/// - any other pack: used as it is, with a warning when shards are newer than it.
///
/// It never deletes, truncates or replaces a pack: a refusal names the `m3tis pack --force`
/// command. Returns the pack to load when exactly one is usable, and `None` for checkpoints
/// without a pack loader or routed experts, or when several packs leave the choice to the
/// loader.
#[cfg(test)]
pub fn ensure_pack(dir: &Path) -> Result<Option<PathBuf>> {
    ensure_pack_with_drafter(dir, true)
}

/// [`ensure_pack`] with explicit control over whether optional DSpark companion packs are
/// checked or built (`use_drafter = false` honors `--no-drafter`).
pub fn ensure_pack_with_drafter(dir: &Path, use_drafter: bool) -> Result<Option<PathBuf>> {
    let path = check_or_build(dir, true)?;
    if path.is_some() && use_drafter {
        companion(dir, false, false)?;
    }
    Ok(path)
}

/// [`ensure_pack`] for diagnostics (`forward-check`, `bench-moe`): where it would build a pack,
/// fail with the `m3tis pack` command instead.
pub fn check_pack(dir: &Path) -> Result<Option<PathBuf>> {
    check_or_build(dir, false)
}

fn check_or_build(dir: &Path, build: bool) -> Result<Option<PathBuf>> {
    if !loads_pack(dir) {
        return Ok(None);
    }
    let shards = Shards::scan(dir);
    if (shards.exl3 || shards.mxfp4)
        && let Some(e) = &shards.incomplete
    {
        return Err(e.clone().into());
    }
    // Checking a pack takes no lock: only a build holds the model directory.
    if packs_in(dir)?.is_empty() {
        if shards.slim() {
            return Err(format!(
                "{} has no expert pack, and its shards hold no routed experts to build one from: \
                 the pack comes with the download. Download it again with 'm3tis pull --force {}'.",
                dir.display(),
                pull_name(dir)
            )
            .into());
        }
        if !shards.routed {
            // The loader reports which tensors it needs.
            return Ok(None);
        }
        if !build {
            return Err(format!(
                "{dir} has no expert pack. Build it first with 'm3tis pack {dir}'.",
                dir = dir.display()
            )
            .into());
        }
        let _lock = lock_dir(dir)?;
        // Another build may have finished while this one waited for the lock.
        if packs_in(dir)?.is_empty() {
            let why = format!(
                "{} has no expert pack; building {PACK_NAME} once from its safetensors shards",
                dir.display()
            );
            return build_locked(
                dir,
                &dir.join(PACK_NAME),
                false,
                false,
                None,
                Some(why),
                &mut || {},
            )
            .map(Some);
        }
    }
    choose_pack(dir, &shards)
}

/// Pick the pack to load among the `*.m3tis` files in `dir`. Without routed experts in the
/// shards (a slim bundle), any compatible pack that opens is used. There is nothing to check it against,
/// and a source record left from when the shards held them does not count.
fn choose_pack(dir: &Path, shards: &Shards) -> Result<Option<PathBuf>> {
    let sources = shards.routed.then_some(shards.sources.as_slice());
    let fix = |pack: &Path| {
        if shards.slim() {
            format!(
                "download it again with 'm3tis pull --force {}'",
                pull_name(dir)
            )
        } else {
            format!("rebuild it with '{}'", rebuild_command(dir, pack))
        }
    };
    let (mut usable, mut unverified, mut broken) = (Vec::new(), Vec::new(), Vec::new());
    for pack in packs_in(dir)? {
        match pack_state(dir, &pack, sources, shards.mxfp4)? {
            PackState::Verified => usable.push(pack),
            PackState::Unverified => {
                unverified.push(pack.clone());
                usable.push(pack);
            }
            PackState::Stale => {
                return Err(format!(
                    "{pack} was built by m3tis from the shards in {dir}, and they have changed since, \
                     so its experts may not match them. m3tis does not replace packs: rebuild it with \
                     '{cmd}', or delete it and rerun.",
                    pack = pack.display(),
                    dir = dir.display(),
                    cmd = rebuild_command(dir, &pack),
                )
                .into());
            }
            PackState::Broken(e) => broken.push((pack, e)),
        }
    }
    for (pack, e) in &broken {
        let (fix, pack) = (fix(pack), pack.display());
        if usable.is_empty() {
            return Err(format!(
                "{pack} is not a usable expert pack ({e}). m3tis does not replace packs: {fix}, \
                 or delete it and rerun."
            )
            .into());
        }
        eprintln!(
            "[m3tis pack] warning: skipped {pack}, which is not a usable expert pack ({e}). \
             Delete it, or {fix}."
        );
    }
    for pack in &unverified {
        let newer = newer_shards(pack, &shards.sources)?;
        if newer > 0 {
            eprintln!(
                "[m3tis pack] warning: {newer} shard(s) in {dir} are newer than {pack}, which m3tis \
                 did not build from them. If the shards changed, rebuild it with '{cmd}'.",
                pack = pack.display(),
                dir = dir.display(),
                cmd = rebuild_command(dir, pack),
            );
        }
    }
    Ok(match usable.as_slice() {
        [one] => Some(one.clone()),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(path: &Path, tensors: &[(&str, [usize; 3], u8)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, fill) in tensors {
            let bytes = shape.iter().product::<usize>() * 2;
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "I16", "shape": shape, "data_offsets": [data.len(), data.len() + bytes]}),
            );
            data.extend(std::iter::repeat_n(*fill, bytes));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(data);
        fs::write(path, out).unwrap();
    }

    /// A Flash-Next-shaped checkpoint: `layers` MoE layers of two experts in one shard per
    /// layer, listed in `model.safetensors.index.json`. Expert trellises are filled with `fill`.
    fn checkpoint(dir: &Path, layers: usize, fill: u8) {
        fs::write(
            dir.join("config.json"),
            format!(r#"{{"model_type": "qwen4_exp", "text_config": {{"num_hidden_layers": {layers}, "num_experts": 2}}}}"#),
        )
        .unwrap();
        let mut weight_map = serde_json::Map::new();
        for l in 0..layers {
            let file = format!("model-{:05}-of-{layers:05}.safetensors", l + 1);
            let names: Vec<String> = (0..2)
                .flat_map(|e| {
                    PROJS.map(|p| format!("model.layers.{l}.mlp.experts.{e}.{p}.trellis"))
                })
                .collect();
            for n in &names {
                weight_map.insert(n.clone(), json!(file));
            }
            let tensors: Vec<_> = names
                .iter()
                .map(|n| (n.as_str(), [2, 4, 48], fill))
                .collect();
            shard(&dir.join(&file), &tensors);
        }
        fs::write(
            dir.join(INDEX_NAME),
            serde_json::to_vec(&json!({"weight_map": weight_map})).unwrap(),
        )
        .unwrap();
    }

    fn err(r: Result<Option<PathBuf>>) -> String {
        r.expect_err("expected an error").to_string()
    }

    fn ernie_checkpoint(dir: &Path, draft: bool, change_tensor: impl Fn(&str, &mut Value)) {
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"ernie5_5_moe","num_hidden_layers":3,"first_k_dense_replace":1,"n_routed_experts":4}"#,
        ).unwrap();
        let mut weight_map = serde_json::Map::new();
        for (file, suffix, dtype, shape, len, base) in [
            ("weights.safetensors", "weight", "I8", [2, 32], 64, 0),
            (
                "scales.safetensors",
                "weight_scale_inv",
                "F8_E8M0",
                [2, 2],
                4,
                128,
            ),
        ] {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            let layers = if draft { 4 } else { 2 };
            for (logical, layer) in ["layers.1", "layers.2", "mtp.0", "mtp.1"][..layers]
                .iter()
                .enumerate()
            {
                for expert in 0..4 {
                    for (p, proj) in ["w1", "w3", "w2"].iter().enumerate() {
                        let name = format!(
                            "model.{layer}.block_sparse_moe.experts.{expert}.{proj}.{suffix}"
                        );
                        let mut tensor = json!({
                            "dtype": dtype, "shape": shape,
                            "data_offsets": [data.len(), data.len() + len],
                        });
                        change_tensor(&name, &mut tensor);
                        weight_map.insert(name.clone(), json!(file));
                        header.insert(name, tensor);
                        let fill = base + ((logical * 4 + expert) * 3 + p) as u8;
                        data.extend(std::iter::repeat_n(fill, len));
                    }
                }
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut shard = File::create(dir.join(file)).unwrap();
            shard
                .write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            shard.write_all(&header).unwrap();
            shard.write_all(&data).unwrap();
        }
        shard(
            &dir.join("dense.safetensors"),
            &[("model.layers.0.mlp.w1.weight", [1, 2, 3], 15)],
        );
        weight_map.insert(
            "model.layers.0.mlp.w1.weight".into(),
            json!("dense.safetensors"),
        );
        fs::write(
            dir.join(INDEX_NAME),
            json!({"weight_map": weight_map}).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn deepseek_autopack_roundtrips_all_backbone_formats() {
        deepseek_roundtrip(false);
    }

    #[test]
    #[ignore = "requires DeepSeek V4.1 and REAP128 checkpoint headers"]
    fn real_dspark_companion_plans() -> Result<()> {
        for suffix in ["", "-REAP128-Coding-EXL3-3.28bpw"] {
            let dir = PathBuf::from(format!(
                "/mnt/models/m3tis/DeepSeek-V4.1-Flash-1214{suffix}"
            ));
            let index = open_index(&dir)?;
            let cfg = read_json(&dir.join("config.json"))?;
            if !suffix.is_empty() {
                let pack = dir.join(PACK_NAME);
                require_usable(&dir, &pack, &expert_shards(&index, is_deepseek_expert))?;
            }
            let plan = Plan::open_deepseek(index, &cfg, true, true)?;
            assert_eq!((plan.layers, plan.experts, plan.tensors.len()), (3, 128, 384));
            eprintln!("{} DSpark {:?}, {} expert shards", dir.display(), plan.version, plan.sources.len());
        }
        Ok(())
    }

    #[test]
    fn deepseek_dspark_companion_preserves_fresh_backbone() {
        deepseek_roundtrip(true);
    }

    fn deepseek_roundtrip(draft: bool) {
        use PackVersion::*;
        for version in [V4Mxfp4, V5Mxfp8, V2MixedZipf] {
            if draft && version == V5Mxfp8 {
                continue;
            }
            let dir = tempfile::tempdir().unwrap();
            let dir = dir.path();
            let mut cfg: Value = serde_json::from_str(if version == V5Mxfp8 {
                include_str!("../../m3tis-models/src/deepseek_v4/fixture_v4.json")
            } else {
                include_str!("../../m3tis-models/src/deepseek_v4/fixture.json")
            })
            .unwrap();
            if version == V2MixedZipf {
                cfg["quantization_config"] = json!({"quant_method":"exl3","codebook":"mul1"});
            }
            if draft {
                let t = &mut cfg["text_config"];
                t["num_nextn_predict_layers"] = json!(3);
                t["dspark_block_size"] = json!(5);
                t["dspark_markov_rank"] = json!(64);
                t["dspark_target_layer_ids"] = json!([1, 4, 5]);
                t["dspark_noise_token_id"] = json!(125);
                t["dspark_n_routed_experts"] = json!(4);
            }
            fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
            let layers = if version == V5Mxfp8 { 3 } else { 6 };
            let mut data = Vec::new();
            let mut header = serde_json::Map::new();
            let mut map = serde_json::Map::new();
            let mut add = |name: String, dtype: &str, shape: &[usize], size: usize, fill: u8| {
                let len = size * shape.iter().product::<usize>();
                header.insert(
                    name.clone(),
                    json!({"dtype":dtype,"shape":shape,"data_offsets":[data.len(),data.len()+len]}),
                );
                map.insert(name, json!("routed.safetensors"));
                data.resize(data.len() + len, fill);
            };
            for (prefix, n, experts) in
                [("layers", layers, 3), ("mtp", if draft { 3 } else { 0 }, 4)]
            {
                for l in 0..n {
                    for e in 0..experts {
                        for (p, w) in [1, 3, 2].into_iter().enumerate() {
                            let base = format!("{prefix}.{l}.ffn.experts.{e}.w{w}");
                            let fill = ((l * experts + e) * 3 + p) as u8
                                + if prefix == "mtp" { 64 } else { 0 };
                            match version {
                                V2MixedZipf => {
                                    add(
                                        format!("{base}.trellis"),
                                        "I16",
                                        &[8, 8, if w == 2 { 64 } else { 48 }],
                                        2,
                                        fill,
                                    );
                                    add(format!("{base}.mul1"), "I32", &[], 4, 0);
                                    add(format!("{base}.suh"), "F16", &[128], 2, 0);
                                    add(format!("{base}.svh"), "F16", &[128], 2, 0);
                                }
                                V5Mxfp8 => {
                                    add(format!("{base}.weight"), "F8_E4M3", &[128, 128], 1, fill);
                                    add(
                                        format!("{base}.weight_scale"),
                                        "U8",
                                        &[128, 4],
                                        1,
                                        128 + fill,
                                    );
                                }
                                _ => {
                                    add(format!("{base}.weight"), "I8", &[128, 64], 1, fill);
                                    add(
                                        format!("{base}.scale"),
                                        "F8_E8M0",
                                        &[128, 4],
                                        1,
                                        128 + fill,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if !draft {
                add(
                    "mtp.0.ffn.experts.0.w1.weight".into(),
                    "I8",
                    &[128, 64],
                    1,
                    127,
                );
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut out = File::create(dir.join("routed.safetensors")).unwrap();
            out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&header).unwrap();
            out.write_all(&data).unwrap();
            drop(out);
            fs::write(dir.join(INDEX_NAME), json!({"weight_map":map}).to_string()).unwrap();
            let pack = ensure_pack(dir).unwrap().unwrap();
            assert_eq!(check_pack(dir).unwrap().as_ref(), Some(&pack));
            let cat = PackCatalog::open(&pack).unwrap();
            assert_eq!(cat.version, version);
            assert_eq!(cat.layers, layers);
            if draft {
                let companion = dir.join(DSPARK_PACK_NAME);
                let ds = PackCatalog::open(&companion).unwrap();
                assert_eq!(
                    (ds.version, ds.layers, ds.experts_per_layer),
                    (version, 3, 4)
                );
                let expected = fs::read(&companion).unwrap();
                for (key, entry) in ds.entries.iter().enumerate() {
                    for (p, c) in entry.components.iter().enumerate() {
                        assert_eq!(expected[c.offset as usize], (64 + key * 3 + p) as u8);
                    }
                }
                let original = inode(&pack);
                let stamp = fs::read(sources_path(&pack)).unwrap();
                for auto in [true, false] {
                    fs::remove_file(&companion).unwrap();
                    if auto {
                        assert_eq!(ensure_pack(dir).unwrap().as_ref(), Some(&pack));
                    } else {
                        build(dir, &pack, false, false).unwrap();
                    }
                    assert_eq!(inode(&pack), original);
                    assert_eq!(fs::read(sources_path(&pack)).unwrap(), stamp);
                    assert_eq!(fs::read(&companion).unwrap(), expected);
                    assert!(read_sources(&companion).is_some());
                }
                let second = inode(&companion);
                let mut record = read_sources(&companion).unwrap();
                record["shards"] = json!([]);
                write_sources(&companion, &record).unwrap();
                let stale_msg = err(ensure_pack(dir));
                assert!(stale_msg.contains("stale"), "unexpected stale msg: {stale_msg}");
                assert!(stale_msg.contains("Delete"), "stale companion msg must suggest delete: {stale_msg}");
                assert!(!stale_msg.contains("--force"), "stale companion msg must not ask to rebuild backbone: {stale_msg}");
                assert_eq!(
                    ensure_pack_with_drafter(dir, false).unwrap().as_ref(),
                    Some(&pack)
                );
                assert_eq!(inode(&pack), original);
                assert_eq!(inode(&companion), second);
                // Corrupt companion is refused when drafter is on, skipped when drafter is off.
                fs::write(&companion, b"corrupt").unwrap();
                assert!(err(ensure_pack(dir)).contains("invalid"));
                assert_eq!(
                    ensure_pack_with_drafter(dir, false).unwrap().as_ref(),
                    Some(&pack)
                );
                // Missing companion is not built when drafter is off.
                fs::remove_file(&companion).unwrap();
                assert_eq!(
                    ensure_pack_with_drafter(dir, false).unwrap().as_ref(),
                    Some(&pack)
                );
                assert!(!companion.exists());
                // Companion build failure on a read-only dir warns instead of failing serve or out-of-tree pack.
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let orig_mode = fs::metadata(dir).unwrap().permissions().mode();
                    let other = tempfile::tempdir().unwrap();
                    let out_pack = other.path().join(PACK_NAME);
                    fs::set_permissions(dir, fs::Permissions::from_mode(0o555)).unwrap();
                    let ensure_res = ensure_pack(dir);
                    let out_res = build(dir, &out_pack, false, false);
                    fs::set_permissions(dir, fs::Permissions::from_mode(orig_mode)).unwrap();
                    assert_eq!(ensure_res.unwrap().as_ref(), Some(&pack));
                    assert!(!companion.exists());
                    assert_eq!(out_res.unwrap(), out_pack);
                    assert!(out_pack.exists());
                }
                build(dir, &pack, false, true).unwrap();
                assert_ne!(inode(&pack), original);
                assert!(companion.exists());
                assert_eq!(fs::read(&companion).unwrap(), expected);
            }
            let bytes = fs::read(&pack).unwrap();
            for (key, entry) in cat.entries.iter().enumerate() {
                for (p, c) in entry.components.iter().enumerate() {
                    let offset = c.offset as usize;
                    let fill = (key * 3 + p) as u8;
                    let k2 = match version {
                        V5Mxfp8 => 16,
                        V4Mxfp4 => 8,
                        _ if p == 2 => 8,
                        _ => 6,
                    };
                    assert_eq!(c.k2, k2);
                    let weights = 1024 * k2 as usize;
                    assert!(bytes[offset..offset + weights].iter().all(|&b| b == fill));
                    if version != V2MixedZipf {
                        assert_eq!(c.len, weights + 512);
                        assert_eq!(bytes[offset + weights..offset + c.len], [fill + 128; 512]);
                    } else {
                        assert_eq!(c.len, weights);
                    }
                }
            }
        }
    }

    #[test]
    fn ernie_autopack_streams_weights_and_scales_in_target_then_dspark_order() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        ernie_checkpoint(dir, true, |_, _| {});
        assert!(err(check_pack(dir)).contains("m3tis pack"));
        assert!(!dir.join(PACK_NAME).exists());
        let pack = ensure_pack(dir).unwrap().unwrap();
        assert_eq!(pack, dir.join(PACK_NAME));
        let cat = PackCatalog::open(&pack).unwrap();
        assert_eq!(cat.version, PackVersion::V4Mxfp4);
        assert_eq!((cat.layers, cat.experts_per_layer), (4, 4));
        assert_eq!(cat.max_strides, [4096; 3]);
        assert_eq!(cat.total_experts(), 16);
        let bytes = fs::read(&pack).unwrap();
        let mut offset = 4096;
        for (key, entry) in cat.entries.iter().enumerate() {
            assert_eq!(
                (entry.layer, entry.expert),
                ((key / 4) as u16, (key % 4) as u16)
            );
            assert_eq!(entry.zipf_rank, key as u32);
            for (p, projection) in entry.components.iter().enumerate() {
                assert_eq!(projection.offset, offset as u64);
                assert_eq!(
                    (projection.len, projection.aligned_len, projection.k2),
                    (68, 4096, 8)
                );
                let fill = (key * 3 + p) as u8;
                assert_eq!(bytes[offset..offset + 64], [fill; 64]);
                assert_eq!(bytes[offset + 64..offset + 68], [128 + fill; 4]);
                assert_eq!(bytes[offset + 68..offset + 4096], [0; 4096 - 68]);
                offset += 4096;
            }
        }
        assert_eq!(bytes.len(), offset + 16 * TOC_RECORD);
        assert!(!partial_path(&pack).exists());

        let record = read_sources(&pack).unwrap();
        assert_eq!(
            record["shards"],
            shard_stamps(&[
                dir.join("scales.safetensors"),
                dir.join("weights.safetensors"),
            ])
            .unwrap()
        );
        assert_eq!(ensure_pack(dir).unwrap(), Some(pack.clone()));
        assert!(
            build(dir, &pack, false, false)
                .unwrap_err()
                .to_string()
                .contains("already exists")
        );
        OpenOptions::new()
            .append(true)
            .open(dir.join("scales.safetensors"))
            .unwrap()
            .write_all(&[0])
            .unwrap();
        assert!(err(ensure_pack(dir)).contains("they have changed since"));
        assert_eq!(fs::read(&pack).unwrap(), bytes);
        assert_eq!(build(dir, &pack, true, true).unwrap(), pack);
        assert_eq!(fs::read(&pack).unwrap(), bytes);

        // The index still names the routed tensors when a full download is missing its shards.
        fs::remove_file(dir.join("scales.safetensors")).unwrap();
        fs::remove_file(dir.join("weights.safetensors")).unwrap();
        assert!(
            err(ensure_pack(dir))
                .contains("shards that model.safetensors.index.json lists are missing")
        );
        fs::write(
            dir.join(INDEX_NAME),
            json!({
                "weight_map": {"model.layers.0.mlp.w1.weight": "dense.safetensors"}
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(ensure_pack(dir).unwrap(), Some(pack.clone()));

        let legacy = dir.join("legacy.m3tis");
        PackCatalog::write_v2(&legacy, 1, 1, &[(0, [(&[0x33], 4); 3])]).unwrap();
        assert_eq!(ensure_pack(dir).unwrap(), Some(pack.clone()));
        fs::remove_file(pack).unwrap();
        assert!(err(ensure_pack(dir)).contains("requires a native MXFP4"));
    }

    #[test]
    fn ernie_pack_validates_tensor_metadata_before_writing() {
        let prefix = "model.layers.1.block_sparse_moe.experts.0.w1";
        for (suffix, field, bad, expected) in [
            ("weight", "dtype", json!("F16"), "I8 or U8"),
            ("weight", "shape", json!([2, 30]), "columns divisible by 16"),
            ("weight", "shape", json!([1, 32]), "matching its byte count"),
            ("weight_scale_inv", "dtype", json!("I8"), "F8_E8M0 or U8"),
            ("weight_scale_inv", "shape", json!([1, 4]), "shape [2, 2]"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path();
            let target = format!("{prefix}.{suffix}");
            ernie_checkpoint(path, true, |name, tensor| {
                if name == target {
                    tensor[field] = bad.clone();
                }
            });
            let pack = path.join(PACK_NAME);
            let err = build(path, &pack, false, false).unwrap_err().to_string();
            assert!(err.contains(&target) && err.contains(expected), "{err}");
            assert!(!pack.exists());
            assert!(!partial_path(&pack).exists());
        }
    }

    #[test]
    fn ernie_rejects_a_gap_in_indexed_dspark_layers() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        ernie_checkpoint(dir, true, |_, _| {});
        let index_path = dir.join(INDEX_NAME);
        let index = fs::read_to_string(&index_path).unwrap();
        fs::write(index_path, index.replace("model.mtp.1.", "model.mtp.3.")).unwrap();
        assert!(err(ensure_pack(dir)).contains("must be contiguous from model.mtp.0"));
        assert!(!dir.join(PACK_NAME).exists());
    }

    #[test]
    fn ernie_packs_u8_without_dspark_and_refuses_to_publish_after_a_shard_change() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        ernie_checkpoint(dir, false, |_, tensor| tensor["dtype"] = json!("U8"));
        let pack = dir.join(PACK_NAME);
        build(dir, &pack, false, false).unwrap();
        let cat = PackCatalog::open(&pack).unwrap();
        assert_eq!((cat.layers, cat.experts_per_layer), (2, 4));
        let inode = fs::metadata(&pack).unwrap().ino();
        let sources = fs::read(sources_path(&pack)).unwrap();
        let _lock = lock_dir(dir).unwrap();
        let err = build_locked(dir, &pack, false, true, None, None, &mut || {
            OpenOptions::new()
                .append(true)
                .open(dir.join("scales.safetensors"))
                .unwrap()
                .write_all(&[0])
                .unwrap();
        })
        .unwrap_err();
        assert!(err.to_string().contains("changed while the pack was read"));
        assert_eq!(fs::metadata(&pack).unwrap().ino(), inode);
        assert_eq!(fs::read(sources_path(&pack)).unwrap(), sources);
        assert!(!partial_path(&pack).exists());
    }

    #[test]
    fn only_non_looped_inkling_uses_the_exl3_pack() {
        let dir = tempfile::tempdir().unwrap();
        for (arch, expected) in [("inkling2", true), ("inkling2_text", true), ("inkling2_loop", false)] {
            fs::write(dir.path().join("config.json"), format!(r#"{{"model_type":"{arch}"}}"#)).unwrap();
            assert_eq!(loads_pack(dir.path()), expected, "{arch}");
        }
    }

    /// Only pack-loading MoE architectures with expert trellises get a pack built, and only once.
    #[test]
    fn auto_build_needs_a_pack_loader_and_trellises() {
        for (model_type, suffix, builds) in [
            ("qwen3_5_moe", "trellis", true),
            ("qwen4_exp", "trellis", true),
            ("qwen3_5", "trellis", false),
            ("qwen3_5_moe", "weight", false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            fs::write(
                dir.path().join("config.json"),
                format!(r#"{{"text_config": {{"model_type": "{model_type}", "num_hidden_layers": 1, "num_experts": 1}}}}"#),
            )
            .unwrap();
            let names = PROJS.map(|p| format!("model.layers.0.mlp.experts.0.{p}.{suffix}"));
            let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [2, 4, 48], 7)).collect();
            shard(&dir.path().join("model.safetensors"), &tensors);
            let built = ensure_pack(dir.path()).unwrap();
            assert_eq!(built.is_some(), builds, "{model_type} {suffix}");
            let inode = built.as_ref().map(|p| fs::metadata(p).unwrap().ino());
            assert_eq!(ensure_pack(dir.path()).unwrap(), built);
            assert_eq!(built.map(|p| fs::metadata(p).unwrap().ino()), inode);
        }
    }

    /// Two MoE layers of two experts, 3- and 4-bit widths: an `M3TISPK2` pack with each trellis
    /// 4K-aligned, the TOC after the slabs, a source record, and no partial file left behind.
    #[test]
    fn indexed_pack_layout() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2, "num_experts": 2}}"#,
        )
        .unwrap();
        let mut tensors = Vec::new();
        let names: Vec<String> = (0..2)
            .flat_map(|l| {
                (0..2).flat_map(move |e| {
                    PROJS.map(|p| format!("model.layers.{l}.mlp.experts.{e}.{p}.trellis"))
                })
            })
            .collect();
        for (i, n) in names.iter().enumerate() {
            tensors.push((
                n.as_str(),
                [2, 4, if i % 2 == 0 { 48 } else { 64 }],
                i as u8 + 1,
            ));
        }
        shard(&dir.path().join("model.safetensors"), &tensors);
        let pack = build(dir.path(), &dir.path().join(PACK_NAME), false, false).unwrap();
        assert!(!partial_path(&pack).exists());
        assert!(read_sources(&pack).is_some());
        let bytes = fs::read(&pack).unwrap();
        assert_eq!(&bytes[..8], b"M3TISPK2");
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 2);
        let toc_offset = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        assert_eq!(toc_offset, 4096 + 12 * 4096);
        assert_eq!(bytes.len(), toc_offset + 4 * TOC_RECORD);
        for key in 0..4 {
            let r = &bytes[toc_offset + key * TOC_RECORD..][..TOC_RECORD];
            for p in 0..3 {
                let i = key * 3 + p;
                let offset = u64::from_le_bytes(r[8 * p..8 * p + 8].try_into().unwrap()) as usize;
                let len =
                    u32::from_le_bytes(r[24 + 4 * p..28 + 4 * p].try_into().unwrap()) as usize;
                assert_eq!(offset, 4096 * (1 + i));
                assert_eq!(
                    len,
                    if i % 2 == 0 {
                        2 * 4 * 48 * 2
                    } else {
                        2 * 4 * 64 * 2
                    }
                );
                assert!(
                    bytes[offset..offset + len]
                        .iter()
                        .all(|&b| b == i as u8 + 1)
                );
                assert!(bytes[offset + len..offset + 4096].iter().all(|&b| b == 0));
                assert_eq!(r[52 + p], if i % 2 == 0 { 3 } else { 4 });
            }
            assert_eq!(
                u32::from_le_bytes(r[48..52].try_into().unwrap()),
                key as u32
            );
        }
    }

    #[test]
    fn inkling_model_llm_auto_pack() {
        assert!(is_routed_trellis(
            "model.llm.layers.0.mlp.experts.0.gate_proj.trellis"
        ));
        assert!(!is_routed_trellis("model.llm.layers.0.attn.wq_du.weight"));
        assert!(!is_routed_trellis(
            "mtp.layers.0.mlp.experts.0.gate_proj.trellis"
        ));

        for (model_type, narrow, magic) in [
            ("inkling2", 32, b"M3TISPK2"),
            ("inkling2_text", 40, b"M3TISPK3"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let config = json!({
                "model_type": model_type,
                "text_config": {"num_hidden_layers": 2, "n_routed_experts": 2}
            });
            fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
            let mut named = Vec::new();
            for layer in 0..2 {
                for expert in 0..2 {
                    for proj in PROJS {
                        let name =
                            format!("model.llm.layers.{layer}.mlp.experts.{expert}.{proj}.trellis");
                        let width = if layer == 1 && proj != "down_proj" {
                            narrow
                        } else {
                            48
                        };
                        named.push((name, [8, 8, width], named.len() as u8 + 1));
                    }
                }
            }
            let tensors: Vec<_> = named
                .iter()
                .map(|(n, s, fill)| (n.as_str(), *s, *fill))
                .collect();
            let experts = dir.path().join("model-experts.safetensors");
            shard(&experts, &tensors);
            let dense = "model.llm.layers.0.attn.wq_du.weight";
            shard(
                &dir.path().join("model-dense.safetensors"),
                &[(dense, [1, 1, 1], 31)],
            );
            shard(
                &dir.path().join("mtp.safetensors"),
                &[(
                    "mtp.layers.0.mlp.experts.0.gate_proj.trellis",
                    [8, 8, 48],
                    32,
                )],
            );

            assert_eq!(sources(dir.path()), vec![experts.clone()]);
            let pack = ensure_pack(dir.path()).unwrap().unwrap();
            assert_eq!(pack, dir.path().join(PACK_NAME));
            assert_eq!(check_pack(dir.path()).unwrap(), Some(pack.clone()));
            let catalog = PackCatalog::open(&pack).unwrap();
            assert_eq!((catalog.layers, catalog.experts_per_layer), (2, 2));
            let bytes = fs::read(&pack).unwrap();
            assert_eq!(&bytes[..8], magic);
            for (component, (_, shape, fill)) in catalog
                .entries
                .iter()
                .flat_map(|entry| entry.components.iter())
                .zip(&named)
            {
                assert_eq!(component.k2 as usize, shape[2] / 8);
                assert_eq!(component.len, shape.iter().product::<usize>() * 2);
                let start = component.offset as usize;
                assert_eq!(
                    &bytes[start..start + component.len],
                    vec![*fill; component.len]
                );
            }

            fs::remove_file(experts).unwrap();
            let slim_index = json!({
                "metadata": {"m3tis_pack_file": PACK_NAME},
                "weight_map": {dense: "model-dense.safetensors"}
            });
            fs::write(dir.path().join(INDEX_NAME), slim_index.to_string()).unwrap();
            assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));
            fs::remove_file(pack).unwrap();
            assert!(
                ensure_pack(dir.path())
                    .unwrap_err()
                    .to_string()
                    .contains("the pack comes with the download")
            );
        }
    }

    /// A half-downloaded checkpoint never gets a pack: a shard the index lists is missing, a
    /// shard is shorter than its header says, or a configured layer has no experts.
    #[test]
    fn incomplete_checkpoint_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        checkpoint(dir.path(), 3, 7);
        let second = dir.path().join("model-00002-of-00003.safetensors");
        let bytes = fs::read(&second).unwrap();

        fs::remove_file(&second).unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(
            e.contains("1 of the 3 shards") && e.contains("model-00002-of-00003"),
            "{e}"
        );

        fs::write(&second, &bytes[..bytes.len() - 10]).unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(
            e.contains("model-00002-of-00003.safetensors is incomplete"),
            "{e}"
        );

        // Without an index, a shard with no layer-1 experts still leaves the configured layer short.
        fs::remove_file(dir.path().join(INDEX_NAME)).unwrap();
        fs::remove_file(&second).unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(
            e.contains("6 of the 18 routed-expert trellises") && e.contains("layers.1."),
            "{e}"
        );
        assert!(packs_in(dir.path()).unwrap().is_empty());
        assert!(!partial_path(&dir.path().join(PACK_NAME)).exists());
    }

    fn sources(dir: &Path) -> Vec<PathBuf> {
        Shards::scan(dir).sources
    }

    fn inode(path: &Path) -> u64 {
        fs::metadata(path).unwrap().ino()
    }

    /// Nothing replaces a pack but `m3tis pack --force`: a CLI-built pack whose shards changed,
    /// or one damaged in place, is refused with that command, and stays as it is.
    #[test]
    fn stale_or_damaged_packs_are_refused_never_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        let force = format!("m3tis pack {} --force", dir.path().display());
        checkpoint(dir.path(), 2, 7);
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));
        let (first, ino) = (fs::read(&pack).unwrap(), inode(&pack));
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));

        // `pull --force` rewrote the shards: same geometry, new trellises.
        std::thread::sleep(Duration::from_millis(20));
        checkpoint(dir.path(), 2, 9);
        for _ in 0..2 {
            let e = err(ensure_pack(dir.path()));
            assert!(
                e.contains("have changed since") && e.contains(&force),
                "{e}"
            );
            assert_eq!(
                (fs::read(&pack).unwrap(), inode(&pack)),
                (first.clone(), ino)
            );
        }

        // `m3tis pack` refuses to overwrite without --force; with it, it rebuilds.
        let e = build(dir.path(), &pack, false, false)
            .unwrap_err()
            .to_string();
        assert!(e.contains("already exists") && e.contains("--force"), "{e}");
        build(dir.path(), &pack, false, true).unwrap();
        let second = fs::read(&pack).unwrap();
        assert!(!second[4096..].contains(&7) && second[4096..].contains(&9));
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));

        // A CLI-built pack damaged in place is refused, not rebuilt.
        std::thread::sleep(Duration::from_millis(20));
        fs::write(&pack, &second[..second.len() / 2]).unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(
            e.contains("not a usable expert pack") && e.contains(&force),
            "{e}"
        );
        assert_eq!(fs::read(&pack).unwrap(), &second[..second.len() / 2]);
    }

    /// Review finding 1: `cp` over a CLI-built pack keeps its inode and creation time, but not
    /// its modification time: the copy counts as built elsewhere. A valid one is used as it is,
    /// a broken one is refused; neither is deleted or rebuilt.
    #[test]
    fn a_pack_copied_over_a_cli_pack_is_never_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 2, 9);
        ensure_pack(dir.path()).unwrap();
        let ino = inode(&pack);
        let other = tempfile::tempdir().unwrap();
        checkpoint(other.path(), 2, 7);
        let valid = build(other.path(), &other.path().join(PACK_NAME), false, false).unwrap();
        let broken = other.path().join("broken");
        fs::write(&broken, b"not a pack").unwrap();

        std::thread::sleep(Duration::from_millis(20));
        let cp = |from: &Path| {
            assert!(
                std::process::Command::new("cp")
                    .arg(from)
                    .arg(&pack)
                    .status()
                    .unwrap()
                    .success()
            );
            assert_eq!(inode(&pack), ino);
        };
        cp(&valid);
        assert!(read_sources(&pack).is_none());
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));
        assert_eq!(fs::read(&pack).unwrap(), fs::read(&valid).unwrap());
        cp(&broken);
        let e = err(ensure_pack(dir.path()));
        assert!(
            e.contains("not a usable expert pack") && e.contains("--force"),
            "{e}"
        );
        assert_eq!(fs::read(&pack).unwrap(), b"not a pack");
    }

    /// Review finding 2: a pack built from A into B records A, so B's own shards never mark it
    /// stale: it is used as it is, not rebuilt from B.
    #[test]
    fn a_pack_built_from_another_directory_is_not_rebuilt() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        checkpoint(a.path(), 2, 7);
        checkpoint(b.path(), 2, 9);
        let pack = b.path().join(PACK_NAME);
        build(a.path(), &pack, false, false).unwrap();
        let (bytes, ino) = (fs::read(&pack).unwrap(), inode(&pack));
        assert!(read_sources(&pack).is_some());
        std::thread::sleep(Duration::from_millis(20));
        checkpoint(b.path(), 2, 5);
        assert_eq!(ensure_pack(b.path()).unwrap(), Some(pack.clone()));
        assert_eq!(check_pack(b.path()).unwrap(), Some(pack.clone()));
        assert_eq!((fs::read(&pack).unwrap(), inode(&pack)), (bytes, ino));
        // It still checks against A, where it was built from.
        assert!(matches!(
            pack_state(a.path(), &pack, Some(&sources(a.path())), false).unwrap(),
            PackState::Verified
        ));
    }

    /// Review finding 4: a shard rewritten while the build reads it fails the build, and leaves
    /// neither a pack nor a partial behind.
    #[test]
    fn a_shard_changed_mid_build_fails_the_build() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 2, 7);
        let e = build_locked(dir.path(), &pack, false, false, None, None, &mut || {
            std::thread::sleep(Duration::from_millis(20));
            checkpoint(dir.path(), 2, 9);
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("changed while the pack was read"), "{e}");
        assert!(!pack.exists() && !partial_path(&pack).exists() && !sources_path(&pack).exists());

        // A shard replaced after the stamps but before its header is read: the plan takes the
        // new layout, the stamps the old file, and the build is discarded.
        let first = dir.path().join("model-00001-of-00002.safetensors");
        let e = build_locked(dir.path(), &pack, false, false, None, None, &mut || {
            let names: Vec<String> = (0..2)
                .flat_map(|e| PROJS.map(|p| format!("model.layers.0.mlp.experts.{e}.{p}.trellis")))
                .collect();
            let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [2, 4, 64], 5)).collect();
            let new = dir.path().join("replacement");
            shard(&new, &tensors);
            fs::rename(&new, &first).unwrap();
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("changed while the pack was read"), "{e}");
        assert!(!pack.exists() && !partial_path(&pack).exists() && !sources_path(&pack).exists());
    }

    /// A pack that appears at the auto-build's path while it runs is kept: the build fails.
    #[test]
    fn a_build_never_replaces_a_pack_that_appeared_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 1, 7);
        let e = build_locked(dir.path(), &pack, false, false, None, None, &mut || {
            fs::write(&pack, b"theirs").unwrap();
            fs::write(sources_path(&pack), b"their record").unwrap();
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("appeared while this build ran"), "{e}");
        assert_eq!(fs::read(&pack).unwrap(), b"theirs");
        assert_eq!(fs::read(sources_path(&pack)).unwrap(), b"their record");
        assert!(!partial_path(&pack).exists());
    }

    /// A leftover partial that is also a pack's name (a hard link) is dropped, not truncated:
    /// the build writes a fresh file and the pack it was linked to keeps its bytes.
    #[test]
    fn a_hard_linked_partial_never_overwrites_a_pack() {
        let dir = tempfile::tempdir().unwrap();
        let out = tempfile::tempdir().unwrap();
        checkpoint(dir.path(), 1, 7);
        let theirs = build(dir.path(), &out.path().join(PACK_NAME), false, false).unwrap();
        let bytes = fs::read(&theirs).unwrap();
        fs::hard_link(&theirs, partial_path(&dir.path().join(PACK_NAME))).unwrap();
        let pack = ensure_pack(dir.path()).unwrap().unwrap();
        assert_eq!(fs::read(&theirs).unwrap(), bytes);
        assert_eq!(fs::metadata(&theirs).unwrap().nlink(), 1);
        assert_ne!(inode(&pack), inode(&theirs));
        assert!(!partial_path(&pack).exists());
    }

    /// The suggested rebuild keeps an indexed pack indexed.
    #[test]
    fn rebuild_command_keeps_the_pack_format() {
        let dir = tempfile::tempdir().unwrap();
        checkpoint(dir.path(), 1, 7);
        let v1 = build(dir.path(), &dir.path().join("v1.m3tis"), false, false).unwrap();
        let v2 = build(dir.path(), &dir.path().join("v2.m3tis"), true, false).unwrap();
        assert_eq!(&fs::read(&v2).unwrap()[..8], b"M3TISPK2");
        assert!(!rebuild_command(dir.path(), &v1).contains("--v2"));
        assert!(rebuild_command(dir.path(), &v2).ends_with(" --v2 --force"));
        // A damaged pack keeps the format its record names.
        let record = read_sources(&v2).unwrap();
        fs::write(&v2, b"cut short").unwrap();
        let mut moved = record.clone();
        moved["pack"] = pack_identity(&fs::metadata(&v2).unwrap());
        write_sources(&v2, &moved).unwrap();
        assert!(rebuild_command(dir.path(), &v2).ends_with(" --v2 --force"));
    }

    /// A folder moved with its pack keeps the pack verified while the shards keep their names
    /// and sizes, and refuses it when they do not.
    #[test]
    fn a_moved_folder_checks_its_pack_by_shard_name_and_size() {
        let root = tempfile::tempdir().unwrap();
        let (old, new) = (root.path().join("old"), root.path().join("new"));
        fs::create_dir(&old).unwrap();
        checkpoint(&old, 2, 7);
        let pack = ensure_pack(&old).unwrap().unwrap();
        let id = inode(&pack);
        fs::rename(&old, &new).unwrap();
        let pack = new.join(PACK_NAME);
        assert!(matches!(
            pack_state(&new, &pack, Some(&sources(&new)), false).unwrap(),
            PackState::Verified
        ));
        assert_eq!(ensure_pack(&new).unwrap(), Some(pack.clone()));
        assert_eq!(inode(&pack), id);

        // A shard of another size: refused, and the pack stays.
        let first = new.join("model-00001-of-00002.safetensors");
        let names: Vec<String> = (0..2)
            .flat_map(|e| PROJS.map(|p| format!("model.layers.0.mlp.experts.{e}.{p}.trellis")))
            .collect();
        let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [2, 4, 64], 5)).collect();
        shard(&first, &tensors);
        let e = err(ensure_pack(&new));
        assert!(e.contains("have changed since"), "{e}");
        assert_eq!(inode(&pack), id);

        // While the folder it was built in still exists, the record does not speak for this one.
        fs::create_dir(&old).unwrap();
        assert!(matches!(
            pack_state(&new, &pack, Some(&sources(&new)), false).unwrap(),
            PackState::Unverified
        ));
    }

    /// A partial download of a full checkpoint is not a slim bundle, even when none of the
    /// shards it has holds a routed expert: its index lists them, and the missing shards are
    /// reported as missing, with or without a pack.
    #[test]
    fn a_partial_full_checkpoint_is_not_slim() {
        let dir = tempfile::tempdir().unwrap();
        checkpoint(dir.path(), 2, 7);
        let pack = ensure_pack(dir.path()).unwrap().unwrap();
        let bytes = fs::read(&pack).unwrap();
        let mtp = PROJS.map(|p| format!("mtp.layers.0.mlp.experts.0.{p}.trellis"));
        let tensors: Vec<_> = mtp.iter().map(|n| (n.as_str(), [2, 4, 48], 3)).collect();
        shard(&dir.path().join("model-mtp.safetensors"), &tensors);
        let mut index = read_json(&dir.path().join(INDEX_NAME)).unwrap();
        for n in &mtp {
            index["weight_map"][n] = json!("model-mtp.safetensors");
        }
        fs::write(dir.path().join(INDEX_NAME), index.to_string()).unwrap();
        for l in 1..=2 {
            fs::remove_file(
                dir.path()
                    .join(format!("model-{l:05}-of-00002.safetensors")),
            )
            .unwrap();
        }
        let shards = Shards::scan(dir.path());
        assert!(shards.routed && !shards.slim() && shards.sources.is_empty());
        for e in [err(ensure_pack(dir.path())), err(check_pack(dir.path()))] {
            assert!(
                e.contains("2 of the 3 shards") && e.contains("missing"),
                "{e}"
            );
            assert!(!e.contains("pull --force"), "{e}");
        }
        assert_eq!(fs::read(&pack).unwrap(), bytes);
        fs::remove_file(&pack).unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(e.contains("2 of the 3 shards"), "{e}");
        assert!(packs_in(dir.path()).unwrap().is_empty());
    }

    /// The real bundles: the slim one reads as slim with its pack, the full one as a full
    /// checkpoint whose pack is used as it is. `cargo test -- --ignored real_bundles`.
    #[test]
    #[ignore = "reads ~/models"]
    fn real_bundles() {
        let home = PathBuf::from(std::env::var("HOME").unwrap());
        let slim = home.join("models/Qwen3.8-Flash-Next-M3TiS-v2-slim");
        let shards = Shards::scan(&slim);
        assert!(shards.slim() && shards.incomplete.is_none());
        assert_eq!(check_pack(&slim).unwrap(), Some(slim.join(PACK_NAME)));
        let full = home.join("models/Qwen3.8-Flash-Next-exl3-2.68bpw");
        let shards = Shards::scan(&full);
        assert!(!shards.slim() && shards.incomplete.is_none() && shards.sources.len() == 6);
        assert_eq!(check_pack(&full).unwrap(), Some(full.join(PACK_NAME)));
    }

    /// Review finding 7: the MTP head's experts are read from the shards, not the pack. A newer
    /// shard holding only them neither warns about a pack built elsewhere nor marks a CLI-built
    /// pack stale.
    #[test]
    fn mtp_expert_shards_are_not_pack_sources() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 2, 7);
        ensure_pack(dir.path()).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let names = PROJS.map(|p| format!("mtp.layers.0.mlp.experts.0.{p}.trellis"));
        let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [2, 4, 48], 3)).collect();
        shard(&dir.path().join("model-mtp.safetensors"), &tensors);
        let index = dir.path().join(INDEX_NAME);
        let mut map = read_json(&index).unwrap();
        for n in &names {
            map["weight_map"][n] = json!("model-mtp.safetensors");
        }
        fs::write(&index, map.to_string()).unwrap();
        for (name, routed) in [
            ("model.layers.0.mlp.experts.0.gate_proj.trellis", true),
            (
                "model.language_model.layers.3.mlp.experts.1.up_proj.trellis",
                true,
            ),
            ("mtp.layers.0.mlp.experts.0.gate_proj.trellis", false),
            ("model.mtp.layers.0.mlp.experts.0.gate_proj.trellis", false),
            ("model.layers.0.mlp.shared_expert.gate_proj.trellis", false),
            ("model.layers.0.mlp.experts.0.gate_proj.weight", false),
        ] {
            assert_eq!(is_routed_trellis(name), routed, "{name}");
        }
        assert_eq!(sources(dir.path()).len(), 2);
        assert!(matches!(
            pack_state(dir.path(), &pack, Some(&sources(dir.path())), false).unwrap(),
            PackState::Verified
        ));
        // The same pack, built elsewhere: no shard it was built from is newer.
        fs::remove_file(sources_path(&pack)).unwrap();
        assert_eq!(newer_shards(&pack, &sources(dir.path())).unwrap(), 0);
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));
        checkpoint(dir.path(), 2, 7);
        assert_eq!(newer_shards(&pack, &sources(dir.path())).unwrap(), 2);
    }

    /// A slim bundle (the Flash-Next Hub bundle) keeps the MTP head's expert trellises and ships
    /// its routed experts only in the pack. Any pack that opens is used, with no source or mtime
    /// check, even with a source record left from when the shards held routed experts. A broken
    /// or missing pack points at downloading it again, not at `m3tis pack`, and nothing is built.
    #[test]
    fn slim_bundle_uses_its_shipped_pack() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 2, 7);
        ensure_pack(dir.path()).unwrap();
        assert!(read_sources(&pack).is_some());
        let bytes = fs::read(&pack).unwrap();

        // Slim it: the routed shards go, a newer shard holds the MTP experts.
        std::thread::sleep(Duration::from_millis(20));
        for l in 1..=2 {
            fs::remove_file(
                dir.path()
                    .join(format!("model-{l:05}-of-00002.safetensors")),
            )
            .unwrap();
        }
        let names = PROJS.map(|p| format!("mtp.layers.0.mlp.experts.0.{p}.trellis"));
        let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [2, 4, 48], 3)).collect();
        shard(
            &dir.path().join("model-00001-of-00001.safetensors"),
            &tensors,
        );
        let weight_map: serde_json::Map<String, Value> = names
            .iter()
            .map(|n| (n.clone(), json!("model-00001-of-00001.safetensors")))
            .collect();
        fs::write(
            dir.path().join(INDEX_NAME),
            json!({"weight_map": weight_map}).to_string(),
        )
        .unwrap();
        fs::write(
            dir.path().join(".m3tis-download.json"),
            json!({"repo": "CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2"}).to_string(),
        )
        .unwrap();
        let shards = Shards::scan(dir.path());
        assert!(shards.slim() && shards.sources.is_empty());
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));
        assert_eq!(check_pack(dir.path()).unwrap(), Some(pack.clone()));
        assert_eq!(fs::read(&pack).unwrap(), bytes);

        let pull = "m3tis pull --force qwen3.8-flash-next";
        fs::write(&pack, b"cut short").unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(
            e.contains("not a usable expert pack") && e.contains(pull),
            "{e}"
        );
        assert!(!e.contains("m3tis pack "), "{e}");
        assert_eq!(fs::read(&pack).unwrap(), b"cut short");

        fs::remove_file(&pack).unwrap();
        for e in [err(ensure_pack(dir.path())), err(check_pack(dir.path()))] {
            assert!(e.contains("has no expert pack") && e.contains(pull), "{e}");
            assert!(!e.contains("m3tis pack "), "{e}");
        }
        assert!(packs_in(dir.path()).unwrap().is_empty());
        assert!(!partial_path(&pack).exists());
    }

    /// Review finding 9: a broken leftover pack does not block a good one next to it.
    #[test]
    fn a_broken_leftover_does_not_block_a_good_pack() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 1, 7);
        let leftover = dir.path().join("old.m3tis");
        fs::write(&leftover, b"half a pack").unwrap();
        // With only the leftover, nothing is built over it or next to it.
        let e = err(ensure_pack(dir.path()));
        assert!(e.contains("old.m3tis is not a usable expert pack"), "{e}");
        assert!(!pack.exists());
        build(dir.path(), &pack, false, false).unwrap();
        assert_eq!(ensure_pack(dir.path()).unwrap(), Some(pack.clone()));
        assert_eq!(check_pack(dir.path()).unwrap(), Some(pack));
        assert_eq!(fs::read(&leftover).unwrap(), b"half a pack");
    }

    /// A build holds the lock `m3tis pull` and `m3tis rm` take on the model directory, so `rm`
    /// cannot run during a build and a build cannot start during a pull.
    #[test]
    fn builds_hold_the_model_directory_lock() {
        let dir = tempfile::tempdir().unwrap();
        checkpoint(dir.path(), 2, 7);
        // What `m3tis rm` and `m3tis pull` do: an exclusive flock on the directory.
        let other = File::open(dir.path()).unwrap();
        other.try_lock().unwrap();
        let e = err(ensure_pack(dir.path()));
        assert!(e.contains("is busy"), "{e}");
        assert!(build(dir.path(), &dir.path().join(PACK_NAME), false, false).is_err());
        assert!(packs_in(dir.path()).unwrap().is_empty());
        drop(other);

        let held = lock_dir(dir.path()).unwrap();
        assert!(matches!(
            File::open(dir.path()).unwrap().try_lock(),
            Err(TryLockError::WouldBlock)
        ));
        drop(held);
        let pack = ensure_pack(dir.path()).unwrap();
        assert!(pack.is_some());

        // Review finding 10: checking a valid pack takes no lock, so a `pull` or another
        // `serve` holding the directory does not make it busy.
        let other = File::open(dir.path()).unwrap();
        other.try_lock().unwrap();
        assert_eq!(ensure_pack(dir.path()).unwrap(), pack);
    }

    /// One shard with tiny 2-bit trellises for `experts` experts of each of `layers`.
    fn expert_shard(path: &Path, prefix: &str, layers: &[usize], experts: usize) {
        let names: Vec<String> = layers
            .iter()
            .flat_map(|l| {
                (0..experts).flat_map(move |e| {
                    PROJS.map(|p| format!("{prefix}layers.{l}.mlp.experts.{e}.{p}.trellis"))
                })
            })
            .collect();
        let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [1, 1, 16], 1)).collect();
        shard(path, &tensors);
    }

    /// GLM-4.x maps to the GLM-5.3 loader, whose geometry is built in: no pack is built for
    /// it, nor for a GLM-5.3 config of another size, and nothing is written.
    #[test]
    fn glm_builds_only_for_glm53() {
        for config in [
            r#"{"model_type": "glm4_moe", "num_hidden_layers": 2, "n_routed_experts": 2}"#,
            r#"{"model_type": "glm5_next", "text_config": {"model_type": "glm5_next_text", "num_hidden_layers": 2, "n_routed_experts": 2}}"#,
        ] {
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join("config.json"), config).unwrap();
            expert_shard(&dir.path().join("model.safetensors"), "model.", &[0, 1], 2);
            let e = err(ensure_pack(dir.path()));
            assert!(
                e.contains("runs only GLM-5.3 (glm5_next, 45 layers x 288 experts)"),
                "{e}"
            );
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
        }
    }

    /// The layer check uses each loader's geometry: GLM-5.3's 42 sparse layers of 288 experts
    /// (dense layers 0-2 need none) and all 60 layers of 512 experts for the Ornith-1.5-397B.
    /// One missing layer refuses the build.
    #[test]
    fn missing_layer_refused_for_glm53_and_397b() {
        for (config, prefix, layers, experts, missing, want) in [
            (
                r#"{"model_type": "glm5_next", "text_config": {"model_type": "glm5_next_text", "num_hidden_layers": 45, "n_routed_experts": 288}}"#,
                GLM_PREFIX,
                3..45,
                288,
                10,
                "864 of the 36288 routed-expert trellises for 42 MoE layers x 288 experts",
            ),
            (
                r#"{"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 60, "num_experts": 512}}"#,
                "model.language_model.",
                0..60,
                512,
                30,
                "1536 of the 92160 routed-expert trellises for 60 MoE layers x 512 experts",
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join("config.json"), config).unwrap();
            let present: Vec<usize> = layers.filter(|&l| l != missing).collect();
            expert_shard(
                &dir.path().join("model.safetensors"),
                prefix,
                &present,
                experts,
            );
            let e = err(ensure_pack(dir.path()));
            assert!(e.contains(want), "{e}");
            assert!(e.contains(&format!("layers.{missing}.mlp")), "{e}");
            assert!(packs_in(dir.path()).unwrap().is_empty());
        }
    }

    /// `forward-check` and `bench-moe` never build: a missing or stale pack is an error that
    /// names the `m3tis pack` command, and the files stay as they were.
    #[test]
    fn check_pack_never_builds() {
        let dir = tempfile::tempdir().unwrap();
        let pack = dir.path().join(PACK_NAME);
        checkpoint(dir.path(), 2, 7);
        let e = check_pack(dir.path()).unwrap_err().to_string();
        assert!(
            e.contains("has no expert pack") && e.contains("m3tis pack"),
            "{e}"
        );
        assert!(packs_in(dir.path()).unwrap().is_empty());
        ensure_pack(dir.path()).unwrap();
        check_pack(dir.path()).unwrap();
        let built = fs::read(&pack).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        checkpoint(dir.path(), 2, 9);
        let e = check_pack(dir.path()).unwrap_err().to_string();
        assert!(
            e.contains("have changed since") && e.contains("m3tis pack") && e.contains("--force"),
            "{e}"
        );
        assert_eq!(fs::read(&pack).unwrap(), built);
    }

    #[test]
    fn pack_path_accepts_a_directory() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path().to_str().unwrap();
        assert_eq!(pack_path(dir.path(), None), dir.path().join(PACK_NAME));
        assert_eq!(pack_path(dir.path(), Some(d)), dir.path().join(PACK_NAME));
        assert_eq!(
            pack_path(dir.path(), Some(&format!("{d}/new/"))),
            dir.path().join("new").join(PACK_NAME)
        );
        let file = format!("{d}/x.m3tis");
        assert_eq!(pack_path(dir.path(), Some(&file)), PathBuf::from(&file));
    }

    /// `m3tis pack` into a missing directory creates it and builds there.
    #[test]
    fn build_creates_a_missing_parent() {
        let dir = tempfile::tempdir().unwrap();
        checkpoint(dir.path(), 1, 7);
        let out = dir.path().join("elsewhere/deeper").join(PACK_NAME);
        build(dir.path(), &out, false, false).unwrap();
        assert!(PackCatalog::open(&out).is_ok());
    }

    #[test]
    fn mxfp4_repack_block_identity_and_rne_midpoints() {
        // 1. Verify every exact FP4 E2M1 tie-to-even midpoint.
        assert_eq!(quantize_e2m1_rne(0.25), 0);
        assert_eq!(quantize_e2m1_rne(0.2501), 1);
        assert_eq!(quantize_e2m1_rne(0.75), 2);
        assert_eq!(quantize_e2m1_rne(0.7499), 1);
        assert_eq!(quantize_e2m1_rne(1.25), 2);
        assert_eq!(quantize_e2m1_rne(1.2501), 3);
        assert_eq!(quantize_e2m1_rne(1.75), 4);
        assert_eq!(quantize_e2m1_rne(2.5), 4);
        assert_eq!(quantize_e2m1_rne(3.5), 6);
        assert_eq!(quantize_e2m1_rne(5.0), 6);
        assert_eq!(quantize_e2m1_rne(5.001), 7);
        assert_eq!(quantize_e2m1_rne(-3.0), 5 | 8);
        assert_eq!(quantize_e2m1_rne(-0.1), 0);

        // 2. Identity on any representable MXFP4 block (zero reconstruction error).
        for sc_exp in [115u8, 123, 127, 132] {
            let sc = f32::from_bits(u32::from(sc_exp) << 23);
            let mut vals = [0.0f32; 32];
            for (i, v) in vals.iter_mut().enumerate() {
                *v = E2M1_TABLE[i % 16] * sc;
            }
            let (packed, out_exp) = quantize_mxfp4_block(&vals).unwrap();
            let out_sc = f32::from_bits(u32::from(out_exp) << 23);
            for i in 0..32 {
                let nib = if i & 1 == 0 {
                    packed[i / 2] & 0xF
                } else {
                    packed[i / 2] >> 4
                };
                let got = E2M1_TABLE[nib as usize] * out_sc;
                assert_eq!(got, vals[i], "identity mismatch at sc_exp={sc_exp} idx={i}");
            }
        }

        // 3. All-zero block encodes to scale 0, nibbles 0.
        let (z_out, z_exp) = quantize_mxfp4_block(&[0.0; 32]).unwrap();
        assert_eq!(z_out, [0u8; 16]);
        assert_eq!(z_exp, 0);
    }

    #[test]
    fn mistral5_prune_expert_arbitrary_dead_positions_preserves_matmul() {
        let eh = 128usize;
        let lat = 64usize;
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        let mut w1_w = vec![0u8; eh * (lat / 2)];
        let mut w1_s = vec![123u8; eh * (lat / 32)];
        let mut w2_w = vec![0u8; lat * (eh / 2)];
        let w2_s = vec![123u8; lat * (eh / 32)];
        for b in &mut w1_w {
            *b = next_u8();
        }
        for b in &mut w2_w {
            *b = next_u8();
        }
        // Scatter 64 dead rows across EVERY odd index so every output 32-col block of w2
        // crosses original 32-col block boundaries!
        for r in (1..eh).step_by(2) {
            for g in 0..(lat / 32) {
                w1_s[r * (lat / 32) + g] = 100; // 2^-27 (dead)
            }
        }
        let keep = select_live_mxfp4_rows(&w1_s, eh, lat / 32, DEFAULT_PRUNE_DEAD_EXP);
        assert_eq!(keep.len(), 64);
        let mut sorted_keep = keep.clone();
        sorted_keep.sort_unstable();
        assert!(sorted_keep.iter().enumerate().all(|(i, &r)| r == (2 * i) as u32));

        let ([w1_lo, w1_hi, w2_p], _stats) =
            prune_mistral5_expert(&w1_w, &w1_s, &w2_w, &w2_s, eh, lat, &keep).unwrap();
        assert_eq!(w1_lo.len(), 32 * (lat / 2 + lat / 32));
        assert_eq!(w1_hi.len(), 32 * (lat / 2 + lat / 32));
        assert_eq!(w2_p.len(), lat * (64 / 2 + 64 / 32));

        // Compare full MLP `w2 @ clamped_relu2(w1 @ x)` unpruned vs pruned.
        let deq_mat = |nibs: &[u8], scs: &[u8], rows: usize, cols: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let b = nibs[r * (cols / 2) + (c / 2)];
                    let nib = if c & 1 == 0 { b & 0xF } else { b >> 4 };
                    let sc = f32::from_bits(u32::from(scs[r * (cols / 32) + (c / 32)]) << 23) as f64;
                    out[r * cols + c] = (E2M1_TABLE[nib as usize] as f64) * sc;
                }
            }
            out
        };
        let run_mlp = |w1: &[f64], w2: &[f64], h: usize, x: &[f64]| -> Vec<f64> {
            let mut mid = vec![0.0f64; h];
            for r in 0..h {
                let dot: f64 = (0..lat).map(|c| w1[r * lat + c] * x[c]).sum();
                let cl = 16.0 * (dot / 16.0).tanh();
                mid[r] = cl.max(0.0).powi(2);
            }
            (0..lat)
                .map(|r| (0..h).map(|c| w2[r * h + c] * mid[c]).sum())
                .collect()
        };

        let w1_full = deq_mat(&w1_w, &w1_s, eh, lat);
        let w2_full = deq_mat(&w2_w, &w2_s, lat, eh);
        let half_nib = 32 * (lat / 2);
        let mut w1_p_nibs = Vec::new();
        w1_p_nibs.extend_from_slice(&w1_lo[..half_nib]);
        w1_p_nibs.extend_from_slice(&w1_hi[..half_nib]);
        let mut w1_p_scs = Vec::new();
        w1_p_scs.extend_from_slice(&w1_lo[half_nib..]);
        w1_p_scs.extend_from_slice(&w1_hi[half_nib..]);
        let w1_pruned = deq_mat(&w1_p_nibs, &w1_p_scs, 64, lat);
        let w2_pruned = deq_mat(&w2_p[..lat * 32], &w2_p[lat * 32..], lat, 64);

        let x: Vec<f64> = (0..lat)
            .map(|i| ((i as f64 * 0.37).sin()) * 0.6)
            .collect();
        let y_full = run_mlp(&w1_full, &w2_full, eh, &x);
        let y_pruned = run_mlp(&w1_pruned, &w2_pruned, 64, &x);
        let max_err = y_full
            .iter()
            .zip(&y_pruned)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-6,
            "uniform-scale cross-boundary w2 repack must be exact (got max_err={max_err})"
        );
    }

    #[test]
    fn mistral5_prune_expert_mixed_w2_scales_hole_filling_beats_shift_left() {
        // Realistic mixed-scale w2 (4 distinct exponents 120..=126 across 16 blocks = 512 cols)
        // with 32 dead neurons (6.25% dead) concentrated in 4 partial blocks while 12 blocks are 32/32 intact.
        let eh = 512usize;
        let lat = 64usize;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        let mut w1_w = vec![0u8; eh * (lat / 2)];
        let mut w1_s = vec![124u8; eh * (lat / 32)];
        let mut w2_w = vec![0u8; lat * (eh / 2)];
        let mut w2_s = vec![0u8; lat * (eh / 32)];
        for b in &mut w1_w {
            *b = next_u8();
        }
        for b in &mut w2_w {
            *b = next_u8();
        }
        for row in 0..lat {
            for g in 0..(eh / 32) {
                w2_s[row * (eh / 32) + g] = 120 + (((row * 7 + g * 3) % 7) as u8);
            }
        }
        // Put dead rows in blocks 0 (4 dead), 1 (4 dead), 2 (4 dead), and 15 (20 dead) -> 32 dead total.
        // Blocks 3..14 (12 blocks) are 100% intact 32/32!
        let mut dead_rows = Vec::new();
        for b in [0usize, 1, 2] {
            for j in [1usize, 7, 15, 29] {
                dead_rows.push(b * 32 + j);
            }
        }
        for j in 0..20 {
            dead_rows.push(15 * 32 + j);
        }
        for &r in &dead_rows {
            for g in 0..(lat / 32) {
                w1_s[r * (lat / 32) + g] = 95;
            }
        }

        let keep_hole = select_live_mxfp4_rows(&w1_s, eh, lat / 32, DEFAULT_PRUNE_DEAD_EXP);
        assert_eq!(keep_hole.len(), eh - 32);
        // Naive ascending shift-left over the exact same kept set.
        let mut keep_shift = keep_hole.clone();
        keep_shift.sort_unstable();
        // Verify keep_hole is a bijection of keep_shift (no duplicates, no dropped live rows).
        assert_eq!(keep_shift.len(), eh - 32);
        for w in keep_shift.windows(2) {
            assert!(w[0] < w[1]);
        }

        let (_, stats_hole) =
            prune_mistral5_expert(&w1_w, &w1_s, &w2_w, &w2_s, eh, lat, &keep_hole).unwrap();
        let (_, stats_shift) =
            prune_mistral5_expert(&w1_w, &w1_s, &w2_w, &w2_s, eh, lat, &keep_shift).unwrap();

        // All 12 intact blocks (12 * 64 = 768 blocks) MUST stay 100% verbatim under hole-filling,
        // whereas shift-left shifts block 1..14 and destroys every single block!
        assert_eq!(stats_hole.verbatim_blocks, 12 * lat as u64);
        assert_eq!(stats_shift.verbatim_blocks, 0);
        assert!(
            stats_hole.changed_elems * 4 < stats_shift.changed_elems,
            "hole-filling changed {} elems vs shift-left {} elems",
            stats_hole.changed_elems,
            stats_shift.changed_elems
        );
        assert!(
            stats_hole.err_sq < stats_shift.err_sq * 0.25,
            "hole-filling err_sq {} not dramatically below shift-left {}",
            stats_hole.err_sq,
            stats_shift.err_sq
        );
    }

    #[test]
    fn mistral5_pack_prune_dead_roundtrip_and_rejects_non_mistral5() {
        // 1. Non-Mistral5 checkpoint rejects --prune-dead cleanly.
        let qwen_dir = tempfile::tempdir().unwrap();
        checkpoint(qwen_dir.path(), 1, 7);
        let qwen_out = qwen_dir.path().join(PACK_NAME);
        let err_msg = build_with_options(
            qwen_dir.path(),
            &qwen_out,
            false,
            false,
            Some(DEFAULT_PRUNE_DEAD_EXP),
        )
        .unwrap_err()
        .to_string();
        assert!(err_msg.contains("Mistral 5"), "{err_msg}");

        // 2. Synthetic Mistral 5 checkpoint with mixed live/dead experts packs cleanly with --prune-dead,
        //    shrinks on disk, passes Mistral5Engine::preflight_cpu, and records prune_dead_exp in .src.
        let dir = tempfile::tempdir().unwrap();
        let params = r#"{
  "dim": 256, "n_layers": 2, "head_dim": 256, "hidden_dim": 512,
  "n_heads": 2, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 256,
  "hybrid_layer_pattern": "ME",
  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
  "dsa": {"topk": 4, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
  "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 2.0, "expert_hidden_dim": 256, "expert_latent_dim": 256, "num_shared_experts": 1, "router_bias_space": "score"}
}"#;
        fs::write(dir.path().join("params.json"), params).unwrap();

        let (eh, lat) = (256usize, 256usize);
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |name: String, dtype: &str, shape: [usize; 2], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name,
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        };
        // Expert 0: 0 dead (verbatim fast path), 1: 64 dead, 2: 128 dead, 3: 224 dead (min 32 kept).
        let dead_counts = [0usize, 64, 128, 224];
        for (e, &dead_n) in dead_counts.iter().enumerate() {
            let w1_w = vec![0x34u8; eh * (lat / 2)];
            let mut w1_s = vec![124u8; eh * (lat / 32)];
            for r in (eh - dead_n)..eh {
                for g in 0..(lat / 32) {
                    w1_s[r * (lat / 32) + g] = 95;
                }
            }
            let w2_w = vec![0x21u8; lat * (eh / 2)];
            let w2_s = vec![123u8; lat * (eh / 32)];
            add(format!("layers.0.experts.{e}.w1.weight"), "U8", [eh, lat / 2], &w1_w);
            add(format!("layers.0.experts.{e}.w1.weight_scale"), "F8_E8M0", [eh, lat / 32], &w1_s);
            add(format!("layers.0.experts.{e}.w2.weight"), "U8", [lat, eh / 2], &w2_w);
            add(format!("layers.0.experts.{e}.w2.weight_scale"), "F8_E8M0", [lat, eh / 32], &w2_s);
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut st = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(&hdr_bytes);
        st.extend_from_slice(&data);
        fs::write(dir.path().join("consolidated.safetensors"), st).unwrap();

        let pack_full = dir.path().join("full.m3tis");
        let pack_pruned = dir.path().join("pruned.m3tis");
        build_with_options(dir.path(), &pack_full, false, false, None).unwrap();
        build_with_options(
            dir.path(),
            &pack_pruned,
            false,
            false,
            Some(DEFAULT_PRUNE_DEAD_EXP),
        )
        .unwrap();

        assert!(
            fs::metadata(&pack_pruned).unwrap().len() < fs::metadata(&pack_full).unwrap().len()
        );
        m3tis_models::mistral5::Mistral5Engine::preflight_cpu(dir.path(), &pack_pruned).unwrap();
        let cat = PackCatalog::open(&pack_pruned).unwrap();
        let expected_kept = [256usize, 192, 128, 32];
        for (e, &kh) in expected_kept.iter().enumerate() {
            assert_eq!(cat.entries[e].components[0].len, (kh / 2) * (lat / 2 + lat / 32));
            assert_eq!(cat.entries[e].components[1].len, (kh / 2) * (lat / 2 + lat / 32));
            assert_eq!(cat.entries[e].components[2].len, lat * (kh / 2 + kh / 32));
        }
        assert!(rebuild_command(dir.path(), &pack_pruned).contains("--prune-dead"));
    }
}
