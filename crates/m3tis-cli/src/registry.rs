//! Built-in model catalog, local discovery, and Hugging Face pull helper (`m3tis pull` / `m3tis models`).

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
mod manifest;
mod storage;
mod transfer;

pub(crate) use storage::{Located, Status, bytes, free_space, remove_model};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Repo<'a> {
    pub name: &'a str,
    pub revision: Option<&'a str>,
}

impl<'a> Repo<'a> {
    fn rev(self) -> &'a str {
        self.revision.unwrap_or("main")
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub display_name: &'static str,
    pub hf_repo: &'static str,
    pub hf_revision: Option<&'static str>,
    pub drafter_hf_repo: Option<&'static str>,
    pub default_lora_hf_repo: Option<&'static str>,
    pub default_preset: &'static str,
    pub default_max_ctx: usize,
    pub default_prefill_batch: usize,
    pub default_kv_int8: bool,
    pub default_ram_gib: f64,
    pub default_thinking: bool,
    pub supports_vision: bool,
    pub max_output_tokens: usize,
    /// Hard engine limit on prompt + output tokens; requests past it are refused.
    pub max_ctx_ceiling: Option<usize>,
}

impl CatalogEntry {
    fn repos(&self, drafter: bool, lora: bool) -> Vec<Repo<'static>> {
        let mut repos = vec![Repo {
            name: self.hf_repo,
            revision: self.hf_revision,
        }];
        for name in [
            self.drafter_hf_repo.filter(|_| drafter),
            self.default_lora_hf_repo.filter(|_| lora),
        ]
        .into_iter()
        .flatten()
        {
            repos.push(Repo {
                name,
                revision: None,
            });
        }
        repos
    }
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "glm-5.3-flash",
        aliases: &["glm-5.3-flash", "glm53", "glm"],
        display_name: "GLM-5.3-Flash (M3TiS 320B)",
        hf_repo: "CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("incoai/GLM-5.3-Flash-DFlash2"),
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 131_072,
        default_prefill_batch: 8192,
        default_kv_int8: true,
        default_ram_gib: 28.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 16_384,
        max_ctx_ceiling: None,
    },
    CatalogEntry {
        id: "ornith-1.5-35b",
        aliases: &["ornith-1.5-35b", "ornith-35b", "qwen3.5-35b", "35b"],
        display_name: "Ornith-1.5-35B-A3B (M3TiS Qwen3.5-MoE)",
        hf_repo: "JRamirez-UAB/Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB",
        hf_revision: None,
        drafter_hf_repo: Some("ornith-ai/Ornith-1.5-35B-A3B-DFlash"),
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 1.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: None,
    },
    CatalogEntry {
        id: "ornith-1.5-122b",
        aliases: &["ornith-1.5-122b", "ornith-122b", "qwen3.5-122b", "122b"],
        display_name: "Ornith-1.5-122B (M3TiS Qwen3.5-MoE)",
        hf_repo: "davetha/Ornith-1.5-122B-EXL3-3bpw-mixed",
        hf_revision: None,
        drafter_hf_repo: Some("incoai/Ornith-1.5-122B-DFlash2"),
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 32_768,
        default_prefill_batch: 8192,
        default_kv_int8: false,
        default_ram_gib: 30.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: None,
    },
    CatalogEntry {
        id: "ornith-1.5-397b",
        aliases: &["ornith-1.5-397b", "ornith-397b", "qwen3.5-397b", "397b"],
        display_name: "Ornith-1.5-397B (M3TiS Qwen3.5-MoE)",
        hf_repo: "emwesoft/Ornith-1.5-397B-EXL3-HQ-35bpw",
        hf_revision: None,
        drafter_hf_repo: Some("ornith-ai/Ornith-1.5-397B-DFlash"),
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 32_768,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 36.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: None,
    },
    CatalogEntry {
        id: "inkling-2-mini",
        aliases: &["inkling-2-mini", "inkling2-mini", "inkling2", "inkling"],
        display_name: "Inkling-2-Mini (Pi-Adapted Looped MoE + DFlash2)",
        hf_repo: "thinkingmachines/Inkling-2-Mini",
        hf_revision: None,
        drafter_hf_repo: Some("incoai/Inkling-2-Mini-DFlash2"),
        default_lora_hf_repo: Some("harness-hub/Inkling-2-Mini-pi-adapted"),
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 1.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 32_768,
        max_ctx_ceiling: None,
    },
    CatalogEntry {
        id: "qwen3.8-flash-next",
        aliases: &["qwen3.8-flash-next", "flash-next"],
        display_name: "Qwen3.8-Flash-Next (125B-A6B EXL3)",
        hf_repo: "turboderp/Qwen3.8-Flash-Next-exl3",
        hf_revision: Some("2.68bpw_h6_ng8"),
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: m3tis_models::qwen4_exp::MAX_CONTEXT,
        default_prefill_batch: 64,
        default_kv_int8: false,
        default_ram_gib: 2.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 2048,
        max_ctx_ceiling: Some(m3tis_models::qwen4_exp::MAX_CONTEXT),
    },
    CatalogEntry {
        id: "qwen3.8-27b",
        aliases: &["qwen3.8-27b", "qwen38-27b", "qwen38", "qwen3.8", "27b"],
        display_name: "Qwen3.8-27B (Pi-Adapted Dense Hybrid + DFlash2)",
        hf_repo: "turboderp/Qwen3.8-27B-exl3",
        hf_revision: Some("4.00bpw"),
        drafter_hf_repo: Some("incoai/Qwen3.8-27B-DFlash2"),
        default_lora_hf_repo: Some("harness-hub/Qwen3.8-27B-pi-adapted"),
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 0,
        default_kv_int8: false,
        default_ram_gib: 0.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 32_768,
        max_ctx_ceiling: None,
    },
];

/// Split `hf:owner/repo@rev` or `owner/repo@rev` into `(repo, Option<revision>)`.
pub fn parse_hf_repo_spec(spec: &str) -> (&str, Option<&str>) {
    let trimmed = spec.trim();
    let trimmed = trimmed.strip_prefix("hf:").unwrap_or(trimmed);
    if let Some((repo, rev)) = trimmed.rsplit_once('@') {
        if repo.contains('/') && !rev.trim().is_empty() {
            return (repo, Some(rev.trim()));
        }
    }
    (trimmed, None)
}

/// Reversible case-preserving encoding for revision names used in local cache directory names.
fn encode_revision_segment(rev: &str) -> String {
    let mut out = String::with_capacity(rev.len());
    for &b in rev.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn revision_dir_name(base: &str, revision: Option<&str>) -> String {
    match revision.map(str::trim).filter(|r| !r.is_empty() && *r != "main") {
        Some(rev) => format!("{base}@{}", encode_revision_segment(rev)),
        None => base.to_owned(),
    }
}

pub fn lookup_catalog_exact(hf_repo: &str, revision: Option<&str>) -> Option<&'static CatalogEntry> {
    let eff_rev = revision.map(str::trim).filter(|r| !r.is_empty() && *r != "main");
    CATALOG.iter().find(|entry| {
        entry.hf_repo.eq_ignore_ascii_case(hf_repo) && entry.hf_revision == eff_rev
    })
}

pub fn lookup_catalog(name: &str) -> Option<&'static CatalogEntry> {
    let (trimmed, opt_rev) = parse_hf_repo_spec(name);
    let lower = trimmed.to_ascii_lowercase();
    for entry in CATALOG {
        if entry.id == lower || entry.aliases.iter().any(|a| *a == lower) {
            return Some(entry);
        }
        if entry.hf_repo.eq_ignore_ascii_case(trimmed)
            && (opt_rev.is_none() || entry.hf_revision == opt_rev)
        {
            return Some(entry);
        }
    }
    None
}

pub fn lookup_catalog_by_dir(dir: &Path) -> Option<&'static CatalogEntry> {
    let fname = dir.file_name()?.to_str()?;
    for entry in CATALOG {
        let repo_tail = repo_tail_name(entry.hf_repo);
        let flat = entry.hf_repo.replace('/', "--");
        if fname.eq_ignore_ascii_case(entry.id) {
            return Some(entry);
        }
        match entry.hf_revision {
            Some(rev) => {
                // Compare encoded revision suffix case-sensitively so `4.00BPW` does not match `4.00bpw`.
                let rev_suffix = format!("@{}", encode_revision_segment(rev));
                if let Some(stem) = fname.strip_suffix(&rev_suffix) {
                    if stem.eq_ignore_ascii_case(repo_tail) || stem.eq_ignore_ascii_case(&flat) {
                        return Some(entry);
                    }
                }
            }
            None => {
                if fname.eq_ignore_ascii_case(repo_tail) || fname.eq_ignore_ascii_case(&flat) {
                    return Some(entry);
                }
            }
        }
    }
    None
}

pub fn repo_tail_name(hf_repo: &str) -> &str {
    hf_repo.rsplit('/').next().unwrap_or(hf_repo)
}

pub fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn default_models_root() -> PathBuf {
    if let Ok(d) = env::var("M3TIS_MODELS_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    home_dir().join(".cache/m3tis/models")
}

pub fn default_prefix_cache_dir() -> PathBuf {
    if let Ok(d) = env::var("M3TIS_PREFIX_CACHE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    home_dir().join(".cache/m3tis/prefix-cache")
}

pub fn default_weight_cache_dir() -> PathBuf {
    if let Ok(d) = env::var("M3TIS_WEIGHT_CACHE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    home_dir().join(".cache/m3tis/packed-weights")
}

/// Reserve short directory names (bare repo tail, `<repo>@<revision>`, and catalog id) for
/// catalog-registered `(owner/repo, revision)` entries so forks (`fork/Qwen3.8-27B-exl3@4.00bpw`)
/// use `owner--repo[@rev]` in both lookup and download and cannot alias an official checkpoint.
fn repo_uses_flat_dir(hf_repo: &str, revision: Option<&str>) -> bool {
    let tail = repo_tail_name(hf_repo);
    let short_dir = revision_dir_name(tail, revision);
    let eff_rev = revision.map(str::trim).filter(|r| !r.is_empty() && *r != "main");
    for entry in CATALOG {
        if short_dir.eq_ignore_ascii_case(entry.id)
            && !(entry.hf_repo.eq_ignore_ascii_case(hf_repo) && entry.hf_revision == eff_rev)
        {
            return true;
        }
        for (known, known_rev) in [
            (Some(entry.hf_repo), entry.hf_revision),
            (entry.drafter_hf_repo, None),
            (entry.default_lora_hf_repo, None),
        ] {
            let Some(known_repo) = known else { continue };
            let known_tail = repo_tail_name(known_repo);
            let known_dir = revision_dir_name(known_tail, known_rev);
            let same_entry = known_repo.eq_ignore_ascii_case(hf_repo) && known_rev == eff_rev;
            if !same_entry
                && (short_dir.eq_ignore_ascii_case(&known_dir)
                    || (known_tail.eq_ignore_ascii_case(tail) && !known_repo.eq_ignore_ascii_case(hf_repo)))
            {
                return true;
            }
        }
    }
    false
}

fn models_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(d) = env::var("M3TIS_MODELS_DIR") {
        if !d.trim().is_empty() {
            roots.push(PathBuf::from(d));
        }
    }
    roots.push(home_dir().join("models"));
    roots.push(home_dir().join(".cache/m3tis/models"));

    roots
}

/// Candidate directories where a Hugging Face model repo (and optional branch/revision) may already exist locally.
/// When a non-default revision is pinned, ONLY revision-specific directories are returned so a pinned pull/lookup
/// can never silently reuse or overwrite an unversioned checkout of another revision.
pub fn local_repo_candidates_rev(hf_repo: &str, revision: Option<&str>) -> Vec<PathBuf> {
    let tail = repo_tail_name(hf_repo);
    let flat = hf_repo.replace('/', "--");
    let tail_rev = revision_dir_name(tail, revision);
    let flat_rev = revision_dir_name(&flat, revision);
    let force_flat = repo_uses_flat_dir(hf_repo, revision);

    let roots = models_roots();

    let mut out = Vec::new();
    for root in &roots {
        if !force_flat {
            out.push(root.join(&tail_rev));
        }
        out.push(root.join(&flat_rev));
    }
    out
}

pub fn find_local_repo_dir_rev(hf_repo: &str, revision: Option<&str>) -> Option<PathBuf> {
    let local = storage::locate(Repo {
        name: hf_repo,
        revision,
    });
    local.ready().then_some(local.dir)
}

pub fn find_local_repo_dir(hf_repo: &str) -> Option<PathBuf> {
    find_local_repo_dir_rev(hf_repo, None)
}

fn dir_looks_populated(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            if ext == "safetensors" || ext == "m3tis" {
                return true;
            }
        }
    }
    false
}

pub fn default_download_dir_rev(hf_repo: &str, revision: Option<&str>) -> PathBuf {
    let base = if repo_uses_flat_dir(hf_repo, revision) {
        hf_repo.replace('/', "--")
    } else {
        repo_tail_name(hf_repo).to_owned()
    };
    default_models_root().join(revision_dir_name(&base, revision))
}

fn command_exists(name: &str) -> bool {
    let Some(paths) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&paths).any(|dir| dir.join(name).is_file())
}

pub struct PullResult {
    pub model_dir: PathBuf,
    pub drafter_dir: Option<PathBuf>,
    pub lora_dir: Option<PathBuf>,
    pub catalog: Option<&'static CatalogEntry>,
}

/// Resolve `(hf_repo, effective_revision, exact_catalog_entry)` for a model target + optional `--revision` override.
/// Shared by `pull`, `run`, and `serve` so a bare known repo (`turboderp/Qwen3.8-27B-exl3`) preserves its
/// catalog revision pin (`4.00bpw`) unless overridden via `@rev` or `--revision`.
pub fn resolve_pull_spec<'a>(
    target: &'a str,
    revision_override: Option<&'a str>,
) -> Result<(String, Option<&'a str>, Option<&'static CatalogEntry>), Box<dyn Error>> {
    let (spec_repo, spec_rev) = parse_hf_repo_spec(target);
    let base_entry = lookup_catalog(spec_repo);
    let hf_repo = base_entry
        .map(|c| c.hf_repo.to_owned())
        .unwrap_or_else(|| spec_repo.to_owned());
    if !hf_repo.split_once('/').is_some_and(|(owner, name)| {
        [owner, name].iter().all(|part| {
            !part.is_empty()
                && !part.starts_with(['.', '-'])
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
    }) {
        return Err(format!(
            "unknown model alias '{target}'. Run 'm3tis models' to list aliases, or pass 'owner/repo[@rev]'."
        )
        .into());
    }
    let effective_rev = revision_override
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .or(spec_rev)
        .or_else(|| base_entry.and_then(|c| c.hf_revision));
    let catalog = lookup_catalog_exact(&hf_repo, effective_rev);
    Ok((hf_repo, effective_rev, catalog))
}

/// Pull a catalog alias (`qwen3.8-27b`, `glm-5.3-flash`) or explicit HF repo (`owner/repo[@rev]`).
pub fn pull_target(
    target: &str,
    revision_override: Option<&str>,
    include_drafter: bool,
    include_lora: bool,
    force: bool,
    plain: bool,
) -> Result<PullResult, Box<dyn Error>> {
    let (hf_repo, revision, catalog) = resolve_pull_spec(target, revision_override)?;
    let repos = match catalog {
        Some(entry) => entry.repos(include_drafter, include_lora),
        None => vec![Repo {
            name: &hf_repo,
            revision,
        }],
    };
    let dirs = transfer::acquire(&repos, force, plain, false)?.expect("noninteractive pull");
    let mut dirs = dirs.into_iter();
    let model_dir = dirs.next().unwrap();
    let drafter_dir = catalog
        .and_then(|c| c.drafter_hf_repo)
        .filter(|_| include_drafter)
        .and_then(|_| dirs.next());
    Ok(PullResult {
        model_dir,
        drafter_dir,
        lora_dir: dirs.next(),
        catalog,
    })
}

pub fn prepare_launch(
    entry: &CatalogEntry,
    drafter: bool,
    lora: bool,
    plain: bool,
) -> Result<bool, Box<dyn Error>> {
    Ok(transfer::acquire(&entry.repos(drafter, lora), false, plain, true)?.is_some())
}

/// Resolve an explicit `--lora <dir|hf_repo[@rev]>` argument into a local directory (pulling if `auto_pull`).
pub fn resolve_lora_spec(spec: &str, auto_pull: bool) -> Result<PathBuf, Box<dyn Error>> {
    let trimmed = spec.trim();
    let as_path = PathBuf::from(trimmed);
    if as_path.is_dir() {
        return Ok(as_path);
    }
    let (hf_repo, rev) = parse_hf_repo_spec(trimmed);
    if hf_repo.contains('/') {
        if let Some(dir) = find_local_repo_dir_rev(hf_repo, rev) {
            return Ok(dir);
        }
        if auto_pull {
            return Ok(pull_target(trimmed, None, false, false, false, false)?.model_dir);
        }
        let full_spec = match rev {
            Some(r) => format!("{hf_repo}@{r}"),
            None => hf_repo.to_owned(),
        };
        return Err(format!(
            "LoRA repo '{full_spec}' not downloaded locally. Run 'm3tis pull {full_spec}' or pass a local directory."
        )
        .into());
    }
    Err(format!("LoRA path '{trimmed}' not found").into())
}

pub struct ResolvedModelTarget {
    pub ckpt_dir: PathBuf,
    pub pack_path: PathBuf,
    pub auto_drafter: Option<PathBuf>,
    pub auto_lora: Option<PathBuf>,
    pub catalog: Option<&'static CatalogEntry>,
    pub default_model_name: String,
}

/// Resolve a CLI model target (`glm-5.3-flash`, `hf:owner/repo`, or `/local/dir`) plus optional
/// explicit `[pack.m3tis]` path.
pub fn resolve_model_target(
    args: &[String],
    auto_pull: bool,
    allow_auto_drafter: bool,
    allow_auto_lora: bool,
) -> Result<ResolvedModelTarget, Box<dyn Error>> {
    let raw = args
        .first()
        .ok_or("missing <model_or_checkpoint_dir> (try 'glm-5.3-flash' or a local directory)")?;
    let explicit_pack = args
        .get(1)
        .filter(|a| !a.starts_with('-'))
        .map(PathBuf::from);

    let as_path = PathBuf::from(raw);
    let (ckpt_dir, catalog, auto_drafter, auto_lora) = if as_path.is_dir() {
        let cat = lookup_catalog_by_dir(&as_path);
        let dr = if allow_auto_drafter {
            cat.and_then(|c| c.drafter_hf_repo)
                .and_then(find_local_repo_dir)
        } else {
            None
        };
        let lr = if allow_auto_lora {
            cat.and_then(|c| c.default_lora_hf_repo)
                .and_then(find_local_repo_dir)
        } else {
            None
        };
        (as_path, cat, dr, lr)
    } else if let Ok((hf_repo, rev, maybe_cat)) = resolve_pull_spec(raw, None) {
        if auto_pull {
            let pulled = pull_target(raw, None, allow_auto_drafter, allow_auto_lora, false, false)?;
            (pulled.model_dir, pulled.catalog, pulled.drafter_dir, pulled.lora_dir)
        } else if let Some(dir) = find_local_repo_dir_rev(&hf_repo, rev) {
            let dr = maybe_cat.and_then(|e| e.drafter_hf_repo).filter(|_| allow_auto_drafter).and_then(find_local_repo_dir);
            let lr = maybe_cat.and_then(|e| e.default_lora_hf_repo).filter(|_| allow_auto_lora).and_then(find_local_repo_dir);
            (dir, maybe_cat, dr, lr)
        } else if let Some(cat) = maybe_cat {
            return Err(format!(
                "model '{}' ({}) is not downloaded yet. Run 'm3tis pull {}' first, or use 'm3tis run {}'.",
                cat.id, cat.hf_repo, cat.id, cat.id
            )
            .into());
        } else {
            return Err(format!(
                "repo '{hf_repo}' is not downloaded yet. Run 'm3tis pull {raw}' first, or use 'm3tis run {raw}'."
            )
            .into());
        }
    } else {
        return Err(format!(
            "model or directory '{raw}' not found. Run 'm3tis models' to see available models."
        )
        .into());
    };

    let pack_path = match explicit_pack {
        Some(p) => p,
        None => match discover_pack_in_dir(&ckpt_dir) {
            Ok(p) => p,
            Err(e) => {
                // Native safetensors models (Inkling-2-Mini NVFP4/MXFP8, dense Qwen3.8-27B EXL3) do not require a `.m3tis` pack.
                if matches!(
                    m3tis_models::engine::detect_model_arch(&ckpt_dir),
                    Ok(m3tis_models::engine::ModelArch::Inkling2Loop
                        | m3tis_models::engine::ModelArch::Qwen35Dense)
                ) {
                    PathBuf::new()
                } else {
                    return Err(e);
                }
            }
        },
    };

    let default_model_name = catalog
        .map(|c| c.id.to_owned())
        .unwrap_or_else(|| {
            ckpt_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("m3tis-model")
                .to_owned()
        });

    Ok(ResolvedModelTarget {
        ckpt_dir,
        pack_path,
        auto_drafter,
        auto_lora,
        catalog,
        default_model_name,
    })
}

pub fn discover_pack_in_dir(ckpt_dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let mut packs: Vec<PathBuf> = fs::read_dir(ckpt_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("m3tis"))
        .collect();
    packs.sort();
    match packs.len() {
        1 => Ok(packs.remove(0)),
        0 => Err(format!(
            "missing <pack.m3tis> and no *.m3tis file found in {}",
            ckpt_dir.display()
        )
        .into()),
        _ => {
            // If exactly one M3TISPK2 mixed-bitwidth v2 pack exists alongside v1 pack(s), prefer it automatically!
            let v2_packs: Vec<PathBuf> = packs
                .iter()
                .filter(|p| {
                    m3tis_format::PackCatalog::open(p)
                        .ok()
                        .map(|c| c.version != m3tis_format::PackVersion::V1Uniform)
                        .unwrap_or(false)
                })
                .cloned()
                .collect();
            if v2_packs.len() == 1 {
                Ok(v2_packs.into_iter().next().unwrap())
            } else {
                Err(format!(
                    "multiple *.m3tis files in {}; pass <pack.m3tis> explicitly",
                    ckpt_dir.display()
                )
                .into())
            }
        }
    }
}

pub struct CatalogModel {
    pub entry: &'static CatalogEntry,
    pub parts: Vec<Located<'static>>,
    spaces: Vec<Option<(u64, u64)>>,
}

impl CatalogModel {
    pub fn status(&self) -> Status {
        let states = self.parts.iter().map(Located::status);
        let total = states.clone().map(Status::total).sum::<Option<u64>>();
        if self.parts.iter().all(Located::ready) {
            Status::OnDisk(total.unwrap())
        } else if states.clone().all(|s| matches!(s, Status::Remote(_))) {
            Status::Remote(total)
        } else {
            Status::Partial {
                present: states.map(Status::present).sum(),
                total,
            }
        }
    }

    pub fn fits(&self) -> bool {
        let mut needed = std::collections::HashMap::new();
        for (part, space) in self.parts.iter().zip(&self.spaces) {
            let s = part.status();
            if let (Some((device, free)), Some(total)) = (space, s.total()) {
                let sum = needed.entry(device).or_insert(0);
                *sum += total.saturating_sub(s.present());
                if *sum > *free {
                    return false;
                }
            }
        }
        true
    }
}

pub fn catalog_models(drafter: bool, lora: bool) -> Vec<CatalogModel> {
    CATALOG
        .iter()
        .map(|entry| {
            let parts: Vec<_> = entry
                .repos(drafter, lora)
                .into_iter()
                .map(storage::locate)
                .collect();
            for part in parts.iter().filter(|p| p.needs_tree()) {
                let repo = part.repo;
                std::thread::spawn(move || {
                    let _ = manifest::remote(repo);
                });
            }
            let spaces = parts
                .iter()
                .map(|p| storage::filesystem(&p.dir).ok())
                .collect();
            CatalogModel {
                entry,
                parts,
                spaces,
            }
        })
        .collect()
}

pub fn print_model_sizes() -> Result<(), Box<dyn Error>> {
    let models = catalog_models(true, true);
    let mut seen = std::collections::HashSet::new();
    let mut usage = storage::DiskUsage::default();
    let mut total = 0;
    for model in models {
        for part in &model.parts {
            if part.needs_tree() {
                let _ = manifest::remote(part.repo);
            }
        }
        let s = model.status();
        println!("{}  [{}]  {}", model.entry.id, s.badge(), s.size_label());
        for part in model.parts {
            let s = part.status();
            println!(
                "  {}@{}  [{}]  {}",
                part.repo.name,
                part.repo.rev(),
                s.badge(),
                s.size_label()
            );
            for dir in local_repo_candidates_rev(part.repo.name, part.repo.revision) {
                if dir.is_dir() && seen.insert(dir.canonicalize()?) {
                    total += usage.measure(&dir, false)?;
                }
            }
        }
    }
    println!("Total catalog disk usage: {}", bytes(total));
    Ok(())
}

pub fn print_models_catalog() {
    println!("M3TiS Model Catalog:");
    for entry in CATALOG {
        let local_m = find_local_repo_dir_rev(entry.hf_repo, entry.hf_revision);
        let local_d = entry.drafter_hf_repo.and_then(find_local_repo_dir);
        let local_l = entry.default_lora_hf_repo.and_then(find_local_repo_dir);
        let status = match &local_m {
            Some(p) => format!("local ({})", p.display()),
            None => "not downloaded (run: m3tis pull)".to_owned(),
        };
        let dr_status = match (entry.drafter_hf_repo, &local_d) {
            (Some(_), Some(p)) => format!("local ({})", p.display()),
            (Some(r), None) => format!("not downloaded ({r})"),
            (None, _) => "none".to_owned(),
        };
        let lr_status = match (entry.default_lora_hf_repo, &local_l) {
            (Some(_), Some(p)) => format!("local ({})", p.display()),
            (Some(r), None) => format!("not downloaded ({r})"),
            (None, _) => "none".to_owned(),
        };
        println!("  {}  [{}]", entry.id, entry.display_name);
        if let Some(rev) = entry.hf_revision {
            println!("    HF repo : {}@{rev}", entry.hf_repo);
        } else {
            println!("    HF repo : {}", entry.hf_repo);
        }
        println!("    Status  : {status}");
        println!("    Drafter : {dr_status}");
        if entry.default_lora_hf_repo.is_some() {
            println!("    Pi LoRA : {lr_status}");
        }
        println!(
            "    Defaults: preset={}, max_ctx={}, kv_int8={}, prefill_batch={}, vision={}",
            entry.default_preset,
            entry.default_max_ctx,
            entry.default_kv_int8,
            entry.default_prefill_batch,
            entry.supports_vision
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_lookup_matches_aliases_and_hf_repo() {
        assert_eq!(lookup_catalog("glm-5.3-flash").unwrap().id, "glm-5.3-flash");
        assert_eq!(lookup_catalog("glm53").unwrap().id, "glm-5.3-flash");
        assert_eq!(
            lookup_catalog("hf:CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2")
                .unwrap()
                .id,
            "glm-5.3-flash"
        );
        let i2m = lookup_catalog("inkling-2-mini").unwrap();
        assert_eq!(i2m.id, "inkling-2-mini");
        assert_eq!(i2m.drafter_hf_repo, Some("incoai/Inkling-2-Mini-DFlash2"));
        assert_eq!(
            i2m.default_lora_hf_repo,
            Some("harness-hub/Inkling-2-Mini-pi-adapted")
        );
        let flash = lookup_catalog("qwen3.8-flash-next").unwrap();
        assert_eq!(lookup_catalog_exact(flash.hf_repo, Some("2.68bpw_h6_ng8")).unwrap().id, flash.id);
        assert!(lookup_catalog_exact(flash.hf_repo, Some("4.00bpw")).is_none());
        let q38 = lookup_catalog("qwen3.8-27b").unwrap();
        assert_eq!(q38.id, "qwen3.8-27b");
        assert_eq!(q38.hf_repo, "turboderp/Qwen3.8-27B-exl3");
        assert_eq!(q38.hf_revision, Some("4.00bpw"));
        assert_eq!(q38.drafter_hf_repo, Some("incoai/Qwen3.8-27B-DFlash2"));
        assert_eq!(
            q38.default_lora_hf_repo,
            Some("harness-hub/Qwen3.8-27B-pi-adapted")
        );
        assert_eq!(lookup_catalog("27b").unwrap().id, "qwen3.8-27b");
        assert_eq!(
            lookup_catalog("turboderp/Qwen3.8-27B-exl3@4.00bpw")
                .unwrap()
                .id,
            "qwen3.8-27b"
        );
        assert!(lookup_catalog("turboderp/Qwen3.8-27B-exl3@5.00bpw").is_none());
        assert_eq!(
            lookup_catalog_by_dir(Path::new("/home/riels/models/Qwen3.8-27B-exl3@4.00bpw"))
                .unwrap()
                .id,
            "qwen3.8-27b"
        );
        assert!(lookup_catalog_by_dir(Path::new("/home/riels/models/Qwen3.8-27B-exl3-4.00bpw")).is_none());
        assert_eq!(
            parse_hf_repo_spec("hf:turboderp/Qwen3.8-27B-exl3@4.00bpw"),
            ("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw"))
        );
        assert_eq!(
            parse_hf_repo_spec("qwen3.8-27b"),
            ("qwen3.8-27b", None)
        );
        // S1: pinned revisions never match unversioned directories
        let cands = local_repo_candidates_rev("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw"));
        assert!(cands.iter().all(|p| p.file_name().unwrap().to_str().unwrap().ends_with("@4.00bpw")));
        // S4 + S11: effective repo + revision resolved consistently for bare repos, @rev, and --revision
        let (r0, rev0, cat0) = resolve_pull_spec("turboderp/Qwen3.8-27B-exl3", None).unwrap();
        assert_eq!((r0.as_str(), rev0, cat0.map(|c| c.id)), ("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw"), Some("qwen3.8-27b")));
        let (r1, rev1, cat1) = resolve_pull_spec("turboderp/Qwen3.8-27B-exl3@5.00bpw", Some("4.00bpw")).unwrap();
        assert_eq!((r1.as_str(), rev1, cat1.map(|c| c.id)), ("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw"), Some("qwen3.8-27b")));
        let (r2, rev2, cat2) = resolve_pull_spec("qwen3.8-27b", Some("5.00bpw")).unwrap();
        assert_eq!((r2.as_str(), rev2, cat2.map(|c| c.id)), ("turboderp/Qwen3.8-27B-exl3", Some("5.00bpw"), None));
        // S13: pinned LoRA miss error preserves `@rev`
        let err = resolve_lora_spec("harness-hub/Qwen3.8-27B-pi-adapted@deadbeef0000", false).unwrap_err();
        assert!(err.to_string().contains("m3tis pull harness-hub/Qwen3.8-27B-pi-adapted@deadbeef0000"));
        // S15: directory revision suffix comparison is case-sensitive
        assert!(lookup_catalog_by_dir(Path::new("/home/riels/models/Qwen3.8-27B-exl3@4.00BPW")).is_none());
        // S18: same-named fork uses `owner--repo@<rev>` in both lookup and download, never aliasing official dir
        let fork_cands = local_repo_candidates_rev("review-fork/Qwen3.8-27B-exl3", Some("4.00bpw"));
        assert!(fork_cands.iter().all(|p| p.file_name().unwrap().to_str().unwrap() == "review-fork--Qwen3.8-27B-exl3@4.00bpw"));
        assert_eq!(
            default_download_dir_rev("review-fork/Qwen3.8-27B-exl3", Some("4.00bpw"))
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            "review-fork--Qwen3.8-27B-exl3@4.00bpw"
        );
        assert_eq!(
            default_download_dir_rev("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw"))
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            "Qwen3.8-27B-exl3@4.00bpw"
        );
        // S19: `@` revision delimiter keeps quant-suffixed repos completely disjoint from pinned revisions
        let official_cands = local_repo_candidates_rev("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw"));
        let baked_official = local_repo_candidates_rev("turboderp/Qwen3.8-27B-exl3-4.00bpw", Some("main"));
        let baked_fork = local_repo_candidates_rev("review-fork/Qwen3.8-27B-exl3-4.00bpw", None);
        assert!(baked_official.iter().all(|p| !official_cands.contains(p)));
        assert!(baked_fork.iter().all(|p| !official_cands.contains(p) && !fork_cands.contains(p)));
        assert_ne!(
            default_download_dir_rev("review-fork/Qwen3.8-27B-exl3", Some("4.00bpw")),
            default_download_dir_rev("review-fork/Qwen3.8-27B-exl3-4.00bpw", None)
        );
        assert_ne!(
            default_download_dir_rev("turboderp/Qwen3.8-27B-exl3", Some("4.00bpw")),
            default_download_dir_rev("turboderp/Qwen3.8-27B-exl3-4.00bpw", Some("main"))
        );
        // S6: reversible case-preserving revision encoding avoids collisions
        assert_ne!(
            revision_dir_name("repo", Some("feature/foo")),
            revision_dir_name("repo", Some("feature-foo"))
        );
        assert_ne!(
            revision_dir_name("repo", Some("Main")),
            revision_dir_name("repo", Some("main"))
        );
        assert_eq!(revision_dir_name("Qwen3.8-27B-exl3", Some("4.00bpw")), "Qwen3.8-27B-exl3@4.00bpw");
        assert!(lookup_catalog("nonexistent-model").is_none());
    }
}
