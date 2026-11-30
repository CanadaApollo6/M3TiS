//! Built-in model catalog, local discovery, and Hugging Face pull helper (`m3tis pull` / `m3tis models`).

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub display_name: &'static str,
    pub hf_repo: &'static str,
    pub drafter_hf_repo: Option<&'static str>,
    pub default_lora_hf_repo: Option<&'static str>,
    pub default_preset: &'static str,
    pub default_max_ctx: usize,
    pub default_prefill_batch: usize,
    pub default_kv_int8: bool,
    pub default_ram_gib: f64,
    pub default_thinking: bool,
    pub max_output_tokens: usize,
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "glm-5.3-flash",
        aliases: &["glm-5.3-flash", "glm53", "glm"],
        display_name: "GLM-5.3-Flash (M3TiS 320B)",
        hf_repo: "CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2",
        drafter_hf_repo: Some("incoai/GLM-5.3-Flash-DFlash2"),
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 131_072,
        default_prefill_batch: 8192,
        default_kv_int8: true,
        default_ram_gib: 28.0,
        default_thinking: true,
        max_output_tokens: 16_384,
    },
    CatalogEntry {
        id: "ornith-1.5-35b",
        aliases: &["ornith-1.5-35b", "ornith-35b", "qwen3.5-35b", "35b"],
        display_name: "Ornith-1.5-35B-A3B (M3TiS Qwen3.5-MoE)",
        hf_repo: "JRamirez-UAB/Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB",
        drafter_hf_repo: Some("ornith-ai/Ornith-1.5-35B-A3B-DFlash"),
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 1.0,
        default_thinking: true,
        max_output_tokens: 16_384,
    },
    CatalogEntry {
        id: "ornith-1.5-122b",
        aliases: &["ornith-1.5-122b", "ornith-122b", "qwen3.5-122b", "122b"],
        display_name: "Ornith-1.5-122B (M3TiS Qwen3.5-MoE)",
        hf_repo: "davetha/Ornith-1.5-122B-EXL3-3bpw-mixed",
        drafter_hf_repo: Some("incoai/Ornith-1.5-122B-DFlash2"),
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 32_768,
        default_prefill_batch: 8192,
        default_kv_int8: false,
        default_ram_gib: 30.0,
        default_thinking: true,
        max_output_tokens: 16_384,
    },
    CatalogEntry {
        id: "ornith-1.5-397b",
        aliases: &["ornith-1.5-397b", "ornith-397b", "qwen3.5-397b", "397b"],
        display_name: "Ornith-1.5-397B (M3TiS Qwen3.5-MoE)",
        hf_repo: "emwesoft/Ornith-1.5-397B-EXL3-HQ-35bpw",
        drafter_hf_repo: Some("ornith-ai/Ornith-1.5-397B-DFlash"),
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 32_768,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 36.0,
        default_thinking: true,
        max_output_tokens: 16_384,
    },
    CatalogEntry {
        id: "inkling-2-mini",
        aliases: &["inkling-2-mini", "inkling2-mini", "inkling2", "inkling"],
        display_name: "Inkling-2-Mini (Pi-Adapted Looped MoE + MTP)",
        hf_repo: "thinkingmachines/Inkling-2-Mini",
        drafter_hf_repo: None,
        default_lora_hf_repo: Some("harness-hub/Inkling-2-Mini-pi-adapted"),
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 1.0,
        default_thinking: true,
        max_output_tokens: 32_768,
    },
];

pub fn lookup_catalog(name: &str) -> Option<&'static CatalogEntry> {
    let trimmed = name.trim().strip_prefix("hf:").unwrap_or(name.trim());
    let lower = trimmed.to_ascii_lowercase();
    for entry in CATALOG {
        if entry.id == lower
            || entry.hf_repo.eq_ignore_ascii_case(trimmed)
            || entry.aliases.iter().any(|a| *a == lower)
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
        if fname.eq_ignore_ascii_case(repo_tail)
            || fname.eq_ignore_ascii_case(&flat)
            || fname.eq_ignore_ascii_case(entry.id)
        {
            return Some(entry);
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

/// Candidate directories where a Hugging Face model repo may already exist locally.
pub fn local_repo_candidates(hf_repo: &str) -> Vec<PathBuf> {
    let tail = repo_tail_name(hf_repo);
    let flat = hf_repo.replace('/', "--");
    let mut roots = Vec::new();
    if let Ok(d) = env::var("M3TIS_MODELS_DIR") {
        if !d.trim().is_empty() {
            roots.push(PathBuf::from(d));
        }
    }
    roots.push(home_dir().join("models"));
    roots.push(home_dir().join(".cache/m3tis/models"));

    let mut out = Vec::new();
    for root in roots {
        out.push(root.join(tail));
        out.push(root.join(&flat));
    }
    out
}

pub fn find_local_repo_dir(hf_repo: &str) -> Option<PathBuf> {
    for cand in local_repo_candidates(hf_repo) {
        if cand.is_dir() && dir_looks_populated(&cand) {
            return Some(cand);
        }
    }
    None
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

pub fn default_download_dir(hf_repo: &str) -> PathBuf {
    default_models_root().join(repo_tail_name(hf_repo))
}

fn hf_download_repo(hf_repo: &str, dest: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(dest)?;
    let (program, prefix_args): (&str, &[&str]) = if command_exists("hf") {
        ("hf", &[])
    } else if command_exists("uvx") {
        ("uvx", &["--from", "huggingface_hub", "hf"])
    } else {
        return Err(
            "neither 'hf' nor 'uvx' found on PATH; install huggingface_hub or uv to use 'm3tis pull'"
                .into(),
        );
    };

    println!("[m3tis pull] downloading {hf_repo} -> {}", dest.display());
    let mut cmd = Command::new(program);
    cmd.args(prefix_args)
        .args(["download", hf_repo, "--local-dir"])
        .arg(dest)
        .env("HF_XET_HIGH_PERFORMANCE", "1");
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("hf download failed for {hf_repo} (exit status {status})").into());
    }
    Ok(())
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

/// Pull a catalog alias (`glm-5.3-flash`) or explicit HF repo (`owner/repo`, `hf:owner/repo`).
pub fn pull_target(
    target: &str,
    include_drafter: bool,
    include_lora: bool,
    force: bool,
) -> Result<PullResult, Box<dyn Error>> {
    let catalog = lookup_catalog(target);
    let hf_repo = catalog
        .map(|c| c.hf_repo.to_owned())
        .unwrap_or_else(|| target.trim().strip_prefix("hf:").unwrap_or(target.trim()).to_owned());

    if !hf_repo.contains('/') {
        return Err(format!(
            "unknown model alias '{target}'. Run 'm3tis models' to list aliases, or pass 'owner/repo'."
        )
        .into());
    }

    let model_dir = if !force {
        if let Some(existing) = find_local_repo_dir(&hf_repo) {
            println!("[m3tis pull] model already local at {}", existing.display());
            existing
        } else {
            let dest = default_download_dir(&hf_repo);
            hf_download_repo(&hf_repo, &dest)?;
            dest
        }
    } else {
        let dest = find_local_repo_dir(&hf_repo).unwrap_or_else(|| default_download_dir(&hf_repo));
        hf_download_repo(&hf_repo, &dest)?;
        dest
    };

    let drafter_dir = if include_drafter {
        if let Some(dr_repo) = catalog.and_then(|c| c.drafter_hf_repo) {
            let dr_path = if !force {
                if let Some(existing) = find_local_repo_dir(dr_repo) {
                    println!("[m3tis pull] drafter already local at {}", existing.display());
                    existing
                } else {
                    let dest = default_download_dir(dr_repo);
                    hf_download_repo(dr_repo, &dest)?;
                    dest
                }
            } else {
                let dest = find_local_repo_dir(dr_repo).unwrap_or_else(|| default_download_dir(dr_repo));
                hf_download_repo(dr_repo, &dest)?;
                dest
            };
            Some(dr_path)
        } else {
            None
        }
    } else {
        None
    };

    let lora_dir = if include_lora {
        if let Some(lr_repo) = catalog.and_then(|c| c.default_lora_hf_repo) {
            let lr_path = if !force {
                if let Some(existing) = find_local_repo_dir(lr_repo) {
                    println!("[m3tis pull] LoRA adapter already local at {}", existing.display());
                    existing
                } else {
                    let dest = default_download_dir(lr_repo);
                    hf_download_repo(lr_repo, &dest)?;
                    dest
                }
            } else {
                let dest = find_local_repo_dir(lr_repo).unwrap_or_else(|| default_download_dir(lr_repo));
                hf_download_repo(lr_repo, &dest)?;
                dest
            };
            Some(lr_path)
        } else {
            None
        }
    } else {
        None
    };

    Ok(PullResult {
        model_dir,
        drafter_dir,
        lora_dir,
        catalog,
    })
}

/// Resolve an explicit `--lora <dir|hf_repo>` argument into a local directory (pulling if `auto_pull`).
pub fn resolve_lora_spec(spec: &str, auto_pull: bool) -> Result<PathBuf, Box<dyn Error>> {
    let trimmed = spec.trim();
    let as_path = PathBuf::from(trimmed);
    if as_path.is_dir() {
        return Ok(as_path);
    }
    let hf_repo = trimmed.strip_prefix("hf:").unwrap_or(trimmed);
    if hf_repo.contains('/') {
        if let Some(dir) = find_local_repo_dir(hf_repo) {
            return Ok(dir);
        }
        if auto_pull {
            let dest = default_download_dir(hf_repo);
            hf_download_repo(hf_repo, &dest)?;
            return Ok(dest);
        }
        return Err(format!(
            "LoRA repo '{hf_repo}' not downloaded locally. Run 'm3tis pull {hf_repo}' or pass a local directory."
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
    } else if let Some(cat) = lookup_catalog(raw) {
        if let Some(dir) = find_local_repo_dir(cat.hf_repo) {
            let dr = if allow_auto_drafter {
                match cat.drafter_hf_repo {
                    Some(dr_repo) => match find_local_repo_dir(dr_repo) {
                        Some(p) => Some(p),
                        None if auto_pull => {
                            let dest = default_download_dir(dr_repo);
                            hf_download_repo(dr_repo, &dest)?;
                            Some(dest)
                        }
                        None => None,
                    },
                    None => None,
                }
            } else {
                None
            };
            let lr = if allow_auto_lora {
                match cat.default_lora_hf_repo {
                    Some(lr_repo) => match find_local_repo_dir(lr_repo) {
                        Some(p) => Some(p),
                        None if auto_pull => {
                            let dest = default_download_dir(lr_repo);
                            hf_download_repo(lr_repo, &dest)?;
                            Some(dest)
                        }
                        None => None,
                    },
                    None => None,
                }
            } else {
                None
            };
            (dir, Some(cat), dr, lr)
        } else if auto_pull {
            let pulled = pull_target(cat.id, allow_auto_drafter, allow_auto_lora, false)?;
            (pulled.model_dir, pulled.catalog, pulled.drafter_dir, pulled.lora_dir)
        } else {
            return Err(format!(
                "model '{}' ({}) is not downloaded yet. Run 'm3tis pull {}' first, or use 'm3tis run {}'.",
                cat.id, cat.hf_repo, cat.id, cat.id
            )
            .into());
        }
    } else if raw.starts_with("hf:") || raw.contains('/') {
        let hf_repo = raw.strip_prefix("hf:").unwrap_or(raw);
        if let Some(dir) = find_local_repo_dir(hf_repo) {
            (dir, None, None, None)
        } else if auto_pull {
            let pulled = pull_target(hf_repo, allow_auto_drafter, allow_auto_lora, false)?;
            (pulled.model_dir, pulled.catalog, pulled.drafter_dir, pulled.lora_dir)
        } else {
            return Err(format!(
                "repo '{hf_repo}' is not downloaded yet. Run 'm3tis pull {hf_repo}' first, or use 'm3tis run {hf_repo}'."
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
                // Native safetensors models (e.g. Inkling-2-Mini NVFP4/MXFP8) do not require a `.m3tis` pack.
                if matches!(
                    m3tis_models::engine::detect_model_arch(&ckpt_dir),
                    Ok(m3tis_models::engine::ModelArch::Inkling2Loop)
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
                        .map(|c| c.version == m3tis_format::PackVersion::V2MixedZipf)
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

pub fn print_models_catalog() {
    println!("M3TiS Model Catalog:");
    for entry in CATALOG {
        let local_m = find_local_repo_dir(entry.hf_repo);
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
        println!("    HF repo : {}", entry.hf_repo);
        println!("    Status  : {status}");
        println!("    Drafter : {dr_status}");
        if entry.default_lora_hf_repo.is_some() {
            println!("    Pi LoRA : {lr_status}");
        }
        println!(
            "    Defaults: preset={}, max_ctx={}, kv_int8={}, prefill_batch={}",
            entry.default_preset,
            entry.default_max_ctx,
            entry.default_kv_int8,
            entry.default_prefill_batch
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
        assert!(lookup_catalog("nonexistent-model").is_none());
    }
}
