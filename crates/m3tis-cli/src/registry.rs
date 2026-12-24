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
    pub directory_aliases: &'static [&'static str],
    /// Directories under a models root that already hold this entry's exact files (the same
    /// checkpoint fetched from an older upstream) and are used instead of downloading again.
    /// Only the entry's own model repo adopts them, and only while no manifest names another repo.
    pub adopted_dirs: &'static [&'static str],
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
    /// Disk taken by the expert pack m3tis builds after downloading a checkpoint that ships
    /// without one (`m3tis pack` output size); 0 when the repo has its pack.
    pub pack_build_bytes: u64,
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
        directory_aliases: &[],
        adopted_dirs: &[],
        display_name: "GLM-5.3-Flash (M3TiS 320B)",
        hf_repo: "CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/GLM-5.3-Flash-DFlash2"),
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
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "ornith-1.5-35b",
        aliases: &["ornith-1.5-35b", "ornith-35b", "qwen3.5-35b", "35b"],
        directory_aliases: &["Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB"],
        adopted_dirs: &[],
        display_name: "Ornith-1.5-35B-A3B (M3TiS Qwen3.5-MoE)",
        hf_repo: "CanadaApollo6/Ornith-1.5-35B-A3B-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Ornith-1.5-35B-A3B-DFlash"),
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
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "ornith-1.5-122b",
        aliases: &["ornith-1.5-122b", "ornith-122b", "qwen3.5-122b", "122b"],
        directory_aliases: &["Ornith-1.5-122B-EXL3-3bpw-mixed"],
        adopted_dirs: &[],
        display_name: "Ornith-1.5-122B (M3TiS Qwen3.5-MoE)",
        hf_repo: "CanadaApollo6/Ornith-1.5-122B-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Ornith-1.5-122B-DFlash2"),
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
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "ornith-1.5-397b",
        aliases: &["ornith-1.5-397b", "ornith-397b", "qwen3.5-397b", "397b"],
        directory_aliases: &[],
        adopted_dirs: &[],
        display_name: "Ornith-1.5-397B (M3TiS Qwen3.5-MoE)",
        hf_repo: "CanadaApollo6/Ornith-1.5-397B-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Ornith-1.5-397B-DFlash"),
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
        pack_build_bytes: 168_400_000_000,
    },
    CatalogEntry {
        id: "inkling-2-mini",
        aliases: &["inkling-2-mini", "inkling2-mini", "inkling2", "inkling"],
        directory_aliases: &[],
        adopted_dirs: &[],
        display_name: "Inkling-2-Mini (Pi-Adapted Looped MoE + DFlash2)",
        hf_repo: "CanadaApollo6/Inkling-2-Mini-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Inkling-2-Mini-DFlash2"),
        default_lora_hf_repo: Some("CanadaApollo6/Inkling-2-Mini-pi-adapted"),
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 1.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 32_768,
        max_ctx_ceiling: None,
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "inkling-2-small",
        aliases: &["inkling-2-small", "inkling2-small", "inkling-small"],
        directory_aliases: &["Inkling-2-Small-EXL3-2.35bpw"],
        adopted_dirs: &[],
        display_name: "Inkling-2-Small (594B EXL3 2.35 bpw + DSpark)",
        hf_repo: "CanadaApollo6/Inkling-2-Small-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 32_768,
        default_prefill_batch: 4096,
        default_kv_int8: false,
        default_ram_gib: 0.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: None,
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "qwen3.8-flash-next",
        aliases: &["qwen3.8-flash-next", "flash-next"],
        directory_aliases: &[
            "Qwen3.8-Flash-Next-exl3-2.68bpw",
            "Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8",
        ],
        // Only the real directory: adopting the `@2.68bpw_h6_ng8` symlink too makes `rm` refuse the link.
        adopted_dirs: &["Qwen3.8-Flash-Next-exl3-2.68bpw"],
        display_name: "Qwen3.8-Flash-Next (125B-A6B EXL3)",
        hf_repo: "CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Qwen3.8-Flash-Next-DFlash2"),
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 32_768,
        default_prefill_batch: m3tis_models::qwen4_exp::PREFILL_BATCH,
        default_kv_int8: false,
        default_ram_gib: m3tis_models::qwen4_exp::MAX_AUTO_RAM_GIB,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 8_192,
        max_ctx_ceiling: Some(m3tis_models::qwen4_exp::MAX_CONTEXT),
        pack_build_bytes: 39_008_604_160,
    },
    CatalogEntry {
        id: "qwen3.8-flash-next-uncensored",
        aliases: &["qwen3.8-flash-next-uncensored", "flash-next-uncensored"],
        directory_aliases: &[],
        adopted_dirs: &[],
        display_name: "Qwen3.8-Flash-Next Uncensored (125B-A6B EXL3)",
        hf_repo: "CanadaApollo6/Qwen3.8-Flash-Next-Uncensored-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Qwen3.8-Flash-Next-DFlash2"),
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 32_768,
        default_prefill_batch: m3tis_models::qwen4_exp::PREFILL_BATCH,
        default_kv_int8: false,
        default_ram_gib: m3tis_models::qwen4_exp::MAX_AUTO_RAM_GIB,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 8_192,
        max_ctx_ceiling: Some(m3tis_models::qwen4_exp::MAX_CONTEXT),
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "qwen4-35b-a3b",
        aliases: &["qwen4-35b-a3b", "qwen4-35b", "qwen4", "35b-a3b"],
        directory_aliases: &[
            "Qwen4-35B-A3B-M3TiS-v2",
            "Qwen4-35B-A3B-exl3-3.65bpw",
            "Qwen4-35B-A3B-exl3@3.65bpw_h5_ng8",
        ],
        adopted_dirs: &[],
        display_name: "Qwen4-35B-A3B Abliterated (Pi-Adapted EXL3 3.65bpw + DFlash2)",
        hf_repo: "CanadaApollo6/Qwen4-35B-A3B-Abliterated-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Qwen4-35B-A3B-Dflash2"),
        default_lora_hf_repo: Some("CanadaApollo6/Qwen4-35B-A3B-pi-adapted"),
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: m3tis_models::qwen4_exp::PREFILL_BATCH,
        default_kv_int8: false,
        default_ram_gib: 0.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: Some(m3tis_models::qwen4_exp::MAX_CONTEXT),
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "qwen3.8-27b",
        aliases: &["qwen3.8-27b", "qwen38-27b", "qwen38", "qwen3.8", "27b"],
        directory_aliases: &["Qwen3.8-27B-exl3@4.00bpw"],
        adopted_dirs: &[],
        display_name: "Qwen3.8-27B (Pi-Adapted Dense Hybrid + DFlash2)",
        hf_repo: "CanadaApollo6/Qwen3.8-27B-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: Some("CanadaApollo6/Qwen3.8-27B-DFlash2"),
        default_lora_hf_repo: Some("CanadaApollo6/Qwen3.8-27B-pi-adapted"),
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 0,
        default_kv_int8: false,
        default_ram_gib: 0.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 32_768,
        max_ctx_ceiling: None,
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "muse-glimmer-1.5-30b",
        aliases: &[
            "muse-glimmer-1.5-30b",
            "muse-glimmer-1.5",
            "muse-glimmer",
            "glimmer-1.5",
            "glimmer",
        ],
        directory_aliases: &["Muse-Glimmer-1.5-30B-INT4"],
        adopted_dirs: &[],
        display_name: "Muse-Glimmer-1.5-30B (Meta QAD INT4 + DFlash-2)",
        hf_repo: "meta-models/Muse-Glimmer-1.5-30B-INT4",
        hf_revision: None,
        drafter_hf_repo: Some("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"),
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 131_072,
        default_prefill_batch: 0,
        default_kv_int8: false,
        default_ram_gib: 0.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 32_768,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "deepseek-v4.1-flash-reap128",
        aliases: &["deepseek-v4.1-flash-reap128"],
        directory_aliases: &["DeepSeek-V4.1-Flash-1214-REAP128-Coding-EXL3-3.28bpw"],
        adopted_dirs: &[],
        display_name: "DeepSeek-V4.1-Flash-1214-REAP128-Coding-EXL3-3.28bpw",
        hf_repo: "cglab-org/DeepSeek-V4.1-Flash-1214-REAP128-Coding-EXL3-3.28bpw",
        hf_revision: Some("65aaf69632135863bac573049e0032d9f227cdb4"),
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 8192,
        default_prefill_batch: 2048,
        default_kv_int8: false,
        default_ram_gib: 32.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 8192,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 73_421_623_296,
    },
    CatalogEntry {
        id: "deepseek-v4.1-flash",
        aliases: &["deepseek-v4.1-flash"],
        directory_aliases: &["DeepSeek-V4.1-Flash-1214"],
        adopted_dirs: &[],
        display_name: "DeepSeek-V4.1-Flash-1214",
        hf_repo: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        hf_revision: Some("1589ebaad349c28fa53ee02584ff0b48c1728522"),
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 8192,
        default_prefill_batch: 2048,
        default_kv_int8: false,
        default_ram_gib: 32.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 8192,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 288_778_817_536,
    },
    CatalogEntry {
        id: "deepseek-v4.1-flash-uncensored",
        aliases: &["deepseek-v4.1-flash-uncensored"],
        directory_aliases: &["DeepSeek-V4.1-Flash-1214-OBLITERATED"],
        adopted_dirs: &[],
        display_name: "DeepSeek-V4.1-Flash-1214-OBLITERATED",
        hf_repo: "OBLITERATUS/DeepSeek-V4.1-Flash-1214-OBLITERATED",
        hf_revision: Some("1f79f5bc11d20afb449fc2fb4840cd3cf804e46c"),
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 8192,
        default_prefill_batch: 2048,
        default_kv_int8: false,
        default_ram_gib: 32.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 8192,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 288_778_817_536,
    },
    CatalogEntry {
        id: "intellect-4",
        aliases: &["intellect-4"],
        directory_aliases: &["INTELLECT-4"],
        adopted_dirs: &[],
        display_name: "INTELLECT-4",
        hf_repo: "PrimeIntellect/INTELLECT-4",
        hf_revision: Some("443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57"),
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 8192,
        default_prefill_batch: 2048,
        default_kv_int8: false,
        default_ram_gib: 32.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 8192,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 285_683_142_656,
    },
    CatalogEntry {
        id: "ernie-5.5-flash",
        aliases: &["ernie-5.5-flash", "ernie-5.5", "ernie55", "ernie"],
        directory_aliases: &["ERNIE-5.5-Flash-Preview"],
        adopted_dirs: &[],
        display_name: "ERNIE-5.5-Flash-Preview (280B-A14B Native MXFP4 + DSpark)",
        hf_repo: "CanadaApollo6/ERNIE-5.5-Flash-Preview-M3TiS-v2",
        hf_revision: None,
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "warp",
        default_max_ctx: 65_536,
        default_prefill_batch: m3tis_models::ernie55::PREFILL_BATCH,
        default_kv_int8: false,
        default_ram_gib: 32.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 16_384,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 0,
    },
    CatalogEntry {
        id: "mistral-5-nano",
        aliases: &["mistral-5-nano", "nemochonk-nano", "mistral5-nano", "nemo-nano"],
        directory_aliases: &["NemoChonk-Nano-95B-A7B-Preview"],
        adopted_dirs: &[],
        display_name: "Mistral 5 Nano (95B-A7B Native MXFP4 + MTP + Pixtral)",
        hf_repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        hf_revision: None,
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 2048,
        default_kv_int8: false,
        default_ram_gib: 32.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 49_630_000_000,
    },
    CatalogEntry {
        id: "mistral-5-flash",
        aliases: &["mistral-5-flash", "nemochonk-flash", "mistral5-flash", "nemo-flash"],
        directory_aliases: &["NemoChonk-Flash-422B-A24B-Preview"],
        adopted_dirs: &[],
        display_name: "Mistral 5 Flash (422B-A24B Native MXFP4 + MTP + Pixtral)",
        hf_repo: "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        hf_revision: None,
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 2048,
        default_kv_int8: false,
        default_ram_gib: 48.0,
        default_thinking: true,
        supports_vision: true,
        max_output_tokens: 16_384,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 221_610_000_000,
    },
    CatalogEntry {
        id: "cascade-3-30b",
        aliases: &["cascade-3-30b", "nemotron-cascade-3", "cascade-3"],
        directory_aliases: &["Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8"],
        adopted_dirs: &[],
        display_name: "Nemotron-Labs Cascade 3 (30B-A3B Hybrid Mamba-2 + NoPE GQA + MoE EXL3)",
        // Pinned to exact verified commit until mirrored under `CanadaApollo6/` after license check.
        hf_repo: "leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8",
        hf_revision: Some("e776cfd4361a83563554633360e9875053786152"),
        drafter_hf_repo: None,
        default_lora_hf_repo: None,
        default_preset: "exact",
        default_max_ctx: 65_536,
        default_prefill_batch: 64,
        default_kv_int8: false,
        default_ram_gib: 0.0,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 16_384,
        max_ctx_ceiling: Some(1_048_576),
        pack_build_bytes: 0,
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
    match revision
        .map(str::trim)
        .filter(|r| !r.is_empty() && *r != "main")
    {
        Some(rev) => format!("{base}@{}", encode_revision_segment(rev)),
        None => base.to_owned(),
    }
}

pub fn lookup_catalog_exact(
    hf_repo: &str,
    revision: Option<&str>,
) -> Option<&'static CatalogEntry> {
    let eff_rev = revision
        .map(str::trim)
        .filter(|r| !r.is_empty() && *r != "main");
    CATALOG
        .iter()
        .find(|entry| entry.hf_repo.eq_ignore_ascii_case(hf_repo) && entry.hf_revision == eff_rev)
}

pub fn lookup_catalog(name: &str) -> Option<&'static CatalogEntry> {
    let (trimmed, opt_rev) = parse_hf_repo_spec(name);
    let lower = trimmed.to_ascii_lowercase();
    for entry in CATALOG {
        if entry.id == lower || entry.aliases.iter().any(|a| *a == lower) {
            return Some(entry);
        }
        if entry.hf_repo.eq_ignore_ascii_case(trimmed)
            && (opt_rev.is_none()
                || entry.hf_revision.unwrap_or("main") == opt_rev.unwrap_or("main"))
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
        if fname.eq_ignore_ascii_case(entry.id) || entry.directory_aliases.contains(&fname) {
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

fn absolute_home() -> Option<PathBuf> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|home| home.is_absolute())
}

pub fn default_models_root() -> Option<PathBuf> {
    if let Ok(d) = env::var("M3TIS_MODELS_DIR") {
        if !d.trim().is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    absolute_home().map(|home| home.join(".cache/m3tis/models"))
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
/// catalog-registered `(owner/repo, revision)` entries so forks (`fork/Qwen3.8-Flash-Next-M3TiS-v2`)
/// use `owner--repo[@rev]` in both lookup and download and cannot alias an official checkpoint.
fn repo_uses_flat_dir(hf_repo: &str, revision: Option<&str>) -> bool {
    let tail = repo_tail_name(hf_repo);
    let short_dir = revision_dir_name(tail, revision);
    let eff_rev = revision
        .map(str::trim)
        .filter(|r| !r.is_empty() && *r != "main");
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
                    || (known_tail.eq_ignore_ascii_case(tail)
                        && !known_repo.eq_ignore_ascii_case(hf_repo)))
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
    if let Some(home) = absolute_home() {
        roots.push(home.join("models"));
        roots.push(home.join(".cache/m3tis/models"));
    }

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
    let repo = Repo {
        name: hf_repo,
        revision,
    };
    let catalog_repo = known_repo(hf_repo);

    let roots = models_roots();

    let mut out = Vec::new();
    for root in &roots {
        let short = root.join(&tail_rev);
        // Recognize old short directories for uncataloged pulls only with proof of ownership.
        if !force_flat
            && (catalog_repo
                || [manifest::COMPLETE, manifest::PENDING]
                    .iter()
                    .any(|n| manifest::Manifest::read(&short.join(n), repo).is_ok()))
        {
            out.push(short);
        }
        out.push(root.join(&flat_rev));
    }
    if let Some(entry) = lookup_catalog_exact(hf_repo, revision) {
        for root in &roots {
            out.extend(entry.adopted_dirs.iter().map(|d| root.join(d)));
        }
    }
    out
}

pub fn find_local_repo_dir_rev(hf_repo: &str, revision: Option<&str>) -> Option<PathBuf> {
    let local = storage::locate(Repo {
        name: hf_repo,
        revision,
    });
    if local.ready() { local.dir } else { None }
}

pub fn find_local_repo_dir(hf_repo: &str) -> Option<PathBuf> {
    find_local_repo_dir_rev(hf_repo, None)
}

fn has_weights(dir: &Path, follow_links: bool) -> bool {
    fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            let path = entry.path();
            matches!(
                path.extension().and_then(|s| s.to_str()),
                Some("safetensors" | "m3tis")
            ) && if follow_links {
                path.is_file()
            } else {
                entry.file_type().is_ok_and(|t| t.is_file())
            }
        })
    })
}

fn known_repo(name: &str) -> bool {
    CATALOG.iter().any(|entry| {
        [
            Some(entry.hf_repo),
            entry.drafter_hf_repo,
            entry.default_lora_hf_repo,
        ]
        .into_iter()
        .flatten()
        .any(|r| r.eq_ignore_ascii_case(name))
    })
}

pub fn default_download_dir_rev(hf_repo: &str, revision: Option<&str>) -> Option<PathBuf> {
    let root = default_models_root()?;
    let short = root.join(revision_dir_name(repo_tail_name(hf_repo), revision));
    let repo = Repo {
        name: hf_repo,
        revision,
    };
    let base = if !known_repo(hf_repo)
        || repo_uses_flat_dir(hf_repo, revision)
        || storage::check_owner(&short, repo).is_err()
    {
        hf_repo.replace('/', "--")
    } else {
        repo_tail_name(hf_repo).to_owned()
    };
    Some(root.join(revision_dir_name(&base, revision)))
}

pub struct PullResult {
    pub model_dir: PathBuf,
    pub drafter_dir: Option<PathBuf>,
    pub lora_dir: Option<PathBuf>,
    pub catalog: Option<&'static CatalogEntry>,
}

/// Resolve `(hf_repo, effective_revision, exact_catalog_entry)` for a model target + optional `--revision` override.
/// Shared by `pull`, `run`, and `serve` so a bare known repo preserves its catalog revision pin (if any) unless
/// overridden via `@rev` or `--revision`.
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
    pack_plan: PackPlan,
) -> Result<PullResult, Box<dyn Error>> {
    let (hf_repo, revision, catalog) = resolve_pull_spec(target, revision_override)?;
    let repos = match catalog {
        Some(entry) => entry.repos(include_drafter, include_lora),
        None => vec![Repo {
            name: &hf_repo,
            revision,
        }],
    };
    let dirs = transfer::acquire(&repos, force, plain, transfer::Prompt::None, pack_plan)?
        .expect("noninteractive pull");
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

/// Download what launching `entry` needs. `build_pack` is false when the launch was given a pack
/// path, so no expert pack is built next to the checkpoint.
pub fn prepare_launch(
    entry: &CatalogEntry,
    drafter: bool,
    lora: bool,
    plain: bool,
    ask: bool,
    build_pack: bool,
) -> Result<Option<PathBuf>, Box<dyn Error>> {
    let repos = entry.repos(drafter, lora);
    use transfer::Prompt;
    let prompt = if ask {
        Prompt::Checkpoint
    } else {
        Prompt::None
    };
    let pack = if build_pack {
        PackPlan::Build
    } else {
        PackPlan::Skip
    };
    let Some(mut paths) = transfer::acquire(&repos[..1], false, plain, prompt, pack)? else {
        return Ok(None);
    };
    let checkpoint = paths.pop();
    for repo in &repos[1..] {
        let kind = if entry.drafter_hf_repo == Some(repo.name) {
            "drafter"
        } else {
            "LoRA"
        };
        let prompt = if ask {
            Prompt::Companion(kind)
        } else {
            Prompt::None
        };
        match transfer::acquire(
            std::slice::from_ref(repo),
            false,
            plain,
            prompt,
            PackPlan::Skip,
        ) {
            Ok(Some(_)) => {}
            Ok(None) => eprintln!("Skipped optional {kind} {} (download declined).", repo.name),
            Err(e) => eprintln!("Skipped optional {kind} {}: {e}", repo.name),
        }
    }
    Ok(checkpoint)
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
            return Ok(
                pull_target(trimmed, None, false, false, false, false, PackPlan::Skip)?.model_dir,
            );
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
    allow_auto_drafter: impl Fn(&CatalogEntry) -> bool,
    allow_builtin_drafter: bool,
    allow_auto_lora: bool,
) -> Result<ResolvedModelTarget, Box<dyn Error>> {
    resolve_target(
        args,
        auto_pull,
        allow_auto_drafter,
        allow_builtin_drafter,
        allow_auto_lora,
        true,
    )
}

/// [`resolve_model_target`] for diagnostics (`forward-check`, `bench-moe`): no pull, no
/// companions, and a missing or stale expert pack is an error naming `m3tis pack`, not a build.
pub fn resolve_model_target_no_build(
    args: &[String],
) -> Result<ResolvedModelTarget, Box<dyn Error>> {
    resolve_target(args, false, |_| false, false, false, false)
}

fn resolve_target(
    args: &[String],
    auto_pull: bool,
    allow_auto_drafter: impl Fn(&CatalogEntry) -> bool,
    allow_builtin_drafter: bool,
    allow_auto_lora: bool,
    build_pack: bool,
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
        if fs::symlink_metadata(as_path.join(manifest::PENDING)).is_ok() {
            return Err(format!(
                "{} has a pending download. Rerun the pull to finish it.",
                as_path.display()
            )
            .into());
        }
        if let Ok(m) = manifest::Manifest::load(&as_path.join(manifest::COMPLETE)) {
            storage::check_launch_files(&as_path, &m)?;
        }
        let cat = lookup_catalog_by_dir(&as_path);
        let dr = cat.filter(|c| allow_auto_drafter(c))
            .and_then(|c| c.drafter_hf_repo)
            .and_then(find_local_repo_dir);
        let lr = if allow_auto_lora {
            cat.and_then(|c| c.default_lora_hf_repo)
                .and_then(find_local_repo_dir)
        } else {
            None
        };
        (as_path, cat, dr, lr)
    } else if let Ok((hf_repo, rev, maybe_cat)) = resolve_pull_spec(raw, None) {
        // A short unmanaged name cannot prove which Hub owner supplied it.
        // Point to it explicitly before an automatic pull chooses a new directory.
        if maybe_cat.is_none()
            && !known_repo(&hf_repo)
            && matches!(
                storage::locate(Repo {
                    name: &hf_repo,
                    revision: rev
                })
                .status(),
                Status::Remote(_)
            )
        {
            let short = revision_dir_name(repo_tail_name(&hf_repo), rev);
            if let Some(dir) = models_roots()
                .into_iter()
                .map(|r| r.join(&short))
                .find(|p| {
                    ![manifest::COMPLETE, manifest::PENDING]
                        .iter()
                        .any(|name| fs::symlink_metadata(p.join(name)).is_ok())
                        && p.join("config.json").is_file()
                        && has_weights(p, true)
                })
            {
                return Err(format!("Found a matching local directory for '{raw}'. Use 'metis serve {}' to launch it.", dir.display()).into());
            }
        }
        let allow_auto_drafter = maybe_cat.is_some_and(allow_auto_drafter);
        let local = if auto_pull {
            match maybe_cat {
                Some(entry) => prepare_launch(
                    entry,
                    allow_auto_drafter,
                    allow_auto_lora,
                    false,
                    false,
                    explicit_pack.is_none(),
                )?,
                None => {
                    // As for a catalog model: a launch builds the pack, so both must fit.
                    let plan = if explicit_pack.is_none() {
                        PackPlan::Build
                    } else {
                        PackPlan::Skip
                    };
                    Some(pull_target(raw, None, false, false, false, false, plan)?.model_dir)
                }
            }
        } else {
            find_local_repo_dir_rev(&hf_repo, rev)
        };
        if let Some(dir) = local {
            let dr = maybe_cat
                .and_then(|e| e.drafter_hf_repo)
                .filter(|_| allow_auto_drafter)
                .and_then(find_local_repo_dir);
            let lr = maybe_cat
                .and_then(|e| e.default_lora_hf_repo)
                .filter(|_| allow_auto_lora)
                .and_then(find_local_repo_dir);
            (dir, maybe_cat, dr, lr)
        } else {
            let repo = Repo {
                name: &hf_repo,
                revision: rev,
            };
            if let Some(dir) = storage::locate(repo).dir
                && let Ok(m) = manifest::Manifest::read(&dir.join(manifest::COMPLETE), repo)
            {
                storage::check_launch_files(&dir, &m)?;
            }
            if let Some(cat) = maybe_cat {
                return Err(format!(
                "model '{}' ({}) is not downloaded yet. Run 'm3tis pull {}' first, or use 'm3tis run {}'.",
                cat.id, cat.hf_repo, cat.id, cat.id
            )
            .into());
            }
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
        // Flash-Next checkpoints ship without a pack: build it once from the shards. A stale
        // or damaged pack is refused, never replaced.
        None => {
            let chosen = if build_pack {
                crate::exl3_pack::ensure_pack_with_drafter(&ckpt_dir, allow_builtin_drafter)?
            } else {
                crate::exl3_pack::check_pack(&ckpt_dir)?
            };
            match chosen.map_or_else(|| discover_pack_in_dir(&ckpt_dir), Ok) {
                Ok(p) => p,
                Err(e) => {
                    // Native safetensors models (Inkling-2-Mini NVFP4/MXFP8, dense Qwen3 / Qwen3.8 / Muse-Glimmer) do not require a `.m3tis` pack.
                    if matches!(
                        m3tis_models::engine::detect_model_arch(&ckpt_dir),
                        Ok(m3tis_models::engine::ModelArch::Inkling2Loop
                            | m3tis_models::engine::ModelArch::Qwen35Dense
                            | m3tis_models::engine::ModelArch::Qwen3
                            | m3tis_models::engine::ModelArch::MuseGlimmer
                            | m3tis_models::engine::ModelArch::NemotronH)
                    ) {
                        PathBuf::new()
                    } else {
                        return Err(e);
                    }
                }
            }
        }
    };

    let default_model_name = catalog.map(|c| c.id.to_owned()).unwrap_or_else(|| {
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
            "missing <pack.m3tis> and no *.m3tis file found in {dir}. Build the expert pack with \
             'm3tis pack {dir}' (writes {} next to the shards), or pass a pack path after the model",
            crate::exl3_pack::PACK_NAME,
            dir = ckpt_dir.display(),
        )
        .into()),
        _ => {
            use m3tis_format::PackVersion;
            use m3tis_models::engine::{ModelArch, detect_model_arch};

            // Prefer the native format for ERNIE/Mistral 5 or an indexed EXL3 pack over a uniform one.
            let mxfp4 = matches!(
                detect_model_arch(ckpt_dir),
                Ok(ModelArch::Ernie55 | ModelArch::Mistral5)
            );
            let ds = if detect_model_arch(ckpt_dir).ok() == Some(ModelArch::DeepseekV4) {
                Some(m3tis_models::deepseek_v4::DeepseekV4Config::parse(&std::fs::read(ckpt_dir.join("config.json"))?)?)
            } else { None };
            let preferred: Vec<PathBuf> = packs
                .iter()
                .filter(|p| {
                    m3tis_format::PackCatalog::open(p)
                        .ok()
                        .is_some_and(|c| if let Some(cfg) = &ds { cfg.check_pack(&c).is_ok() } else if mxfp4 {
                            c.version == PackVersion::V4Mxfp4
                        } else {
                            matches!(c.version, PackVersion::V2MixedZipf | PackVersion::V3HalfBit)
                        })
                })
                .cloned()
                .collect();
            if preferred.len() == 1 {
                Ok(preferred.into_iter().next().unwrap())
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
    checkpoint_free: Option<u64>,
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

    /// Whether the checkpoint, and the expert pack built from it when it ships without one, fit
    /// in the free space of its filesystem.
    pub fn fits(&self) -> bool {
        let s = self.parts[0].status();
        let pack = if self.parts[0].ships_pack() {
            0
        } else {
            pack_demand(self.entry.hf_repo, self.parts[0].dir.as_deref())
        };
        self.checkpoint_free
            .zip(s.total())
            .is_none_or(|(free, total)| total.saturating_sub(s.present()) + pack <= free)
    }
}

/// Disk the expert pack m3tis builds after downloading `repo` will take: the catalog's
/// `pack_build_bytes`, unless `dir` already holds a `*.m3tis` pack.
pub(crate) fn pack_build_bytes(repo: &str, dir: Option<&Path>) -> u64 {
    let planned = CATALOG
        .iter()
        .find(|e| e.hf_repo.eq_ignore_ascii_case(repo))
        .map_or(0, |e| e.pack_build_bytes);
    let has_pack = dir
        .and_then(|d| fs::read_dir(d).ok())
        .is_some_and(|mut entries| {
            entries.any(|e| e.is_ok_and(|e| e.path().extension().is_some_and(|x| x == "m3tis")))
        });
    if has_pack { 0 } else { planned }
}

/// What the expert pack build after downloading `repo` adds to the disk demand: the pack plus
/// the build's headroom, less the space an interrupted build's partial already takes (the
/// build reuses it).
pub(crate) fn pack_demand(repo: &str, dir: Option<&Path>) -> u64 {
    match pack_build_bytes(repo, dir) {
        0 => 0,
        pack => {
            let partial = dir
                .and_then(|d| {
                    fs::metadata(d.join(format!("{}.partial", crate::exl3_pack::PACK_NAME))).ok()
                })
                .map_or(0, |m| m.len());
            (pack + crate::exl3_pack::DISK_MARGIN).saturating_sub(partial)
        }
    }
}

/// What happens to the expert pack of a checkpoint that ships without one, once downloaded.
#[derive(Clone, Copy)]
pub enum PackPlan {
    /// A launch builds it next to the shards: the download and the pack must both fit.
    Build,
    /// `m3tis pull`: a pack that does not fit is a warning, as it can be built on another disk.
    Warn,
    /// The launch has a pack path, or the repository is a companion: nothing is built.
    Skip,
}

pub fn catalog_models(
    allow_drafter: impl Fn(&CatalogEntry) -> bool,
    lora: bool,
) -> Vec<CatalogModel> {
    CATALOG
        .iter()
        .map(|entry| {
            let parts: Vec<_> = entry
                .repos(allow_drafter(entry), lora)
                .into_iter()
                .map(storage::locate)
                .collect();
            for part in parts.iter().filter(|p| p.needs_tree()) {
                let repo = part.repo;
                std::thread::spawn(move || {
                    let _ = manifest::remote(repo);
                });
            }
            let checkpoint_free = parts[0].dir.as_deref().and_then(storage::free_space);
            CatalogModel {
                entry,
                parts,
                checkpoint_free,
            }
        })
        .collect()
}

pub fn print_model_sizes() -> Result<(), Box<dyn Error>> {
    let models = catalog_models(|_| true, true);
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
                if dir.is_dir()
                    && storage::check_owner(&dir, part.repo).is_ok()
                    && seen.insert(dir.canonicalize()?)
                {
                    total += usage.measure(&dir, false)?;
                }
            }
        }
    }
    for dir in storage::legacy_dirs(&models_roots())? {
        let size = storage::DiskUsage::default().measure(&dir, false)?;
        let label = if let Some(cat) = lookup_catalog_by_dir(&dir)
            && dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| cat.directory_aliases.contains(&n))
        {
            format!("directory alias for {}", cat.id)
        } else if [manifest::COMPLETE, manifest::PENDING]
            .iter()
            .any(|n| manifest::Manifest::load(&dir.join(n)).is_ok())
        {
            "not in catalog".to_owned()
        } else {
            "legacy, not in catalog".to_owned()
        };
        println!("{}  [{label}]  {}", dir.display(), bytes(size));
        total += usage.measure(&dir, false)?;
    }
    println!("Total disk usage: {}", bytes(total));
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
    fn inkling_small_catalog_resolves_aliases_and_builtin_drafter() {
        for alias in ["inkling-2-small", "inkling2-small", "inkling-small"] {
            let entry = lookup_catalog(alias).unwrap();
            assert_eq!(entry.id, "inkling-2-small");
            assert_eq!(entry.hf_repo, "CanadaApollo6/Inkling-2-Small-M3TiS-v2");
            assert_eq!(entry.default_preset, "warp");
            assert!(entry.supports_vision);
            assert!(entry.drafter_hf_repo.is_none());
            assert!(entry.default_lora_hf_repo.is_none());
            assert_eq!(entry.pack_build_bytes, 0);
        }
        assert_eq!(
            lookup_catalog_by_dir(Path::new("/models/Inkling-2-Small-EXL3-2.35bpw"))
                .unwrap()
                .id,
            "inkling-2-small"
        );
    }

    #[test]
    fn ernie55_catalog_resolves_aliases_and_defaults() {
        for alias in [
            "ernie-5.5-flash",
            "ernie-5.5",
            "ernie55",
            "ernie",
            "CanadaApollo6/ERNIE-5.5-Flash-Preview-M3TiS-v2",
        ] {
            let entry = lookup_catalog(alias).unwrap();
            assert_eq!(entry.id, "ernie-5.5-flash");
            assert_eq!(entry.hf_repo, "CanadaApollo6/ERNIE-5.5-Flash-Preview-M3TiS-v2");
            assert_eq!(entry.default_preset, "warp");
            assert_eq!(entry.default_max_ctx, 65_536);
            assert_eq!(entry.max_ctx_ceiling, Some(1_048_576));
            assert_eq!(entry.default_ram_gib, 32.0);
            assert!(!entry.supports_vision);
            assert!(entry.drafter_hf_repo.is_none());
            assert_eq!(entry.pack_build_bytes, 0);
        }
        assert!(lookup_catalog("baidu/ERNIE-5.5-Flash-Preview").is_none());
        for dir in [
            "/models/ERNIE-5.5-Flash-Preview-M3TiS-v2",
            "/models/ERNIE-5.5-Flash-Preview",
        ] {
            assert_eq!(
                lookup_catalog_by_dir(Path::new(dir)).unwrap().id,
                "ernie-5.5-flash",
                "dir alias {dir}"
            );
        }
    }

    #[test]
    fn qwen38_flash_next_uncensored_catalog_resolves_aliases_and_shares_drafter() {
        for alias in [
            "qwen3.8-flash-next-uncensored",
            "flash-next-uncensored",
            "CanadaApollo6/Qwen3.8-Flash-Next-Uncensored-M3TiS-v2",
        ] {
            let entry = lookup_catalog(alias).unwrap();
            assert_eq!(entry.id, "qwen3.8-flash-next-uncensored");
            assert_eq!(
                entry.hf_repo,
                "CanadaApollo6/Qwen3.8-Flash-Next-Uncensored-M3TiS-v2"
            );
            assert_eq!(
                entry.drafter_hf_repo,
                Some("CanadaApollo6/Qwen3.8-Flash-Next-DFlash2")
            );
            assert_eq!(entry.default_preset, "exact");
            assert_eq!(entry.default_max_ctx, 32_768);
            assert_eq!(
                entry.max_ctx_ceiling,
                Some(m3tis_models::qwen4_exp::MAX_CONTEXT)
            );
            assert!(entry.supports_vision);
            assert_eq!(entry.pack_build_bytes, 0);
        }
        assert!(lookup_catalog("orcarouter/Qwen3.8-Flash-Next-Uncensored").is_none());
        assert_eq!(
            lookup_catalog_by_dir(Path::new("/models/Qwen3.8-Flash-Next-Uncensored-M3TiS-v2"))
                .unwrap()
                .id,
            "qwen3.8-flash-next-uncensored"
        );
    }

    #[test]
    fn adopted_dirs_belong_only_to_their_own_catalog_repo() {
        let flash = lookup_catalog("flash-next").unwrap();
        let names = |repo: &str| -> Vec<String> {
            local_repo_candidates_rev(repo, None)
                .iter()
                .map(|p| p.file_name().unwrap().to_str().unwrap().to_owned())
                .collect()
        };
        let own = names(flash.hf_repo);
        for dir in flash.adopted_dirs {
            assert!(own.iter().any(|n| n == dir), "{dir}");
            assert!(
                !names("turboderp/Qwen3.8-Flash-Next-exl3")
                    .iter()
                    .any(|n| n == dir)
            );
            assert!(
                !names("review-fork/Qwen3.8-Flash-Next-M3TiS-v2")
                    .iter()
                    .any(|n| n == dir)
            );
        }
    }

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
        assert_eq!(
            i2m.drafter_hf_repo,
            Some("CanadaApollo6/Inkling-2-Mini-DFlash2")
        );
        assert_eq!(
            i2m.default_lora_hf_repo,
            Some("CanadaApollo6/Inkling-2-Mini-pi-adapted")
        );
        let flash = lookup_catalog("qwen3.8-flash-next").unwrap();
        assert_eq!(
            lookup_catalog_exact(flash.hf_repo, None).unwrap().id,
            flash.id
        );
        assert_eq!(flash.hf_repo, "CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2");
        assert_eq!(flash.hf_revision, None);
        assert_eq!(flash.drafter_hf_repo, Some("CanadaApollo6/Qwen3.8-Flash-Next-DFlash2"));
        for entry in CATALOG {
            for (repo, rev) in [
                (Some(entry.hf_repo), entry.hf_revision),
                (entry.drafter_hf_repo, None),
                (entry.default_lora_hf_repo, None),
            ]
            .into_iter()
            .filter_map(|(r, rev)| r.map(|r| (r, rev)))
            {
                let trusted_org = repo.starts_with("CanadaApollo6/")
                    || repo.starts_with("mistralai/")
                    || repo.starts_with("meta-models/");
                let pinned_sha = rev.is_some_and(|s| {
                    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
                });
                assert!(
                    trusted_org
                        || ([
                            "leventct/",
                            "cglab-org/",
                            "OBLITERATUS/",
                            "deepseek-ai/",
                            "PrimeIntellect/"
                        ]
                        .iter()
                        .any(|org| repo.starts_with(org))
                            && pinned_sha),
                    "{repo} (rev={rev:?})"
                );
            }
        }
        assert!(lookup_catalog_exact(flash.hf_repo, Some("4.00bpw")).is_none());
        let q38 = lookup_catalog("qwen3.8-27b").unwrap();
        assert_eq!(q38.id, "qwen3.8-27b");
        assert_eq!(q38.hf_repo, "CanadaApollo6/Qwen3.8-27B-M3TiS-v2");
        assert_eq!(q38.hf_revision, None);
        assert_eq!(
            q38.drafter_hf_repo,
            Some("CanadaApollo6/Qwen3.8-27B-DFlash2")
        );
        assert_eq!(
            q38.default_lora_hf_repo,
            Some("CanadaApollo6/Qwen3.8-27B-pi-adapted")
        );
        let q4_35b = lookup_catalog("qwen4-35b-a3b").unwrap();
        assert_eq!(
            q4_35b.default_lora_hf_repo,
            Some("CanadaApollo6/Qwen4-35B-A3B-pi-adapted")
        );
        assert_eq!(lookup_catalog("27b").unwrap().id, q38.id);
        for (alias, tail) in [
            ("35b", "Ornith-1.5-35B-A3B"),
            ("122b", "Ornith-1.5-122B"),
            ("inkling", "Inkling-2-Mini"),
            ("27b", "Qwen3.8-27B"),
        ] {
            let (repo, revision, entry) = resolve_pull_spec(alias, None).unwrap();
            assert_eq!(repo, format!("CanadaApollo6/{tail}-M3TiS-v2"));
            assert_eq!(revision, None);
            assert_eq!(
                lookup_catalog_by_dir(Path::new(repo_tail_name(&repo)))
                    .unwrap()
                    .id,
                entry.unwrap().id
            );
        }
        assert!(lookup_catalog("turboderp/Qwen3.8-27B-exl3@4.00bpw").is_none());
        for (dir, id) in [
            ("Qwen3.8-27B-exl3@4.00bpw", "qwen3.8-27b"),
            ("Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB", "ornith-1.5-35b"),
            ("Ornith-1.5-122B-EXL3-3bpw-mixed", "ornith-1.5-122b"),
            ("Qwen3.8-Flash-Next-exl3-2.68bpw", "qwen3.8-flash-next"),
            ("Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8", "qwen3.8-flash-next"),
        ] {
            let checkpoint = tempfile::tempdir().unwrap();
            let path = checkpoint.path().join(dir);
            fs::create_dir(&path).unwrap();
            fs::write(path.join("experts.m3tis"), []).unwrap();
            let model =
                resolve_model_target(&[path.display().to_string()], false, |_| true, true, true).unwrap();
            let cat = model.catalog.unwrap();
            assert_eq!(cat.id, id);
            assert_eq!(
                cat.default_max_ctx,
                lookup_catalog(id).unwrap().default_max_ctx
            );
        }
        for fname in [
            "Qwen3.8-Flash-Next-exl3@5.00bpw",
            "Qwen3.8-Flash-Next-exl3-2.68bpw_h6_ng8",
        ] {
            assert!(lookup_catalog_by_dir(Path::new(fname)).is_none());
        }
        assert!(lookup_catalog("turboderp/Qwen3.8-Flash-Next-exl3@5.00bpw").is_none());
        assert_eq!(
            parse_hf_repo_spec("hf:turboderp/Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8"),
            ("turboderp/Qwen3.8-Flash-Next-exl3", Some("2.68bpw_h6_ng8"))
        );
        assert_eq!(parse_hf_repo_spec(q38.id), (q38.id, None));
        // S1: pinned revisions never match unversioned directories
        let cands =
            local_repo_candidates_rev("turboderp/Qwen3.8-Flash-Next-exl3", Some("2.68bpw_h6_ng8"));
        assert!(cands.iter().all(|p| {
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .ends_with("@2.68bpw_h6_ng8")
        }));
        // S4 + S11: effective repo + revision resolved consistently for bare repos, @rev, and --revision
        let (r0, rev0, cat0) = resolve_pull_spec("qwen3.8-flash-next", None).unwrap();
        assert_eq!(
            (r0.as_str(), rev0, cat0.map(|c| c.id)),
            (
                "CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2",
                None,
                Some("qwen3.8-flash-next")
            )
        );
        // A third-party repo is never mistaken for the catalog entry.
        let (rt, revt, catt) =
            resolve_pull_spec("turboderp/Qwen3.8-Flash-Next-exl3", None).unwrap();
        assert_eq!(
            (rt.as_str(), revt, catt.map(|c| c.id)),
            ("turboderp/Qwen3.8-Flash-Next-exl3", None, None)
        );
        let (r1, rev1, cat1) = resolve_pull_spec(
            "turboderp/Qwen3.8-Flash-Next-exl3@5.00bpw",
            Some("2.68bpw_h6_ng8"),
        )
        .unwrap();
        assert_eq!(
            (r1.as_str(), rev1, cat1.map(|c| c.id)),
            (
                "turboderp/Qwen3.8-Flash-Next-exl3",
                Some("2.68bpw_h6_ng8"),
                None
            )
        );
        let (r2, rev2, cat2) = resolve_pull_spec("qwen3.8-flash-next", Some("5.00bpw")).unwrap();
        assert_eq!(
            (r2.as_str(), rev2, cat2.map(|c| c.id)),
            (
                "CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2",
                Some("5.00bpw"),
                None
            )
        );
        // S13: pinned LoRA miss error preserves `@rev`
        let err = resolve_lora_spec("CanadaApollo6/Qwen3.8-27B-pi-adapted@deadbeef0000", false)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("m3tis pull CanadaApollo6/Qwen3.8-27B-pi-adapted@deadbeef0000")
        );
        // S15: directory revision suffix comparison is case-sensitive
        assert!(
            lookup_catalog_by_dir(Path::new(
                "/home/riels/models/Qwen3.8-Flash-Next-exl3@2.68BPW_h6_ng8"
            ))
            .is_none()
        );
        // S18: same-named fork uses `owner--repo@<rev>` in both lookup and download, never aliasing official dir
        let fork_cands = local_repo_candidates_rev(
            "review-fork/Qwen3.8-Flash-Next-exl3",
            Some("2.68bpw_h6_ng8"),
        );
        assert!(
            fork_cands
                .iter()
                .all(|p| p.file_name().unwrap().to_str().unwrap()
                    == "review-fork--Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8")
        );
        assert_eq!(
            default_download_dir_rev(
                "review-fork/Qwen3.8-Flash-Next-exl3",
                Some("2.68bpw_h6_ng8")
            )
            .unwrap()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap(),
            "review-fork--Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8"
        );
        assert_eq!(
            default_download_dir_rev("turboderp/Qwen3.8-Flash-Next-exl3", Some("2.68bpw_h6_ng8"))
                .unwrap()
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            "turboderp--Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8"
        );
        // S19: `@` revision delimiter keeps quant-suffixed repos completely disjoint from pinned revisions
        let official_cands =
            local_repo_candidates_rev("turboderp/Qwen3.8-Flash-Next-exl3", Some("2.68bpw_h6_ng8"));
        let baked_official = local_repo_candidates_rev(
            "turboderp/Qwen3.8-Flash-Next-exl3-2.68bpw_h6_ng8",
            Some("main"),
        );
        let baked_fork =
            local_repo_candidates_rev("review-fork/Qwen3.8-Flash-Next-exl3-2.68bpw_h6_ng8", None);
        assert!(baked_official.iter().all(|p| !official_cands.contains(p)));
        assert!(
            baked_fork
                .iter()
                .all(|p| !official_cands.contains(p) && !fork_cands.contains(p))
        );
        assert_ne!(
            default_download_dir_rev(
                "review-fork/Qwen3.8-Flash-Next-exl3",
                Some("2.68bpw_h6_ng8")
            ),
            default_download_dir_rev("review-fork/Qwen3.8-Flash-Next-exl3-2.68bpw_h6_ng8", None)
        );
        assert_ne!(
            default_download_dir_rev("turboderp/Qwen3.8-Flash-Next-exl3", Some("2.68bpw_h6_ng8")),
            default_download_dir_rev(
                "turboderp/Qwen3.8-Flash-Next-exl3-2.68bpw_h6_ng8",
                Some("main")
            )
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
        assert_eq!(
            revision_dir_name("Qwen3.8-Flash-Next-exl3", Some("2.68bpw_h6_ng8")),
            "Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8"
        );
        assert!(lookup_catalog("nonexistent-model").is_none());
        let q4 = lookup_catalog("qwen4-35b-a3b").expect("qwen4-35b-a3b catalog entry");
        assert_eq!(q4.id, "qwen4-35b-a3b");
        assert_eq!(lookup_catalog("qwen4").map(|c| c.id), Some("qwen4-35b-a3b"));
        assert_eq!(q4.hf_repo, "CanadaApollo6/Qwen4-35B-A3B-Abliterated-M3TiS-v2");
        assert_eq!(q4.hf_revision, None);
        assert!(q4.adopted_dirs.is_empty());
        assert_eq!(q4.pack_build_bytes, 0);
        assert_eq!(
            q4.drafter_hf_repo,
            Some("CanadaApollo6/Qwen4-35B-A3B-Dflash2")
        );
        assert_eq!(q4.default_ram_gib, 0.0);
        assert!(q4.supports_vision);
        for dir in [
            "/home/riels/models/Qwen4-35B-A3B-Abliterated-M3TiS-v2",
            "/home/riels/models/Qwen4-35B-A3B-M3TiS-v2",
            "/home/riels/models/Qwen4-35B-A3B-exl3-3.65bpw",
            "/home/riels/models/Qwen4-35B-A3B-exl3@3.65bpw_h5_ng8",
        ] {
            assert_eq!(
                lookup_catalog_by_dir(Path::new(dir)).map(|c| c.id),
                Some("qwen4-35b-a3b"),
                "dir alias {dir}"
            );
        }

        // Mistral 5 (NemoChonk) Nano & Flash catalog resolution
        let m5_nano = lookup_catalog("mistral-5-nano").expect("mistral-5-nano catalog entry");
        assert_eq!(m5_nano.hf_repo, "mistralai/NemoChonk-Nano-95B-A7B-Preview");
        assert_eq!(lookup_catalog("nemochonk-nano").map(|c| c.id), Some("mistral-5-nano"));
        assert!(m5_nano.supports_vision);
        let m5_flash = lookup_catalog("mistral-5-flash").expect("mistral-5-flash catalog entry");
        assert_eq!(m5_flash.hf_repo, "mistralai/NemoChonk-Flash-422B-A24B-Preview");
        assert_eq!(lookup_catalog("nemochonk-flash").map(|c| c.id), Some("mistral-5-flash"));
        assert!(m5_flash.supports_vision);
        let mg = lookup_catalog("muse-glimmer-1.5-30b").expect("muse-glimmer-1.5-30b catalog entry");
        assert_eq!(mg.hf_repo, "meta-models/Muse-Glimmer-1.5-30B-INT4");
        assert_eq!(
            mg.drafter_hf_repo,
            Some("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant")
        );
        assert_eq!(lookup_catalog("glimmer").map(|c| c.id), Some("muse-glimmer-1.5-30b"));
        let c3 = lookup_catalog("cascade-3-30b").expect("cascade-3-30b catalog entry");
        assert_eq!(c3.hf_repo, "leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8");
        assert_eq!(c3.default_ram_gib, 0.0);
        assert_eq!(lookup_catalog("nemotron-cascade-3").map(|c| c.id), Some("cascade-3-30b"));
        assert_eq!(lookup_catalog("cascade-3").map(|c| c.id), Some("cascade-3-30b"));
        assert!(mg.supports_vision);
    }
}
