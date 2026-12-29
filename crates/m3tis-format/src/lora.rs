//! Zero-dependency PEFT LoRA adapter reader & module-name matcher for load-time weight fusion.
//!
//! Reads `adapter_config.json` + `adapter_model.safetensors` (supporting both root HuggingFace
//! PEFT directories and `vllm/` subdirectories), resolves canonical checkpoint aliases (e.g.
//! `language_model.layers.N.self_attn.q_proj.linear` <-> `llm.layers.N.attn.wq_du`), and yields
//! FP32 `(lora_A [r, K], lora_B [N, r], scale)` tensors for in-place GPU fusion before quantization.
//!
//! Full weights that PEFT saves for `modules_to_save` are kept next to the pairs as
//! [`FullOverride`]s. Every tensor in the file must be one or the other: anything else is an error,
//! and [`PeftLoraAdapter::unmatched_keys`] reports both kinds, so an engine cannot drop one silently.

use crate::exl3_ref::f32_to_bf16;
use crate::json::{parse_json, JsonVal};
use crate::safetensors::{fast_digest_bytes, SafetensorsIndex};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct LoraPair {
    pub module_key: String,
    pub a_tensor: String,
    pub b_tensor: String,
    pub rank: usize,
    pub scale: f32,
    pub out_features: usize,
    pub in_features: usize,
}

/// A whole replacement weight for one module, saved by PEFT for `modules_to_save`.
#[derive(Debug, Clone)]
pub struct FullOverride {
    pub module_key: String,
    pub tensor: String,
    pub shape: Vec<usize>,
}

pub struct PeftLoraAdapter {
    pub dir: PathBuf,
    pub default_rank: usize,
    pub default_alpha: f32,
    pub use_rslora: bool,
    pub fan_in_fan_out: bool,
    cfg_digest: u64,
    index: SafetensorsIndex,
    pairs: HashMap<String, LoraPair>,
    full: HashMap<String, FullOverride>,
    full_digest: u64,
}

impl PeftLoraAdapter {
    /// Open a PEFT LoRA directory containing `adapter_config.json` and `adapter_model.safetensors`.
    /// If the root lacks them but `<dir>/vllm/` contains them, opens `<dir>/vllm/` automatically.
    pub fn open(dir: &Path) -> io::Result<Self> {
        let resolved_dir = if dir.join("adapter_config.json").is_file()
            && dir.join("adapter_model.safetensors").is_file()
        {
            dir.to_path_buf()
        } else if dir.join("vllm/adapter_config.json").is_file()
            && dir.join("vllm/adapter_model.safetensors").is_file()
        {
            dir.join("vllm")
        } else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "PEFT LoRA files (adapter_config.json + adapter_model.safetensors) not found in {}",
                    dir.display()
                ),
            ));
        };

        let cfg_text = fs::read_to_string(resolved_dir.join("adapter_config.json"))?;
        let mut cfg_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, cfg_text.as_bytes());
        let cfg = parse_json(cfg_text.as_bytes()).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid adapter_config.json: {e}"),
            )
        })?;

        if cfg.get_bool("use_dora").unwrap_or(false) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "DoRA adapters (use_dora=true) are not yet supported",
            ));
        }
        if cfg.get_bool("lora_bias").unwrap_or(false) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "LoRA bias adapters (lora_bias=true) are not yet supported",
            ));
        }
        let default_rank = cfg.get_i64("r").unwrap_or(0) as usize;
        if default_rank == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "adapter_config.json missing positive rank `r`",
            ));
        }
        let default_alpha = cfg.get_f64("lora_alpha").unwrap_or(default_rank as f64) as f32;
        let use_rslora = cfg.get_bool("use_rslora").unwrap_or(false);
        let fan_in_fan_out = cfg.get_bool("fan_in_fan_out").unwrap_or(false);
        let rank_pattern = parse_pattern_map(cfg.get("rank_pattern"));
        let alpha_pattern = parse_pattern_map(cfg.get("alpha_pattern"));

        let index = SafetensorsIndex::open_file(&resolved_dir.join("adapter_model.safetensors"))?;

        let mut a_map: HashMap<String, String> = HashMap::new();
        let mut b_map: HashMap<String, String> = HashMap::new();
        let mut full: HashMap<String, FullOverride> = HashMap::new();
        // `(role, canonical module)` -> tensor. Two spellings of one tensor would otherwise leave the
        // winner to map order. A full weight clashes with a LoRA pair on the same module as well.
        let mut claimed: HashMap<(&str, String), &str> = HashMap::new();
        let mut names: Vec<&String> = index.tensors.keys().collect();
        names.sort_unstable();
        for name in names {
            let (roles, mod_key): (&[&str], String) = if let Some(key) = strip_lora_suffix(name, "lora_A") {
                a_map.insert(key.clone(), name.clone());
                (&["A"], key)
            } else if let Some(key) = strip_lora_suffix(name, "lora_B") {
                b_map.insert(key.clone(), name.clone());
                (&["B"], key)
            } else if let Some(key) = strip_full_suffix(name) {
                let shape = index.get(name)?.shape.clone();
                full.insert(key.clone(), FullOverride { module_key: key.clone(), tensor: name.clone(), shape });
                (&["A", "B"], key)
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unrecognized tensor '{name}' in LoRA adapter {}", resolved_dir.display()),
                ));
            };
            let canonical = canonical_module_key(&mod_key);
            for &role in roles {
                if let Some(other) = claimed.insert((role, canonical.clone()), name) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("LoRA tensors '{other}' and '{name}' both target module '{canonical}'"),
                    ));
                }
            }
        }
        let full_digest = digest_full_overrides(&full);
        if !full.is_empty() {
            cfg_digest = fast_digest_bytes(cfg_digest, &full_digest.to_le_bytes());
        }

        let mut pairs = HashMap::with_capacity(a_map.len());
        for (mod_key, a_tensor) in a_map {
            let Some(b_tensor) = b_map.remove(&mod_key) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("LoRA module '{mod_key}' has lora_A ({a_tensor}) without lora_B"),
                ));
            };
            let a_loc = index.get(&a_tensor)?;
            let b_loc = index.get(&b_tensor)?;
            if a_loc.shape.len() != 2 || b_loc.shape.len() != 2 {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "expected 2D LoRA tensors for '{mod_key}', got A={:?} B={:?}",
                        a_loc.shape, b_loc.shape
                    ),
                ));
            }
            let rank = a_loc.shape[0];
            let in_features = a_loc.shape[1];
            let out_features = b_loc.shape[0];
            if b_loc.shape[1] != rank {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "LoRA rank mismatch for '{mod_key}': A={:?} B={:?}",
                        a_loc.shape, b_loc.shape
                    ),
                ));
            }
            let eff_rank = match_pattern(&rank_pattern, &mod_key)
                .map(|v| v as usize)
                .unwrap_or(default_rank);
            let eff_alpha = match_pattern(&alpha_pattern, &mod_key).unwrap_or(default_alpha);
            let denom = if use_rslora {
                (eff_rank as f32).sqrt()
            } else {
                eff_rank as f32
            };
            let scale = eff_alpha / denom;
            pairs.insert(
                mod_key.clone(),
                LoraPair {
                    module_key: mod_key,
                    a_tensor,
                    b_tensor,
                    rank,
                    scale,
                    out_features,
                    in_features,
                },
            );
        }
        if !b_map.is_empty() {
            let extra: Vec<_> = b_map.keys().take(4).cloned().collect();
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("LoRA has orphan lora_B tensor(s) without lora_A: {extra:?}"),
            ));
        }

        Ok(Self {
            dir: resolved_dir,
            default_rank,
            default_alpha,
            use_rslora,
            fan_in_fan_out,
            cfg_digest,
            index,
            pairs,
            full,
            full_digest,
        })
    }

    pub fn enable_content_digest(&mut self) {
        self.index.enable_content_digest();
    }

    pub fn content_digest(&self) -> u64 {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&self.cfg_digest.to_le_bytes());
        buf[8..16].copy_from_slice(&self.index.content_digest().to_le_bytes());
        fast_digest_bytes(0x9e37_79b9_7f4a_7c15, &buf)
    }

    /// Fast metadata-only digest (`adapter_config.json` + shard headers/dev/ino/len/mtime/ctime)
    /// for pre-packed weight cache fingerprinting without reading full adapter weights.
    pub fn meta_digest(&self) -> io::Result<u64> {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&self.cfg_digest.to_le_bytes());
        buf[8..16].copy_from_slice(&self.index.shards_meta_digest()?.to_le_bytes());
        Ok(fast_digest_bytes(0x9e37_79b9_7f4a_7c15, &buf))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Number of [`FullOverride`]s, which [`Self::len`] does not count.
    #[inline]
    pub fn full_len(&self) -> usize {
        self.full.len()
    }

    /// Digest of the full overrides' modules and shapes. 0 when the adapter has none.
    #[inline]
    pub fn full_digest(&self) -> u64 {
        self.full_digest
    }

    /// Maximum `(lora_A elements, lora_B elements)` across all pairs, accounting for per-module rank overrides.
    pub fn max_ab_elems(&self) -> (usize, usize) {
        let mut max_a = 0usize;
        let mut max_b = 0usize;
        for p in self.pairs.values() {
            max_a = max_a.max(p.rank.saturating_mul(p.in_features));
            max_b = max_b.max(p.out_features.saturating_mul(p.rank));
        }
        (max_a, max_b)
    }

    pub fn module_keys(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.pairs.keys().map(|s| s.as_str()).collect();
        v.sort_unstable();
        v
    }

    /// Look up the LoRA pair targeting `base_weight_name` (e.g. `model.llm.layers.0.attn.wq_du.weight`).
    /// Tries exact match first, then canonical HuggingFace/vLLM naming aliases.
    pub fn find_for_weight(&self, base_weight_name: &str) -> Option<&LoraPair> {
        find_by_alias(&self.pairs, base_weight_name)
    }

    /// Look up the full override of `weight_name`, given with or without its `.weight` suffix.
    pub fn find_full_for_weight(&self, weight_name: &str) -> Option<&FullOverride> {
        find_by_alias(&self.full, weight_name)
    }

    /// Read a full override as BF16, rounding F32 and F16 sources to nearest even.
    pub fn load_full_bf16(&self, ov: &FullOverride) -> io::Result<Vec<u16>> {
        Ok(read_tensor_f32(&self.index, &ov.tensor)?.into_iter().map(f32_to_bf16).collect())
    }

    /// Read `(lora_A [r, K], lora_B [N, r])` as contiguous FP32 vectors.
    pub fn read_ab_f32(&self, pair: &LoraPair) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let a = read_tensor_f32(&self.index, &pair.a_tensor)?;
        let b = read_tensor_f32(&self.index, &pair.b_tensor)?;
        Ok((a, b))
    }

    /// Return module keys in this adapter, LoRA pairs and full overrides, that were NOT present in `applied`.
    pub fn unmatched_keys(&self, applied: &HashSet<String>) -> Vec<String> {
        let mut out: Vec<String> = self
            .pairs
            .keys()
            .chain(self.full.keys())
            .filter(|k| !applied.contains(*k))
            .cloned()
            .collect();
        out.sort();
        out
    }
}

fn parse_pattern_map(val: Option<&JsonVal>) -> Vec<(String, f32)> {
    let Some(entries) = val.and_then(JsonVal::as_obj) else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|(k, v)| v.as_f64().map(|n| (k.clone(), n as f32)))
        .collect()
}

fn match_pattern(patterns: &[(String, f32)], module_key: &str) -> Option<f32> {
    for (pat, val) in patterns {
        if module_key == pat || module_key.ends_with(pat) {
            return Some(*val);
        }
    }
    None
}

fn strip_peft_prefix(name: &str) -> &str {
    let mut s = name;
    while let Some(rest) = s.strip_prefix("base_model.model.") {
        s = rest;
    }
    s
}

fn strip_lora_suffix(name: &str, kind: &str) -> Option<String> {
    let s = strip_peft_prefix(name);
    for suffix in [
        format!(".{kind}.weight"),
        format!(".{kind}.default.weight"),
    ] {
        if let Some(stem) = s.strip_suffix(&suffix) {
            return Some(stem.to_string());
        }
    }
    None
}

/// Module of a full `modules_to_save` weight: `<mod>.weight`, or the wrapper spellings
/// `<mod>.modules_to_save.weight` and `<mod>.modules_to_save.default.weight`.
///
/// Names that still carry a PEFT wrapper after that are not plain module weights: another adapter
/// name, the frozen `original_module` or `base_layer` copy, or a LoRA variant this reader lacks.
fn strip_full_suffix(name: &str) -> Option<String> {
    let s = strip_peft_prefix(name).strip_suffix(".weight")?;
    let stem = s
        .strip_suffix(".modules_to_save")
        .or_else(|| s.strip_suffix(".modules_to_save.default"))
        .unwrap_or(s);
    let wrapped = stem.split('.').any(|part| {
        matches!(part, "" | "modules_to_save" | "original_module" | "base_layer" | "base_model")
            || part.starts_with("lora_")
    });
    (!wrapped).then(|| stem.to_string())
}

/// Order-independent digest of which modules `full` replaces, and with what shapes.
fn digest_full_overrides(full: &HashMap<String, FullOverride>) -> u64 {
    if full.is_empty() {
        return 0;
    }
    let mut entries: Vec<String> = full
        .values()
        .map(|ov| format!("{}|{:?};", canonical_module_key(&ov.module_key), ov.shape))
        .collect();
    entries.sort_unstable();
    fast_digest_bytes(0x6d6f_6475_6c65_7332, entries.concat().as_bytes())
}

fn find_by_alias<'a, T>(map: &'a HashMap<String, T>, weight_name: &str) -> Option<&'a T> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    map.get(stem)
        .or_else(|| canonical_aliases(stem).iter().find_map(|cand| map.get(cand)))
}

/// One name per module for every spelling that [`canonical_aliases`] treats as the same.
fn canonical_module_key(stem: &str) -> String {
    let rest = if let Some(rest) = stem.strip_prefix("model.llm.") {
        INKLING2_ATTN_ALIASES
            .iter()
            .find_map(|(ckpt_sub, hf_sub)| Some(format!("{}{hf_sub}", rest.strip_suffix(ckpt_sub)?)))
            .unwrap_or_else(|| rest.to_string())
    } else if let Some(rest) = stem
        .strip_prefix("model.language_model.")
        .or_else(|| stem.strip_prefix("model."))
    {
        rest.to_string()
    } else {
        return stem.to_string();
    };
    // Inkling-2 adapters name one projection with or without its inner `.linear`.
    let has_inner_linear = INKLING2_ATTN_ALIASES
        .iter()
        .any(|(_, hf_sub)| hf_sub.ends_with(".linear") && rest.ends_with(hf_sub));
    let short = if has_inner_linear { rest.trim_end_matches(".linear") } else { &rest };
    format!("model.{short}")
}

/// Inkling-2 checkpoint attention names and the HF module names an adapter may use for them.
const INKLING2_ATTN_ALIASES: [(&str, &str); 11] = [
    (".attn.wq_du", ".self_attn.q_proj.linear"),
    (".attn.wk_dv", ".self_attn.k_proj.linear"),
    (".attn.wv_dv", ".self_attn.v_proj.linear"),
    (".attn.wo_ud", ".self_attn.o_proj.linear"),
    (".attn.wq_du", ".self_attn.q_proj"),
    (".attn.wk_dv", ".self_attn.k_proj"),
    (".attn.wv_dv", ".self_attn.v_proj"),
    (".attn.wo_ud", ".self_attn.o_proj"),
    (".attn.gate_attn", ".self_attn.o_proj.gate_proj"),
    (".attn.wr_du", ".self_attn.relative_position_bias.linear"),
    (".attn.attn_sink_proj", ".self_attn.sink_proj"),
];

fn canonical_aliases(stem: &str) -> Vec<String> {
    let mut cands = Vec::new();

    // Inkling-2 checkpoint (`model.llm.layers.N.attn.w*`) <-> HF PEFT (`model.language_model.layers.N.self_attn.*_proj.linear`)
    if let Some(rest) = stem.strip_prefix("model.llm.") {
        cands.push(format!("model.language_model.{rest}"));
        cands.push(format!("model.{rest}"));
        for (ckpt_sub, hf_sub) in INKLING2_ATTN_ALIASES {
            if let Some(head) = rest.strip_suffix(ckpt_sub) {
                cands.push(format!("model.language_model.{head}{hf_sub}"));
                cands.push(format!("model.{head}{hf_sub}"));
            }
        }
    }

    // Standard multimodal vs text-only prefix equivalence (`model.language_model.layers.*` <-> `model.layers.*`)
    if let Some(rest) = stem.strip_prefix("model.language_model.") {
        cands.push(format!("model.{rest}"));
    } else if let Some(rest) = stem.strip_prefix("model.") {
        cands.push(format!("model.language_model.{rest}"));
    }

    cands
}

fn read_tensor_f32(index: &SafetensorsIndex, name: &str) -> io::Result<Vec<f32>> {
    let loc = index.get(name)?;
    let elem_bytes: usize = match loc.dtype.as_str() {
        "F32" => 4,
        "BF16" | "F16" => 2,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported LoRA tensor dtype '{other}' for {name}"),
            ));
        }
    };
    let expected_elems = loc.shape.iter().try_fold(1usize, |acc, &dim| acc.checked_mul(dim)).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("LoRA tensor {name} shape {:?} overflows usize", loc.shape),
        )
    })?;
    let expected_bytes = expected_elems.checked_mul(elem_bytes).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("LoRA tensor {name} byte size overflows usize (shape {:?}, dtype {})", loc.shape, loc.dtype),
        )
    })?;
    if loc.nbytes != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "LoRA tensor {name} byte length mismatch: header has {} bytes, shape {:?} ({}) requires {expected_bytes}",
                loc.nbytes, loc.shape, loc.dtype
            ),
        ));
    }
    let raw = index.read_vec(name)?;
    if raw.len() != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("LoRA tensor {name} read {} bytes, expected {expected_bytes}", raw.len()),
        ));
    }
    match loc.dtype.as_str() {
        "F32" => {
            let mut out = Vec::with_capacity(expected_elems);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        "BF16" => {
            let mut out = Vec::with_capacity(expected_elems);
            for c in raw.chunks_exact(2) {
                let u16v = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u16v as u32) << 16));
            }
            Ok(out)
        }
        "F16" => {
            let mut out = Vec::with_capacity(expected_elems);
            for c in raw.chunks_exact(2) {
                let h = u16::from_le_bytes([c[0], c[1]]);
                out.push(f16_to_f32(h));
            }
            Ok(out)
        }
        _ => unreachable!(),
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * (2.0f32).powi(-24);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_aliases_cover_inkling2_and_qwen() {
        let a = canonical_aliases("model.llm.layers.5.attn.wq_du");
        assert!(a.iter().any(|s| s == "model.language_model.layers.5.self_attn.q_proj.linear"));
        let b = canonical_aliases("model.language_model.layers.3.self_attn.k_proj");
        assert!(b.iter().any(|s| s == "model.layers.3.self_attn.k_proj"));
        assert_eq!(
            strip_lora_suffix(
                "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight",
                "lora_A",
            )
            .as_deref(),
            Some("model.language_model.layers.3.self_attn.q_proj")
        );
        assert_eq!(
            strip_lora_suffix(
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight",
                "lora_B",
            )
            .as_deref(),
            Some("model.language_model.layers.0.mlp.gate_proj")
        );
    }

    /// A directory with one adapter in it, removed on drop.
    struct TempAdapter(PathBuf);

    impl Drop for TempAdapter {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    impl TempAdapter {
        /// Writes an adapter whose tensors are `(name, dtype, shape, bytes)`.
        fn new(tag: &str, tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Self {
            let dir = std::env::temp_dir().join(format!("m3tis_lora_{}_{tag}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("adapter_config.json"), r#"{"r":2,"lora_alpha":4}"#).unwrap();
            let (mut header, mut data) = (Vec::new(), Vec::new());
            for (name, dtype, shape, bytes) in tensors {
                let start = data.len();
                data.extend_from_slice(bytes);
                header.push(format!(
                    r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{start},{}]}}"#,
                    data.len()
                ));
            }
            let header = format!("{{{}}}", header.join(","));
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(header.as_bytes());
            file.extend_from_slice(&data);
            fs::write(dir.join("adapter_model.safetensors"), file).unwrap();
            Self(dir)
        }

        fn open(&self) -> io::Result<PeftLoraAdapter> {
            PeftLoraAdapter::open(&self.0)
        }
    }

    fn f32s(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u16s(vals: &[u16]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    const GATE: &str = "model.language_model.layers.0.mlp.gate";
    const Q_PROJ: &str = "base_model.model.model.language_model.layers.0.self_attn.q_proj";

    #[test]
    fn full_override_spellings_resolve_and_load_as_bf16() {
        for (i, spelling) in [
            "base_model.model.model.language_model.layers.0.mlp.gate.weight",
            "base_model.model.model.language_model.layers.0.mlp.gate.modules_to_save.weight",
            "base_model.model.model.language_model.layers.0.mlp.gate.modules_to_save.default.weight",
            "base_model.model.model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.gate.weight",
        ]
        .into_iter()
        .enumerate()
        {
            let dir = TempAdapter::new(&format!("spell{i}"), &[(spelling, "F32", &[2, 1], f32s(&[1.0, -2.0]))]);
            let adapter = dir.open().unwrap();
            assert_eq!((adapter.len(), adapter.full_len()), (0, 1), "{spelling}");
            // Both checkpoint prefixes reach it, with and without `.weight`.
            for name in [GATE, "model.layers.0.mlp.gate", "model.layers.0.mlp.gate.weight"] {
                let ov = adapter.find_full_for_weight(name).unwrap_or_else(|| panic!("{spelling}: {name}"));
                assert_eq!(ov.shape, [2, 1]);
                assert_eq!(adapter.load_full_bf16(ov).unwrap(), [0x3f80, 0xc000]);
            }
            assert!(adapter.find_full_for_weight("model.layers.0.mlp.shared_expert_gate.weight").is_none());
            assert!(adapter.find_for_weight(GATE).is_none());
        }
    }

    /// Mistral 5 checkpoints name layers `layers.N.*`, with no `model.` prefix.
    #[test]
    fn mistral5_native_names_resolve_for_pairs_and_overrides() {
        let pairs = [
            "layers.0.attention.wq",
            "layers.0.attention.wo_gate",
            "layers.0.attention.wo",
            "layers.1.ffn.ffn.w1",
            "layers.2.routed_expert_down_proj",
            "layers.2.shared_experts.w1",
            "output",
        ];
        let full = [
            "layers.2.gate",
            "layers.2.attention.wk",
            "layers.2.attention.wv",
            "layers.0.attention.w_decay",
            "layers.0.attention.w_beta",
        ];
        let forms: [(&str, [&str; 2], &str); 3] = [
            ("", ["lora_A.weight", "lora_B.weight"], "weight"),
            ("base_model.model.", ["lora_A.weight", "lora_B.weight"], "modules_to_save.weight"),
            ("base_model.model.", ["lora_A.default.weight", "lora_B.default.weight"], "modules_to_save.default.weight"),
        ];
        for (i, (prefix, ab, full_suffix)) in forms.into_iter().enumerate() {
            let mut names = Vec::new();
            for m in pairs {
                names.extend(ab.map(|s| (format!("{prefix}{m}.{s}"), f32s(&[1.0, 2.0, 3.0, 4.0]))));
            }
            for (j, m) in full.iter().enumerate() {
                names.push((format!("{prefix}{m}.{full_suffix}"), f32s(&[j as f32, 0.0, 0.0, 1.0])));
            }
            let tensors: Vec<(&str, &str, &[usize], Vec<u8>)> =
                names.iter().map(|(n, b)| (n.as_str(), "F32", &[2usize, 2][..], b.clone())).collect();
            let dir = TempAdapter::new(&format!("m5_{i}"), &tensors);
            let adapter = dir.open().unwrap();
            assert_eq!((adapter.len(), adapter.full_len()), (pairs.len(), full.len()), "{prefix}");

            let mut used = HashSet::new();
            for m in pairs {
                let name = format!("{m}.weight");
                let pair = adapter.find_for_weight(&name).unwrap_or_else(|| panic!("{prefix}: {name}"));
                assert_eq!((pair.rank, pair.scale), (2, 2.0));
                assert!(adapter.find_full_for_weight(&name).is_none());
                assert!(used.insert(pair.module_key.clone()), "{name} shares a module");
            }
            for (j, m) in full.iter().enumerate() {
                let name = format!("{m}.weight");
                let ov = adapter.find_full_for_weight(&name).unwrap_or_else(|| panic!("{prefix}: {name}"));
                let first = crate::exl3_ref::f32_to_bf16(j as f32);
                assert_eq!(adapter.load_full_bf16(ov).unwrap(), [first, 0, 0, 0x3f80], "{name}");
                assert!(adapter.find_for_weight(&name).is_none());
                assert!(used.insert(ov.module_key.clone()), "{name} shares a module");
            }
            assert!(adapter.unmatched_keys(&used).is_empty());

            // Close names, other layers, the MTP drafter and HF-style prefixes stay apart.
            for other in [
                "layers.1.attention.wq.weight",
                "layers.0.attention.wk.weight",
                "layers.2.attention.wq.weight",
                "layers.20.gate.weight",
                "layers.2.attention.indexer.wk.weight",
                "layers.2.shared_experts.w2.weight",
                "mtp_layers.2.gate.weight",
                "mtp_layers.0.attention.wq.weight",
                "model.layers.2.gate.weight",
                "model.layers.0.attention.wq.weight",
            ] {
                assert!(adapter.find_for_weight(other).is_none(), "{prefix}: {other}");
                assert!(adapter.find_full_for_weight(other).is_none(), "{prefix}: {other}");
            }
        }

        // `gate.modules_to_save.weight` and `gate.weight` are one module here too.
        let dup = TempAdapter::new("m5_dup", &[
            ("base_model.model.layers.2.gate.weight", "F32", &[1, 1], f32s(&[1.0])),
            ("base_model.model.layers.2.gate.modules_to_save.weight", "F32", &[1, 1], f32s(&[2.0])),
        ]);
        let err = dup.open().err().expect("duplicate override opened").to_string();
        assert!(err.contains("both target module 'layers.2.gate'"), "{err}");
    }

    #[test]
    fn rejects_mismatched_tensor_byte_length() {
        let dir_full = TempAdapter::new(
            "bad_nbytes_full",
            &[("model.language_model.layers.0.mlp.gate.weight", "F32", &[2, 2], f32s(&[1.0, 2.0]))],
        );
        let ad = dir_full.open().unwrap();
        let ov = ad.find_full_for_weight(GATE).unwrap();
        let err = ad.load_full_bf16(ov).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("byte length mismatch"), "{err}");

        let dir_ab = TempAdapter::new(
            "bad_nbytes_ab",
            &[
                (&format!("{Q_PROJ}.lora_A.weight"), "F32", &[2, 2], f32s(&[1.0, 2.0])),
                (&format!("{Q_PROJ}.lora_B.weight"), "F32", &[2, 2], f32s(&[1.0, 2.0, 3.0, 4.0])),
            ],
        );
        let ad_ab = dir_ab.open().unwrap();
        let pair = ad_ab.find_for_weight("model.language_model.layers.0.self_attn.q_proj").unwrap();
        let err_ab = ad_ab.read_ab_f32(pair).unwrap_err();
        assert_eq!(err_ab.kind(), io::ErrorKind::InvalidData);
        assert!(err_ab.to_string().contains("byte length mismatch"), "{err_ab}");
    }

    #[test]
    fn full_override_rounds_to_nearest_even() {
        // Bits below the BF16 mantissa: a tie on an even value, a tie on an odd one, just over a tie.
        let f32_vals = [0x3f80_8000u32, 0x3f81_8000, 0x3f80_8001].map(f32::from_bits);
        // The same three as F16: 1 + 4/1024, 1 + 12/1024, 1 + 5/1024.
        let f16_vals = [0x3c04u16, 0x3c0c, 0x3c05];
        let raw = [0x3f80u16, 0x7f80, 0x0001];
        for (tag, dtype, bytes, want) in [
            ("rf32", "F32", f32s(&f32_vals), [0x3f80u16, 0x3f82, 0x3f81]),
            ("rf16", "F16", u16s(&f16_vals), [0x3f80, 0x3f82, 0x3f81]),
            ("rbf16", "BF16", u16s(&raw), raw),
        ] {
            let dir = TempAdapter::new(tag, &[("model.layers.0.mlp.gate.weight", dtype, &[3, 1], bytes)]);
            let adapter = dir.open().unwrap();
            let ov = adapter.find_full_for_weight(GATE).unwrap();
            assert_eq!(adapter.load_full_bf16(ov).unwrap(), want, "{dtype}");
        }
        let dir = TempAdapter::new("ri8", &[("model.layers.0.mlp.gate.weight", "I8", &[2, 1], vec![1, 2])]);
        let adapter = dir.open().unwrap();
        let ov = adapter.find_full_for_weight(GATE).unwrap();
        assert!(adapter.load_full_bf16(ov).unwrap_err().to_string().contains("I8"));
    }

    #[test]
    fn duplicate_and_unrecognized_tensors_are_rejected() {
        let pair = |stem: &str| [format!("{stem}.lora_A.weight"), format!("{stem}.lora_B.weight")];
        let [a, b] = pair(Q_PROJ);
        let gate = format!("base_model.model.{GATE}");
        let open_err = |tag: &str, extra: &[String]| {
            let mut names = vec![a.clone(), b.clone()];
            names.extend_from_slice(extra);
            let tensors: Vec<(&str, &str, &[usize], Vec<u8>)> =
                names.iter().map(|n| (n.as_str(), "F32", &[2usize, 2][..], f32s(&[0.0; 4]))).collect();
            match TempAdapter::new(tag, &tensors).open() {
                Ok(_) => panic!("{extra:?} was accepted"),
                Err(e) => e.to_string(),
            }
        };

        let duplicates = [
            vec![format!("{gate}.weight"), format!("{gate}.modules_to_save.weight")],
            vec![format!("{gate}.modules_to_save.weight"), format!("{gate}.modules_to_save.default.weight")],
            // The multimodal and text-only prefixes name the same layer.
            vec![format!("{gate}.weight"), "model.layers.0.mlp.gate.weight".into()],
            vec![format!("{Q_PROJ}.lora_A.default.weight")],
            pair("model.layers.0.self_attn.q_proj").to_vec(),
            // A pair and a whole replacement for the same module.
            vec![format!("{Q_PROJ}.weight")],
            // Inkling-2 checkpoint and HF spellings of the same projection.
            [pair("model.llm.layers.3.attn.wq_du"), pair("model.language_model.layers.3.self_attn.q_proj.linear")].concat(),
        ];
        for (i, extra) in duplicates.iter().enumerate() {
            let err = open_err(&format!("dup{i}"), extra);
            assert!(err.contains("both target module"), "{extra:?}: {err}");
        }

        let strays = [
            format!("{gate}.original_module.weight"),
            format!("{gate}.modules_to_save.other.weight"),
            format!("{gate}.modules_to_save.bias"),
            format!("{gate}.bias"),
            format!("{Q_PROJ}.base_layer.weight"),
            format!("{Q_PROJ}.lora_A.other.weight"),
            format!("{Q_PROJ}.lora_magnitude_vector.weight"),
            format!("{Q_PROJ}.lora_magnitude_vector"),
            "base_model.model.model.embed_tokens.lora_embedding_A".to_string(),
        ];
        for (i, stray) in strays.iter().enumerate() {
            let err = open_err(&format!("stray{i}"), std::slice::from_ref(stray));
            assert!(err.contains("unrecognized tensor") && err.contains(stray), "{stray}: {err}");
        }
    }

    #[test]
    fn unmatched_keys_and_digests_cover_full_overrides() {
        let [a, b] = [format!("{Q_PROJ}.lora_A.weight"), format!("{Q_PROJ}.lora_B.weight")];
        let make = |tag: &str, module: Option<&str>, shape: &[usize]| {
            let name = module.map(|m| format!("{m}.weight"));
            let mut tensors: Vec<(&str, &str, &[usize], Vec<u8>)> =
                vec![(&a, "F32", &[2, 2], f32s(&[0.0; 4])), (&b, "F32", &[2, 2], f32s(&[0.0; 4]))];
            if let Some(name) = &name {
                tensors.push((name, "F32", shape, f32s(&vec![0.0; shape.iter().product()])));
            }
            TempAdapter::new(tag, &tensors)
        };
        let dirs = [
            make("dig_none", None, &[]),
            make("dig_gate", Some(GATE), &[4, 2]),
            make("dig_shape", Some(GATE), &[2, 4]),
            make("dig_layer", Some("model.language_model.layers.1.mlp.gate"), &[4, 2]),
        ];
        let adapters: Vec<_> = dirs.iter().map(|d| d.open().unwrap()).collect();
        for (i, x) in adapters.iter().enumerate() {
            for y in &adapters[..i] {
                assert_ne!(x.cfg_digest, y.cfg_digest);
                assert_ne!(x.full_digest(), y.full_digest());
                assert_ne!(x.content_digest(), y.content_digest());
                assert_ne!(x.meta_digest().unwrap(), y.meta_digest().unwrap());
            }
        }
        // Without overrides the config digest is still the plain hash of the config text.
        assert_eq!(adapters[0].full_digest(), 0);
        assert_eq!(adapters[0].cfg_digest, fast_digest_bytes(0xcbf2_9ce4_8422_2325, br#"{"r":2,"lora_alpha":4}"#));

        let q = adapters[1].find_for_weight("model.layers.0.self_attn.q_proj.weight").unwrap().module_key.clone();
        let g = adapters[1].find_full_for_weight(GATE).unwrap().module_key.clone();
        let unmatched = |keys: &[&String]| {
            adapters[1].unmatched_keys(&keys.iter().map(|k| (*k).clone()).collect())
        };
        assert_eq!(unmatched(&[]), [g.clone(), q.clone()]);
        assert_eq!(unmatched(&[&q]), [g.clone()]);
        assert_eq!(unmatched(&[&g]), [q.clone()]);
        assert!(unmatched(&[&q, &g]).is_empty());
    }

    #[test]
    fn open_qwen38_27b_pi_adapter_if_present() {
        let root = Path::new("/home/riels/models/Qwen3.8-27B-pi-adapted");
        if !root.join("adapter_config.json").is_file() {
            return;
        }
        let adapter = PeftLoraAdapter::open(root).expect("open Qwen3.8-27B Pi LoRA");
        assert_eq!(adapter.len(), 256);
        assert_eq!(adapter.default_rank, 32);
        assert!((adapter.default_alpha - 64.0).abs() < 1e-6);

        let mut matched = HashSet::new();
        for l in 0..64 {
            for (proj, n, k) in [
                ("mlp.gate_proj", 17_408usize, 5_120usize),
                ("mlp.up_proj", 17_408, 5_120),
                ("mlp.down_proj", 5_120, 17_408),
            ] {
                let wname = format!("model.language_model.layers.{l}.{proj}.weight");
                let pair = adapter
                    .find_for_weight(&wname)
                    .unwrap_or_else(|| panic!("missing LoRA match for {wname}"));
                assert_eq!((pair.out_features, pair.in_features, pair.rank), (n, k, 32));
                assert!((pair.scale - 2.0).abs() < 1e-6);
                matched.insert(pair.module_key.clone());
            }
            if (l + 1) % 4 == 0 {
                for (proj, n, k) in [
                    ("self_attn.q_proj", 12_288usize, 5_120usize),
                    ("self_attn.k_proj", 1_024, 5_120),
                    ("self_attn.v_proj", 1_024, 5_120),
                    ("self_attn.o_proj", 5_120, 6_144),
                ] {
                    let wname = format!("model.language_model.layers.{l}.{proj}.weight");
                    let pair = adapter
                        .find_for_weight(&wname)
                        .unwrap_or_else(|| panic!("missing LoRA match for {wname}"));
                    assert_eq!((pair.out_features, pair.in_features, pair.rank), (n, k, 32));
                    assert!((pair.scale - 2.0).abs() < 1e-6);
                    matched.insert(pair.module_key.clone());
                }
            }
        }
        assert!(adapter.unmatched_keys(&matched).is_empty());
    }

    #[test]
    fn open_inkling2_pi_adapter_if_present() {
        let root = Path::new("/home/riels/models/Inkling-2-Mini-pi-adapted");
        if !root.join("adapter_config.json").is_file() {
            return;
        }
        let adapter = PeftLoraAdapter::open(root).expect("open root Inkling-2-Mini Pi LoRA");
        assert_eq!(adapter.len(), 96);
        assert_eq!(adapter.default_rank, 32);
        assert!((adapter.default_alpha - 64.0).abs() < 1e-6);

        let mut matched = HashSet::new();
        for l in 0..24 {
            for (proj, n, k) in [
                ("wq_du", 3072usize, 2304usize),
                ("wk_dv", 1024, 2304),
                ("wv_dv", 1024, 2304),
                ("wo_ud", 2304, 3072),
            ] {
                let wname = format!("model.llm.layers.{l}.attn.{proj}.weight");
                let pair = adapter
                    .find_for_weight(&wname)
                    .unwrap_or_else(|| panic!("missing LoRA match for {wname}"));
                assert_eq!(pair.rank, 32);
                assert!((pair.scale - 2.0).abs() < 1e-6);
                assert_eq!(pair.out_features, n);
                assert_eq!(pair.in_features, k);
                matched.insert(pair.module_key.clone());
            }
        }
        assert!(adapter.unmatched_keys(&matched).is_empty());

        // Also verify `vllm/` subdir opens cleanly and has identical weights on layer 0 wq_du!
        let vllm_dir = root.join("vllm");
        if vllm_dir.join("adapter_config.json").is_file() {
            let vadapter = PeftLoraAdapter::open(&vllm_dir).expect("open vllm Inkling-2-Mini Pi LoRA");
            assert_eq!(vadapter.len(), 96);
            let p_root = adapter.find_for_weight("model.llm.layers.0.attn.wq_du.weight").unwrap();
            let p_vllm = vadapter.find_for_weight("model.llm.layers.0.attn.wq_du.weight").unwrap();
            let (ar, br) = adapter.read_ab_f32(p_root).unwrap();
            let (av, bv) = vadapter.read_ab_f32(p_vllm).unwrap();
            assert_eq!(ar, av);
            assert_eq!(br, bv);
        }
    }
}
