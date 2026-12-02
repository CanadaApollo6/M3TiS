//! Zero-dependency PEFT LoRA adapter reader & module-name matcher for load-time weight fusion.
//!
//! Reads `adapter_config.json` + `adapter_model.safetensors` (supporting both root HuggingFace
//! PEFT directories and `vllm/` subdirectories), resolves canonical checkpoint aliases (e.g.
//! `language_model.layers.N.self_attn.q_proj.linear` <-> `llm.layers.N.attn.wq_du`), and yields
//! FP32 `(lora_A [r, K], lora_B [N, r], scale)` tensors for in-place GPU fusion before quantization.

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

pub struct PeftLoraAdapter {
    pub dir: PathBuf,
    pub default_rank: usize,
    pub default_alpha: f32,
    pub use_rslora: bool,
    pub fan_in_fan_out: bool,
    cfg_digest: u64,
    index: SafetensorsIndex,
    pairs: HashMap<String, LoraPair>,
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
        let cfg_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, cfg_text.as_bytes());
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
        for name in index.tensors.keys() {
            if let Some(mod_key) = strip_lora_suffix(name, "lora_A") {
                a_map.insert(mod_key, name.clone());
            } else if let Some(mod_key) = strip_lora_suffix(name, "lora_B") {
                b_map.insert(mod_key, name.clone());
            }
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
        let stem = base_weight_name
            .strip_suffix(".weight")
            .unwrap_or(base_weight_name);
        if let Some(p) = self.pairs.get(stem) {
            return Some(p);
        }
        for cand in canonical_aliases(stem) {
            if let Some(p) = self.pairs.get(&cand) {
                return Some(p);
            }
        }
        None
    }

    /// Read `(lora_A [r, K], lora_B [N, r])` as contiguous FP32 vectors.
    pub fn read_ab_f32(&self, pair: &LoraPair) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let a = read_tensor_f32(&self.index, &pair.a_tensor)?;
        let b = read_tensor_f32(&self.index, &pair.b_tensor)?;
        Ok((a, b))
    }

    /// Return module keys in this adapter that were NOT present in `applied`.
    pub fn unmatched_keys(&self, applied: &HashSet<String>) -> Vec<String> {
        let mut out: Vec<String> = self
            .pairs
            .keys()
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

fn strip_lora_suffix(name: &str, kind: &str) -> Option<String> {
    let mut s = name;
    while let Some(rest) = s.strip_prefix("base_model.model.") {
        s = rest;
    }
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

fn canonical_aliases(stem: &str) -> Vec<String> {
    let mut cands = Vec::new();

    // Inkling-2 checkpoint (`model.llm.layers.N.attn.w*`) <-> HF PEFT (`model.language_model.layers.N.self_attn.*_proj.linear`)
    if let Some(rest) = stem.strip_prefix("model.llm.") {
        cands.push(format!("model.language_model.{rest}"));
        cands.push(format!("model.{rest}"));
        for (ckpt_sub, hf_sub) in [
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
        ] {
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
    let raw = index.read_vec(name)?;
    match loc.dtype.as_str() {
        "F32" => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        "BF16" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                let u16v = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u16v as u32) << 16));
            }
            Ok(out)
        }
        "F16" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                let h = u16::from_le_bytes([c[0], c[1]]);
                out.push(f16_to_f32(h));
            }
            Ok(out)
        }
        other => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported LoRA tensor dtype '{other}' for {name}"),
        )),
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
