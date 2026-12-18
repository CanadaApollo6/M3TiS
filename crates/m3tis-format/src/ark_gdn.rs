//! Zero-dependency Block-Exit Ark-GDN side-adapter reader (`adapter_config.json` +
//! `ark_gdn_adapter.safetensors`).
//!
//! Validates `m3tis_adapter_version` (`1` legacy tanh, `2` V3/V4 z-score/h_nov/readers, or `3` V5
//! MLP router / lag-1 Bayesian prior / block carry / Householder GDN) and
//! `adapter_type == "block_exit_ark_gdn"`, parses architectural geometry and block-exit routing
//! parameters, and reads per-layer adapter tensors into contiguous BF16 / F32 host buffers.

use crate::exl3_ref::f32_to_bf16;
use crate::json::{parse_json, JsonVal};
use crate::safetensors::SafetensorsIndex;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const ARK_GDN_ADAPTER_TYPE: &str = "block_exit_ark_gdn";
pub const ARK_GDN_ADAPTER_VERSION: i64 = 1;
pub const ARK_GDN_ADAPTER_MAX_VERSION: i64 = 3;

#[derive(Debug, Clone)]
pub struct ArkGdnAdapterConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub embed_scale: f32,
    pub attn_scale: Option<f32>,
    pub mlp_activation: String,
    pub use_post_norms: bool,
    pub rope_linear_factor: f32,
    pub rope_local_theta: Option<f32>,
    pub rotary_dim: Option<usize>,
    pub attn_output_gate: bool,
    pub hc_count: usize,
    pub layer_types: Option<Vec<String>>,
    pub layer_sliding_windows: Option<Vec<Option<usize>>>,
    /// Full-attention layer indices kept as uncompressed full-softmax Reader layers (`arXiv:2611.32063`).
    pub keep_reader_layers: Vec<usize>,
    /// Whether adapted layers include an Integral DeltaNet slow EMA state (`arXiv:2611.32063`).
    pub use_integral_state: bool,
    /// Optional subset of adapted layer indices using Integral DeltaNet (empty => all adapted layers when `use_integral_state`).
    pub integral_layers: Vec<usize>,
    pub sink_tokens: usize,
    pub local_window: usize,
    pub block_span: usize,
    pub target_global_kv_budget: f32,
    pub default_router_threshold: f32,
    pub router_sem_zscore: bool,
    pub router_sem_scale: f32,
    pub router_hnov_scale: f32,
    /// V5 residual 2-layer SiLU bottleneck MLP rank for block-exit router (`0` disables MLP).
    pub router_mlp_rank: usize,
    /// V5 lag-1 Bayesian prior pseudo-observation count for block z-score (`0.0` uses legacy inclusive z-score).
    pub router_prior_count: f32,
    /// V5 causal 2-token boundary straddle carry weight (`0.0` disables cross-block carry).
    pub router_block_carry: f32,
    /// V5 Householder negative-eigenvalue GDN (`beta in (0, 2)` via `2 * sigmoid(b_proj(x))`).
    pub allow_neg_eigval: bool,
    pub gdn_q_lora_rank: usize,
    pub gdn_k_lora_rank: usize,
    pub gdn_v_lora_rank: usize,
    pub kv_block_size: usize,
    pub base_model_id: Option<String>,
}

impl ArkGdnAdapterConfig {
    #[inline]
    pub fn num_kv_groups(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    #[inline]
    pub fn win_obs_window(&self) -> usize {
        self.local_window - self.block_span
    }

    #[inline]
    pub fn win_min_d(&self) -> usize {
        4usize.min(self.win_obs_window().saturating_sub(1).max(1))
    }

    #[inline]
    pub fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        self.layer_sliding_windows
            .as_ref()
            .and_then(|v| v.get(layer_idx).copied().flatten())
    }

    #[inline]
    pub fn effective_rotary_dim(&self) -> usize {
        self.rotary_dim.unwrap_or(self.head_dim)
    }

    #[inline]
    pub fn is_layer_native_recurrent(&self, layer_idx: usize) -> bool {
        self.layer_types
            .as_ref()
            .and_then(|v| v.get(layer_idx))
            .map(|s| s == "linear_attention")
            .unwrap_or(false)
    }

    #[inline]
    pub fn is_layer_kept_reader(&self, layer_idx: usize) -> bool {
        self.keep_reader_layers.binary_search(&layer_idx).is_ok()
    }

    #[inline]
    pub fn is_layer_adapted(&self, layer_idx: usize) -> bool {
        layer_idx < self.num_hidden_layers
            && self.layer_sliding_window(layer_idx).is_none()
            && self
                .layer_types
                .as_ref()
                .and_then(|v| v.get(layer_idx))
                .map(|s| s == "full_attention")
                .unwrap_or(true)
            && !self.is_layer_kept_reader(layer_idx)
    }

    #[inline]
    pub fn layer_uses_integral_state(&self, layer_idx: usize) -> bool {
        self.use_integral_state
            && self.is_layer_adapted(layer_idx)
            && (self.integral_layers.is_empty()
                || self.integral_layers.binary_search(&layer_idx).is_ok())
    }

    pub fn adapted_layer_count(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&l| self.is_layer_adapted(l))
            .count()
    }

    pub fn parse_json_str(text: &str) -> io::Result<Self> {
        let cfg = parse_json(text.as_bytes()).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid adapter_config.json: {e}"),
            )
        })?;

        let adapter_type = cfg.get_str("adapter_type").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "adapter_config.json missing string field `adapter_type`",
            )
        })?;
        if adapter_type != ARK_GDN_ADAPTER_TYPE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported adapter_type '{adapter_type}' (expected '{ARK_GDN_ADAPTER_TYPE}')"
                ),
            ));
        }

        let version = cfg.get_i64("m3tis_adapter_version").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "adapter_config.json missing integer field `m3tis_adapter_version`",
            )
        })?;
        if !(ARK_GDN_ADAPTER_VERSION..=ARK_GDN_ADAPTER_MAX_VERSION).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "unsupported m3tis_adapter_version {version} (expected {ARK_GDN_ADAPTER_VERSION}..={ARK_GDN_ADAPTER_MAX_VERSION})"
                ),
            ));
        }

        let req_usize = |key: &str| -> io::Result<usize> {
            let v = cfg.get_i64(key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("adapter_config.json missing integer field `{key}`"),
                )
            })?;
            if v <= 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("adapter_config.json field `{key}` must be > 0, got {v}"),
                ));
            }
            Ok(v as usize)
        };

        let vocab_size = req_usize("vocab_size")?;
        let hidden_size = req_usize("hidden_size")?;
        let intermediate_size = req_usize("intermediate_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let num_heads = req_usize("num_heads")?;
        let num_kv_heads = req_usize("num_kv_heads")?;
        let head_dim = req_usize("head_dim")?;
        if num_heads % num_kv_heads != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads})"),
            ));
        }

        let sink_tokens = cfg.get_i64("sink_tokens").unwrap_or(4);
        if sink_tokens < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("sink_tokens must be >= 0, got {sink_tokens}"),
            ));
        }
        let sink_tokens = sink_tokens as usize;
        let local_window = req_usize("local_window")?;
        let block_span = req_usize("block_span")?;
        if local_window <= block_span {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "local_window ({local_window}) must exceed block_span ({block_span})"
                ),
            ));
        }

        let rotary_dim = match cfg.get("rotary_dim") {
            None | Some(JsonVal::Null) => None,
            Some(v) => {
                let r = v.as_i64().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid rotary_dim")
                })?;
                if r <= 0 || (r as usize) > head_dim || (r % 2 != 0) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("rotary_dim ({r}) must be an even integer in (0, head_dim={head_dim}]"),
                    ));
                }
                Some(r as usize)
            }
        };
        let attn_output_gate = cfg.get_bool("attn_output_gate").unwrap_or(false);
        let hc_count = match cfg.get("hc_count") {
            None | Some(JsonVal::Null) => 1usize,
            Some(JsonVal::Num(f))
                if f.is_finite() && f.fract() == 0.0 && *f >= 1.0 && *f <= (i64::MAX as f64) =>
            {
                *f as usize
            }
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("hc_count must be a positive integer >= 1, got {other:?}"),
                ));
            }
        };
        let layer_types = match cfg.get("layer_types") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Arr(arr)) => {
                if arr.len() != num_hidden_layers {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer_types length ({}) != num_hidden_layers ({num_hidden_layers})",
                            arr.len()
                        ),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                let mut has_full = false;
                for item in arr {
                    match item {
                        JsonVal::Str(s)
                            if matches!(
                                s.as_str(),
                                "full_attention" | "sliding_attention" | "linear_attention"
                            ) =>
                        {
                            if s == "full_attention" {
                                has_full = true;
                            }
                            out.push(s.clone());
                        }
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid entry in layer_types",
                            ));
                        }
                    }
                }
                if !has_full {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "layer_types must include at least one 'full_attention' layer",
                    ));
                }
                Some(out)
            }
            Some(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "layer_types must be null or array",
                ));
            }
        };

        let layer_sliding_windows = match cfg.get("layer_sliding_windows") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Arr(arr)) => {
                if arr.len() != num_hidden_layers {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer_sliding_windows length ({}) != num_hidden_layers ({num_hidden_layers})",
                            arr.len()
                        ),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        JsonVal::Null => out.push(None),
                        JsonVal::Num(n) if *n > 0.0 => out.push(Some(*n as usize)),
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid entry in layer_sliding_windows",
                            ));
                        }
                    }
                }
                Some(out)
            }
            Some(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "layer_sliding_windows must be null or array",
                ));
            }
        };

        let parse_layer_index_list = |key: &str| -> io::Result<Vec<usize>> {
            match cfg.get(key) {
                None => Ok(Vec::new()),
                Some(JsonVal::Arr(arr)) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        match item {
                            JsonVal::Num(f)
                                if f.is_finite()
                                    && f.fract() == 0.0
                                    && *f >= 0.0
                                    && *f < (num_hidden_layers as f64) =>
                            {
                                out.push(*f as usize);
                            }
                            other => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!(
                                        "{key} entry {other:?} must be an integer in [0, {num_hidden_layers})"
                                    ),
                                ));
                            }
                        }
                    }
                    out.sort_unstable();
                    out.dedup();
                    Ok(out)
                }
                Some(other) => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{key} must be an array of layer indices, got {other:?}"),
                )),
            }
        };

        let keep_reader_layers = parse_layer_index_list("keep_reader_layers")?;
        let use_integral_state = match cfg.get("use_integral_state") {
            None => false,
            Some(JsonVal::Bool(b)) => *b,
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("use_integral_state must be a boolean, got {other:?}"),
                ));
            }
        };
        let integral_layers = parse_layer_index_list("integral_layers")?;

        if !use_integral_state && !integral_layers.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "integral_layers must be empty when use_integral_state is false",
            ));
        }

        let check_full_target = |idx: usize, field: &str| -> io::Result<()> {
            if let Some(lt) = layer_types.as_deref().and_then(|v| v.get(idx))
                && lt != "full_attention"
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{field}[{idx}] must target a full_attention layer, got '{lt}'"),
                ));
            }
            if layer_sliding_windows
                .as_deref()
                .and_then(|v| v.get(idx).copied().flatten())
                .is_some()
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{field}[{idx}] cannot target a sliding_window layer"),
                ));
            }
            Ok(())
        };

        for &idx in &keep_reader_layers {
            check_full_target(idx, "keep_reader_layers")?;
        }
        for &idx in &integral_layers {
            if keep_reader_layers.binary_search(&idx).is_ok() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("integral_layers[{idx}] overlaps keep_reader_layers"),
                ));
            }
            check_full_target(idx, "integral_layers")?;
        }

        let adapted_count = (0..num_hidden_layers)
            .filter(|&l| {
                keep_reader_layers.binary_search(&l).is_err()
                    && layer_sliding_windows
                        .as_deref()
                        .and_then(|v| v.get(l).copied().flatten())
                        .is_none()
                    && layer_types
                        .as_deref()
                        .and_then(|v| v.get(l))
                        .map(|s| s == "full_attention")
                        .unwrap_or(true)
            })
            .count();
        if adapted_count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "keep_reader_layers leaves zero adapted full_attention layers",
            ));
        }

        let attn_scale = match cfg.get("attn_scale") {
            None | Some(JsonVal::Null) => None,
            Some(v) => Some(v.as_f64().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid attn_scale")
            })? as f32),
        };
        let rope_local_theta = match cfg.get("rope_local_theta") {
            None | Some(JsonVal::Null) => None,
            Some(v) => Some(v.as_f64().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid rope_local_theta")
            })? as f32),
        };

        let (router_sem_zscore, default_sem_scale) = match cfg.get("router_sem_mode") {
            None | Some(JsonVal::Null) => (false, 0.4),
            Some(JsonVal::Str(s)) if s == "zscore" => (true, 0.6),
            Some(JsonVal::Str(s)) if s == "tanh" => (false, 0.6),
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported router_sem_mode {other:?} (expected 'zscore' or 'tanh')"
                    ),
                ));
            }
        };
        let router_sem_scale = cfg
            .get_f64("router_sem_scale")
            .unwrap_or(default_sem_scale) as f32;
        if !router_sem_scale.is_finite() || router_sem_scale < 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("router_sem_scale must be finite and >= 0, got {router_sem_scale}"),
            ));
        }
        let router_hnov_scale = match cfg.get("router_sem_mode") {
            None | Some(JsonVal::Null) => 0.0f32,
            _ => cfg.get_f64("router_hnov_scale").unwrap_or(0.0) as f32,
        };
        if !router_hnov_scale.is_finite() || router_hnov_scale < 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("router_hnov_scale must be finite and >= 0, got {router_hnov_scale}"),
            ));
        }

        let router_mlp_rank = match cfg.get("router_mlp_rank") {
            None | Some(JsonVal::Null) => 0usize,
            Some(JsonVal::Num(f))
                if f.is_finite() && f.fract() == 0.0 && *f >= 0.0 && *f <= (i64::MAX as f64) =>
            {
                *f as usize
            }
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("router_mlp_rank must be a non-negative integer, got {other:?}"),
                ));
            }
        };
        let router_prior_count = match cfg.get("router_prior_count") {
            None | Some(JsonVal::Null) => 0.0f32,
            Some(JsonVal::Num(f)) if f.is_finite() && *f >= 0.0 => {
                let v = *f as f32;
                if !v.is_finite() || (*f > 0.0 && v == 0.0) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("router_prior_count ({f}) overflows or underflows f32"),
                    ));
                }
                v
            }
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("router_prior_count must be finite and >= 0, got {other:?}"),
                ));
            }
        };
        let router_block_carry = match cfg.get("router_block_carry") {
            None | Some(JsonVal::Null) => 0.0f32,
            Some(JsonVal::Num(f)) if f.is_finite() && *f >= 0.0 => {
                let v = *f as f32;
                if !v.is_finite() || (*f > 0.0 && v == 0.0) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("router_block_carry ({f}) overflows or underflows f32"),
                    ));
                }
                v
            }
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("router_block_carry must be finite and >= 0, got {other:?}"),
                ));
            }
        };
        let allow_neg_eigval = match cfg.get("allow_neg_eigval") {
            None | Some(JsonVal::Null) => false,
            Some(JsonVal::Bool(b)) => *b,
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("allow_neg_eigval must be a boolean, got {other:?}"),
                ));
            }
        };
        if version < 3
            && (router_mlp_rank > 0
                || router_prior_count > 0.0
                || router_block_carry > 0.0
                || allow_neg_eigval)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "V5 features (router_mlp_rank={router_mlp_rank}, router_prior_count={router_prior_count}, router_block_carry={router_block_carry}, allow_neg_eigval={allow_neg_eigval}) require m3tis_adapter_version >= 3, got {version}"
                ),
            ));
        }

        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_position_embeddings: cfg
                .get_i64("max_position_embeddings")
                .unwrap_or(32_768)
                .max(1) as usize,
            rope_theta: cfg.get_f64("rope_theta").unwrap_or(1_000_000.0) as f32,
            rms_norm_eps: cfg.get_f64("rms_norm_eps").unwrap_or(1e-6) as f32,
            tie_word_embeddings: cfg.get_bool("tie_word_embeddings").unwrap_or(true),
            qkv_bias: cfg.get_bool("qkv_bias").unwrap_or(false),
            qk_norm: cfg.get_bool("qk_norm").unwrap_or(true),
            embed_scale: cfg.get_f64("embed_scale").unwrap_or(1.0) as f32,
            attn_scale,
            mlp_activation: cfg
                .get_str("mlp_activation")
                .unwrap_or("silu")
                .to_string(),
            use_post_norms: cfg.get_bool("use_post_norms").unwrap_or(false),
            rope_linear_factor: cfg.get_f64("rope_linear_factor").unwrap_or(1.0) as f32,
            rope_local_theta,
            rotary_dim,
            attn_output_gate,
            hc_count,
            layer_types,
            layer_sliding_windows,
            keep_reader_layers,
            use_integral_state,
            integral_layers,
            sink_tokens,
            local_window,
            block_span,
            target_global_kv_budget: cfg
                .get_f64("target_global_kv_budget")
                .unwrap_or(0.10) as f32,
            default_router_threshold: cfg
                .get_f64("default_router_threshold")
                .unwrap_or(1.25) as f32,
            router_sem_zscore,
            router_sem_scale,
            router_hnov_scale,
            router_mlp_rank,
            router_prior_count,
            router_block_carry,
            allow_neg_eigval,
            gdn_q_lora_rank: req_usize("gdn_q_lora_rank")?,
            gdn_k_lora_rank: req_usize("gdn_k_lora_rank")?,
            gdn_v_lora_rank: req_usize("gdn_v_lora_rank")?,
            kv_block_size: cfg.get_i64("kv_block_size").unwrap_or(32).max(1) as usize,
            base_model_id: cfg.get_str("base_model_id").map(ToString::to_string),
        })
    }

    fn validate_keep_reader_layers_invariant(&self, num_layers: usize) -> io::Result<()> {
        if !self.keep_reader_layers.windows(2).all(|w| w[0] < w[1]) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Ark-GDN adapter keep_reader_layers must be strictly sorted and unique",
            ));
        }
        if let Some(&last) = self.keep_reader_layers.last()
            && last >= num_layers
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Ark-GDN adapter keep_reader_layers index {last} out of bounds for {num_layers} layers"
                ),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_against_qwen35_model(
        &self,
        num_layers: usize,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        full_attn_mask: &[bool],
    ) -> io::Result<()> {
        self.validate_keep_reader_layers_invariant(num_layers)?;
        let check = |name: &str, got: usize, want: usize| -> io::Result<()> {
            if got != want {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Ark-GDN adapter {name} mismatch: adapter={got}, base model={want}"),
                ))
            } else {
                Ok(())
            }
        };
        check("num_hidden_layers", self.num_hidden_layers, num_layers)?;
        check("hidden_size", self.hidden_size, hidden_size)?;
        check("num_heads", self.num_heads, num_heads)?;
        check("num_kv_heads", self.num_kv_heads, num_kv_heads)?;
        check("head_dim", self.head_dim, head_dim)?;
        check("rotary_dim", self.effective_rotary_dim(), rotary_dim)?;
        check("hc_count", self.hc_count, 1)?;
        if !self.qk_norm {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen3.5 Ark-GDN adapter must have qk_norm=true",
            ));
        }
        if !self.attn_output_gate {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen3.5 Ark-GDN adapter must have attn_output_gate=true",
            ));
        }
        if self.layer_sliding_windows.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen3.5 Ark-GDN adapter must not specify layer_sliding_windows",
            ));
        }
        if full_attn_mask.len() != num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "full_attn_mask length mismatch",
            ));
        }
        for (l, &want_full) in full_attn_mask.iter().enumerate() {
            let want_kind = if want_full {
                "full_attention"
            } else {
                "linear_attention"
            };
            let declared_kind = self
                .layer_types
                .as_deref()
                .and_then(|v| v.get(l))
                .map(String::as_str)
                .unwrap_or("full_attention");
            if declared_kind != want_kind {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Ark-GDN adapter layer {l} type '{declared_kind}' does not match Qwen3.5 expected '{want_kind}'"
                    ),
                ));
            }
            let is_full_role = self.is_layer_adapted(l) || self.is_layer_kept_reader(l);
            if is_full_role != want_full {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Ark-GDN adapter layer {l} adapted={} kept_reader={} does not match Qwen3.5 full_attention={want_full}",
                        self.is_layer_adapted(l),
                        self.is_layer_kept_reader(l),
                    ),
                ));
            }
        }
        if self.adapted_layer_count() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Ark-GDN adapter has zero adapted full_attention layers for Qwen3.5 after excluding keep_reader_layers",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_against_qwen4_model(
        &self,
        num_layers: usize,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        vocab_size: usize,
        hc_count: usize,
        full_attn_mask: &[bool],
    ) -> io::Result<()> {
        self.validate_keep_reader_layers_invariant(num_layers)?;
        let check = |name: &str, got: usize, want: usize| -> io::Result<()> {
            if got != want {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Ark-GDN adapter {name} mismatch: adapter={got}, base model={want}"),
                ))
            } else {
                Ok(())
            }
        };
        check("num_hidden_layers", self.num_hidden_layers, num_layers)?;
        check("hidden_size", self.hidden_size, hidden_size)?;
        check("num_heads", self.num_heads, num_heads)?;
        check("num_kv_heads", self.num_kv_heads, num_kv_heads)?;
        check("head_dim", self.head_dim, head_dim)?;
        check("rotary_dim", self.effective_rotary_dim(), rotary_dim)?;
        check("vocab_size", self.vocab_size, vocab_size)?;
        check("hc_count", self.hc_count, hc_count)?;
        if !self.qk_norm {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen4 Ark-GDN adapter must have qk_norm=true",
            ));
        }
        if !self.attn_output_gate {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen4 Ark-GDN adapter must have attn_output_gate=true",
            ));
        }
        if self.layer_sliding_windows.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen4 Ark-GDN adapter must not specify layer_sliding_windows",
            ));
        }
        if full_attn_mask.len() != num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "full_attn_mask length mismatch",
            ));
        }
        for (l, &want_full) in full_attn_mask.iter().enumerate() {
            let want_kind = if want_full {
                "full_attention"
            } else {
                "linear_attention"
            };
            let declared_kind = self
                .layer_types
                .as_deref()
                .and_then(|v| v.get(l))
                .map(String::as_str)
                .unwrap_or("full_attention");
            if declared_kind != want_kind {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Ark-GDN adapter layer {l} type '{declared_kind}' does not match Qwen4 expected '{want_kind}'"
                    ),
                ));
            }
            let is_full_role = self.is_layer_adapted(l) || self.is_layer_kept_reader(l);
            if is_full_role != want_full {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Ark-GDN adapter layer {l} adapted={} kept_reader={} does not match Qwen4 full_attention={want_full}",
                        self.is_layer_adapted(l),
                        self.is_layer_kept_reader(l),
                    ),
                ));
            }
        }
        if self.adapted_layer_count() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Ark-GDN adapter has zero adapted full_attention layers for Qwen4 after excluding keep_reader_layers",
            ));
        }
        Ok(())
    }
}

/// Host-staged tensors for one adapted Block-Exit Ark-GDN layer, ready for GPU upload.
#[derive(Debug, Clone)]
pub struct ArkGdnLayerTensors {
    pub q_rec_lora_a_bf16: Vec<u16>,      // [r_q, H]
    pub q_rec_lora_b_t_bf16: Vec<u16>,    // [r_q, H_q * D] transposed for coalesced CUDA reads
    pub k_rec_lora_a_bf16: Vec<u16>,      // [r_k, H]
    pub k_rec_lora_b_t_bf16: Vec<u16>,    // [r_k, H_kv * D] transposed
    pub v_rec_lora_a_bf16: Vec<u16>,      // [r_v, H]
    pub v_rec_lora_b_t_bf16: Vec<u16>,    // [r_v, H_kv * D] transposed
    pub q_norm_rec_bf16: Option<Vec<u16>>, // [D]
    pub k_norm_rec_bf16: Option<Vec<u16>>, // [D]
    pub a_proj_bf16: Vec<u16>,            // [H_kv, H]
    pub a_log_f32: Vec<f32>,              // [H_kv]
    pub dt_bias_f32: Vec<f32>,            // [H_kv]
    pub b_proj_bf16: Vec<u16>,            // [H_kv, H]
    pub b_proj_bias_f32: Vec<f32>,        // [H_kv]
    pub gdn_scale_f32: Vec<f32>,          // [H_q * D]
    pub router_proj_bf16: Vec<u16>,       // [H_kv, H]
    pub router_proj_bias_f32: Vec<f32>,   // [H_kv]
    pub router_mlp_a_bf16: Option<Vec<u16>>, // [r_r, H] when router_mlp_rank > 0
    pub router_mlp_b_bf16: Option<Vec<u16>>, // [H_kv, r_r] when router_mlp_rank > 0
    pub router_blk_prior_mean_f32: Option<Vec<f32>>, // [H_kv] when router_prior_count > 0
    pub router_blk_prior_std_f32: Option<Vec<f32>>,  // [H_kv] when router_prior_count > 0
    pub router_stat_weights_f32: Vec<f32>, // [H_kv * 3]
    pub router_threshold_f32: Vec<f32>,   // [H_kv]
    pub mass_proj_bf16: Vec<u16>,         // [H_q, H]
    pub mass_proj_bias_f32: Vec<f32>,     // [H_q]
    pub raw_mass_scale_f32: Vec<f32>,     // [H_q]
}

pub struct ArkGdnAdapter {
    pub dir: PathBuf,
    pub config: ArkGdnAdapterConfig,
    index: SafetensorsIndex,
}

impl ArkGdnAdapter {
    pub fn open(dir: &Path) -> io::Result<Self> {
        let cfg_path = dir.join("adapter_config.json");
        let weights_path = dir.join("ark_gdn_adapter.safetensors");
        if !cfg_path.is_file() || !weights_path.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "Block-Exit Ark-GDN files (adapter_config.json + ark_gdn_adapter.safetensors) not found in {}",
                    dir.display()
                ),
            ));
        }
        let cfg_text = fs::read_to_string(&cfg_path)?;
        let config = ArkGdnAdapterConfig::parse_json_str(&cfg_text)?;
        let index = SafetensorsIndex::open_file(&weights_path)?;
        validate_adapter_tensor_inventory(&config, &index)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }

    pub fn validate_against_model(
        &self,
        num_layers: usize,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        qk_norm: bool,
    ) -> io::Result<()> {
        let c = &self.config;
        let check = |name: &str, got: usize, want: usize| -> io::Result<()> {
            if got != want {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Ark-GDN adapter {name} mismatch: adapter={got}, base model={want}"),
                ))
            } else {
                Ok(())
            }
        };
        check("num_hidden_layers", c.num_hidden_layers, num_layers)?;
        check("hidden_size", c.hidden_size, hidden_size)?;
        check("num_heads", c.num_heads, num_heads)?;
        check("num_kv_heads", c.num_kv_heads, num_kv_heads)?;
        check("head_dim", c.head_dim, head_dim)?;
        if c.qk_norm != qk_norm {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Ark-GDN adapter qk_norm mismatch: adapter={}, base model={qk_norm}",
                    c.qk_norm
                ),
            ));
        }
        if c.attn_output_gate || c.rotary_dim.is_some() || c.layer_types.is_some() || c.hc_count != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Ark-GDN adapter requires Qwen3.5/Qwen4 hybrid gated partial-RoPE engine",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_against_qwen35_model(
        &self,
        num_layers: usize,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        full_attn_mask: &[bool],
    ) -> io::Result<()> {
        self.config.validate_against_qwen35_model(
            num_layers,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            full_attn_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_against_qwen4_model(
        &self,
        num_layers: usize,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        vocab_size: usize,
        hc_count: usize,
        full_attn_mask: &[bool],
    ) -> io::Result<()> {
        self.config.validate_against_qwen4_model(
            num_layers,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            vocab_size,
            hc_count,
            full_attn_mask,
        )
    }

    pub fn read_layer(&self, layer_idx: usize) -> io::Result<ArkGdnLayerTensors> {
        let c = &self.config;
        if !c.is_layer_adapted(layer_idx) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Ark-GDN layer {layer_idx} is not an adapted layer (kept_reader={}, native_recurrent={}, sliding={})",
                    c.is_layer_kept_reader(layer_idx),
                    c.is_layer_native_recurrent(layer_idx),
                    c.layer_sliding_window(layer_idx).is_some()
                ),
            ));
        }
        let p = format!("layers.{layer_idx}.mixer");
        let h = c.hidden_size;
        let hq = c.num_heads;
        let hkv = c.num_kv_heads;
        let d = c.head_dim;
        let q_dim = c.q_dim();
        let kv_dim = c.kv_dim();

        let q_rec_lora_a_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.q_rec_lora_a.weight"), &[c.gdn_q_lora_rank, h])?;
        let q_b_raw =
            read_tensor_bf16_checked(&self.index, &format!("{p}.q_rec_lora_b.weight"), &[q_dim, c.gdn_q_lora_rank])?;
        let q_rec_lora_b_t_bf16 = transpose_2d_u16(&q_b_raw, q_dim, c.gdn_q_lora_rank);

        let k_rec_lora_a_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.k_rec_lora_a.weight"), &[c.gdn_k_lora_rank, h])?;
        let k_b_raw =
            read_tensor_bf16_checked(&self.index, &format!("{p}.k_rec_lora_b.weight"), &[kv_dim, c.gdn_k_lora_rank])?;
        let k_rec_lora_b_t_bf16 = transpose_2d_u16(&k_b_raw, kv_dim, c.gdn_k_lora_rank);

        let v_rec_lora_a_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.v_rec_lora_a.weight"), &[c.gdn_v_lora_rank, h])?;
        let v_b_raw =
            read_tensor_bf16_checked(&self.index, &format!("{p}.v_rec_lora_b.weight"), &[kv_dim, c.gdn_v_lora_rank])?;
        let v_rec_lora_b_t_bf16 = transpose_2d_u16(&v_b_raw, kv_dim, c.gdn_v_lora_rank);

        let (q_norm_rec_bf16, k_norm_rec_bf16) = if c.qk_norm {
            (
                Some(read_tensor_bf16_checked(&self.index, &format!("{p}.q_norm_rec.weight"), &[d])?),
                Some(read_tensor_bf16_checked(&self.index, &format!("{p}.k_norm_rec.weight"), &[d])?),
            )
        } else {
            (None, None)
        };

        let a_proj_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.a_proj.weight"), &[hkv, h])?;
        let a_log_f32 = read_tensor_f32_checked(&self.index, &format!("{p}.A_log"), &[hkv])?;
        let dt_bias_f32 = read_tensor_f32_checked(&self.index, &format!("{p}.dt_bias"), &[hkv])?;
        let b_proj_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.b_proj.weight"), &[hkv, h])?;
        let b_proj_bias_f32 =
            read_tensor_f32_checked(&self.index, &format!("{p}.b_proj.bias"), &[hkv])?;

        // gdn_scale is saved as [1, H_q, 1, D] (or [H_q, D])
        let gdn_scale_name = format!("{p}.gdn_scale");
        let gdn_scale_loc = self.index.get(&gdn_scale_name)?;
        let gdn_scale_elems: usize = gdn_scale_loc.shape.iter().product();
        if gdn_scale_elems != q_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {gdn_scale_name} has shape {:?} ({gdn_scale_elems} elems), expected {q_dim}",
                    gdn_scale_loc.shape
                ),
            ));
        }
        let gdn_scale_f32 = read_tensor_f32(&self.index, &gdn_scale_name)?;

        let router_proj_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.router_proj.weight"), &[hkv, h])?;
        let router_proj_bias_f32 =
            read_tensor_f32_checked(&self.index, &format!("{p}.router_proj.bias"), &[hkv])?;
        let (router_mlp_a_bf16, router_mlp_b_bf16) = if c.router_mlp_rank > 0 {
            (
                Some(read_tensor_bf16_checked(
                    &self.index,
                    &format!("{p}.router_mlp_a.weight"),
                    &[c.router_mlp_rank, h],
                )?),
                Some(read_tensor_bf16_checked(
                    &self.index,
                    &format!("{p}.router_mlp_b.weight"),
                    &[hkv, c.router_mlp_rank],
                )?),
            )
        } else {
            (None, None)
        };
        let (router_blk_prior_mean_f32, router_blk_prior_std_f32) = if c.router_prior_count > 0.0 {
            let pm = read_tensor_f32_checked(&self.index, &format!("{p}.router_blk_prior_mean"), &[hkv])?;
            let ps = read_tensor_f32_checked(&self.index, &format!("{p}.router_blk_prior_std"), &[hkv])?;
            if !pm.iter().all(|v| v.is_finite()) || !ps.iter().all(|v| v.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Ark-GDN layer {layer_idx} router_blk_prior_mean/std contains non-finite values"),
                ));
            }
            (Some(pm), Some(ps))
        } else {
            (None, None)
        };
        let router_stat_weights_f32 =
            read_tensor_f32_checked(&self.index, &format!("{p}.router_stat_weights"), &[hkv, 3])?;
        let router_threshold_f32 =
            read_tensor_f32_checked(&self.index, &format!("{p}.router_threshold"), &[hkv])?;

        let mass_proj_bf16 =
            read_tensor_bf16_checked(&self.index, &format!("{p}.mass_proj.weight"), &[hq, h])?;
        let mass_proj_bias_f32 =
            read_tensor_f32_checked(&self.index, &format!("{p}.mass_proj.bias"), &[hq])?;
        let raw_mass_scale_f32 =
            read_tensor_f32_checked(&self.index, &format!("{p}.raw_mass_scale"), &[hq])?;

        Ok(ArkGdnLayerTensors {
            q_rec_lora_a_bf16,
            q_rec_lora_b_t_bf16,
            k_rec_lora_a_bf16,
            k_rec_lora_b_t_bf16,
            v_rec_lora_a_bf16,
            v_rec_lora_b_t_bf16,
            q_norm_rec_bf16,
            k_norm_rec_bf16,
            a_proj_bf16,
            a_log_f32,
            dt_bias_f32,
            b_proj_bf16,
            b_proj_bias_f32,
            gdn_scale_f32,
            router_proj_bf16,
            router_proj_bias_f32,
            router_mlp_a_bf16,
            router_mlp_b_bf16,
            router_blk_prior_mean_f32,
            router_blk_prior_std_f32,
            router_stat_weights_f32,
            router_threshold_f32,
            mass_proj_bf16,
            mass_proj_bias_f32,
            raw_mass_scale_f32,
        })
    }
}

fn validate_adapter_tensor_inventory(
    config: &ArkGdnAdapterConfig,
    index: &SafetensorsIndex,
) -> io::Result<()> {
    let mut expected = std::collections::HashSet::new();
    for l in 0..config.num_hidden_layers {
        if !config.is_layer_adapted(l) {
            continue;
        }
        let p = format!("layers.{l}.mixer");
        for suffix in [
            "q_rec_lora_a.weight",
            "q_rec_lora_b.weight",
            "k_rec_lora_a.weight",
            "k_rec_lora_b.weight",
            "v_rec_lora_a.weight",
            "v_rec_lora_b.weight",
            "a_proj.weight",
            "A_log",
            "dt_bias",
            "b_proj.weight",
            "b_proj.bias",
            "gdn_scale",
            "router_proj.weight",
            "router_proj.bias",
            "router_stat_weights",
            "router_threshold",
            "mass_proj.weight",
            "mass_proj.bias",
            "raw_mass_scale",
        ] {
            expected.insert(format!("{p}.{suffix}"));
        }
        if config.qk_norm {
            expected.insert(format!("{p}.q_norm_rec.weight"));
            expected.insert(format!("{p}.k_norm_rec.weight"));
        }
        if config.router_mlp_rank > 0 {
            expected.insert(format!("{p}.router_mlp_a.weight"));
            expected.insert(format!("{p}.router_mlp_b.weight"));
        }
        if config.router_prior_count > 0.0 {
            expected.insert(format!("{p}.router_blk_prior_mean"));
            expected.insert(format!("{p}.router_blk_prior_std"));
        }
        if config.layer_uses_integral_state(l) {
            for suffix in [
                "integral_lambda_logit",
                "integral_gate_proj.weight",
                "integral_gate_proj.bias",
                "integral_scale",
            ] {
                expected.insert(format!("{p}.{suffix}"));
            }
        }
    }

    let mut missing: Vec<&str> = expected
        .iter()
        .filter(|k| !index.tensors.contains_key(k.as_str()))
        .map(String::as_str)
        .collect();
    let mut unexpected: Vec<&str> = index
        .tensors
        .keys()
        .filter(|k| !expected.contains(k.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() || !unexpected.is_empty() {
        missing.sort_unstable();
        unexpected.sort_unstable();
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Ark-GDN adapter tensor inventory mismatch: {} missing (first 5: {:?}), {} unexpected (first 5: {:?})",
                missing.len(),
                &missing[..missing.len().min(5)],
                unexpected.len(),
                &unexpected[..unexpected.len().min(5)]
            ),
        ));
    }
    Ok(())
}

fn transpose_2d_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    dst
}

fn check_shape(index: &SafetensorsIndex, name: &str, expected: &[usize]) -> io::Result<()> {
    let loc = index.get(name)?;
    if loc.shape != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Ark-GDN tensor {name} shape mismatch: got {:?}, expected {:?}",
                loc.shape, expected
            ),
        ));
    }
    Ok(())
}

fn read_tensor_bf16_checked(
    index: &SafetensorsIndex,
    name: &str,
    expected: &[usize],
) -> io::Result<Vec<u16>> {
    check_shape(index, name, expected)?;
    let loc = index.get(name)?;
    let raw = index.read_vec(name)?;
    match loc.dtype.as_str() {
        "BF16" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(out)
        }
        "F32" => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
            Ok(out)
        }
        other => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported Ark-GDN tensor dtype '{other}' for {name}"),
        )),
    }
}

fn read_tensor_f32_checked(
    index: &SafetensorsIndex,
    name: &str,
    expected: &[usize],
) -> io::Result<Vec<f32>> {
    check_shape(index, name, expected)?;
    read_tensor_f32(index, name)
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
        other => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported Ark-GDN tensor dtype '{other}' for {name}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "set M3TIS_ARK_GDN_ADAPTER to a real Block-Exit Ark-GDN Qwen3-1.7B adapter dir"]
    fn open_real_qwen3_1_7b_ark_gdn_adapter() {
        let dir_str = std::env::var("M3TIS_ARK_GDN_ADAPTER")
            .expect("M3TIS_ARK_GDN_ADAPTER env var must point to adapter dir");
        let dir = Path::new(&dir_str);
        let adapter = ArkGdnAdapter::open(dir).expect("open real Qwen3-1.7B Ark-GDN adapter");
        assert_eq!(adapter.config.num_hidden_layers, 28);
        assert_eq!(adapter.config.hidden_size, 2048);
        assert_eq!(adapter.config.num_heads, 16);
        assert_eq!(adapter.config.num_kv_heads, 8);
        assert_eq!(adapter.config.head_dim, 128);
        assert_eq!(adapter.config.sink_tokens, 4);
        assert_eq!(adapter.config.local_window, 64);
        assert_eq!(adapter.config.block_span, 16);
        assert_eq!(adapter.config.win_obs_window(), 48);
        assert_eq!(adapter.config.win_min_d(), 4);
        assert_eq!(adapter.config.adapted_layer_count(), 28);

        adapter
            .validate_against_model(28, 2048, 16, 8, 128, true)
            .expect("geometry validation");

        let l0 = adapter.read_layer(0).expect("read layer 0");
        assert_eq!(l0.q_rec_lora_a_bf16.len(), 64 * 2048);
        assert_eq!(l0.q_rec_lora_b_t_bf16.len(), 64 * 2048);
        assert_eq!(l0.k_rec_lora_a_bf16.len(), 64 * 2048);
        assert_eq!(l0.k_rec_lora_b_t_bf16.len(), 64 * 1024);
        assert_eq!(l0.v_rec_lora_a_bf16.len(), 32 * 2048);
        assert_eq!(l0.v_rec_lora_b_t_bf16.len(), 32 * 1024);
        assert_eq!(l0.gdn_scale_f32.len(), 16 * 128);
        assert_eq!(l0.router_stat_weights_f32.len(), 8 * 3);
        assert_eq!(l0.router_threshold_f32.len(), 8);
        assert_eq!(l0.raw_mass_scale_f32.len(), 16);
        assert!(l0.a_log_f32.iter().all(|v| v.is_finite()));
        assert!(l0.gdn_scale_f32.iter().all(|v| v.is_finite()));

        // Verify all 28 layers load cleanly
        for l in 1..28 {
            let _ = adapter.read_layer(l).expect("read layer");
        }
    }

    #[test]
    fn rejects_bad_adapter_version_and_type() {
        let bad_ver = r#"{"adapter_type":"block_exit_ark_gdn","m3tis_adapter_version":4}"#;
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(bad_ver).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
        let bad_type = r#"{"adapter_type":"other","m3tis_adapter_version":1}"#;
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(bad_type).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn parses_legacy_v1_and_v3_router_config() {
        let base = r#"{
            "adapter_type": "block_exit_ark_gdn",
            "m3tis_adapter_version": 1,
            "vocab_size": 1000,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 128,
            "sink_tokens": 4,
            "local_window": 64,
            "block_span": 16,
            "gdn_q_lora_rank": 16,
            "gdn_k_lora_rank": 16,
            "gdn_v_lora_rank": 8
        }"#;
        let legacy = ArkGdnAdapterConfig::parse_json_str(base).expect("parse legacy v1");
        assert!(!legacy.router_sem_zscore);
        assert!((legacy.router_sem_scale - 0.4).abs() < 1e-6);
        assert_eq!(legacy.router_hnov_scale, 0.0);

        let v3_json = base
            .replace("\"m3tis_adapter_version\": 1", "\"m3tis_adapter_version\": 2")
            .replace(
                "\"gdn_v_lora_rank\": 8",
                "\"gdn_v_lora_rank\": 8, \"router_sem_mode\": \"zscore\", \"router_sem_scale\": 0.6, \"router_hnov_scale\": 0.5",
            );
        let v3 = ArkGdnAdapterConfig::parse_json_str(&v3_json).expect("parse v3");
        assert!(v3.router_sem_zscore);
        assert!((v3.router_sem_scale - 0.6).abs() < 1e-6);
        assert!((v3.router_hnov_scale - 0.5).abs() < 1e-6);

        let bad_mode = base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"router_sem_mode\": \"bogus\"",
        );
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&bad_mode).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        let q35_json = r#"{
            "adapter_type": "block_exit_ark_gdn",
            "m3tis_adapter_version": 2,
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 256,
            "rotary_dim": 64,
            "attn_output_gate": true,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "sink_tokens": 4,
            "local_window": 64,
            "block_span": 16,
            "router_sem_mode": "zscore",
            "router_sem_scale": 0.6,
            "router_hnov_scale": 0.5,
            "gdn_q_lora_rank": 64,
            "gdn_k_lora_rank": 64,
            "gdn_v_lora_rank": 32
        }"#;
        let q35 = ArkGdnAdapterConfig::parse_json_str(q35_json).expect("parse Qwen3.5 hybrid");
        assert_eq!(q35.effective_rotary_dim(), 64);
        assert!(q35.attn_output_gate);
        assert_eq!(q35.adapted_layer_count(), 1);
        assert!(q35.is_layer_native_recurrent(0));
        assert!(!q35.is_layer_adapted(0));
        assert!(q35.is_layer_adapted(3));
        q35.validate_against_qwen35_model(4, 2048, 16, 2, 256, 64, &[false, false, false, true])
            .expect("valid Qwen3.5 hybrid adapter");

        let sliding_json = q35_json.replace("\"linear_attention\"", "\"sliding_attention\"");
        let sliding = ArkGdnAdapterConfig::parse_json_str(&sliding_json)
            .expect("parse sliding_attention config");
        let err = sliding
            .validate_against_qwen35_model(4, 2048, 16, 2, 256, 64, &[false, false, false, true])
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("sliding_attention"));

        let win_json = q35_json.replace(
            "\"gdn_v_lora_rank\": 32",
            "\"gdn_v_lora_rank\": 32, \"layer_sliding_windows\": [512, 512, 512, null]",
        );
        let with_win =
            ArkGdnAdapterConfig::parse_json_str(&win_json).expect("parse sliding windows config");
        let err = with_win
            .validate_against_qwen35_model(4, 2048, 16, 2, 256, 64, &[false, false, false, true])
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("layer_sliding_windows"));

        // Qwen4Exp (hc_count=4) validation + cross-architecture rejection.
        let q4_json = q35_json
            .replace("\"hidden_size\": 2048", "\"hidden_size\": 2560")
            .replace("\"num_heads\": 16", "\"num_heads\": 24")
            .replace("\"gdn_v_lora_rank\": 32", "\"gdn_v_lora_rank\": 32, \"hc_count\": 4");
        let q4 = ArkGdnAdapterConfig::parse_json_str(&q4_json).expect("parse Qwen4Exp hybrid");
        assert_eq!(q4.hc_count, 4);
        q4.validate_against_qwen4_model(
            4,
            2560,
            24,
            2,
            256,
            64,
            248320,
            4,
            &[false, false, false, true],
        )
        .expect("valid Qwen4Exp hybrid adapter");
        let q35_err = q4
            .validate_against_qwen35_model(4, 2560, 24, 2, 256, 64, &[false, false, false, true])
            .unwrap_err();
        assert_eq!(q35_err.kind(), io::ErrorKind::InvalidData);
        assert!(q35_err.to_string().contains("hc_count"));

        let q4_err = q35
            .validate_against_qwen4_model(
                4,
                2048,
                16,
                2,
                256,
                64,
                248320,
                4,
                &[false, false, false, true],
            )
            .unwrap_err();
        assert_eq!(q4_err.kind(), io::ErrorKind::InvalidData);
        assert!(q4_err.to_string().contains("hc_count"));

        let bad_hc = q4_json.replace("\"hc_count\": 4", "\"hc_count\": 0");
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&bad_hc).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        let frac_hc = q4_json.replace("\"hc_count\": 4", "\"hc_count\": 4.5");
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&frac_hc).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn parses_and_validates_keep_reader_and_integral_config() {
        let base = r#"{
            "adapter_type": "block_exit_ark_gdn",
            "m3tis_adapter_version": 2,
            "vocab_size": 1000,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 128,
            "sink_tokens": 4,
            "local_window": 64,
            "block_span": 16,
            "gdn_q_lora_rank": 16,
            "gdn_k_lora_rank": 16,
            "gdn_v_lora_rank": 8
        }"#;
        let default_cfg = ArkGdnAdapterConfig::parse_json_str(base).expect("legacy defaults");
        assert!(default_cfg.keep_reader_layers.is_empty());
        assert!(!default_cfg.use_integral_state);
        assert!(default_cfg.integral_layers.is_empty());
        assert_eq!(default_cfg.adapted_layer_count(), 4);

        let reader_json = base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"keep_reader_layers\": [3, 1, 1], \"use_integral_state\": true, \"integral_layers\": [2]",
        );
        let rc = ArkGdnAdapterConfig::parse_json_str(&reader_json).expect("parse reader+integral");
        assert_eq!(rc.keep_reader_layers, vec![1, 3]);
        assert!(rc.use_integral_state);
        assert_eq!(rc.integral_layers, vec![2]);
        assert!(rc.is_layer_adapted(0) && !rc.layer_uses_integral_state(0));
        assert!(rc.is_layer_kept_reader(1) && !rc.is_layer_adapted(1));
        assert!(rc.is_layer_adapted(2) && rc.layer_uses_integral_state(2));
        assert!(rc.is_layer_kept_reader(3) && !rc.is_layer_adapted(3));
        assert_eq!(rc.adapted_layer_count(), 2);

        // All full-attention layers kept as readers => zero adapted layers => rejected
        let all_readers = base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"keep_reader_layers\": [0, 1, 2, 3]",
        );
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&all_readers).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // integral_layers without use_integral_state => rejected
        let bad_int_off = base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"use_integral_state\": false, \"integral_layers\": [0]",
        );
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&bad_int_off).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // integral_layers overlapping keep_reader_layers => rejected
        let overlap = base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"keep_reader_layers\": [1], \"use_integral_state\": true, \"integral_layers\": [1]",
        );
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&overlap).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // Out-of-range / fractional / non-bool / explicit null rejected (S5)
        for bad in [
            "\"keep_reader_layers\": [4]",
            "\"keep_reader_layers\": [1.5]",
            "\"keep_reader_layers\": [-1]",
            "\"keep_reader_layers\": null",
            "\"integral_layers\": null",
            "\"use_integral_state\": \"true\"",
            "\"use_integral_state\": null",
        ] {
            let s = base.replace("\"gdn_v_lora_rank\": 8", &format!("\"gdn_v_lora_rank\": 8, {bad}"));
            assert_eq!(
                ArkGdnAdapterConfig::parse_json_str(&s).unwrap_err().kind(),
                io::ErrorKind::InvalidData,
                "expected InvalidData for {bad}"
            );
        }

        // Targeting linear_attention or sliding_window layers in keep_reader_layers / integral_layers is rejected
        let hyb_base = base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"layer_types\": [\"linear_attention\", \"full_attention\", \"linear_attention\", \"full_attention\"]",
        );
        let bad_lin_reader = hyb_base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"keep_reader_layers\": [0]",
        );
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&bad_lin_reader).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let bad_lin_int = hyb_base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"use_integral_state\": true, \"integral_layers\": [2]",
        );
        assert_eq!(
            ArkGdnAdapterConfig::parse_json_str(&bad_lin_int).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // Partial keep_reader_layers on hybrid Qwen3.5 / Qwen4 is accepted when kept Readers target
        // full_attention layers and at least one full_attention layer remains adapted.
        let hyb_reader_json = hyb_base.replace(
            "\"gdn_v_lora_rank\": 8",
            "\"gdn_v_lora_rank\": 8, \"attn_output_gate\": true, \"rotary_dim\": 64, \"keep_reader_layers\": [1]",
        );
        let hyb_reader = ArkGdnAdapterConfig::parse_json_str(&hyb_reader_json).unwrap();
        assert!(hyb_reader.is_layer_kept_reader(1) && !hyb_reader.is_layer_adapted(1));
        assert!(hyb_reader.is_layer_adapted(3) && !hyb_reader.is_layer_kept_reader(3));
        assert_eq!(hyb_reader.adapted_layer_count(), 1);
        hyb_reader
            .validate_against_qwen35_model(4, 256, 4, 2, 128, 64, &[false, true, false, true])
            .expect("Qwen3.5 validator must accept partial keep_reader_layers");
        hyb_reader
            .validate_against_qwen4_model(4, 256, 4, 2, 128, 64, 1000, 1, &[false, true, false, true])
            .expect("Qwen4 validator must accept partial keep_reader_layers");

        // Reject if all full_attention layers are kept as Readers (zero adapted layers), even on
        // manually mutated structs.
        let mut all_reader_hyb = hyb_reader.clone();
        all_reader_hyb.keep_reader_layers = vec![1, 3];
        assert_eq!(
            all_reader_hyb
                .validate_against_qwen35_model(4, 256, 4, 2, 128, 64, &[false, true, false, true])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            all_reader_hyb
                .validate_against_qwen4_model(4, 256, 4, 2, 128, 64, 1000, 1, &[false, true, false, true])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Reject if a kept Reader targets a linear_attention slot (even on manually mutated structs).
        let mut lin_reader_hyb = hyb_reader.clone();
        lin_reader_hyb.keep_reader_layers = vec![0];
        assert_eq!(
            lin_reader_hyb
                .validate_against_qwen35_model(4, 256, 4, 2, 128, 64, &[false, true, false, true])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            lin_reader_hyb
                .validate_against_qwen4_model(4, 256, 4, 2, 128, 64, 1000, 1, &[false, true, false, true])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Reject unsorted, duplicate, or out-of-range keep_reader_layers on manually built structs.
        for bad_readers in [vec![3, 1], vec![1, 1], vec![1, 99]] {
            let mut bad_hyb = hyb_reader.clone();
            bad_hyb.keep_reader_layers = bad_readers;
            assert_eq!(
                bad_hyb
                    .validate_against_qwen35_model(4, 256, 4, 2, 128, 64, &[false, true, false, true])
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(
                bad_hyb
                    .validate_against_qwen4_model(4, 256, 4, 2, 128, 64, 1000, 1, &[false, true, false, true])
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn open_validates_exact_adapter_tensor_inventory_s4() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("m3tis_ark_inv_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let write_st = |keys: &[String]| {
            let mut entries = Vec::with_capacity(keys.len());
            let mut data = Vec::new();
            for k in keys {
                let start = data.len();
                data.extend_from_slice(&0.0f32.to_le_bytes());
                let end = data.len();
                entries.push(format!(
                    "\"{k}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{start},{end}]}}"
                ));
            }
            let hdr = format!("{{{}}}", entries.join(","));
            let mut f = fs::File::create(dir.join("ark_gdn_adapter.safetensors")).unwrap();
            f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr.as_bytes()).unwrap();
            f.write_all(&data).unwrap();
        };

        let layer_keys = |l: usize, with_int: bool| -> Vec<String> {
            let p = format!("layers.{l}.mixer");
            let mut ks: Vec<String> = [
                "q_rec_lora_a.weight",
                "q_rec_lora_b.weight",
                "k_rec_lora_a.weight",
                "k_rec_lora_b.weight",
                "v_rec_lora_a.weight",
                "v_rec_lora_b.weight",
                "q_norm_rec.weight",
                "k_norm_rec.weight",
                "a_proj.weight",
                "A_log",
                "dt_bias",
                "b_proj.weight",
                "b_proj.bias",
                "gdn_scale",
                "router_proj.weight",
                "router_proj.bias",
                "router_stat_weights",
                "router_threshold",
                "mass_proj.weight",
                "mass_proj.bias",
                "raw_mass_scale",
            ]
            .into_iter()
            .map(|s| format!("{p}.{s}"))
            .collect();
            if with_int {
                for s in [
                    "integral_lambda_logit",
                    "integral_gate_proj.weight",
                    "integral_gate_proj.bias",
                    "integral_scale",
                ] {
                    ks.push(format!("{p}.{s}"));
                }
            }
            ks
        };

        let mk_cfg = |readers: &str, use_int: bool| {
            format!(
                r#"{{
                    "adapter_type": "block_exit_ark_gdn",
                    "m3tis_adapter_version": 2,
                    "vocab_size": 64,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 2,
                    "num_heads": 2,
                    "num_kv_heads": 2,
                    "head_dim": 128,
                    "qk_norm": true,
                    "sink_tokens": 4,
                    "local_window": 32,
                    "block_span": 8,
                    "gdn_q_lora_rank": 16,
                    "gdn_k_lora_rank": 16,
                    "gdn_v_lora_rank": 8,
                    "keep_reader_layers": [{readers}],
                    "use_integral_state": {use_int}
                }}"#
            )
        };

        // 1. Valid keep_reader_layers=[1] inventory opens cleanly; read_layer(1) rejected.
        fs::write(dir.join("adapter_config.json"), mk_cfg("1", false)).unwrap();
        write_st(&layer_keys(0, false));
        let ad = ArkGdnAdapter::open(&dir).expect("matching inventory opens");
        assert_eq!(ad.read_layer(1).unwrap_err().kind(), io::ErrorKind::InvalidData);

        // 2. Undeclared integral tensors on use_integral_state=false rejected at open().
        write_st(&layer_keys(0, true));
        let err = ArkGdnAdapter::open(&dir).err().expect("must reject undeclared integral tensors");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("unexpected"), "{err}");

        // 3. Unexpected tensors present on kept Reader layer 1 rejected at open().
        let mut both = layer_keys(0, false);
        both.extend(layer_keys(1, false));
        write_st(&both);
        let err = ArkGdnAdapter::open(&dir).err().expect("must reject reader layer tensors");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("unexpected"), "{err}");

        // 4. Swapped keep_reader_layers=[0] when tensors are on layer 0 rejected at open().
        fs::write(dir.join("adapter_config.json"), mk_cfg("0", false)).unwrap();
        write_st(&layer_keys(0, false));
        let err = ArkGdnAdapter::open(&dir).err().expect("must reject swapped reader index");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("missing"), "{err}");

        // 5. Valid integral adapter inventory opens cleanly (later gated by CUDA kernel limits).
        fs::write(dir.join("adapter_config.json"), mk_cfg("1", true)).unwrap();
        write_st(&layer_keys(0, true));
        assert!(ArkGdnAdapter::open(&dir).is_ok());

        // 6. V5 (m3tis_adapter_version=3) config + inventory validation (MLP router + lag-1 prior).
        let v5_cfg = r#"{
            "adapter_type": "block_exit_ark_gdn",
            "m3tis_adapter_version": 3,
            "vocab_size": 64,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_heads": 2,
            "num_kv_heads": 2,
            "head_dim": 128,
            "qk_norm": true,
            "sink_tokens": 4,
            "local_window": 32,
            "block_span": 8,
            "gdn_q_lora_rank": 16,
            "gdn_k_lora_rank": 16,
            "gdn_v_lora_rank": 8,
            "keep_reader_layers": [1],
            "router_mlp_rank": 32,
            "router_prior_count": 16.0,
            "router_block_carry": 0.25,
            "allow_neg_eigval": true
        }"#;
        fs::write(dir.join("adapter_config.json"), v5_cfg).unwrap();
        // Missing V5 tensors must be rejected
        write_st(&layer_keys(0, false));
        let err = ArkGdnAdapter::open(&dir).err().expect("must reject missing V5 tensors");
        assert!(err.to_string().contains("missing"), "{err}");

        // Adding all 4 V5 tensors opens cleanly
        let mut v5_keys = layer_keys(0, false);
        for s in [
            "router_mlp_a.weight",
            "router_mlp_b.weight",
            "router_blk_prior_mean",
            "router_blk_prior_std",
        ] {
            v5_keys.push(format!("layers.0.mixer.{s}"));
        }
        write_st(&v5_keys);
        let ad_v5 = ArkGdnAdapter::open(&dir).expect("valid v3 adapter opens");
        assert_eq!(ad_v5.config.router_mlp_rank, 32);
        assert!((ad_v5.config.router_prior_count - 16.0).abs() < 1e-6);
        assert!((ad_v5.config.router_block_carry - 0.25).abs() < 1e-6);
        assert!(ad_v5.config.allow_neg_eigval);

        // 7. V5 fields must be rejected on version < 3, and f64->f32 overflow/underflow must be rejected.
        for bad_json in [
            v5_cfg.replace("\"m3tis_adapter_version\": 3", "\"m3tis_adapter_version\": 2"),
            v5_cfg.replace("\"router_prior_count\": 16.0", "\"router_prior_count\": 1e39"),
            v5_cfg.replace("\"router_prior_count\": 16.0", "\"router_prior_count\": 1e-50"),
            v5_cfg.replace("\"router_block_carry\": 0.25", "\"router_block_carry\": 1e39"),
            v5_cfg.replace("\"router_block_carry\": 0.25", "\"router_block_carry\": 1e-50"),
        ] {
            let err = ArkGdnAdapterConfig::parse_json_str(&bad_json)
                .err()
                .expect("expected bad V5 config to fail");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
