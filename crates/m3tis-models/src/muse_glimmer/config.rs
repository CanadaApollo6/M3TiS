//! Configuration parser for Meta Muse-Glimmer-1.5 (`muse_glimmer` / `muse_glimmer_text`).

use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::fs;
use std::path::Path;

pub const MG_BOS_ID: i32 = 200_000;
pub const MG_EOT_ID: i32 = 200_008;
pub const MG_EOM_ID: i32 = 200_007;
pub const MG_EOS_TEXT_ID: i32 = 200_001;
pub const MG_START_ID: i32 = 200_022;
pub const MG_MESSAGE_ID: i32 = 200_023;

#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub layer_is_sliding: Vec<bool>,
    pub layer_rope_theta: Vec<f32>,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: i32,
    pub eos_tokens: Vec<i32>,
    pub is_fractional_q4: bool,
    pub weight_prefix: String,
    pub has_vision_weights: bool,
}

impl MuseGlimmerConfig {
    pub fn from_ckpt_dir(
        ckpt_dir: &Path,
        index: &SafetensorsIndex,
    ) -> Result<Self, Box<dyn Error>> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let root = parse_json(&cfg_raw).map_err(|e| format!("invalid config.json: {e}"))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = tc
            .get_i64("hidden_size")
            .ok_or("muse_glimmer config.json missing text_config.hidden_size")?
            as usize;
        let intermediate_size = tc
            .get_i64("intermediate_size")
            .ok_or("muse_glimmer config.json missing text_config.intermediate_size")?
            as usize;
        let num_layers = tc
            .get_i64("num_hidden_layers")
            .ok_or("muse_glimmer config.json missing text_config.num_hidden_layers")?
            as usize;
        let num_attention_heads = tc
            .get_i64("num_attention_heads")
            .ok_or("muse_glimmer config.json missing text_config.num_attention_heads")?
            as usize;
        let num_key_value_heads = tc
            .get_i64("num_key_value_heads")
            .ok_or("muse_glimmer config.json missing text_config.num_key_value_heads")?
            as usize;
        let head_dim = tc
            .get_i64("head_dim")
            .unwrap_or((hidden_size / num_attention_heads) as i64) as usize;
        if head_dim != 128 {
            return Err(format!(
                "MuseGlimmerEngine requires head_dim == 128 (got {head_dim})"
            )
            .into());
        }
        if num_attention_heads == 0
            || num_key_value_heads == 0
            || num_attention_heads % num_key_value_heads != 0
        {
            return Err(format!(
                "invalid Muse-Glimmer head counts: q={num_attention_heads}, kv={num_key_value_heads}"
            )
            .into());
        }
        if hidden_size % 256 != 0 || intermediate_size % 256 != 0 || (num_attention_heads * head_dim) % 256 != 0 {
            return Err(format!(
                "MuseGlimmerEngine fractional_q4 kernels require H ({hidden_size}), FF ({intermediate_size}), and Q_DIM ({}) divisible by 256",
                num_attention_heads * head_dim
            )
            .into());
        }

        let vocab_size = tc
            .get_i64("vocab_size")
            .ok_or("muse_glimmer config.json missing text_config.vocab_size")?
            as usize;
        let max_position_embeddings = tc
            .get_i64("max_position_embeddings")
            .unwrap_or(1_048_576) as usize;
        let sliding_window = tc.get_i64("sliding_window").unwrap_or(2048) as usize;
        if sliding_window == 0 {
            return Err("muse_glimmer sliding_window must be > 0".into());
        }

        let rms_norm_eps = tc.get_f64("rms_norm_eps").unwrap_or(1e-5) as f32;
        let post_norm_eps = tc.get_f64("post_norm_eps").unwrap_or(1e-8) as f32;
        let qk_scale_factor = tc.get_f64("qk_scale_factor").unwrap_or(3.87) as f32;
        let output_multiplier = tc
            .get_f64("output_multiplier")
            .unwrap_or(0.196_116_135_138_184_04) as f32;
        let final_logit_softcapping = tc
            .get_f64("final_logit_softcapping")
            .unwrap_or(20.0) as f32;
        let default_rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get_f64("rope_theta"))
            .or_else(|| tc.get_f64("rope_theta"))
            .unwrap_or(500_000.0) as f32;

        let layer_is_sliding: Vec<bool> = match tc.get("layer_types").and_then(JsonVal::as_arr) {
            Some(arr) => {
                if arr.len() != num_layers {
                    return Err(format!(
                        "muse_glimmer layer_types len {} != num_hidden_layers {num_layers}",
                        arr.len()
                    )
                    .into());
                }
                arr.iter()
                    .enumerate()
                    .map(|(i, v)| match v.as_str() {
                        Some("sliding_attention") => Ok(true),
                        Some("full_attention") => Ok(false),
                        other => Err(format!(
                            "unsupported muse_glimmer layer_types[{i}] = {other:?}"
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => (0..num_layers).map(|i| (i % 4) != 3).collect(),
        };

        let layer_rope_theta: Vec<f32> = match tc.get("layer_rope_theta").and_then(JsonVal::as_arr) {
            Some(arr) => {
                if arr.len() != num_layers {
                    return Err(format!(
                        "muse_glimmer layer_rope_theta len {} != num_hidden_layers {num_layers}",
                        arr.len()
                    )
                    .into());
                }
                arr.iter()
                    .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                    .collect()
            }
            None => layer_is_sliding
                .iter()
                .map(|&s| if s { default_rope_theta } else { 0.0 })
                .collect(),
        };

        // Validate that local layers use RoPE and global layers are NoPE (or honor per-layer theta cleanly).
        for i in 0..num_layers {
            if !layer_is_sliding[i] && layer_rope_theta[i] != 0.0 {
                return Err(format!(
                    "muse_glimmer global layer {i} has non-zero layer_rope_theta={} (expected NoPE=0)",
                    layer_rope_theta[i]
                )
                .into());
            }
            if layer_is_sliding[i] && layer_rope_theta[i] <= 0.0 {
                return Err(format!(
                    "muse_glimmer sliding layer {i} has non-positive layer_rope_theta={}",
                    layer_rope_theta[i]
                )
                .into());
            }
        }

        let bos_token_id = tc
            .get_i64("bos_token_id")
            .or_else(|| root.get_i64("bos_token_id"))
            .unwrap_or(MG_BOS_ID as i64) as i32;

        let mut eos_tokens = Vec::new();
        let mut push_eos = |node: Option<&JsonVal>| match node {
            Some(JsonVal::Num(n)) => {
                let id = *n as i32;
                if !eos_tokens.contains(&id) {
                    eos_tokens.push(id);
                }
            }
            Some(JsonVal::Arr(arr)) => {
                for item in arr {
                    if let Some(id) = item.as_i64() {
                        let id = id as i32;
                        if !eos_tokens.contains(&id) {
                            eos_tokens.push(id);
                        }
                    }
                }
            }
            _ => {}
        };
        push_eos(root.get("eos_token_id"));
        push_eos(tc.get("eos_token_id"));
        if let Ok(gen_raw) = fs::read(ckpt_dir.join("generation_config.json")) {
            if let Ok(gen_root) = parse_json(&gen_raw) {
                push_eos(gen_root.get("eos_token_id"));
            }
        }
        if eos_tokens.is_empty() {
            eos_tokens.push(MG_EOS_TEXT_ID);
            eos_tokens.push(MG_EOT_ID);
        }

        let weight_prefix = if index
            .tensors
            .contains_key("model.language_model.layers.0.input_layernorm.weight")
        {
            "model.language_model".to_string()
        } else if index
            .tensors
            .contains_key("model.layers.0.input_layernorm.weight")
        {
            "model".to_string()
        } else {
            return Err(
                "muse_glimmer checkpoint missing layer 0 input_layernorm.weight under model.language_model.* or model.*"
                    .into(),
            );
        };

        let is_fractional_q4 = index
            .tensors
            .contains_key(&format!("{weight_prefix}.layers.0.self_attn.q_proj.weight_packed"));
        if !is_fractional_q4 {
            return Err(
                "MuseGlimmerEngine currently requires the canonical packed QAD INT4 checkpoint (`meta-models/Muse-Glimmer-1.5-30B-INT4`, quant_method=fractional_q4)"
                    .into(),
            );
        }

        if let Some(qc) = root.get("quantization_config").or_else(|| tc.get("quantization_config")) {
            if let Some(qm) = qc.get_str("quant_method") {
                if qm != "fractional_q4" {
                    return Err(format!(
                        "unsupported muse_glimmer quantization_config.quant_method '{qm}' (expected 'fractional_q4')"
                    )
                    .into());
                }
            }
            if let Some(gs) = qc.get_i64("group_size") {
                if gs != 256 {
                    return Err(format!(
                        "unsupported muse_glimmer fractional_q4 group_size {gs} (expected 256)"
                    )
                    .into());
                }
            }
        }

        let has_vision_weights = index
            .tensors
            .contains_key("model.vision_tower.patch_embedder.patch_embedding.weight");

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            layer_is_sliding,
            layer_rope_theta,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            bos_token_id,
            eos_tokens,
            is_fractional_q4,
            weight_prefix,
            has_vision_weights,
        })
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn qkvg_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim() + self.q_dim()
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        self.qk_scale_factor / (self.head_dim as f32).sqrt()
    }

    pub fn num_swa_layers(&self) -> usize {
        self.layer_is_sliding.iter().filter(|&&s| s).count()
    }

    pub fn num_global_layers(&self) -> usize {
        self.layer_is_sliding.iter().filter(|&&s| !s).count()
    }
}
