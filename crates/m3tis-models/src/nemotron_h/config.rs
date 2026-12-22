//! Nemotron-H (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) configuration parser.
//!
//! Reads `config.json` and merges optional `generation_config.json` so both `eos_token_id`
//! entries (e.g. `[2, 11]` for Cascade 3) are honored consistently.

use m3tis_format::json::{JsonVal, parse_json};
use std::error::Error;
use std::fs;
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Kernel-specialized Cascade 3 Mamba-2 and NoPE-GQA mixer geometry (`NemotronHOps`).
pub const CASCADE_MAMBA_HEADS: usize = 64;
pub const CASCADE_MAMBA_HEAD_DIM: usize = 64;
pub const CASCADE_SSM_STATE_SIZE: usize = 128;
pub const CASCADE_N_GROUPS: usize = 8;
pub const CASCADE_CONV_KERNEL: usize = 4;
pub const CASCADE_Q_HEADS: usize = 32;
pub const CASCADE_KV_HEADS: usize = 2;
pub const CASCADE_HEAD_DIM: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    /// `M` — Mamba-2 selective state space mixer.
    Mamba { mamba_idx: usize },
    /// `E` — Sigmoid-routed ReLU² MoE with shared expert.
    Moe,
    /// `*` — Pure-NoPE grouped-query attention.
    Attention { attn_idx: usize },
    /// `-` — Dense ReLU² MLP.
    Mlp,
}

#[derive(Debug, Clone)]
pub struct NemotronHConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub hybrid_override_pattern: String,
    pub layers: Vec<BlockKind>,
    pub tie_word_embeddings: bool,
    pub layer_norm_epsilon: f32,
    pub max_position_embeddings: usize,
    pub bos_token_id: i32,
    pub pad_token_id: i32,
    pub eos_token_ids: Vec<i32>,
    pub use_bias: bool,
    pub mlp_bias: bool,
    pub attention_bias: bool,
    pub mlp_hidden_act: String,

    // Mamba-2
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub n_groups: usize,
    pub conv_kernel: usize,
    pub use_conv_bias: bool,
    pub mamba_hidden_act: String,
    pub time_step_limit: (f32, f32),

    // Attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,

    // MoE
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub routed_scaling_factor: f32,
    pub n_group: usize,
    pub topk_group: usize,
    pub norm_topk_prob: bool,

    // Exact counts
    pub num_mamba_layers: usize,
    pub num_moe_layers: usize,
    pub num_attn_layers: usize,
    pub num_mlp_layers: usize,

    // Raw config digests for M3TISPFX v2 fingerprinting.
    pub config_raw: Vec<u8>,
    pub gen_config_raw: Vec<u8>,
}

fn get_usize(obj: &JsonVal, key: &str, default: usize) -> Result<usize> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .filter(|&n| n >= 0)
            .map(|n| n as usize)
            .ok_or_else(|| format!("nemotron_h config field '{key}' must be a non-negative integer").into()),
    }
}

fn get_req_usize(obj: &JsonVal, key: &str) -> Result<usize> {
    obj.get(key)
        .and_then(|v| v.as_i64())
        .filter(|&n| n > 0)
        .map(|n| n as usize)
        .ok_or_else(|| format!("nemotron_h config missing positive integer '{key}'").into())
}

fn get_f32(obj: &JsonVal, key: &str, default: f32) -> Result<f32> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| format!("nemotron_h config field '{key}' must be numeric").into()),
    }
}

fn get_bool(obj: &JsonVal, key: &str, default: bool) -> Result<bool> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("nemotron_h config field '{key}' must be a boolean").into()),
    }
}

fn get_str<'a>(obj: &'a JsonVal, key: &str, default: &'a str) -> Result<&'a str> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| format!("nemotron_h config field '{key}' must be a string").into()),
    }
}

fn push_eos_ids(val: &JsonVal, out: &mut Vec<i32>) -> Result<()> {
    match val {
        JsonVal::Null => Ok(()),
        JsonVal::Num(n) => {
            let id = *n as i32;
            if id < 0 {
                return Err(format!("invalid negative eos_token_id {id}").into());
            }
            if !out.contains(&id) {
                out.push(id);
            }
            Ok(())
        }
        JsonVal::Arr(items) => {
            for item in items {
                let id = item
                    .as_i64()
                    .filter(|&n| n >= 0 && n <= i32::MAX as i64)
                    .ok_or("eos_token_id array must contain non-negative integers")? as i32;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            Ok(())
        }
        _ => Err("eos_token_id must be an integer or array of integers".into()),
    }
}

fn parse_time_step_limit(obj: &JsonVal) -> Result<(f32, f32)> {
    let val = obj
        .get("time_step_limit")
        .or_else(|| obj.get("mamba_dt_limit"));
    let Some(val) = val else {
        return Ok((0.0, f32::INFINITY));
    };
    let arr = val
        .as_arr()
        .filter(|a| a.len() == 2)
        .ok_or("time_step_limit must be a 2-element array")?;
    let parse_bound = |v: &JsonVal| -> Result<f32> {
        match v {
            JsonVal::Num(n) => Ok(*n as f32),
            JsonVal::Str(s) if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") => {
                Ok(f32::INFINITY)
            }
            JsonVal::Null => Ok(f32::INFINITY),
            _ => Err("invalid bound in time_step_limit".into()),
        }
    };
    let lo = parse_bound(&arr[0])?;
    let hi = parse_bound(&arr[1])?;
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(format!("invalid time_step_limit ({lo}, {hi})").into());
    }
    Ok((lo, hi))
}

impl NemotronHConfig {
    pub fn from_ckpt_dir(ckpt_dir: &Path) -> Result<Self> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let gen_path = ckpt_dir.join("generation_config.json");
        let gen_raw = if gen_path.exists() {
            fs::read(gen_path)?
        } else {
            Vec::new()
        };
        Self::parse_bytes(&cfg_raw, &gen_raw)
    }

    pub fn parse_bytes(cfg_raw: &[u8], gen_raw: &[u8]) -> Result<Self> {
        let root = parse_json(cfg_raw)?;

        let pattern = get_str(&root, "hybrid_override_pattern", "")?.to_owned();
        if pattern.is_empty() {
            return Err("nemotron_h config missing non-empty 'hybrid_override_pattern'".into());
        }
        let num_hidden_layers = get_req_usize(&root, "num_hidden_layers")?;
        if pattern.len() != num_hidden_layers {
            return Err(format!(
                "nemotron_h hybrid_override_pattern length {} != num_hidden_layers {}",
                pattern.len(),
                num_hidden_layers
            )
            .into());
        }

        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut num_mamba_layers = 0usize;
        let mut num_moe_layers = 0usize;
        let mut num_attn_layers = 0usize;
        let mut num_mlp_layers = 0usize;
        for (idx, ch) in pattern.chars().enumerate() {
            let kind = match ch {
                'M' => {
                    let mamba_idx = num_mamba_layers;
                    num_mamba_layers += 1;
                    BlockKind::Mamba { mamba_idx }
                }
                'E' => {
                    num_moe_layers += 1;
                    BlockKind::Moe
                }
                '*' => {
                    let attn_idx = num_attn_layers;
                    num_attn_layers += 1;
                    BlockKind::Attention { attn_idx }
                }
                '-' => {
                    num_mlp_layers += 1;
                    BlockKind::Mlp
                }
                other => {
                    return Err(format!(
                        "invalid character '{other}' at index {idx} in nemotron_h hybrid_override_pattern"
                    )
                    .into());
                }
            };
            layers.push(kind);
        }

        let hidden_size = get_req_usize(&root, "hidden_size")?;
        let num_attention_heads = get_usize(&root, "num_attention_heads", 32)?;
        let num_key_value_heads = get_usize(&root, "num_key_value_heads", num_attention_heads)?;
        let head_dim = match root.get("head_dim") {
            Some(JsonVal::Num(n)) if *n > 0.0 => *n as usize,
            _ => hidden_size
                .checked_div(num_attention_heads)
                .filter(|&d| d > 0)
                .ok_or("cannot derive nemotron_h head_dim")?,
        };

        let mut eos_token_ids = Vec::new();
        if let Some(v) = root.get("eos_token_id") {
            push_eos_ids(v, &mut eos_token_ids)?;
        }
        if !gen_raw.is_empty() {
            let gen_root = parse_json(gen_raw)?;
            if let Some(v) = gen_root.get("eos_token_id") {
                push_eos_ids(v, &mut eos_token_ids)?;
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(2);
        }

        let n_groups = match root.get("n_groups") {
            Some(_) => get_usize(&root, "n_groups", 8)?,
            None => get_usize(&root, "mamba_n_groups", 8)?,
        };
        let conv_kernel = match root.get("conv_kernel") {
            Some(_) => get_usize(&root, "conv_kernel", 4)?,
            None => get_usize(&root, "mamba_d_conv", 4)?,
        };
        let use_conv_bias = match root.get("use_conv_bias") {
            Some(_) => get_bool(&root, "use_conv_bias", true)?,
            None => get_bool(&root, "mamba_conv_bias", true)?,
        };
        let time_step_limit = parse_time_step_limit(&root)?;

        let cfg = Self {
            vocab_size: get_req_usize(&root, "vocab_size")?,
            hidden_size,
            intermediate_size: get_usize(&root, "intermediate_size", 0)?,
            num_hidden_layers,
            hybrid_override_pattern: pattern,
            layers,
            tie_word_embeddings: get_bool(&root, "tie_word_embeddings", false)?,
            layer_norm_epsilon: get_f32(
                &root,
                "layer_norm_epsilon",
                get_f32(&root, "norm_eps", 1e-5)?,
            )?,
            max_position_embeddings: get_usize(&root, "max_position_embeddings", 4096)?,
            bos_token_id: get_usize(&root, "bos_token_id", 1)? as i32,
            pad_token_id: get_usize(&root, "pad_token_id", 0)? as i32,
            eos_token_ids,
            use_bias: get_bool(&root, "use_bias", false)?,
            mlp_bias: get_bool(&root, "mlp_bias", false)?,
            attention_bias: get_bool(&root, "attention_bias", false)?,
            mlp_hidden_act: get_str(&root, "mlp_hidden_act", "relu2")?.to_owned(),

            mamba_num_heads: get_usize(&root, "mamba_num_heads", CASCADE_MAMBA_HEADS)?,
            mamba_head_dim: get_usize(&root, "mamba_head_dim", CASCADE_MAMBA_HEAD_DIM)?,
            ssm_state_size: get_usize(&root, "ssm_state_size", CASCADE_SSM_STATE_SIZE)?,
            n_groups,
            conv_kernel,
            use_conv_bias,
            mamba_hidden_act: get_str(&root, "mamba_hidden_act", "silu")?.to_owned(),
            time_step_limit,

            num_attention_heads,
            num_key_value_heads,
            head_dim,

            n_routed_experts: get_usize(&root, "n_routed_experts", 0)?,
            n_shared_experts: get_usize(&root, "n_shared_experts", 1)?,
            num_experts_per_tok: get_usize(&root, "num_experts_per_tok", 0)?,
            moe_intermediate_size: get_usize(&root, "moe_intermediate_size", 0)?,
            moe_shared_expert_intermediate_size: get_usize(
                &root,
                "moe_shared_expert_intermediate_size",
                0,
            )?,
            routed_scaling_factor: get_f32(&root, "routed_scaling_factor", 1.0)?,
            n_group: get_usize(&root, "n_group", 1)?,
            topk_group: get_usize(&root, "topk_group", 1)?,
            norm_topk_prob: get_bool(&root, "norm_topk_prob", true)?,

            num_mamba_layers,
            num_moe_layers,
            num_attn_layers,
            num_mlp_layers,

            config_raw: cfg_raw.to_vec(),
            gen_config_raw: gen_raw.to_vec(),
        };
        cfg.validate_runtime()?;
        Ok(cfg)
    }

    pub fn validate_runtime(&self) -> Result<()> {
        if self.layer_norm_epsilon <= 0.0 || !self.layer_norm_epsilon.is_finite() {
            return Err(format!("invalid layer_norm_epsilon {}", self.layer_norm_epsilon).into());
        }
        if self.use_bias || self.mlp_bias || self.attention_bias {
            return Err("nemotron_h linear biases are not supported".into());
        }
        if self.mamba_hidden_act != "silu" {
            return Err(format!(
                "unsupported nemotron_h mamba_hidden_act '{}' (expected 'silu')",
                self.mamba_hidden_act
            )
            .into());
        }
        if self.mlp_hidden_act != "relu2" {
            return Err(format!(
                "unsupported nemotron_h mlp_hidden_act '{}' (expected 'relu2')",
                self.mlp_hidden_act
            )
            .into());
        }
        if self.num_mamba_layers > 0 {
            if self.mamba_num_heads != CASCADE_MAMBA_HEADS
                || self.mamba_head_dim != CASCADE_MAMBA_HEAD_DIM
                || self.ssm_state_size != CASCADE_SSM_STATE_SIZE
                || self.n_groups != CASCADE_N_GROUPS
                || self.conv_kernel != CASCADE_CONV_KERNEL
            {
                return Err(format!(
                    "nemotron_h Mamba-2 geometry ({}, {}, {}, {}, {}) does not match compiled Cascade 3 NemotronHOps kernels ({}, {}, {}, {}, {})",
                    self.mamba_num_heads,
                    self.mamba_head_dim,
                    self.ssm_state_size,
                    self.n_groups,
                    self.conv_kernel,
                    CASCADE_MAMBA_HEADS,
                    CASCADE_MAMBA_HEAD_DIM,
                    CASCADE_SSM_STATE_SIZE,
                    CASCADE_N_GROUPS,
                    CASCADE_CONV_KERNEL,
                )
                .into());
            }
        }
        if self.num_attn_layers > 0 {
            if self.num_attention_heads != CASCADE_Q_HEADS
                || self.num_key_value_heads != CASCADE_KV_HEADS
                || self.head_dim != CASCADE_HEAD_DIM
            {
                return Err(format!(
                    "nemotron_h GQA geometry ({}, {}, {}) does not match compiled Cascade 3 NemotronHOps kernels ({}, {}, {})",
                    self.num_attention_heads,
                    self.num_key_value_heads,
                    self.head_dim,
                    CASCADE_Q_HEADS,
                    CASCADE_KV_HEADS,
                    CASCADE_HEAD_DIM,
                )
                .into());
            }
        }
        if self.num_moe_layers > 0 {
            if self.n_routed_experts == 0 || self.n_routed_experts > 512 {
                return Err(format!(
                    "nemotron_h n_routed_experts={} out of supported range 1..=512",
                    self.n_routed_experts
                )
                .into());
            }
            let max_k = self.n_routed_experts.min(16);
            if self.num_experts_per_tok == 0 || self.num_experts_per_tok > max_k {
                return Err(format!(
                    "nemotron_h num_experts_per_tok={} out of supported range 1..={max_k}",
                    self.num_experts_per_tok
                )
                .into());
            }
            if self.n_group != 1 || self.topk_group != 1 {
                return Err(format!(
                    "nemotron_h grouped routing n_group={} topk_group={} is not supported (expected 1, 1)",
                    self.n_group, self.topk_group
                )
                .into());
            }
            if !self.norm_topk_prob {
                return Err("nemotron_h requires norm_topk_prob=true".into());
            }
            if self.moe_intermediate_size == 0 {
                return Err("nemotron_h moe_intermediate_size must be positive".into());
            }
            if self.n_shared_experts > 1 {
                return Err(format!(
                    "nemotron_h n_shared_experts={} > 1 is not supported",
                    self.n_shared_experts
                )
                .into());
            }
            if self.n_shared_experts == 1 && self.moe_shared_expert_intermediate_size == 0 {
                return Err("nemotron_h moe_shared_expert_intermediate_size must be positive".into());
            }
        }
        if self.num_mlp_layers > 0 && self.intermediate_size == 0 {
            return Err("nemotron_h intermediate_size must be positive for '-' MLP layers".into());
        }
        Ok(())
    }

    #[inline]
    pub fn mamba_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    #[inline]
    pub fn mamba_conv_dim(&self) -> usize {
        self.mamba_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    #[inline]
    pub fn mamba_proj_dim(&self) -> usize {
        self.mamba_inner() + self.mamba_conv_dim() + self.mamba_num_heads
    }

    #[inline]
    pub fn attn_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn attn_kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn is_eos(&self, tok: i32) -> bool {
        self.eos_token_ids.contains(&tok)
    }
}
