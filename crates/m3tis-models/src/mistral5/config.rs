//! Mistral 5 (`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B`) configuration parser from `params.json`.

use m3tis_format::json::{JsonVal, parse_json};
use std::error::Error;
use std::path::Path;

pub const EOS_TOKEN_ID: i32 = 2;
pub const BOS_TOKEN_ID: i32 = 1;
pub const THINK_OPEN_ID: i32 = 34;
pub const THINK_CLOSE_ID: i32 = 35;
pub const TOOL_CALLS_ID: i32 = 9;
pub const ARGS_ID: i32 = 32;
pub const CALL_ID_TOKEN: i32 = 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated Delta Product (`M` in `hybrid_layer_pattern`).
    Gdp { gdp_idx: usize },
    /// DSA Sparse MQA NoPE Attention (`*` in `hybrid_layer_pattern`).
    Dsa { dsa_idx: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    /// Mixer-only block (e.g. `M` immediately followed by `*`).
    None,
    /// Dense Clamped-Squared-ReLU FFN (`-`), stored under `layers.{ffn_slot}.ffn.ffn.*`.
    Dense { ffn_slot: usize },
    /// Latent Shortcut MXFP4 MoE (`E`), stored under `layers.{mixer_slot}.*` (fallback `layers.{ffn_slot}.*`).
    Moe { ffn_slot: usize, pack_layer: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_idx: usize,
    pub mixer_slot: usize,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

#[derive(Debug, Clone)]
pub struct Mistral5MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    pub dsa_fp8_indexer: bool,
    pub dsa_fp8_kv_cache: bool,
}

#[derive(Debug, Clone)]
pub struct Mistral5VisionConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub max_image_size: usize,
    pub rope_theta: f32,
    pub add_pre_mm_projector_layer_norm: bool,
    pub projector_gelu_tanh_approximate: bool,
}

#[derive(Debug, Clone)]
pub struct Mistral5Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_sublayers: usize,
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub clamp_scale: f32,
    pub unemb_logits_in_fp32: bool,

    // Wide residual
    pub num_residuals: usize,
    pub wide_max_forget: f32,

    // GDP
    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel_size: usize,
    pub gdp_num_householder: usize,
    pub gdp_decay_lower_bound: Option<f32>,

    // DSA
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    pub dsa_fp8_indexer: bool,
    pub dsa_fp8_kv_cache: bool,

    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub num_shared_experts: usize,
    pub shortcut_moe_pos1: bool,
    /// `false` for `"score"` (Nano: `sigmoid(logits) + bias`), `true` for `"logit"` (Flash: `logits + bias`).
    pub router_bias_on_logits: bool,

    // Block layout parsed from `hybrid_layer_pattern`
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<BlockSpec>,
    pub num_gdp_layers: usize,
    pub num_dsa_layers: usize,
    pub num_moe_layers: usize,

    pub mtp: Option<Mistral5MtpConfig>,
    pub vision: Option<Mistral5VisionConfig>,
}

impl Mistral5Config {
    pub fn from_ckpt_dir(dir: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = std::fs::read(dir.join("params.json"))?;
        Self::parse(&raw)
    }

    pub fn parse(raw: &[u8]) -> Result<Self, Box<dyn Error>> {
        let v = parse_json(raw).map_err(|e| format!("failed to parse Mistral 5 params.json: {e}"))?;
        let req_u = |obj: &JsonVal, key: &str| -> Result<usize, Box<dyn Error>> {
            obj.get_i64(key)
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| format!("params.json missing integer '{key}'").into())
        };
        let opt_u = |obj: &JsonVal, key: &str, def: usize| -> usize {
            obj.get_i64(key)
                .and_then(|x| usize::try_from(x).ok())
                .unwrap_or(def)
        };
        let req_f = |obj: &JsonVal, key: &str| -> Result<f32, Box<dyn Error>> {
            obj.get_f64(key)
                .map(|x| x as f32)
                .ok_or_else(|| format!("params.json missing float '{key}'").into())
        };

        let dim = req_u(&v, "dim")?;
        let hidden_dim = req_u(&v, "hidden_dim")?;
        let n_sublayers = req_u(&v, "n_layers")?;
        let head_dim = req_u(&v, "head_dim")?;
        let n_heads = req_u(&v, "n_heads")?;
        let n_kv_heads = req_u(&v, "n_kv_heads")?;
        let norm_eps = v.get_f64("norm_eps").unwrap_or(1e-5) as f32;
        let vocab_size = req_u(&v, "vocab_size")?;
        let max_position_embeddings = opt_u(&v, "max_position_embeddings", 1_048_576);
        let clamp_scale = v.get_f64("squared_relu_tanh_clamp_scale").unwrap_or(16.0) as f32;
        let unemb_logits_in_fp32 = v.get_bool("unemb_logits_in_fp32").unwrap_or(true);

        let wr = v
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .ok_or("params.json missing residual.wide_residual")?;
        let num_residuals = req_u(wr, "num_residuals")?;
        let wide_max_forget = wr
            .get("retention")
            .and_then(|r| r.get_f64("max_forget"))
            .unwrap_or(0.1) as f32;
        if num_residuals != 3 {
            return Err(format!("Mistral 5 expects num_residuals=3, got {num_residuals}").into());
        }

        let gdp = v.get("gdp").ok_or("params.json missing gdp")?;
        let gdp_n_qk_heads = req_u(gdp, "n_qk_heads")?;
        let gdp_n_v_heads = req_u(gdp, "n_v_heads")?;
        let gdp_qk_head_dim = req_u(gdp, "qk_head_dim")?;
        let gdp_v_head_dim = req_u(gdp, "v_head_dim")?;
        let gdp_conv_kernel_size = opt_u(gdp, "conv_kernel_size", 4);
        let gdp_num_householder = opt_u(gdp, "num_householder", 3);
        let gdp_decay_lower_bound = gdp
            .get("decay")
            .and_then(|d| d.get_f64("lower_bound"))
            .map(|x| x as f32);
        if gdp_n_qk_heads != gdp_n_v_heads || gdp_qk_head_dim != 128 || gdp_v_head_dim != 64 || gdp_conv_kernel_size != 4 {
            return Err(format!(
                "unsupported Mistral 5 GDP dims: qk_heads={gdp_n_qk_heads} v_heads={gdp_n_v_heads} qk_dim={gdp_qk_head_dim} v_dim={gdp_v_head_dim} conv={gdp_conv_kernel_size}"
            ).into());
        }

        let dsa = v.get("dsa").ok_or("params.json missing dsa")?;
        let dsa_topk = req_u(dsa, "topk")?;
        let dsa_n_heads = req_u(dsa, "n_heads")?;
        let dsa_head_dim = req_u(dsa, "head_dim")?;
        let dsa_norm_eps = dsa.get_f64("norm_eps").unwrap_or(1e-6) as f32;
        let dsa_fp8_indexer = dsa.get_bool("fp8_indexer").unwrap_or(true);
        let dsa_fp8_kv_cache = dsa.get_bool("fp8_kv_cache").unwrap_or(false);
        if head_dim != 256 || n_kv_heads != 1 || dsa_head_dim != 128 {
            return Err(format!(
                "unsupported Mistral 5 DSA dims: head_dim={head_dim} n_kv_heads={n_kv_heads} dsa_head_dim={dsa_head_dim}"
            ).into());
        }

        let moe = v.get("moe").ok_or("params.json missing moe")?;
        let num_experts = req_u(moe, "num_experts")?;
        let num_experts_per_tok = req_u(moe, "num_experts_per_tok")?;
        let routed_scale = req_f(moe, "routed_scale")?;
        let expert_hidden_dim = req_u(moe, "expert_hidden_dim")?;
        let expert_latent_dim = req_u(moe, "expert_latent_dim")?;
        let num_shared_experts = opt_u(moe, "num_shared_experts", 1);
        let shortcut_moe_pos1 = moe.get_bool("shortcut_moe_pos1").unwrap_or(true);
        let router_bias_on_logits = match moe.get_str("router_bias_space").unwrap_or("score") {
            "logit" => true,
            "score" => false,
            other => return Err(format!("unsupported moe.router_bias_space '{other}'").into()),
        };

        let pattern = v
            .get_str("hybrid_layer_pattern")
            .ok_or("params.json missing hybrid_layer_pattern")?
            .to_owned();
        let (blocks, num_gdp_layers, num_dsa_layers, num_moe_layers) =
            parse_hybrid_pattern(&pattern, n_sublayers)?;

        let mtp = if let Some(m) = v.get("mtp").filter(|m| !matches!(m, JsonVal::Null)) {
            let mdsa = m.get("dsa").unwrap_or(dsa);
            Some(Mistral5MtpConfig {
                n_layers: opt_u(m, "n_layers", 1),
                depth: opt_u(m, "depth", 3),
                is_moe: m.get_bool("is_moe").unwrap_or(true),
                shortcut_moe: m.get_bool("shortcut_moe").unwrap_or(false),
                dsa_topk: opt_u(mdsa, "topk", dsa_topk),
                dsa_n_heads: opt_u(mdsa, "n_heads", dsa_n_heads),
                dsa_head_dim: opt_u(mdsa, "head_dim", dsa_head_dim),
                dsa_norm_eps: mdsa.get_f64("norm_eps").unwrap_or(1e-6) as f32,
                dsa_fp8_indexer: mdsa.get_bool("fp8_indexer").unwrap_or(true),
                dsa_fp8_kv_cache: mdsa.get_bool("fp8_kv_cache").unwrap_or(dsa_fp8_kv_cache),
            })
        } else {
            None
        };

        let vision = if let Some(vis) = v
            .get("vision_encoder")
            .filter(|vis| !matches!(vis, JsonVal::Null))
        {
            Some(Mistral5VisionConfig {
                image_token_id: opt_u(vis, "image_token_id", 10) as u32,
                image_break_token_id: opt_u(vis, "image_break_token_id", 12) as u32,
                image_end_token_id: opt_u(vis, "image_end_token_id", 13) as u32,
                hidden_size: opt_u(vis, "hidden_size", 2048),
                intermediate_size: opt_u(vis, "intermediate_size", 6144),
                num_hidden_layers: opt_u(vis, "num_hidden_layers", 30),
                num_attention_heads: opt_u(vis, "num_attention_heads", 16),
                patch_size: opt_u(vis, "patch_size", 14),
                spatial_merge_size: opt_u(vis, "spatial_merge_size", 2),
                max_image_size: opt_u(vis, "max_image_size", 1540),
                rope_theta: vis.get_f64("rope_theta").unwrap_or(10000.0) as f32,
                add_pre_mm_projector_layer_norm: vis
                    .get_bool("add_pre_mm_projector_layer_norm")
                    .unwrap_or(true),
                projector_gelu_tanh_approximate: vis
                    .get_bool("projector_gelu_tanh_approximate")
                    .unwrap_or(true),
            })
        } else {
            None
        };

        Ok(Self {
            dim,
            hidden_dim,
            n_sublayers,
            head_dim,
            n_heads,
            n_kv_heads,
            norm_eps,
            vocab_size,
            max_position_embeddings,
            clamp_scale,
            unemb_logits_in_fp32,
            num_residuals,
            wide_max_forget,
            gdp_n_qk_heads,
            gdp_n_v_heads,
            gdp_qk_head_dim,
            gdp_v_head_dim,
            gdp_conv_kernel_size,
            gdp_num_householder,
            gdp_decay_lower_bound,
            dsa_topk,
            dsa_n_heads,
            dsa_head_dim,
            dsa_norm_eps,
            dsa_fp8_indexer,
            dsa_fp8_kv_cache,
            num_experts,
            num_experts_per_tok,
            routed_scale,
            expert_hidden_dim,
            expert_latent_dim,
            num_shared_experts,
            shortcut_moe_pos1,
            router_bias_on_logits,
            hybrid_layer_pattern: pattern,
            blocks,
            num_gdp_layers,
            num_dsa_layers,
            num_moe_layers,
            mtp,
            vision,
        })
    }

    #[inline]
    pub fn gdp_q_dim(&self) -> usize {
        self.gdp_n_qk_heads * self.gdp_qk_head_dim
    }

    #[inline]
    pub fn gdp_k_dim(&self) -> usize {
        self.gdp_n_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim
    }

    #[inline]
    pub fn gdp_v_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_num_householder * self.gdp_v_head_dim
    }

    #[inline]
    pub fn gdp_conv_dim(&self) -> usize {
        self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim()
    }

    #[inline]
    pub fn gdp_out_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_v_head_dim
    }

    #[inline]
    pub fn expert_w1_half_bytes(&self) -> usize {
        let half_n = self.expert_hidden_dim / 2;
        half_n * (self.expert_latent_dim / 2) + half_n * (self.expert_latent_dim / 32)
    }

    #[inline]
    pub fn expert_w2_bytes(&self) -> usize {
        self.expert_latent_dim * (self.expert_hidden_dim / 2)
            + self.expert_latent_dim * (self.expert_hidden_dim / 32)
    }

    /// Expected `M3TISPK4` `[w1_lo, w1_hi, w2]` logical lengths and 4K-aligned strides.
    pub fn pack_component_lens(&self) -> [usize; 3] {
        let h = self.expert_w1_half_bytes();
        [h, h, self.expert_w2_bytes()]
    }

    pub fn pack_component_strides(&self) -> [usize; 3] {
        self.pack_component_lens().map(|n| n.next_multiple_of(4096))
    }

    /// Total pack layers including MTP (`num_moe_layers + mtp_moe_layers`).
    pub fn total_pack_layers_with_mtp(&self) -> usize {
        let mtp_moe = self
            .mtp
            .as_ref()
            .filter(|m| m.is_moe)
            .map_or(0, |m| m.n_layers);
        self.num_moe_layers + mtp_moe
    }
}

/// Parse Mistral 5 `hybrid_layer_pattern` (`M` = GDP, `*` = DSA, `-` = dense FFN, `E` = MoE)
/// into decoder blocks, matching `blocks_of_sublayers` in Mistral's reference code.
pub fn parse_hybrid_pattern(
    pattern: &str,
    expected_sublayers: usize,
) -> Result<(Vec<BlockSpec>, usize, usize, usize), Box<dyn Error>> {
    let chars: Vec<char> = pattern.chars().collect();
    if chars.len() != expected_sublayers {
        return Err(format!(
            "hybrid_layer_pattern length {} != n_layers {}",
            chars.len(),
            expected_sublayers
        )
        .into());
    }
    let mut blocks = Vec::new();
    let mut gdp_idx = 0usize;
    let mut dsa_idx = 0usize;
    let mut moe_idx = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let mixer_slot = i;
        let mixer = match chars[i] {
            'M' => {
                let m = MixerKind::Gdp { gdp_idx };
                gdp_idx += 1;
                m
            }
            '*' => {
                let m = MixerKind::Dsa { dsa_idx };
                dsa_idx += 1;
                m
            }
            other => {
                return Err(format!(
                    "expected mixer ('M' or '*') at hybrid_layer_pattern[{i}], got '{other}'"
                )
                .into());
            }
        };
        i += 1;
        let ffn = if i < chars.len() {
            match chars[i] {
                '-' => {
                    let f = FfnKind::Dense { ffn_slot: i };
                    i += 1;
                    f
                }
                'E' => {
                    let f = FfnKind::Moe {
                        ffn_slot: i,
                        pack_layer: moe_idx,
                    };
                    moe_idx += 1;
                    i += 1;
                    f
                }
                'M' | '*' => FfnKind::None,
                other => {
                    return Err(format!(
                        "unexpected char '{other}' at hybrid_layer_pattern[{i}]"
                    )
                    .into());
                }
            }
        } else {
            FfnKind::None
        };
        blocks.push(BlockSpec {
            block_idx: blocks.len(),
            mixer_slot,
            mixer,
            ffn,
        });
    }
    Ok((blocks, gdp_idx, dsa_idx, moe_idx))
}
