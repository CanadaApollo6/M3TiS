use super::Result;
use m3tis_format::json::{JsonVal, parse_json};

pub(crate) const D: usize = 4096;
pub(crate) const VOCAB: usize = 201216;
pub(crate) const LAYERS: usize = 43;
pub(crate) const HEADS: usize = 64;
pub(crate) const Q_RANK: usize = 1024;
pub(crate) const KV_RANK: usize = 512;
pub(crate) const ROPE: usize = 64;
pub(crate) const MLA_NOPE: usize = 192;
pub(crate) const MLA_V: usize = 256;
pub(crate) const IDX_DIM: usize = 128;
pub(crate) const IDX_TOPK: usize = 2048;
pub(crate) const C128: usize = 128;
pub(crate) const SWA: usize = 128;
pub(crate) const SWA_RING: usize = 512;
pub(crate) const MLA_STRIDE: usize = KV_RANK + ROPE;
pub(crate) const O_GROUPS: usize = 8;
pub(crate) const O_RANK: usize = 1024;
pub(crate) const EXPERTS: usize = 512;
pub(crate) const TOP_K: usize = 10;
pub(crate) const LATENT: usize = 2048;
pub(crate) const DENSE_FFN: usize = 14336;
pub(crate) const HC_STREAMS: usize = 4;
pub(crate) const HC_MIXES: usize = 24;
pub(crate) const PREFILL_ROWS: usize = 256;
pub(crate) const DECODE_ROWS: usize = 8;
pub const PREFILL_BATCH: usize = 4096;
pub(super) const DRAFT_LAYERS: usize = 3;
pub(super) const MARKOV_RANK: usize = 256;
pub(super) const FIRST_DRAFT_PACK_LAYER: usize = LAYERS - 1;

pub(super) struct DsparkConfig {
    pub(super) block_size: usize,
    pub(super) noise_id: i32,
    pub(super) target_layers: [usize; DRAFT_LAYERS],
}

impl DsparkConfig {
    pub(super) fn parse(bytes: &[u8]) -> Result<Self> {
        let obj = parse_json(bytes)?;
        let block_size = obj
            .get_i64("dspark_block_size")
            .filter(|n| (1..DECODE_ROWS as i64).contains(n))
            .ok_or("invalid ERNIE-5.5 DSpark block size")? as usize;
        let noise_id = obj
            .get_i64("dspark_noise_token_id")
            .filter(|n| (0..VOCAB as i64).contains(n))
            .ok_or("invalid ERNIE-5.5 DSpark noise token")? as i32;
        let ids = obj
            .get("dspark_target_layer_ids")
            .and_then(JsonVal::as_arr)
            .filter(|ids| ids.len() == DRAFT_LAYERS)
            .ok_or("expected three ERNIE-5.5 DSpark target layers")?;
        let mut target_layers = [0; DRAFT_LAYERS];
        for (slot, id) in ids.iter().enumerate() {
            target_layers[slot] =
                id.as_i64()
                    .filter(|id| (0..LAYERS as i64).contains(id))
                    .ok_or("invalid ERNIE-5.5 DSpark target layer")? as usize;
        }
        if target_layers.windows(2).any(|ids| ids[0] >= ids[1])
            || obj.get_i64("dspark_markov_rank") != Some(MARKOV_RANK as i64)
        {
            return Err("unsupported ERNIE-5.5 DSpark target layers or Markov rank".into());
        }
        Ok(Self {
            block_size,
            noise_id,
            target_layers,
        })
    }
}

pub(crate) struct Ernie55Config {
    pub(crate) compress_ratios: [i64; LAYERS],
    pub(crate) max_positions: usize,
    pub(crate) eps: f32,
    pub(crate) hc_eps: f32,
    pub(crate) sinkhorn_iters: u32,
    pub(crate) situ_beta: f32,
    pub(crate) situ_linear_beta: f32,
    pub(crate) rope_theta: f32,
    pub(crate) compress_rope_theta: f32,
    pub(crate) yarn_orig_positions: f32,
    pub(crate) yarn_factor: f32,
    pub(crate) yarn_beta_fast: f32,
    pub(crate) yarn_beta_slow: f32,
}

fn positive(obj: &JsonVal, key: &str) -> Result<f32> {
    obj.get_f64(key)
        .map(|n| n as f32)
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or_else(|| format!("invalid ERNIE-5.5 config field {key}").into())
}

impl Ernie55Config {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let obj = parse_json(bytes)?;
        if obj.get_str("model_type") != Some("ernie5_5_moe") {
            return Err("expected ernie5_5_moe config".into());
        }
        // These dimensions define the layouts compiled into Ernie55Ops.
        for (key, expected) in [
            ("num_hidden_layers", LAYERS),
            ("hidden_size", D),
            ("vocab_size", VOCAB),
            ("num_attention_heads", HEADS),
            ("q_lora_rank", Q_RANK),
            ("head_dim", KV_RANK),
            ("qk_rope_head_dim", ROPE),
            ("hybrid_mla_num_attention_heads", HEADS),
            ("hybrid_mla_q_lora_rank", Q_RANK),
            ("hybrid_mla_kv_lora_rank", KV_RANK),
            ("hybrid_mla_qk_nope_head_dim", MLA_NOPE),
            ("hybrid_mla_qk_rope_head_dim", ROPE),
            ("hybrid_mla_v_head_dim", MLA_V),
            ("index_n_heads", HEADS),
            ("index_head_dim", IDX_DIM),
            ("index_topk", IDX_TOPK),
            ("sliding_window", SWA),
            ("o_groups", O_GROUPS),
            ("o_lora_rank", O_RANK),
            ("n_routed_experts", EXPERTS),
            ("num_experts_per_tok", TOP_K),
            ("moe_latent_size", LATENT),
            ("moe_intermediate_size", LATENT),
            ("intermediate_size", DENSE_FFN),
            ("hc_mult", HC_STREAMS),
            ("first_k_dense_replace", 1),
            ("n_shared_experts", 1),
        ] {
            if obj.get_i64(key) != Some(expected as i64) {
                return Err(
                    format!("unsupported ERNIE-5.5 config {key}, expected {expected}").into(),
                );
            }
        }
        let ratios = obj
            .get("compress_ratios")
            .and_then(JsonVal::as_arr)
            .filter(|v| v.len() == LAYERS)
            .ok_or("expected 43 compress_ratios")?;
        let mut compress_ratios = [0; LAYERS];
        for (i, ratio) in ratios.iter().enumerate() {
            let expected = if i != 0 && i % 7 == 0 {
                -2
            } else {
                C128 as i64
            };
            if ratio.as_i64() != Some(expected) {
                return Err(format!("unsupported ERNIE-5.5 attention at layer {i}").into());
            }
            compress_ratios[i] = expected;
        }
        let yarn = obj
            .get("rope_scaling")
            .ok_or("missing ERNIE-5.5 rope_scaling")?;
        if yarn.get_str("type") != Some("yarn")
            || obj.get_f64("rope_theta").unwrap_or(0.0) <= 1.0
            || obj.get_f64("compress_rope_theta").unwrap_or(0.0) <= 1.0
        {
            return Err("unsupported ERNIE-5.5 RoPE configuration".into());
        }
        let situ_beta = positive(&obj, "activation_situ_beta")?;
        let situ_linear_beta = positive(&obj, "activation_situ_linear_beta")?;
        if situ_beta != 4.0 || situ_linear_beta != 25.0 {
            return Err(format!(
                "unsupported ERNIE-5.5 SiTU parameters ({situ_beta}, {situ_linear_beta}); routed MXFP4 kernels require (4, 25)"
            )
            .into());
        }
        Ok(Self {
            compress_ratios,
            max_positions: obj
                .get_i64("max_position_embeddings")
                .filter(|n| (1..=1048576).contains(n))
                .ok_or("invalid max_position_embeddings")? as usize,
            eps: positive(&obj, "rms_norm_eps")?,
            hc_eps: positive(&obj, "hc_eps")?,
            sinkhorn_iters: obj
                .get_i64("hc_sinkhorn_iters")
                .filter(|n| (1..=100).contains(n))
                .ok_or("invalid hc_sinkhorn_iters")? as u32,
            situ_beta,
            situ_linear_beta,
            rope_theta: positive(&obj, "rope_theta")?,
            compress_rope_theta: positive(&obj, "compress_rope_theta")?,
            yarn_orig_positions: positive(yarn, "original_max_position_embeddings")?,
            yarn_factor: positive(yarn, "factor")?,
            yarn_beta_fast: positive(yarn, "beta_fast")?,
            yarn_beta_slow: positive(yarn, "beta_slow")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ernie55_checkpoint_config() {
        let path = std::env::var_os("M3TIS_ERNIE55_TEST_CHECKPOINT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
                let slim = home.join(".cache/m3tis/models/ERNIE-5.5-Flash-Preview-M3TiS-v2");
                if slim.is_dir() {
                    slim
                } else {
                    home.join(".cache/m3tis/models/ERNIE-5.5-Flash-Preview")
                }
            })
            .join("config.json");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("checkpoint fixture unavailable at {}", path.display());
                return;
            }
            Err(err) => panic!("{}: {err}", path.display()),
        };
        let cfg = Ernie55Config::parse(&bytes).unwrap();
        assert_eq!(cfg.max_positions, 1_048_576);
        assert_eq!(cfg.compress_ratios.iter().filter(|&&r| r == -2).count(), 6);
        assert_eq!(cfg.yarn_factor, 16.0);
        assert_eq!(cfg.compress_rope_theta, 160_000.0);
        assert_eq!(cfg.rope_theta, 8_000_000.0);
        let bad = String::from_utf8(bytes)
            .unwrap()
            .replace("\"activation_situ_beta\": 4.0", "\"activation_situ_beta\": 3.0");
        assert!(Ernie55Config::parse(bad.as_bytes()).is_err());
    }
}
