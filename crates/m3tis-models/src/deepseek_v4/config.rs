use super::{Result, engram::EngramLayout};
use crate::engine::ChatTemplateKind;
use m3tis_format::{
    PackCatalog, PackVersion,
    json::{JsonVal, parse_json},
    tokenizer::BpeTokenizer,
};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    V41,
    V4,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertKind {
    Mxfp4,
    Mxfp8,
    Exl3,
}

#[derive(Clone, Debug)]
pub struct DsparkConfig {
    pub layers: usize,
    pub block_size: usize,
    pub noise_id: usize,
    pub markov_rank: usize,
    pub target_layers: Vec<usize>,
    pub experts: usize,
    pub topk: usize,
}

#[derive(Clone)]
pub struct DeepseekV4Config {
    pub dspark: Option<DsparkConfig>,
    pub variant: Variant,
    pub layers: usize,
    pub h: usize,
    pub inter: usize,
    pub vocab: usize,
    pub experts: usize,
    pub topk: usize,
    pub heads: usize,
    pub q_rank: usize,
    pub groups: usize,
    pub o_rank: usize,
    pub index_heads: usize,
    pub index_topk: usize,
    pub window: usize,
    pub max_positions: usize,
    pub ratios: Vec<usize>,
    pub kv_owner: Vec<usize>,
    pub index_source: Vec<bool>,
    pub candidate: Option<usize>,
    pub candidate_blocks: usize,
    pub hash_layers: usize,
    pub engram: Option<EngramLayout>,
    pub eps: f32,
    pub hc_eps: f32,
    pub iters: u32,
    pub limit: f32,
    pub route_scale: f32,
    pub theta: f32,
    pub compress_theta: f32,
    pub yarn: [f32; 4],
    pub block: [usize; 2],
    pub kind: ExpertKind,
    pub eos_tokens: Vec<i32>,
}

fn positive(o: &JsonVal, key: &str) -> Result<f32> {
    o.get_f64(key)
        .map(|v| v as f32)
        .filter(|x| x.is_finite() && *x > 0.)
        .ok_or_else(|| format!("invalid DeepSeek {key}").into())
}
fn ids(o: &JsonVal, key: &str) -> Result<Vec<usize>> {
    o.get(key)
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| format!("missing {key}"))?
        .iter()
        .map(|x| {
            x.as_f64()
                .filter(|i| i.fract() == 0. && (0.0..=16777216.).contains(i))
                .map(|v| v as usize)
                .ok_or_else(|| format!("invalid {key}").into())
        })
        .collect()
}
impl DeepseekV4Config {
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let root = parse_json(raw)?;
        let o = root.get("text_config").unwrap_or(&root);
        let variant = match root
            .get_str("model_type")
            .or_else(|| root.get("architectures")?.as_arr()?.first()?.as_str())
        {
            Some("deepseek_v41" | "deepseek_v41_text" | "DeepseekV41ForCausalLM") => Variant::V41,
            Some("deepseek_v4" | "DeepseekV4ForCausalLM") => Variant::V4,
            _ => return Err("expected DeepSeek-V4 or V4.1".into()),
        };
        let v41 = variant == Variant::V41;
        let dim = |key: &str| -> Result<usize> {
            o.get_f64(key)
                .filter(|v| v.fract() == 0. && (1.0..=16777216.).contains(v))
                .map(|v| v as usize)
                .ok_or_else(|| format!("invalid DeepSeek {key}").into())
        };
        for (k, n) in [
            ("head_dim", 512),
            ("index_head_dim", 128),
            ("qk_rope_head_dim", 64),
            ("hc_mult", 4),
            ("n_shared_experts", 1),
            ("num_key_value_heads", 1),
        ] {
            if dim(k)? != n {
                return Err(format!("unsupported {k}, expected {n}").into());
            }
        }
        let layers = dim("num_hidden_layers")?;
        let h = dim("hidden_size")?;
        let inter = dim("moe_intermediate_size")?;
        let experts = dim("n_routed_experts")?;
        let topk = dim("num_experts_per_tok")?;
        let heads = dim("num_attention_heads")?;
        let groups = dim("o_groups")?;
        let index_heads = dim("index_n_heads")?;
        let hash_layers = if v41 {
            0
        } else {
            o.get_f64("num_hash_layers")
                .filter(|x| x.fract() == 0. && *x >= 0. && *x <= layers as f64)
                .ok_or("invalid num_hash_layers")? as usize
        };
        if layers > 65535
            || topk > experts.min(32)
            || experts > 512
            || h % 32 != 0
            || inter % 32 != 0
            || heads % groups != 0
            || heads > 1024
            || !matches!(index_heads, 32 | 64)
            || o.get_str("scoring_func") != Some("sqrtsoftplus")
            || o.get_bool("norm_topk_prob") == Some(false)
            || o.get_bool("attention_bias") == Some(true)
            || o.get_str("hidden_act").is_some_and(|s| s != "silu")
        {
            return Err("unsupported DeepSeek attention or MoE geometry".into());
        }
        let mut ratios = ids(o, "compress_ratios")?;
        ratios.truncate(layers);
        if ratios.len() != layers {
            return Err("short compress_ratios".into());
        }
        let mut kv_owner: Vec<_> = (0..layers).collect();
        let mut index_source = vec![false; layers];
        let kv = if v41 {
            ids(o, "kv_source_layer_ids")?
        } else {
            vec![]
        };
        let ix = if v41 {
            ids(o, "index_source_layer_ids")?
        } else {
            vec![]
        };
        if kv.iter().chain(&ix).any(|&l| l >= layers || ratios[l] == 0)
            || kv.iter().any(|l| !ix.contains(l))
        {
            return Err("invalid source layers".into());
        }
        for (l, &r) in ratios.iter().enumerate() {
            match (v41, r) {
                (_, 0) => (),
                (true, 1 | 2) => {
                    if !kv.contains(&l) {
                        if l == 0 || ratios[l - 1] != r {
                            return Err("missing matching KV source".into());
                        }
                        kv_owner[l] = kv_owner[l - 1];
                    }
                    index_source[l] = ix.contains(&l);
                }
                (false, 4 | 128) => index_source[l] = r == 4,
                _ => return Err(format!("unsupported compression ratio {r}").into()),
            }
        }
        let candidate = o
            .get_i64("candidate_source_layer_id")
            .filter(|&i| i >= 0)
            .map(|i| i as usize);
        if candidate.is_some_and(|l| {
            !v41 || l >= layers
                || !index_source[l]
                || ratios[l] != 1
                || o.get_i64("candidate_block_size") != Some(8)
                || ratios[l..].iter().any(|&r| r > 1)
        }) {
            return Err("invalid candidate source".into());
        }
        let candidate_blocks = if candidate.is_some() {
            dim("candidate_topk_blocks")?
        } else {
            0
        };
        let yarn = if let Some(y) = o
            .get("rope_scaling")
            .or_else(|| o.get("rope_parameters")?.get("compress"))
        {
            [
                positive(y, "original_max_position_embeddings")?,
                positive(y, "factor")?,
                positive(y, "beta_fast")?,
                positive(y, "beta_slow")?,
            ]
        } else {
            [1., 1., 1., 1.]
        };
        let q = root.get("quantization_config").unwrap_or(&root);
        let kind = match q.get_str("quant_method") {
            Some("exl3") if q.get_str("codebook") == Some("mul1") => ExpertKind::Exl3,
            Some("modelopt") if q.get_str("quant_algo") == Some("MXFP8") => ExpertKind::Mxfp8,
            Some("fp8") | None => ExpertKind::Mxfp4,
            _ => return Err("unsupported DeepSeek quantization".into()),
        };
        let block = if v41 {
            [32, 32]
        } else if kind == ExpertKind::Mxfp8 {
            [1, 32]
        } else {
            [128, 128]
        };
        if q.get("weight_block_size").is_some() && ids(q, "weight_block_size")? != block {
            return Err("unexpected FP8 block size".into());
        }
        let engram = EngramLayout::from_config_json(&root).map_err(|e| e.to_string())?;
        if engram
            .as_ref()
            .is_some_and(|e| !v41 || e.layer_ids.iter().any(|&l| l >= layers))
        {
            return Err("invalid Engram layers".into());
        }
        let dspark = if v41
            && o.get_i64("num_nextn_predict_layers").unwrap_or(0) > 0
            && o.get_i64("dspark_block_size").unwrap_or(0) > 0
        {
            let optional = |key, default| match o.get(key) {
                None | Some(JsonVal::Null) => Ok(default),
                Some(v) if v.as_i64() == Some(0) => Ok(default),
                _ => dim(key),
            };
            let mut target_layers = ids(o, "dspark_target_layer_ids")?;
            // Upstream collects taps in backbone traversal order.
            target_layers.sort_unstable();
            let ds = DsparkConfig {
                layers: dim("num_nextn_predict_layers")?,
                block_size: dim("dspark_block_size")?,
                noise_id: o
                    .get_f64("dspark_noise_token_id")
                    .filter(|i| i.fract() == 0. && *i >= 0.)
                    .ok_or("invalid DSpark noise id")? as usize,
                markov_rank: dim("dspark_markov_rank")?,
                experts: optional("dspark_n_routed_experts", experts)?,
                topk: optional("dspark_num_experts_per_tok", topk)?,
                target_layers,
            };
            if ds.target_layers.is_empty()
                || ds.target_layers.iter().any(|&l| l >= layers)
                || ds.target_layers.windows(2).any(|a| a[0] == a[1])
                || ds.layers > 65535
                || ds.experts > 512
                || ds.topk > ds.experts.min(32)
                || ds.noise_id >= dim("vocab_size")?
            {
                return Err("invalid DeepSeek DSpark configuration".into());
            }
            Some(ds)
        } else {
            None
        };
        let mut eos_tokens = vec![1];
        if !v41
            && (root.get_i64("eos_token_id") == Some(128016)
                || root
                    .get("eos_token_id")
                    .and_then(JsonVal::as_arr)
                    .is_some_and(|a| a.iter().any(|v| v.as_i64() == Some(128016))))
        {
            eos_tokens.push(128016)
        }
        Ok(Self {
            variant,
            dspark,
            layers,
            h,
            inter,
            experts,
            topk,
            heads,
            groups,
            index_heads,
            hash_layers,
            ratios,
            kv_owner,
            index_source,
            candidate,
            candidate_blocks,
            yarn,
            kind,
            block,
            engram,
            eos_tokens,
            vocab: dim("vocab_size")?,
            q_rank: dim("q_lora_rank")?,
            o_rank: dim("o_lora_rank")?,
            index_topk: dim("index_topk")?,
            window: dim("sliding_window")?,
            max_positions: dim("max_position_embeddings")?,
            eps: positive(o, "rms_norm_eps")?,
            hc_eps: positive(o, "hc_eps")?,
            iters: dim("hc_sinkhorn_iters")? as u32,
            limit: positive(o, "swiglu_limit")?,
            route_scale: positive(o, "routed_scaling_factor")?,
            theta: positive(o, "rope_theta")?,
            compress_theta: positive(o, "compress_rope_theta")?,
        })
    }
    /// Whether the target's `next` token confirms a draft. An EOS always ends the accepted run.
    pub(super) fn accepts(&self, next: i32, draft: i32) -> bool {
        next == draft && !self.eos_tokens.contains(&next)
    }
    pub fn chat_template(&mut self, dir: &Path) -> Result<ChatTemplateKind> {
        if self.variant == Variant::V41 {
            return Ok(ChatTemplateKind::DeepseekV41);
        }
        let path = dir.join("tokenizer.json");
        if path.exists() {
            let tok = BpeTokenizer::from_path(&path)?;
            let ret = tok.token_id("<｜return｜>");
            if ret == Some(128016) && !self.eos_tokens.contains(&128016) {
                self.eos_tokens.push(128016)
            }
            if ret.is_some() || tok.token_id("<｜environment｜>").is_some() {
                return Ok(ChatTemplateKind::Intellect4);
            }
        }
        Ok(ChatTemplateKind::DeepseekV4Unsupported)
    }
    // REAP++ can narrow routed weights independently of the dense weights,
    // activation block size, and separate DSpark pack.
    pub(super) fn pack_kind(&self, cat: &PackCatalog) -> ExpertKind {
        match (self.kind, cat.version) {
            (ExpertKind::Mxfp8, PackVersion::V4Mxfp4) => ExpertKind::Mxfp4,
            _ => self.kind,
        }
    }

    pub fn check_pack(&self, cat: &PackCatalog) -> Result<()> {
        self.pack_inters(cat).map(|_| ())
    }

    pub fn check_dspark_pack(&self, cat: &PackCatalog) -> Result<()> {
        self.draft_config()?.check_pack(cat)
    }

    pub(super) fn draft_config(&self) -> Result<Self> {
        let ds = self
            .dspark
            .as_ref()
            .ok_or("checkpoint does not declare DSpark")?;
        // The MTP namespace shares the backbone geometry without compression or Engram.
        let mut draft = self.clone();
        draft.layers = ds.layers;
        draft.experts = ds.experts;
        draft.topk = ds.topk;
        draft.ratios = vec![0; ds.layers];
        draft.kv_owner = (0..ds.layers).collect();
        draft.index_source = vec![false; ds.layers];
        draft.engram = None;
        draft.candidate = None;
        Ok(draft)
    }

    pub(super) fn pack_inters(&self, cat: &PackCatalog) -> Result<Vec<i32>> {
        if self.kind != ExpertKind::Exl3 {
            return validate_mx_pack_geometry(self, cat);
        }
        let elems = self.h * self.inter;
        if matches!(cat.version, PackVersion::V4Mxfp4 | PackVersion::V5Mxfp8)
            || cat.layers != self.layers
            || cat.experts_per_layer != self.experts
            || cat.entries.len() != self.layers * self.experts
            || (0..self.layers).any(|l| cat.layer_live_count(l) < self.topk)
            || cat
                .entries
                .iter()
                .filter(|e| !e.is_pruned())
                .flat_map(|e| e.components)
                .any(|p| p.len != elems / 16 * p.k2 as usize)
        {
            return Err(format!(
                "DeepSeek pack does not match {:?} {}x{} experts, {}x{}, top_k={}",
                self.kind, self.layers, self.experts, self.h, self.inter, self.topk
            )
            .into());
        }
        Ok(Vec::new())
    }
}

/// Logical MX intermediate widths in pack order. Tombstones retain their expert IDs.
pub fn validate_mx_pack_geometry(c: &DeepseekV4Config, catalog: &PackCatalog) -> Result<Vec<i32>> {
    let divisor = match (c.pack_kind(catalog), catalog.version) {
        (ExpertKind::Mxfp4, PackVersion::V4Mxfp4) => 2,
        (ExpertKind::Mxfp8, PackVersion::V5Mxfp8) => 1,
        _ => {
            return Err(format!(
                "DeepSeek {:?} cannot use {:?} MX pack",
                c.kind, catalog.version
            )
            .into());
        }
    };
    let align = c.block[1].max(32);
    if c.h == 0
        || c.h > i32::MAX as usize
        || c.h % 32 != 0
        || c.inter == 0
        || c.inter % 32 != 0
        || c.inter > i32::MAX as usize
        || c.layers == 0
        || c.topk == 0
        || c.topk > c.experts
        || catalog.layers != c.layers
        || catalog.experts_per_layer != c.experts
        || c.layers.checked_mul(c.experts) != Some(catalog.entries.len())
    {
        return Err("invalid DeepSeek MX pack dimensions".into());
    }
    let row_bytes = c.h / divisor + c.h / 32;
    let full = row_bytes
        .checked_mul(c.inter)
        .and_then(|n| n.checked_next_multiple_of(m3tis_format::SECTOR_BYTES))
        .ok_or("DeepSeek MX expert size overflow")?;
    if catalog.max_strides.iter().any(|&s| s == 0 || s > full) {
        return Err(format!(
            "DeepSeek MX strides {:?} outside 1..={full}",
            catalog.max_strides
        )
        .into());
    }
    crate::engine::validate_pack_live_experts(catalog, c.topk, "DeepSeek")?;
    let mut inters = Vec::with_capacity(catalog.entries.len());
    for (key, entry) in catalog.entries.iter().enumerate() {
        if entry.is_pruned() {
            if entry
                .components
                .iter()
                .any(|p| p.len != 0 || p.aligned_len != 0)
            {
                return Err(format!("partial DeepSeek MX tombstone {key}").into());
            }
            inters.push(0);
            continue;
        }
        let [gate, up, down] = entry.components.map(|p| p.len);
        let width = gate / row_bytes;
        if gate != up
            || gate % row_bytes != 0
            || !(align..=c.inter).contains(&width)
            || width % align != 0
            || width % 32 != 0
            || down != c.h * (width / divisor + width / 32)
            || entry
                .components
                .iter()
                .zip(catalog.max_strides)
                .any(|(p, stride)| p.len > p.aligned_len || p.aligned_len > stride)
        {
            return Err(format!(
                "invalid DeepSeek MX expert {key} lengths [{gate}, {up}, {down}] for width {width}, expected a multiple of {align} up to {}",
                c.inter
            ).into());
        }
        inters.push(width as i32);
    }
    Ok(inters)
}
