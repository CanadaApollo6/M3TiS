//! Model-agnostic inference engine boundary for M3TiS.
//!
//! Each supported model family implements [`InferenceEngine`], encapsulating its own concrete
//! GPU forward pass, KV/recurrent state, and speculative drafter while exposing one uniform
//! interface to the OpenAI/SSE HTTP server and CLI.

use crate::glm53::{ForwardOpts, GenerateResult, Glm53LoadOptions, Glm53Model, Glm53State, LoadSummary};
use crate::inkling2::Inkling2LoopEngine;
use crate::qwen35_moe::Qwen35MoeEngine;
use crate::vision::{EncodedImage, VisionEmbedSpan, VisionSpec};
use m3tis_cache::PoolStats;
use m3tis_cuda::CudaContext;
use m3tis_format::image::DecodedImage;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Unified load options shared across model architectures.
pub type LoadOptions = Glm53LoadOptions;

/// Supported (and planned) model architecture families detected from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Glm5Next,
    Qwen35Dense,
    Qwen35Moe,
    Qwen4Exp,
    MiMoV2,
    Inkling2Loop,
}

impl ModelArch {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelArch::Glm5Next => "glm5_next",
            ModelArch::Qwen35Dense => "qwen3_5",
            ModelArch::Qwen35Moe => "qwen3_5_moe",
            ModelArch::Qwen4Exp => "qwen4_exp",
            ModelArch::MiMoV2 => "mimo_v2",
            ModelArch::Inkling2Loop => "inkling2_loop",
        }
    }

    pub fn default_chat_template(self) -> ChatTemplateKind {
        match self {
            ModelArch::Glm5Next => ChatTemplateKind::Glm5,
            ModelArch::Qwen35Dense => ChatTemplateKind::ChatMlQwen38,
            ModelArch::Qwen35Moe
            | ModelArch::Qwen4Exp
            | ModelArch::MiMoV2 => ChatTemplateKind::ChatMl,
            ModelArch::Inkling2Loop => ChatTemplateKind::Inkling2,
        }
    }
}

/// Chat prompt & tool-call serialization dialect for a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    /// GLM-5.3 `[gMASK]<sop><|system|>/<|user|>/<|assistant|>/<|observation|>` with `<tool_call>` XML.
    Glm5,
    /// Qwen / ChatML `<|im_start|>/<|im_end|>`.
    ChatMl,
    /// Qwen3.8 dense ChatML `<|im_start|>/<|im_end|>` with `reasoning_effort` system instructions (`xhigh` / `medium` / `low`).
    ChatMlQwen38,
    /// Inkling-2 `<|message_system|>/<|message_user|>/<|message_model|>/<|content_thinking|>/<|content_invoke_tool_json|>`.
    Inkling2,
}

/// Live server health snapshot returned by `GET /health`.
#[derive(Debug, Clone, Copy)]
pub struct EngineHealth {
    pub arch: &'static str,
    pub drafter: bool,
    pub vision: bool,
    pub max_ctx: usize,
    pub vram_slots: usize,
    pub ram_slots: usize,
    pub vram_am_pinned: usize,
    pub ram_am_pinned: usize,
}

/// Model-agnostic streaming generation request.
#[derive(Debug, Clone, Copy)]
pub struct GenerateRequest<'a> {
    pub prompt_tokens: &'a [i32],
    pub vision_spans: &'a [VisionEmbedSpan<'a>],
    pub max_tokens: usize,
    pub max_drafts: usize,
    pub conf_threshold: f64,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub fwd_opts: ForwardOpts,
}

/// Common runtime boundary implemented by every M3TiS model backend.
///
/// Each implementation owns both its model weights and its mutable sequence/KV state so
/// callers (`m3tis serve`, CLI commands) never pass paired `(model, state)` handles around.
pub trait InferenceEngine {
    fn arch(&self) -> ModelArch;
    fn chat_template(&self) -> ChatTemplateKind;
    fn load_summary(&self) -> &LoadSummary;
    fn max_ctx(&self) -> usize;
    fn has_drafter(&self) -> bool;
    fn vision_spec(&self) -> Option<VisionSpec> {
        None
    }
    fn encode_images(&mut self, images: &[DecodedImage]) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
        if images.is_empty() {
            Ok(Vec::new())
        } else {
            Err("this model does not have a vision encoder".into())
        }
    }
    fn pool_stats(&self) -> PoolStats;
    fn expert_hits(&self) -> &[u64];
    fn health(&self) -> EngineHealth;
    /// Optional `(open_think_id, close_think_id)` special token IDs if `<think>`/`</think>` are single tokens.
    fn think_token_ids(&self) -> Option<(i32, i32)>;
    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>>;
}

/// GLM-5.3-Flash engine owning both `Glm53Model` weights/caches and `Glm53State` KV/KDA/DSA state.
pub struct Glm53Engine {
    pub model: Glm53Model,
    pub state: Glm53State,
}

impl Glm53Engine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let (model, state) = Glm53Model::load(ctx, ckpt_dir, pack_path, opts)?;
        Ok(Self { model, state })
    }
}

impl InferenceEngine for Glm53Engine {
    fn arch(&self) -> ModelArch {
        ModelArch::Glm5Next
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::Glm5
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.model.load_summary
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.model.drafter.is_some()
    }

    fn pool_stats(&self) -> PoolStats {
        self.model.pool_stats()
    }

    fn expert_hits(&self) -> &[u64] {
        &self.model.pool.expert_hits
    }

    fn health(&self) -> EngineHealth {
        let ls = &self.model.load_summary;
        EngineHealth {
            arch: self.arch().as_str(),
            drafter: self.model.drafter.is_some(),
            vision: false,
            max_ctx: self.state.max_ctx,
            vram_slots: ls.vram_slots,
            ram_slots: ls.ram_slots,
            vram_am_pinned: self.model.pool.vram_cache.protected_count(),
            ram_am_pinned: self.model.pool.ram_cache.protected_count(),
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((154841, 154842))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        if !req.vision_spans.is_empty() {
            return Err("this model does not have a vision encoder".into());
        }
        self.model.generate_stream(
            &mut self.state,
            req.prompt_tokens,
            req.max_tokens,
            req.max_drafts,
            req.conf_threshold,
            req.temperature,
            req.top_p,
            req.seed,
            req.fwd_opts,
            on_token,
        )
    }
}

/// Detect the model architecture from `<ckpt_dir>/config.json` with zero external crates.
pub fn detect_model_arch(ckpt_dir: &Path) -> Result<ModelArch, Box<dyn Error>> {
    let cfg_path = ckpt_dir.join("config.json");
    if !cfg_path.exists() {
        return Ok(ModelArch::Glm5Next);
    }
    let text = fs::read_to_string(&cfg_path)?;
    detect_model_arch_from_json(&text)
}

pub fn detect_model_arch_from_json(json_text: &str) -> Result<ModelArch, Box<dyn Error>> {
    // Check `model_type` values anywhere in config.json (preferring text_config if both appear).
    let mut found_types: Vec<String> = Vec::new();
    let needle = "\"model_type\"";
    let mut rest = json_text;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        if let Some(colon) = after.find(':') {
            let vpart = after[colon + 1..].trim_start();
            if let Some(stripped) = vpart.strip_prefix('"') {
                if let Some(endq) = stripped.find('"') {
                    found_types.push(stripped[..endq].to_string());
                }
            }
        }
        rest = &rest[idx + needle.len()..];
    }

    for mt in &found_types {
        match mt.as_str() {
            "glm5_next" | "glm5_next_text" | "glm4_moe" => return Ok(ModelArch::Glm5Next),
            "qwen3_5_moe" | "qwen3_5_moe_text" => return Ok(ModelArch::Qwen35Moe),
            "qwen3_5" | "qwen3_5_text" => return Ok(ModelArch::Qwen35Dense),
            "qwen4_exp" | "qwen4_exp_text" => return Ok(ModelArch::Qwen4Exp),
            "mimo_v2" => return Ok(ModelArch::MiMoV2),
            "inkling2_loop" | "inkling2_loop_text" => return Ok(ModelArch::Inkling2Loop),
            _ => {}
        }
    }

    Err(format!(
        "unsupported or unrecognized model_type in config.json (found: {:?})",
        found_types
    )
    .into())
}

/// Open the appropriate [`InferenceEngine`] implementation for `<ckpt_dir>`.
pub fn open_engine(
    ctx: &Arc<CudaContext>,
    ckpt_dir: &Path,
    pack_path: &Path,
    opts: &LoadOptions,
) -> Result<Box<dyn InferenceEngine>, Box<dyn Error>> {
    let arch = detect_model_arch(ckpt_dir)?;
    match arch {
        ModelArch::Glm5Next => Ok(Box::new(Glm53Engine::load(ctx, ckpt_dir, pack_path, opts)?)),
        ModelArch::Qwen35Dense | ModelArch::Qwen35Moe => {
            Ok(Box::new(Qwen35MoeEngine::load(ctx, ckpt_dir, pack_path, opts)?))
        }
        ModelArch::Inkling2Loop => Ok(Box::new(Inkling2LoopEngine::load(ctx, ckpt_dir, opts)?)),
        other => Err(format!(
            "detected architecture '{}' from config.json, which is not yet wired into this build of M3TiS",
            other.as_str()
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_model_arch_from_config_json() {
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"glm5_next_text"},"model_type":"glm5_next"}"#)
                .unwrap(),
            ModelArch::Glm5Next
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"qwen3_5_moe_text"}}"#).unwrap(),
            ModelArch::Qwen35Moe
        );
        assert_eq!(
            detect_model_arch_from_json(
                r#"{"vision_config":{"model_type":"qwen3_5_vision"},"text_config":{"model_type":"qwen3_5_text"},"model_type":"qwen3_5"}"#
            )
            .unwrap(),
            ModelArch::Qwen35Dense
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"qwen4_exp_text"}}"#).unwrap(),
            ModelArch::Qwen4Exp
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"model_type":"mimo_v2"}"#).unwrap(),
            ModelArch::MiMoV2
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"inkling2_loop_text"}}"#).unwrap(),
            ModelArch::Inkling2Loop
        );
        assert!(detect_model_arch_from_json(r#"{"model_type":"unknown_arch"}"#).is_err());
    }
}
