//! On-demand streaming native vision encoders for M3TiS.
//!
//! Architecture invariants:
//! - **0 MiB idle VRAM overhead**: vision weights are NEVER resident at startup or during
//!   text-only requests. When a request includes images, the vision tower streams one ViT
//!   block at a time from safetensors into reusable single-block GPU buffers (<180 MiB peak
//!   VRAM even for 27-layer ViTs and EXL3-quantized vision towers), produces compact BF16
//!   visual embeddings, and drops every GPU buffer before returning.
//! - **Multi-architecture support**:
//!   - [`VisionSpec::Qwen3Vl`]: Qwen3.5 / Qwen3.8 (`Qwen3.8-27B`, `Ornith-1.5-35B` EXL3+F16,
//!     `Ornith-1.5-122B` BF16, upcoming `Qwen3.8-Flash-Next`) with exact 3D interleaved M-RoPE.
//!   - [`VisionSpec::Inkling2`]: Inkling-2 (`Inkling-2-Mini`, upcoming `Inkling-2-Small`)
//!     Perception-Encoder ViT with CLS token, 1-indexed `(W, H)` pairwise 2D RoPE, and LayerScale.

pub mod deepseek_v41_vision;
use deepseek_v41_vision::{DeepseekV41VisionConfig, encode_deepseek_v41_images};
pub mod inkling2_vision;
pub mod muse_glimmer_vision;
pub mod pixtral;
pub mod qwen3_vl;

use crate::vision::inkling2_vision::{encode_inkling2_images, Inkling2VisionConfig};
use crate::vision::muse_glimmer_vision::{encode_muse_glimmer_images, MuseGlimmerVisionConfig};
use crate::vision::pixtral::{encode_pixtral_images, PixtralVisionConfig};
use crate::vision::qwen3_vl::{encode_qwen3_vl_images, Qwen3VlVisionConfig};
use m3tis_cuda::exl3::{Codebook, Exl3MoeKernels};
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::vision::VisionKernels;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::image::{DecodedImage, Sha256};
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Planned token count & spatial grid for a single image (computed on CPU in microseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionImageLayout {
    /// Number of LLM placeholder tokens this image occupies in `prompt_tokens`.
    pub token_count: usize,
    /// `[t, h, w]` grid (`[1, patch_h, patch_w]` for Qwen3-VL; `[1, rows, cols]` for Inkling-2).
    pub grid_thw: [usize; 3],
}

/// Encoded visual embeddings for one image returned by [`encode_images_on_demand`].
#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub grid_thw: [usize; 3],
    pub token_count: usize,
    pub hidden_size: usize,
    /// Tightly packed `[token_count, hidden_size]` BF16 visual embeddings in host RAM.
    pub embeds_bf16: Vec<u16>,
    /// Canonical SHA-256 content hash of the source decoded image (for prefix-cache safety).
    pub content_sha256: [u8; 32],
}

/// One vision embedding span spliced into an LLM prompt at `[token_start .. token_start + token_len)`.
#[derive(Debug, Clone, Copy)]
pub struct VisionEmbedSpan<'a> {
    pub token_start: usize,
    pub token_len: usize,
    pub grid_thw: [usize; 3],
    pub embeds_bf16: &'a [u16],
    pub content_sha256: [u8; 32],
}

/// Compute the canonical 32-byte SHA-256 identity of an encoded visual span from its source
/// image digest, 3D spatial grid (`grid_thw`), and exact BF16 embedding bytes.
///
/// Binding the encoded embeddings guarantees any change in vision weights, `preprocessor_config.json`,
/// or `processor_config.json` automatically invalidates cached multimodal prefixes.
pub fn encoded_vision_sha256(
    source_sha256: &[u8; 32],
    grid_thw: [usize; 3],
    embeds_bf16: &[u16],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"M3TISVIS_EMB_V1");
    hasher.update(source_sha256);
    for &d in &grid_thw {
        hasher.update(&(d as u64).to_le_bytes());
    }
    hasher.update(&(embeds_bf16.len() as u64).to_le_bytes());
    #[cfg(target_endian = "little")]
    unsafe {
        let bytes = std::slice::from_raw_parts(
            embeds_bf16.as_ptr() as *const u8,
            embeds_bf16.len() * 2,
        );
        hasher.update(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    for &v in embeds_bf16 {
        hasher.update(&v.to_le_bytes());
    }
    hasher.finalize()
}

/// Compact prefix-cache fingerprint for one vision span (`(token_start, token_len, bound_sha256)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionSpanKey {
    pub token_start: usize,
    pub token_len: usize,
    pub content_sha256: [u8; 32],
}

impl VisionSpanKey {
    #[inline]
    pub fn from_span(s: &VisionEmbedSpan<'_>) -> Self {
        Self {
            token_start: s.token_start,
            token_len: s.token_len,
            content_sha256: encoded_vision_sha256(&s.content_sha256, s.grid_thw, s.embeds_bf16),
        }
    }
}

/// Validate persisted or cached `VisionSpanKey` metadata against `prompt_len`:
/// non-zero `token_len`, checked `token_start + token_len <= prompt_len`, ordered & non-overlapping.
pub fn validate_vision_span_keys(prompt_len: usize, spans: &[VisionSpanKey]) -> Result<(), String> {
    let mut prev_end = 0usize;
    for (idx, sp) in spans.iter().enumerate() {
        if sp.token_len == 0 {
            return Err(format!("vision span key {idx} has zero token_len"));
        }
        let end = sp
            .token_start
            .checked_add(sp.token_len)
            .ok_or_else(|| format!("vision span key {idx} token range overflow"))?;
        if end > prompt_len {
            return Err(format!(
                "vision span key {idx} range {}..{} exceeds prompt_len {prompt_len}",
                sp.token_start, end
            ));
        }
        if sp.token_start < prev_end {
            return Err(format!(
                "vision span key {idx} starts at {} before previous span end {prev_end}",
                sp.token_start
            ));
        }
        prev_end = end;
    }
    Ok(())
}

/// Validate every vision span against `(prompt_len, hidden_size)` before cache lookup or state mutation:
/// - `[token_start .. token_start + token_len)` must fit in `0..=prompt_len` without overflow.
/// - Spans must be ordered and non-overlapping (`prev_end <= token_start`).
/// - `embeds_bf16.len()` must equal `token_len * hidden_size` exactly.
pub fn validate_vision_spans(
    prompt_len: usize,
    hidden_size: usize,
    spans: &[VisionEmbedSpan<'_>],
) -> Result<(), String> {
    let mut prev_end = 0usize;
    for (idx, sp) in spans.iter().enumerate() {
        if sp.token_len == 0 {
            return Err(format!("vision span {idx} has zero token_len"));
        }
        let end = sp
            .token_start
            .checked_add(sp.token_len)
            .ok_or_else(|| format!("vision span {idx} token range overflow"))?;
        if end > prompt_len {
            return Err(format!(
                "vision span {idx} range {}..{} exceeds prompt_len {prompt_len}",
                sp.token_start, end
            ));
        }
        if sp.token_start < prev_end {
            return Err(format!(
                "vision span {idx} starts at {} before previous span end {prev_end}",
                sp.token_start
            ));
        }
        let need = sp
            .token_len
            .checked_mul(hidden_size)
            .ok_or_else(|| format!("vision span {idx} embedding size overflow"))?;
        if sp.embeds_bf16.len() != need {
            return Err(format!(
                "vision span {idx} embeds_bf16 len {} != token_len ({}) * hidden_size ({hidden_size}) = {need}",
                sp.embeds_bf16.len(),
                sp.token_len
            ));
        }
        prev_end = end;
    }
    Ok(())
}

/// Check whether a cached prefix of length `prefix_len` with `cached_spans` is collision-free
/// for precomputed incoming `req_keys`:
/// 1. `prefix_len` must not split inside any vision span in either cached or incoming request.
/// 2. The ordered list of vision spans inside `[0..prefix_len)` must match identically (including bound SHA-256).
pub fn vision_prefix_keys_compatible(
    prefix_len: usize,
    cached_spans: &[VisionSpanKey],
    req_keys: &[VisionSpanKey],
) -> bool {
    if cached_spans.is_empty() && req_keys.is_empty() {
        return true;
    }
    let mut c_in: Vec<VisionSpanKey> = Vec::new();
    for &cs in cached_spans {
        if cs.token_start < prefix_len {
            let Some(end) = cs.token_start.checked_add(cs.token_len) else {
                return false;
            };
            if cs.token_len == 0 || end > prefix_len {
                return false; // never slice mid-image or accept corrupt zero/overflow span
            }
            c_in.push(cs);
        }
    }
    let mut r_in: Vec<VisionSpanKey> = Vec::new();
    for &rs in req_keys {
        if rs.token_start < prefix_len {
            let Some(end) = rs.token_start.checked_add(rs.token_len) else {
                return false;
            };
            if rs.token_len == 0 || end > prefix_len {
                return false;
            }
            r_in.push(rs);
        }
    }
    c_in == r_in
}

/// Check whether a cached prefix of length `prefix_len` with `cached_spans` is collision-free
/// for an incoming request with `req_spans`.
pub fn vision_prefix_compatible(
    prefix_len: usize,
    cached_spans: &[VisionSpanKey],
    req_spans: &[VisionEmbedSpan<'_>],
) -> bool {
    if cached_spans.is_empty() && req_spans.is_empty() {
        return true;
    }
    let req_keys: Vec<VisionSpanKey> = req_spans.iter().map(VisionSpanKey::from_span).collect();
    vision_prefix_keys_compatible(prefix_len, cached_spans, &req_keys)
}

/// Vision tower specification detected from `<ckpt_dir>` (only `Some` when weights actually exist).
#[derive(Debug, Clone)]
pub enum VisionSpec {
    Qwen3Vl(Qwen3VlVisionConfig),
    Inkling2(Inkling2VisionConfig),
    Pixtral(PixtralVisionConfig),
    DeepseekV41(DeepseekV41VisionConfig),
    MuseGlimmer(MuseGlimmerVisionConfig),
}

impl VisionSpec {
    pub fn arch_name(&self) -> &'static str {
        match self {
            VisionSpec::Qwen3Vl(_) => "qwen3_vl",
            VisionSpec::Inkling2(_) => "inkling2_vision",
            VisionSpec::DeepseekV41(_) => "deepseek_v41_vision",
            VisionSpec::Pixtral(_) => "pixtral",
            VisionSpec::MuseGlimmer(_) => "muse_glimmer_vision",
        }
    }

    pub fn image_token_id(&self) -> i32 {
        match self {
            VisionSpec::Qwen3Vl(c) => c.image_token_id,
            VisionSpec::Inkling2(c) => c.image_token_id,
            VisionSpec::DeepseekV41(c) => c.image_token_id,
            VisionSpec::Pixtral(c) => c.image_token_id,
            VisionSpec::MuseGlimmer(c) => c.image_token_id,
        }
    }

    /// Pure-CPU layout plan (microseconds): returns the exact LLM placeholder token count & grid.
    pub fn plan_image(&self, img: &DecodedImage) -> Result<VisionImageLayout, String> {
        match self {
            VisionSpec::Qwen3Vl(c) => c.plan_image(img),
            VisionSpec::Inkling2(c) => c.plan_image(img),
            VisionSpec::DeepseekV41(c) => c.plan_image(img),
            VisionSpec::Pixtral(c) => c.plan_image(img),
            VisionSpec::MuseGlimmer(c) => c.plan_image(img),
        }
    }

    /// Canonical fingerprint tag capturing every parsed vision/preprocessor configuration field
    /// without re-reading files from disk.
    pub fn fingerprint_tag(&self) -> String {
        match self {
            VisionSpec::Qwen3Vl(c) => format!(
                "q3vl:d={}:h={}:i={}:nh={}:hd={}:ps={}:tp={}:sm={}:np={}:pg={}:oh={}:rt={:08x}:eps={:08x}:px={}-{}:m={:08x},{:08x},{:08x}:s={:08x},{:08x},{:08x}:tok={},{},{}",
                c.depth,
                c.hidden_size,
                c.intermediate_size,
                c.num_heads,
                c.head_dim,
                c.patch_size,
                c.temporal_patch_size,
                c.spatial_merge_size,
                c.num_position_embeddings,
                c.pos_grid_side,
                c.out_hidden_size,
                c.rope_theta.to_bits(),
                c.layer_norm_eps.to_bits(),
                c.min_pixels,
                c.max_pixels,
                c.image_mean[0].to_bits(),
                c.image_mean[1].to_bits(),
                c.image_mean[2].to_bits(),
                c.image_std[0].to_bits(),
                c.image_std[1].to_bits(),
                c.image_std[2].to_bits(),
                c.image_token_id,
                c.vision_start_token_id,
                c.vision_end_token_id,
            ),
            VisionSpec::Inkling2(c) => format!(
                "ink2v:l={}:h={}:i={}:nh={}:hd={}:ps={}:ms={}:ch={}:cw={}:pg={}:ph={}:th={}:eps={:08x}:rt={:08x}:m={:08x},{:08x},{:08x}:s={:08x},{:08x},{:08x}:tok={}",
                c.num_hidden_layers,
                c.hidden_size,
                c.intermediate_size,
                c.num_attention_heads,
                c.head_dim,
                c.patch_size,
                c.merge_size,
                c.cell_height,
                c.cell_width,
                c.posemb_grid_size,
                c.projection_hidden_dim,
                c.text_hidden_size,
                c.layer_norm_eps.to_bits(),
                c.rope_theta.to_bits(),
                c.image_mean[0].to_bits(),
                c.image_mean[1].to_bits(),
                c.image_mean[2].to_bits(),
                c.image_std[0].to_bits(),
                c.image_std[1].to_bits(),
                c.image_std[2].to_bits(),
                c.image_token_id,
            ),
            VisionSpec::DeepseekV41(c) => format!("deepseek_v41_vision_v1:{c:?}"),
            VisionSpec::Pixtral(c) => format!(
                "pixtral:l={}:h={}:i={}:nh={}:ps={}:sm={}:ms={}:th={}:rt={:08x}:pn={}:gt={}:tok={},{},{}",
                c.num_hidden_layers,
                c.hidden_size,
                c.intermediate_size,
                c.num_attention_heads,
                c.patch_size,
                c.spatial_merge_size,
                c.max_image_size,
                c.text_hidden_size,
                c.rope_theta.to_bits(),
                u8::from(c.add_pre_mm_projector_layer_norm),
                u8::from(c.projector_gelu_tanh_approximate),
                c.image_token_id,
                c.image_break_token_id,
                c.image_end_token_id,
            ),
            VisionSpec::MuseGlimmer(c) => {
                let win_bits: String = c
                    .layer_is_window
                    .iter()
                    .map(|&w| if w { '1' } else { '0' })
                    .collect();
                format!(
                    "mgv:l={}:h={}:i={}:nh={}:hd={}:ps={}:pt={}:ms={}:pe={}x{}:ij={}:oh={}:ph={}:th={}:eps={:08x}:teps={:08x}:rt={:08x}:act={},{}:mt={}:rf={:08x}:m={:08x},{:08x},{:08x}:s={:08x},{:08x},{:08x}:tok={}:w={win_bits}",
                    c.num_hidden_layers,
                    c.hidden_size,
                    c.intermediate_size,
                    c.num_attention_heads,
                    c.head_dim,
                    c.patch_size,
                    c.patch_temporal,
                    c.merge_size,
                    c.pos_emb_height,
                    c.pos_emb_width,
                    u8::from(c.use_ij_pos_encoding),
                    c.out_hidden_size,
                    c.projector_hidden_size,
                    c.text_hidden_size,
                    c.layer_norm_eps.to_bits(),
                    c.text_rms_norm_eps.to_bits(),
                    c.rope_theta.to_bits(),
                    c.hidden_act as i32,
                    c.projector_hidden_act as i32,
                    c.max_image_tokens,
                    c.rescale_factor.to_bits(),
                    c.image_mean[0].to_bits(),
                    c.image_mean[1].to_bits(),
                    c.image_mean[2].to_bits(),
                    c.image_std[0].to_bits(),
                    c.image_std[1].to_bits(),
                    c.image_std[2].to_bits(),
                    c.image_token_id,
                )
            }
        }
    }
}

/// Detect whether `<ckpt_dir>` has an active, weight-backed vision tower.
///
/// Pruned text-only checkpoints (such as `GLM-5.3-Flash-Uncensored-M3TiS-v2`, which retains
/// `vision_config` in `config.json` but has 0 `model.visual.*` safetensors) return `Ok(None)`.
pub fn detect_vision_spec(ckpt_dir: &Path) -> Result<Option<VisionSpec>, Box<dyn Error>> {
    let params_path = ckpt_dir.join("params.json");
    if params_path.exists() {
        if let Ok(m5) = crate::mistral5::config::Mistral5Config::from_ckpt_dir(ckpt_dir) {
            if let Some(vc) = &m5.vision {
                let st = SafetensorsIndex::open_dir(ckpt_dir)?;
                if st.tensors.contains_key("vision_encoder.patch_conv.weight") {
                    return Ok(Some(VisionSpec::Pixtral(PixtralVisionConfig::from_mistral5(
                        vc, m5.dim,
                    ))));
                }
            }
            return Ok(None);
        }
    }
    let cfg_path = ckpt_dir.join("config.json");
    if !cfg_path.exists() {
        return Ok(None);
    }
    let cfg_raw = fs::read(&cfg_path)?;
    let root = parse_json(&cfg_raw)?;
    let Some(vc) = root.get("vision_config") else {
        return Ok(None);
    };
    if matches!(vc, JsonVal::Null) {
        return Ok(None);
    }
    let st = SafetensorsIndex::open_dir(ckpt_dir)?;
    detect_vision_spec_from_parsed(ckpt_dir, &root, &st)
}

/// Detect whether `<ckpt_dir>` has an active, weight-backed vision tower using caller-supplied
/// `config.json` bytes and an already-opened [`SafetensorsIndex`] (avoids reopening either path).
pub fn detect_vision_spec_from_loaded(
    ckpt_dir: &Path,
    cfg_raw: &[u8],
    st: &SafetensorsIndex,
) -> Result<Option<VisionSpec>, Box<dyn Error>> {
    let root = parse_json(cfg_raw)?;
    detect_vision_spec_from_parsed(ckpt_dir, &root, st)
}

fn detect_vision_spec_from_parsed(
    ckpt_dir: &Path,
    root: &JsonVal,
    st: &SafetensorsIndex,
) -> Result<Option<VisionSpec>, Box<dyn Error>> {
    let Some(vc) = root.get("vision_config") else {
        return Ok(None);
    };
    if matches!(vc, JsonVal::Null) {
        return Ok(None);
    }

    let vtype = vc.get_str("model_type").unwrap_or("");
    let root_type = root.get_str("model_type").unwrap_or("");

    if vtype == "deepseek_v41_vision" || root_type == "deepseek_v41" {
        if vc.get_i64("num_hidden_layers").unwrap_or(0) <= 0 ||
            !["vision.patch_embed.proj.weight", "aligner.w1.weight", "image_start", "image_end", "image_newline"]
                .iter().all(|&name| st.tensors.contains_key(name)) {
            return Ok(None);
        }
        return Ok(Some(VisionSpec::DeepseekV41(DeepseekV41VisionConfig::parse(root, vc)?)));
    }
    let text_type = root.get("text_config").and_then(|tc| tc.get_str("model_type"));
    let inkling_type = |ty| matches!(ty, "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text");
    if vtype == "inkling2_vision" || inkling_type(root_type) || text_type.is_some_and(inkling_type) {
        if !st
            .tensors
            .contains_key("model.visual.backbone.embeddings.patch_embedding.weight")
        {
            return Ok(None);
        }
        let cfg = Inkling2VisionConfig::from_dir(ckpt_dir, root, vc)?;
        return Ok(Some(VisionSpec::Inkling2(cfg)));
    }

    if matches!(
        vtype,
        "qwen3_5"
            | "qwen3_5_moe_vision"
            | "qwen3_5_vision"
            | "qwen3_vl"
            | "qwen3_vl_moe"
            | "qwen4_exp"
            | "qwen4_exp_vision"
            | "qwen4_moe"
            | "qwen4_moe_vision"
    ) || matches!(root_type, "qwen3_5" | "qwen3_5_moe" | "qwen4_exp" | "qwen4_moe")
    {
        if !st.tensors.contains_key("model.visual.patch_embed.proj.weight") {
            return Ok(None);
        }
        let cfg = Qwen3VlVisionConfig::from_dir(ckpt_dir, root, vc)?;
        return Ok(Some(VisionSpec::Qwen3Vl(cfg)));
    }

    if vtype == "muse_glimmer_vision"
        || root_type == "muse_glimmer"
        || text_type == Some("muse_glimmer_text")
    {
        if !st
            .tensors
            .contains_key("model.vision_tower.patch_embedder.patch_embedding.weight")
        {
            return Ok(None);
        }
        let cfg = MuseGlimmerVisionConfig::from_dir(ckpt_dir, root, vc)?;
        return Ok(Some(VisionSpec::MuseGlimmer(cfg)));
    }

    Ok(None)
}

/// Stream the checkpoint's vision tower on demand, encode `images` into BF16 embeddings,
/// and release all temporary GPU buffers before returning.
#[allow(clippy::too_many_arguments)]
pub fn encode_images_on_demand(
    spec: &VisionSpec,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    linear: &LinearKernels,
    exl3: Option<&Exl3MoeKernels>,
    ckpt_dir: &Path,
    images: &[DecodedImage],
) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let vis = VisionKernels::load(ctx)?;
    let st = SafetensorsIndex::open_dir(ckpt_dir)?;
    match spec {
        VisionSpec::Qwen3Vl(cfg) => {
            encode_qwen3_vl_images(cfg, ctx, stream, linear, exl3, &vis, &st, images)
        }
        VisionSpec::Inkling2(cfg) => {
            encode_inkling2_images(cfg, ctx, stream, linear, &vis, &st, images)
        }
        VisionSpec::DeepseekV41(cfg) => {
            encode_deepseek_v41_images(cfg, ctx, stream, linear, &vis, &st, images)
        }
        VisionSpec::Pixtral(cfg) => {
            encode_pixtral_images(cfg, ctx, stream, linear, &vis, &st, images)
        }
        VisionSpec::MuseGlimmer(cfg) => {
            encode_muse_glimmer_images(cfg, ctx, stream, linear, &vis, &st, images)
        }
    }
}

// =================================================================================================
// Shared On-Demand Vision Tensor Loaders (BF16, F16, and EXL3 Trellis -> BF16)
// =================================================================================================

#[inline]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

#[inline]
pub(crate) fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub(crate) fn round_up_64(n: usize) -> usize {
    (n + 63) & !63
}

/// Load a 1D/ND BF16 or F16 tensor from safetensors directly into a device BF16 buffer.
pub(crate) fn load_tensor_as_bf16(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    name: &str,
) -> Result<(DeviceBuf, Vec<usize>), Box<dyn Error>> {
    let loc = st
        .get(name)
        .map_err(|e| format!("missing vision tensor {name}: {e}"))?;
    let shape = loc.shape.clone();
    let raw = st.read_vec(name)?;
    match loc.dtype.as_str() {
        "BF16" => {
            let dst = ctx.alloc_device(raw.len())?;
            unsafe {
                stream.htod_async(dst.ptr(), raw.as_ptr(), raw.len())?;
            }
            stream.synchronize()?;
            Ok((dst, shape))
        }
        "F16" => {
            let elems = raw.len() / 2;
            let tmp = ctx.alloc_device(raw.len())?;
            let dst = ctx.alloc_device(raw.len())?;
            unsafe {
                stream.htod_async(tmp.ptr(), raw.as_ptr(), raw.len())?;
            }
            vis.f16_to_bf16(stream, tmp.ptr(), dst.ptr(), elems)?;
            stream.synchronize()?;
            Ok((dst, shape))
        }
        "F32" => {
            let elems = raw.len() / 4;
            let mut bf = Vec::with_capacity(elems);
            for chunk in raw.chunks_exact(4) {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                bf.push(f32_to_bf16(f));
            }
            let dst = ctx.alloc_device(bf.len() * 2)?;
            unsafe {
                stream.htod_async(dst.ptr(), bf.as_ptr() as *const u8, bf.len() * 2)?;
            }
            stream.synchronize()?;
            Ok((dst, shape))
        }
        other => Err(format!("unsupported vision tensor dtype {other} for {name}").into()),
    }
}

/// Validate logical `(n, k)` dimensions of a dense vision weight header before allocation/padding.
pub(crate) fn validate_dense_linear_shape(
    name: &str,
    shape: &[usize],
    expected_n: usize,
    expected_k: usize,
) -> Result<(usize, usize), String> {
    if shape.len() < 2 {
        return Err(format!("vision weight {name} has <2 dims: {shape:?}"));
    }
    let n = shape[0];
    let k = shape[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("vision weight {name} shape overflow: {shape:?}"))?;
    if n != expected_n || k != expected_k {
        return Err(format!(
            "vision weight {name} logical shape [{n}, {k}] (raw {shape:?}) != expected [{expected_n}, {expected_k}]"
        ));
    }
    Ok((n, k))
}

/// Validate EXL3 vision trellis header shape, logical `(n, k)`, 128-tile alignment, and half-bitwidth
/// before uploading or calling `Exl3MoeKernels::dequant_to_bf16_chunk`.
pub(crate) fn validate_exl3_trellis_shape(
    name: &str,
    shape: &[usize],
    expected_n: usize,
    expected_k: usize,
    max_k: usize,
    chunk_n: usize,
) -> Result<(usize, usize, usize), String> {
    if shape.len() != 3 || shape[2] == 0 || shape[2] % 8 != 0 {
        return Err(format!("invalid EXL3 vision trellis shape {shape:?} for {name}"));
    }
    let k_dim = shape[0]
        .checked_mul(16)
        .ok_or_else(|| format!("EXL3 vision weight {name} K overflow"))?;
    let n_dim = shape[1]
        .checked_mul(16)
        .ok_or_else(|| format!("EXL3 vision weight {name} N overflow"))?;
    let k2 = shape[2] / 8;
    if !matches!(k2, 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16) {
        return Err(format!("invalid EXL3 vision half-bitwidth k2={k2} for {name}"));
    }
    if n_dim != expected_n || k_dim != expected_k {
        return Err(format!(
            "EXL3 vision weight {name} logical shape [{n_dim}, {k_dim}] != expected [{expected_n}, {expected_k}]"
        ));
    }
    if k_dim == 0 || n_dim == 0 || k_dim % 128 != 0 || n_dim % 128 != 0 || chunk_n == 0 || chunk_n % 128 != 0 {
        return Err(format!(
            "EXL3 vision weight {name} shape [{n_dim}, {k_dim}] (chunk_n={chunk_n}) is not 128-aligned"
        ));
    }
    if k_dim > max_k {
        return Err(format!(
            "EXL3 vision weight {name} K={k_dim} exceeds scratch max_k={max_k}"
        ));
    }
    Ok((n_dim, k_dim, k2))
}

/// Load a 1D/ND BF16 or F16 tensor from safetensors, validating its header element count before upload.
pub(crate) fn load_tensor_as_bf16_checked(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    name: &str,
    expected_elems: usize,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let loc = st
        .get(name)
        .map_err(|e| format!("missing vision tensor {name}: {e}"))?;
    let elems = loc
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("vision tensor {name} shape overflow: {:?}", loc.shape))?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| format!("vision tensor {name} expected byte size overflow"))?;
    if elems != expected_elems {
        return Err(format!(
            "vision tensor {name} shape {:?} ({elems} elems) != expected {expected_elems} elems",
            loc.shape
        )
        .into());
    }
    let (buf, _) = load_tensor_as_bf16(ctx, stream, vis, st, name)?;
    if buf.len() != expected_bytes {
        return Err(format!(
            "vision tensor {name} buffer bytes {} != expected {expected_bytes}",
            buf.len()
        )
        .into());
    }
    Ok(buf)
}

/// Reusable scratch buffer for dequantizing EXL3 vision matrices on checkpoints like Ornith-1.5-35B.
pub(crate) struct VisionExl3Scratch {
    tmp_f32: DeviceBuf,
    chunk_n: usize,
    max_k: usize,
}

impl VisionExl3Scratch {
    pub(crate) fn new(ctx: &Arc<CudaContext>, max_k: usize, chunk_n: usize) -> Result<Self, Box<dyn Error>> {
        // Exl3MoeKernels::dequant_to_bf16_chunk needs chunk_n * k_dim * 4 bytes of tmp_f32
        let tmp_f32 = ctx.alloc_device(chunk_n * max_k * 4)?;
        Ok(Self {
            tmp_f32,
            chunk_n,
            max_k,
        })
    }
}

/// Load a linear projection weight (`{base}.weight` in BF16/F16/F32 OR `{base}.trellis` in EXL3) as
/// row-major BF16 `[expected_n, pk]` (with `pk = round_up_64(expected_k)` when `pad_k_to_64`),
/// validating logical `(expected_n, expected_k)` and EXL3 tile alignment from the header before
/// allocating, padding, or launching dequantization kernels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_linear_as_bf16_checked(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    vis: &VisionKernels,
    exl3: Option<&Exl3MoeKernels>,
    exl3_scratch: Option<&VisionExl3Scratch>,
    st: &SafetensorsIndex,
    base_name: &str,
    pad_k_to_64: bool,
    expected_n: usize,
    expected_k: usize,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let expected_pk = if pad_k_to_64 {
        round_up_64(expected_k)
    } else {
        expected_k
    };
    let w_name = format!("{base_name}.weight");
    if let Ok(loc) = st.get(&w_name) {
        let (n, k) = validate_dense_linear_shape(&w_name, &loc.shape, expected_n, expected_k)?;
        let (buf, _) = load_tensor_as_bf16(ctx, stream, vis, st, &w_name)?;
        let expect_raw_bytes = n
            .checked_mul(k)
            .and_then(|e| e.checked_mul(2))
            .ok_or_else(|| format!("vision weight {w_name} byte size overflow"))?;
        if buf.len() != expect_raw_bytes {
            return Err(format!(
                "vision weight {w_name} buffer bytes {} != expected {expect_raw_bytes} ({n}x{k})",
                buf.len()
            )
            .into());
        }
        if expected_pk == k {
            return Ok(buf);
        }
        let padded = ctx.alloc_device(n * expected_pk * 2)?;
        vis.pad_rows_bf16(stream, buf.ptr(), padded.ptr(), n, k, expected_pk)?;
        stream.synchronize()?;
        return Ok(padded);
    }

    let tr_name = format!("{base_name}.trellis");
    let tr_loc = st
        .get(&tr_name)
        .map_err(|_| format!("missing vision weight {w_name} or {tr_name}"))?;
    let exl3 = exl3.ok_or_else(|| format!("EXL3 vision weight {tr_name} requires Exl3MoeKernels"))?;
    let deq = exl3_scratch.ok_or_else(|| format!("EXL3 vision weight {tr_name} missing scratch"))?;

    let (n_dim, k_dim, k2) = validate_exl3_trellis_shape(
        &tr_name,
        &tr_loc.shape,
        expected_n,
        expected_k,
        deq.max_k,
        deq.chunk_n,
    )?;
    let kt = tr_loc.shape[0];
    let nt = tr_loc.shape[1];
    let cb = if st.tensors.contains_key(&format!("{base_name}.mul1")) {
        Codebook::Mul1
    } else {
        Codebook::Mcg
    };

    let suh_raw = st.read_vec(&format!("{base_name}.suh"))?;
    let svh_raw = st.read_vec(&format!("{base_name}.svh"))?;
    let tr_raw = st.read_vec(&tr_name)?;
    let expect_tr = kt * nt * tr_loc.shape[2] * 2;
    if suh_raw.len() != k_dim * 2 || svh_raw.len() != n_dim * 2 || tr_raw.len() != expect_tr {
        return Err(format!(
            "EXL3 vision weight {base_name} byte length mismatch (suh={}, svh={}, trellis={})",
            suh_raw.len(),
            svh_raw.len(),
            tr_raw.len()
        )
        .into());
    }
    let d_suh = ctx.alloc_device(suh_raw.len())?;
    let d_svh = ctx.alloc_device(svh_raw.len())?;
    let d_tr = ctx.alloc_device(tr_raw.len())?;
    unsafe {
        stream.htod_async(d_suh.ptr(), suh_raw.as_ptr(), suh_raw.len())?;
        stream.htod_async(d_svh.ptr(), svh_raw.as_ptr(), svh_raw.len())?;
        stream.htod_async(d_tr.ptr(), tr_raw.as_ptr(), tr_raw.len())?;
    }

    let out = ctx.alloc_device(n_dim * k_dim * 2)?;
    let mut n0 = 0usize;
    while n0 < n_dim {
        let nc = (n_dim - n0).min(deq.chunk_n);
        exl3.dequant_to_bf16_chunk(
            stream,
            d_tr.ptr(),
            d_suh.ptr(),
            d_svh.ptr(),
            deq.tmp_f32.ptr(),
            out.at(n0 * k_dim * 2),
            k_dim,
            n_dim,
            n0,
            nc,
            k2,
            cb,
        )?;
        n0 += nc;
    }
    stream.synchronize()?;

    if expected_pk == k_dim {
        Ok(out)
    } else {
        let padded = ctx.alloc_device(n_dim * expected_pk * 2)?;
        vis.pad_rows_bf16(stream, out.ptr(), padded.ptr(), n_dim, k_dim, expected_pk)?;
        stream.synchronize()?;
        Ok(padded)
    }
}

/// Optional BF16/F16 bias vector loader (`None` if tensor is absent), checking exact length when present.
pub(crate) fn load_opt_bias_bf16_checked(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    name: &str,
    expected_elems: usize,
) -> Result<Option<DeviceBuf>, Box<dyn Error>> {
    if !st.tensors.contains_key(name) {
        return Ok(None);
    }
    let buf = load_tensor_as_bf16_checked(ctx, stream, vis, st, name, expected_elems)?;
    Ok(Some(buf))
}

/// Compute 4-tap separable bilinear interpolation indices & weights for a 2D learned position grid
/// of shape `(side, side)` evaluated at patch coordinate `(row, col)` on a `(grid_h, grid_w)` grid.
///
/// Exact match to HuggingFace `transformers/vision_utils.py::get_vision_interpolation_indices_and_weights`.
#[inline]
pub(crate) fn bilinear_pos_taps(
    row: usize,
    col: usize,
    grid_h: usize,
    grid_w: usize,
    side: usize,
    align_corners: bool,
) -> ([i32; 4], [f32; 4]) {
    let axis = |idx: usize, size: usize| -> ([usize; 2], [f32; 2]) {
        let src = if align_corners {
            (idx as f32) * ((side - 1) as f32) / ((size.saturating_sub(1)).max(1) as f32)
        } else {
            ((idx as f32) + 0.5) * (side as f32) / (size as f32) - 0.5
        };
        let fl = src.floor();
        let d0 = (src - fl).abs();
        let d1 = (src - (fl + 1.0)).abs();
        let t0 = (fl as isize).clamp(0, (side - 1) as isize) as usize;
        let t1 = ((fl as isize) + 1).clamp(0, (side - 1) as isize) as usize;
        let w0 = (1.0 - d0).max(0.0);
        let w1 = (1.0 - d1).max(0.0);
        ([t0, t1], [w0, w1])
    };
    let (ht, hw) = axis(row, grid_h);
    let (wt, ww) = axis(col, grid_w);
    let indices = [
        (ht[0] * side + wt[0]) as i32,
        (ht[0] * side + wt[1]) as i32,
        (ht[1] * side + wt[0]) as i32,
        (ht[1] * side + wt[1]) as i32,
    ];
    let weights = [hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]];
    (indices, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_prefix_compatibility_blocks_image_collisions_and_mid_splits() {
        let h_a = [1u8; 32];
        let h_b = [2u8; 32];
        let emb_a = vec![0u16; 16];
        let mut emb_changed = vec![0u16; 16];
        emb_changed[0] = 0x3C00;
        let req_same = vec![VisionEmbedSpan {
            token_start: 10,
            token_len: 16,
            grid_thw: [1, 8, 8],
            embeds_bf16: &emb_a,
            content_sha256: h_a,
        }];
        let cached = vec![VisionSpanKey::from_span(&req_same[0])];
        let req_diff = vec![VisionEmbedSpan {
            token_start: 10,
            token_len: 16,
            grid_thw: [1, 8, 8],
            embeds_bf16: &emb_a,
            content_sha256: h_b,
        }];
        let req_changed_emb = vec![VisionEmbedSpan {
            token_start: 10,
            token_len: 16,
            grid_thw: [1, 8, 8],
            embeds_bf16: &emb_changed,
            content_sha256: h_a,
        }];
        let req_changed_grid = vec![VisionEmbedSpan {
            token_start: 10,
            token_len: 16,
            grid_thw: [1, 4, 16],
            embeds_bf16: &emb_a,
            content_sha256: h_a,
        }];

        // Text-only system prefix BEFORE image (len=10) is compatible across both images!
        assert!(vision_prefix_compatible(10, &cached, &req_same));
        assert!(vision_prefix_compatible(10, &cached, &req_diff));
        // Mid-image split (len=18) is NEVER valid!
        assert!(!vision_prefix_compatible(18, &cached, &req_same));
        // Full image prefix (len=30): valid ONLY when SHA-256, embeddings, AND grid_thw all match!
        assert!(vision_prefix_compatible(30, &cached, &req_same));
        assert!(!vision_prefix_compatible(30, &cached, &req_diff));
        assert!(!vision_prefix_compatible(30, &cached, &req_changed_emb));
        assert!(!vision_prefix_compatible(30, &cached, &req_changed_grid));

        // Overflowing cached span range must return false instead of panicking/wrapping!
        let bad_cached = vec![VisionSpanKey {
            token_start: 5,
            token_len: usize::MAX,
            content_sha256: h_a,
        }];
        assert!(!vision_prefix_compatible(30, &bad_cached, &req_same));
        assert!(validate_vision_span_keys(30, &bad_cached).is_err());
        assert!(validate_vision_span_keys(30, &cached).is_ok());
    }

    #[test]
    fn validate_vision_spans_rejects_bad_ranges_lengths_and_overlaps() {
        let emb_ok = vec![0u16; 4 * 8];
        let emb_short = vec![0u16; 4 * 8 - 1];
        let valid = vec![
            VisionEmbedSpan {
                token_start: 2,
                token_len: 4,
                grid_thw: [1, 4, 4],
                embeds_bf16: &emb_ok,
                content_sha256: [1u8; 32],
            },
            VisionEmbedSpan {
                token_start: 6,
                token_len: 4,
                grid_thw: [1, 4, 4],
                embeds_bf16: &emb_ok,
                content_sha256: [2u8; 32],
            },
        ];
        assert!(validate_vision_spans(12, 8, &valid).is_ok());

        // Zero-length span must be rejected (cannot advance M-RoPE positions for zero image tokens)
        let zero_len = vec![VisionEmbedSpan {
            token_start: 1,
            token_len: 0,
            grid_thw: [1, 4, 4],
            embeds_bf16: &[],
            content_sha256: [1u8; 32],
        }];
        assert!(validate_vision_spans(12, 8, &zero_len).is_err());

        // Short embeds_bf16 slice must be rejected before any CUDA copy
        let short = vec![VisionEmbedSpan {
            token_start: 2,
            token_len: 4,
            grid_thw: [1, 4, 4],
            embeds_bf16: &emb_short,
            content_sha256: [1u8; 32],
        }];
        assert!(validate_vision_spans(12, 8, &short).is_err());

        // Out-of-bounds token range
        let oob = vec![VisionEmbedSpan {
            token_start: 9,
            token_len: 4,
            grid_thw: [1, 4, 4],
            embeds_bf16: &emb_ok,
            content_sha256: [1u8; 32],
        }];
        assert!(validate_vision_spans(12, 8, &oob).is_err());

        // Overlapping spans
        let overlap = vec![
            VisionEmbedSpan {
                token_start: 2,
                token_len: 4,
                grid_thw: [1, 4, 4],
                embeds_bf16: &emb_ok,
                content_sha256: [1u8; 32],
            },
            VisionEmbedSpan {
                token_start: 5,
                token_len: 4,
                grid_thw: [1, 4, 4],
                embeds_bf16: &emb_ok,
                content_sha256: [2u8; 32],
            },
        ];
        assert!(validate_vision_spans(12, 8, &overlap).is_err());
    }

    #[test]
    fn vision_weight_header_validators_reject_logical_k_and_exl3_alignment_mismatches() {
        // Dense: logical K=1199 must fail when expecting 1200 even though both pad to 1216
        assert!(validate_dense_linear_shape("patch_embedding.weight", &[1024, 1200], 1024, 1200).is_ok());
        assert!(validate_dense_linear_shape("patch_embedding.weight", &[1024, 1199], 1024, 1200).is_err());

        // EXL3: valid 6-bit [72, 272, 96] -> K=1152, N=4352 (both 128-aligned) passes
        assert_eq!(
            validate_exl3_trellis_shape("fc1.trellis", &[72, 272, 96], 4352, 1152, 4608, 1024).unwrap(),
            (4352, 1152, 12)
        );
        // EXL3: non-128-aligned [70, 72, 96] -> K=1120 must fail before dequantizer assert
        assert!(validate_exl3_trellis_shape("bad.trellis", &[70, 72, 96], 1152, 1120, 4608, 1024).is_err());
        // EXL3: logical N/K mismatch must fail before dequantizer launch
        assert!(validate_exl3_trellis_shape("bad.trellis", &[72, 72, 96], 2048, 1152, 4608, 1024).is_err());
    }

    #[test]
    fn detect_vision_spec_requires_actual_weights_and_checks_synthetic_ckpts() {
        let write_ckpt = |tag: &str, config_json: &[u8], tensor_name: &str| {
            let dir = std::env::temp_dir().join(format!("m3tis_vis_detect_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), config_json).unwrap();
            let hdr = format!(r#"{{"{tensor_name}":{{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}}}"#);
            let mut st_bytes = Vec::new();
            st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            st_bytes.extend_from_slice(hdr.as_bytes());
            st_bytes.extend_from_slice(&[0u8, 0u8]);
            fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();
            dir
        };

        // 1. Pruned checkpoint: config claims Qwen3.5 vision_config, but no model.visual.* weights exist
        let pruned = write_ckpt(
            "pruned",
            br#"{"model_type":"qwen3_5_moe","vision_config":{"model_type":"qwen3_5_moe_vision","depth":27}}"#,
            "model.embed_tokens.weight",
        );
        assert!(
            detect_vision_spec(&pruned).unwrap().is_none(),
            "pruned checkpoint without model.visual.* weights must return None"
        );
        let _ = fs::remove_dir_all(&pruned);

        // 2. Positive Qwen3Vl detection from synthetic checkpoint
        let qwen = write_ckpt(
            "qwen3vl",
            br#"{"model_type":"qwen3_5_moe","image_token_id":248056,"vision_config":{"model_type":"qwen3_5_moe_vision","depth":27,"hidden_size":1152,"out_hidden_size":2048}}"#,
            "model.visual.patch_embed.proj.weight",
        );
        match detect_vision_spec(&qwen).unwrap() {
            Some(VisionSpec::Qwen3Vl(c)) => {
                assert_eq!(c.depth, 27);
                assert_eq!(c.hidden_size, 1152);
                assert_eq!(c.out_hidden_size, 2048);
                assert_eq!(c.image_token_id, 248_056);
            }
            other => panic!("expected VisionSpec::Qwen3Vl, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&qwen);

        // 3. Positive Inkling2 detection from synthetic checkpoint
        let inkling = write_ckpt(
            "inkling2",
            br#"{"model_type":"inkling2_loop","image_token_id":200054,"text_config":{"hidden_size":2304},"vision_config":{"model_type":"inkling2_vision","num_hidden_layers":23,"hidden_size":1024}}"#,
            "model.visual.backbone.embeddings.patch_embedding.weight",
        );
        match detect_vision_spec(&inkling).unwrap() {
            Some(VisionSpec::Inkling2(c)) => {
                assert_eq!(c.num_hidden_layers, 23);
                assert_eq!(c.hidden_size, 1024);
                assert_eq!(c.text_hidden_size, 2304);
                assert_eq!(c.image_token_id, 200_054);
            }
            other => panic!("expected VisionSpec::Inkling2, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&inkling);

        let small = write_ckpt(
            "inkling2_small",
            br#"{"text_config":{"model_type":"inkling2_text","hidden_size":4608},"vision_config":{"num_hidden_layers":23,"hidden_size":1024}}"#,
            "model.visual.backbone.embeddings.patch_embedding.weight",
        );
        let Some(VisionSpec::Inkling2(cfg)) = detect_vision_spec(&small).unwrap() else {
            panic!("Inkling-2-Small vision config was not detected");
        };
        assert_eq!(cfg.text_hidden_size, 4608);
        let _ = fs::remove_dir_all(&small);
    }
}
