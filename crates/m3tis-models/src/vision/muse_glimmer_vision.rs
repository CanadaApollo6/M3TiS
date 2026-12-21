//! On-demand streaming ViT-G/14 Vision Encoder for Meta Muse-Glimmer-1.5 (`muse_glimmer_vision`).
//!
//! Architecture invariants:
//! - **0 MiB idle VRAM**: all vision weights stream one ViT block at a time from shard 4
//!   safetensors into reusable single-block GPU staging buffers and are dropped before
//!   returning. Multi-image requests batch up to `192 MiB` of hidden states per shard pass with
//!   2048-row tiled MLP (~380 MiB peak for one 4096-token image, ~525 MiB for a full 4-image batch).
//! - **Exact Meta Muse-Glimmer-1.5 ViT-G/14 math**:
//!   - `smart_resize` + PIL-exact Lanczos + `[T=2, C=3, 14, 14]` patchify (`preprocess_muse_glimmer_image`)
//!   - Linear `patch_embedding` (`[1536, 1176]`, padded to `1216` for `tc64`) + bilinear
//!     zero-padded `position_embedding_table` (`32x32`, respecting `use_ij_pos_encoding`)
//!   - `ln_pre` LayerNorm (`eps=1e-5`) -> window partition (`32x32` patch windows)
//!   - 50 ViT blocks (`37` `window_attention` + `13` `full_attention`), 1-indexed `(W+1, H+1)`
//!     axial 2D RoPE (`theta=10000`, `rotate_half`, `hd=96`), exact erf GELU MLP, supporting
//!     both packed `int4_affine` (`gs=32`) + `int8_symmetric` (`gs=32`) weights and dense BF16/F16
//!   - Un-window -> `ln_post` -> fused channel-outer `pixel_shuffle` (`merge_size=2` -> `6144`) ->
//!     `vision_adapter` (`fc1 -> gelu -> fc2 -> gelu`) -> `vision_projection` (`-> 6656`) ->
//!     weightless RMSNorm `perception_emb_norm` (`eps = text_config.rms_norm_eps`).

use crate::vision::{
    f32_to_bf16, load_tensor_as_bf16_checked, round_up_64, validate_dense_linear_shape,
    EncodedImage, VisionImageLayout,
};
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::muse_glimmer::MuseGlimmerKernels;
use m3tis_cuda::vision::{VisionAct, VisionKernels};
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::exl3_ref::f32_slice_to_bf16;
use m3tis_format::image::{
    muse_glimmer_smart_resize, preprocess_muse_glimmer_image, DecodedImage,
    MUSE_GLIMMER_IMAGE_MEAN, MUSE_GLIMMER_IMAGE_STD,
};
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

const MLP_TILE_ROWS: usize = 2048;
/// Cap total per-image hidden-state (`x`) VRAM held simultaneously across a multi-image batch
/// (`192 MiB` fits up to 4 max-res 4096-token images or ~16 1080p screenshots in a single pass
/// of shard 4 while keeping peak VRAM tightly bounded).
const MAX_BATCH_X_BYTES: usize = 192 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct MuseGlimmerVisionConfig {
    pub image_token_id: i32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub use_ij_pos_encoding: bool,
    pub layer_norm_eps: f32,
    pub hidden_act: VisionAct,
    pub rope_theta: f32,
    pub layer_is_window: Vec<bool>,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub projector_hidden_act: VisionAct,
    pub text_hidden_size: usize,
    pub text_rms_norm_eps: f32,
    pub max_image_tokens: u32,
    pub rescale_factor: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

fn parse_vision_act(name: &str) -> Result<VisionAct, String> {
    match name {
        "gelu" => Ok(VisionAct::GeluExact),
        "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Ok(VisionAct::GeluPytorchTanh),
        other => Err(format!("unsupported Muse-Glimmer vision activation '{other}'")),
    }
}

fn json_usize_opt(v: &JsonVal, key: &str) -> Result<Option<usize>, String> {
    let Some(raw) = v.get(key) else {
        return Ok(None);
    };
    let n = raw
        .as_i64()
        .ok_or_else(|| format!("expected integer for '{key}'"))?;
    if n < 0 {
        return Err(format!("expected non-negative integer for '{key}', got {n}"));
    }
    Ok(Some(n as usize))
}

fn json_usize_req(v: &JsonVal, key: &str) -> Result<usize, String> {
    json_usize_opt(v, key)?.ok_or_else(|| format!("missing required integer field '{key}'"))
}

fn parse_f32_triple(val: Option<&JsonVal>, default: [f32; 3]) -> Result<[f32; 3], String> {
    let Some(v) = val else {
        return Ok(default);
    };
    let arr = v
        .as_arr()
        .ok_or_else(|| "expected 3-element float array in processor_config.json".to_owned())?;
    if arr.len() != 3 {
        return Err(format!("expected 3-element float array, got len {}", arr.len()));
    }
    let mut out = [0.0f32; 3];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item
            .as_f64()
            .ok_or_else(|| "non-numeric element in image_mean/image_std".to_owned())?
            as f32;
    }
    Ok(out)
}

impl MuseGlimmerVisionConfig {
    pub fn from_dir(
        ckpt_dir: &Path,
        root: &JsonVal,
        vc: &JsonVal,
    ) -> Result<Self, Box<dyn Error>> {
        let tc = root
            .get("text_config")
            .ok_or("muse_glimmer config.json missing text_config")?;

        let image_token_id = root
            .get_i64("image_token_id")
            .unwrap_or(200_092) as i32;
        let hidden_size = json_usize_req(vc, "hidden_size")?;
        let intermediate_size = json_usize_req(vc, "intermediate_size")?;
        let num_hidden_layers = json_usize_req(vc, "num_hidden_layers")?;
        let num_attention_heads = json_usize_req(vc, "num_attention_heads")?;
        if num_attention_heads == 0 || hidden_size == 0 || hidden_size % num_attention_heads != 0 {
            return Err(format!(
                "invalid muse_glimmer vision hidden_size={hidden_size} num_attention_heads={num_attention_heads}"
            )
            .into());
        }
        let head_dim = hidden_size / num_attention_heads;
        if head_dim == 0 || head_dim % 4 != 0 || head_dim > 128 {
            return Err(format!(
                "unsupported muse_glimmer vision head_dim={head_dim} (requires multiple of 4, <= 128)"
            )
            .into());
        }
        if intermediate_size == 0 || num_hidden_layers == 0 {
            return Err(format!(
                "invalid muse_glimmer vision intermediate_size={intermediate_size} num_hidden_layers={num_hidden_layers}"
            )
            .into());
        }

        let patch_size = json_usize_opt(vc, "patch_size")?.unwrap_or(14);
        let patch_temporal = json_usize_opt(vc, "patch_temporal")?.unwrap_or(2);
        let merge_size = json_usize_opt(vc, "merge_size")?.unwrap_or(2);
        let pos_emb_height = json_usize_opt(vc, "pos_emb_height")?.unwrap_or(32);
        let pos_emb_width = json_usize_opt(vc, "pos_emb_width")?.unwrap_or(pos_emb_height);
        if patch_size == 0 || patch_temporal == 0 || merge_size == 0 || pos_emb_height == 0 || pos_emb_width == 0 {
            return Err("muse_glimmer vision_config has zero patch/merge/pos_emb dim".into());
        }
        let use_ij_pos_encoding = vc.get_bool("use_ij_pos_encoding").unwrap_or(false);
        let layer_norm_eps = vc.get_f64("layer_norm_eps").unwrap_or(1e-5) as f32;
        let hidden_act = parse_vision_act(vc.get_str("hidden_act").unwrap_or("gelu"))?;
        let rope_theta = vc
            .get("rope_parameters")
            .and_then(|rp| rp.get_f64("rope_theta"))
            .or_else(|| vc.get_f64("rope_theta"))
            .unwrap_or(10_000.0) as f32;

        let layer_is_window = if let Some(lt_arr) = vc.get("layer_types").and_then(|v| v.as_arr()) {
            if lt_arr.len() != num_hidden_layers {
                return Err(format!(
                    "muse_glimmer vision layer_types len {} != num_hidden_layers {}",
                    lt_arr.len(),
                    num_hidden_layers
                )
                .into());
            }
            let mut flags = Vec::with_capacity(num_hidden_layers);
            for (i, item) in lt_arr.iter().enumerate() {
                match item.as_str() {
                    Some("window_attention") => flags.push(true),
                    Some("full_attention") => flags.push(false),
                    other => {
                        return Err(format!(
                            "unsupported muse_glimmer vision layer_types[{i}] = {other:?}"
                        )
                        .into());
                    }
                }
            }
            flags
        } else {
            vec![false; num_hidden_layers]
        };

        let expected_out_hidden = hidden_size
            .checked_mul(merge_size)
            .and_then(|v| v.checked_mul(merge_size))
            .ok_or("muse_glimmer vision out_hidden_size overflow")?;
        let out_hidden_size = json_usize_opt(root, "out_hidden_size")?.unwrap_or(expected_out_hidden);
        if out_hidden_size != expected_out_hidden {
            return Err(format!(
                "muse_glimmer out_hidden_size {out_hidden_size} != hidden_size * merge_size^2 ({expected_out_hidden})"
            )
            .into());
        }
        let projector_hidden_size = json_usize_req(root, "projector_hidden_size")?;
        if projector_hidden_size == 0 {
            return Err("muse_glimmer projector_hidden_size cannot be 0".into());
        }
        let projector_hidden_act =
            parse_vision_act(root.get_str("projector_hidden_act").unwrap_or("gelu"))?;
        let text_hidden_size = json_usize_req(tc, "hidden_size")?;
        let text_rms_norm_eps = tc.get_f64("rms_norm_eps").unwrap_or(1e-5) as f32;

        let mut max_image_tokens = 4096u32;
        let mut rescale_factor = 1.0f32 / 255.0f32;
        let mut image_mean = MUSE_GLIMMER_IMAGE_MEAN;
        let mut image_std = MUSE_GLIMMER_IMAGE_STD;

        let proc_path = ckpt_dir.join("processor_config.json");
        if proc_path.exists() {
            let proc_raw = fs::read(&proc_path)?;
            let proc_root = parse_json(&proc_raw)?;
            if let Some(ip) = proc_root.get("image_processor") {
                if let Some(m) = json_usize_opt(ip, "max_image_tokens")? {
                    if m == 0 || m > u32::MAX as usize {
                        return Err(format!("invalid max_image_tokens={m}").into());
                    }
                    max_image_tokens = m as u32;
                }
                if let Some(rf) = ip.get_f64("rescale_factor") {
                    rescale_factor = rf as f32;
                }
                image_mean = parse_f32_triple(ip.get("image_mean"), image_mean)?;
                image_std = parse_f32_triple(ip.get("image_std"), image_std)?;
            }
        }
        if !rescale_factor.is_finite()
            || image_mean.iter().any(|v| !v.is_finite())
            || image_std.iter().any(|v| !v.is_finite() || *v == 0.0)
        {
            return Err("invalid Muse-Glimmer image normalization parameters".into());
        }

        Ok(Self {
            image_token_id,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            patch_size,
            patch_temporal,
            merge_size,
            pos_emb_height,
            pos_emb_width,
            use_ij_pos_encoding,
            layer_norm_eps,
            hidden_act,
            rope_theta,
            layer_is_window,
            out_hidden_size,
            projector_hidden_size,
            projector_hidden_act,
            text_hidden_size,
            text_rms_norm_eps,
            max_image_tokens,
            rescale_factor,
            image_mean,
            image_std,
        })
    }

    pub fn plan_image(&self, img: &DecodedImage) -> Result<VisionImageLayout, String> {
        if img.width() == 0 || img.height() == 0 {
            return Err("empty image".to_owned());
        }
        let factor = (self.patch_size as u32)
            .checked_mul(self.merge_size as u32)
            .ok_or_else(|| "Muse-Glimmer patch_size * merge_size overflow".to_owned())?;
        let (resized_h, resized_w) =
            muse_glimmer_smart_resize(img.height(), img.width(), factor, self.max_image_tokens)?;
        let grid_h = (resized_h as usize) / self.patch_size;
        let grid_w = (resized_w as usize) / self.patch_size;
        let token_count = (grid_h / self.merge_size) * (grid_w / self.merge_size);
        Ok(VisionImageLayout {
            token_count,
            grid_thw: [1, grid_h, grid_w],
        })
    }
}

/// Reusable single-block GPU staging buffers for streaming `int4_affine` / `int8_symmetric` / BF16
/// ViT-G/14 weights without per-layer CUDA allocations.
struct MgWeightStaging {
    q4_packed: DeviceBuf,
    i8_weight: DeviceBuf,
    scale_f16: DeviceBuf,
    min_f16: DeviceBuf,
    vec_tmp_f16: DeviceBuf,
}

impl MgWeightStaging {
    fn alloc(ctx: &Arc<CudaContext>, d: usize, ff: usize) -> Result<Self, Box<dyn Error>> {
        let max_elems = (d * d).max(ff * d);
        let max_groups = (d * (d / 32)).max(ff * (d / 32)).max(d * (ff / 32)).max(1);
        let max_vec = d.max(ff);
        Ok(Self {
            q4_packed: ctx.alloc_device((max_elems / 2).max(1))?,
            i8_weight: ctx.alloc_device(max_elems.max(1))?,
            scale_f16: ctx.alloc_device(max_groups * 2)?,
            min_f16: ctx.alloc_device(max_groups * 2)?,
            vec_tmp_f16: ctx.alloc_device(max_vec * 2)?,
        })
    }
}

/// Load a 1D BF16/F16/F32 vector into an existing `[expected_elems]` BF16 device buffer.
fn load_vec_into_bf16(
    stream: &Stream,
    vis: &VisionKernels,
    staging: &MgWeightStaging,
    st: &SafetensorsIndex,
    name: &str,
    dst: &DeviceBuf,
    expected_elems: usize,
) -> Result<(), Box<dyn Error>> {
    let loc = st
        .get(name)
        .map_err(|e| format!("missing Muse-Glimmer vision vector {name}: {e}"))?;
    let elems = loc
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("vision vector {name} shape overflow: {:?}", loc.shape))?;
    if elems != expected_elems {
        return Err(format!(
            "vision vector {name} len {elems} != expected {expected_elems}"
        )
        .into());
    }
    if dst.len() < expected_elems * 2 {
        return Err(format!("vision vector {name} dst buffer too small").into());
    }
    let raw = st.read_vec(name)?;
    match loc.dtype.as_str() {
        "BF16" => {
            if raw.len() != expected_elems * 2 {
                return Err(format!("vision vector {name} BF16 byte len mismatch").into());
            }
            unsafe {
                stream.htod_async(dst.ptr(), raw.as_ptr(), raw.len())?;
            }
            stream.synchronize()?;
        }
        "F16" => {
            if raw.len() != expected_elems * 2 || staging.vec_tmp_f16.len() < raw.len() {
                return Err(format!("vision vector {name} F16 byte len mismatch").into());
            }
            unsafe {
                stream.htod_async(staging.vec_tmp_f16.ptr(), raw.as_ptr(), raw.len())?;
            }
            vis.f16_to_bf16(stream, staging.vec_tmp_f16.ptr(), dst.ptr(), expected_elems)?;
            stream.synchronize()?;
        }
        "F32" => {
            if raw.len() != expected_elems * 4 {
                return Err(format!("vision vector {name} F32 byte len mismatch").into());
            }
            let mut bf = Vec::with_capacity(expected_elems);
            for chunk in raw.chunks_exact(4) {
                bf.push(f32_to_bf16(f32::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3],
                ])));
            }
            unsafe {
                stream.htod_async(dst.ptr(), bf.as_ptr() as *const u8, bf.len() * 2)?;
            }
            stream.synchronize()?;
        }
        other => {
            return Err(format!("unsupported vision vector dtype {other} for {name}").into());
        }
    }
    Ok(())
}

/// Load and dequantize one Muse-Glimmer ViT linear weight (`int4_affine` gs=32, `int8_symmetric`
/// gs=32, or dense BF16/F16/F32) into a caller-owned `[expected_n, expected_k]` BF16 device buffer.
#[allow(clippy::too_many_arguments)]
fn load_mg_vision_linear_into_bf16(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    vis: &VisionKernels,
    mg: &MuseGlimmerKernels,
    staging: &MgWeightStaging,
    st: &SafetensorsIndex,
    base: &str,
    dst: &DeviceBuf,
    expected_n: usize,
    expected_k: usize,
) -> Result<(), Box<dyn Error>> {
    let need_bytes = expected_n
        .checked_mul(expected_k)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("vision linear {base} byte size overflow"))?;
    if dst.len() < need_bytes {
        return Err(format!(
            "vision linear {base} dst len {} < need {need_bytes}",
            dst.len()
        )
        .into());
    }

    let pk_name = format!("{base}.weight_packed");
    if let Ok(pk_loc) = st.get(&pk_name) {
        // Path 1: int4_affine (group_size = 32)
        if expected_k % 32 != 0 {
            return Err(format!(
                "int4_affine vision weight {base} requires K % 32 == 0 (got K={expected_k})"
            )
            .into());
        }
        let sc_name = format!("{base}.weight_scale");
        let mn_name = format!("{base}.weight_min");
        let sc_loc = st
            .get(&sc_name)
            .map_err(|e| format!("missing {sc_name}: {e}"))?;
        let mn_loc = st
            .get(&mn_name)
            .map_err(|e| format!("missing {mn_name}: {e}"))?;
        if pk_loc.dtype != "U8" || sc_loc.dtype != "F16" || mn_loc.dtype != "F16" {
            return Err(format!(
                "unexpected int4_affine dtypes for {base}: packed={} scale={} min={}",
                pk_loc.dtype, sc_loc.dtype, mn_loc.dtype
            )
            .into());
        }
        let groups = expected_k / 32;
        if pk_loc.shape != [expected_n, expected_k / 2]
            || sc_loc.shape != [expected_n, groups]
            || mn_loc.shape != [expected_n, groups]
        {
            return Err(format!(
                "unexpected int4_affine shapes for {base}: packed={:?} scale={:?} min={:?} (expected N={expected_n} K={expected_k})",
                pk_loc.shape, sc_loc.shape, mn_loc.shape
            )
            .into());
        }
        let pk_raw = st.read_vec(&pk_name)?;
        let sc_raw = st.read_vec(&sc_name)?;
        let mn_raw = st.read_vec(&mn_name)?;
        if pk_raw.len() != expected_n * (expected_k / 2)
            || sc_raw.len() != expected_n * groups * 2
            || mn_raw.len() != expected_n * groups * 2
        {
            return Err(format!("int4_affine byte length mismatch for {base}").into());
        }
        unsafe {
            stream.htod_async(staging.q4_packed.ptr(), pk_raw.as_ptr(), pk_raw.len())?;
            stream.htod_async(staging.scale_f16.ptr(), sc_raw.as_ptr(), sc_raw.len())?;
            stream.htod_async(staging.min_f16.ptr(), mn_raw.as_ptr(), mn_raw.len())?;
        }
        mg.dequant_q4_affine_gs32_bf16(
            stream,
            staging.q4_packed.ptr(),
            staging.scale_f16.ptr(),
            staging.min_f16.ptr(),
            dst.ptr(),
            expected_n,
            expected_k,
        )?;
        // Synchronize before pageable host Vecs (`pk_raw`, `sc_raw`, `mn_raw`) drop.
        stream.synchronize()?;
        return Ok(());
    }

    let w_name = format!("{base}.weight");
    let w_loc = st
        .get(&w_name)
        .map_err(|e| format!("missing vision weight {w_name} or {pk_name}: {e}"))?;
    if w_loc.dtype == "I8" {
        // Path 2: int8_symmetric (group_size = 32)
        if expected_k % 32 != 0 {
            return Err(format!(
                "int8_symmetric vision weight {base} requires K % 32 == 0 (got K={expected_k})"
            )
            .into());
        }
        let sc_name = format!("{base}.weight_scale");
        let sc_loc = st
            .get(&sc_name)
            .map_err(|e| format!("missing {sc_name}: {e}"))?;
        if sc_loc.dtype != "F16" {
            return Err(format!(
                "unexpected int8_symmetric scale dtype {} for {base}",
                sc_loc.dtype
            )
            .into());
        }
        let groups = expected_k / 32;
        if w_loc.shape != [expected_n, expected_k] || sc_loc.shape != [expected_n, groups] {
            return Err(format!(
                "unexpected int8_symmetric shapes for {base}: weight={:?} scale={:?} (expected N={expected_n} K={expected_k})",
                w_loc.shape, sc_loc.shape
            )
            .into());
        }
        let w_raw = st.read_vec(&w_name)?;
        let sc_raw = st.read_vec(&sc_name)?;
        if w_raw.len() != expected_n * expected_k || sc_raw.len() != expected_n * groups * 2 {
            return Err(format!("int8_symmetric byte length mismatch for {base}").into());
        }
        unsafe {
            stream.htod_async(staging.i8_weight.ptr(), w_raw.as_ptr(), w_raw.len())?;
            stream.htod_async(staging.scale_f16.ptr(), sc_raw.as_ptr(), sc_raw.len())?;
        }
        mg.dequant_i8_sym_gs32_bf16(
            stream,
            staging.i8_weight.ptr(),
            staging.scale_f16.ptr(),
            dst.ptr(),
            expected_n,
            expected_k,
        )?;
        stream.synchronize()?;
        return Ok(());
    }

    // Path 3: Dense BF16 / F16 / F32 fallback (for synthetic/unquantized checkpoints)
    let _ = validate_dense_linear_shape(&w_name, &w_loc.shape, expected_n, expected_k)?;
    let raw = st.read_vec(&w_name)?;
    match w_loc.dtype.as_str() {
        "BF16" => {
            if raw.len() != need_bytes {
                return Err(format!("vision weight {w_name} BF16 byte length mismatch").into());
            }
            unsafe {
                stream.htod_async(dst.ptr(), raw.as_ptr(), raw.len())?;
            }
            stream.synchronize()?;
        }
        "F16" => {
            if raw.len() != need_bytes {
                return Err(format!("vision weight {w_name} F16 byte length mismatch").into());
            }
            let tmp = ctx.alloc_device(raw.len())?;
            unsafe {
                stream.htod_async(tmp.ptr(), raw.as_ptr(), raw.len())?;
            }
            vis.f16_to_bf16(stream, tmp.ptr(), dst.ptr(), expected_n * expected_k)?;
            stream.synchronize()?;
        }
        "F32" => {
            if raw.len() != expected_n * expected_k * 4 {
                return Err(format!("vision weight {w_name} F32 byte length mismatch").into());
            }
            let mut bf = Vec::with_capacity(expected_n * expected_k);
            for chunk in raw.chunks_exact(4) {
                bf.push(f32_to_bf16(f32::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3],
                ])));
            }
            unsafe {
                stream.htod_async(dst.ptr(), bf.as_ptr() as *const u8, bf.len() * 2)?;
            }
            stream.synchronize()?;
        }
        other => {
            return Err(format!("unsupported vision weight dtype {other} for {w_name}").into());
        }
    }
    Ok(())
}

/// Build bilinear zero-padded position embedding 4-tap indices & weights for a single image grid.
///
/// Matches `sglang`'s `muse_glimmer_bilinear_pos_embed_lookup` and HF
/// `get_vision_interpolation_indices_and_weights(mode="bilinear", align_corners=False, padding="zeros")`:
/// - `use_ij_pos_encoding == true` (Muse-Glimmer 1.5): `(h_eff, w_eff) = (grid_h, grid_w)`
/// - `use_ij_pos_encoding == false` (Muse-Glimmer 1.0): `(h_eff, w_eff) = (grid_w, grid_h)`
pub(crate) fn build_muse_glimmer_pos_embed_interp(
    grid_h: usize,
    grid_w: usize,
    pos_emb_h: usize,
    pos_emb_w: usize,
    use_ij_pos_encoding: bool,
) -> (Vec<i32>, Vec<f32>) {
    let (h_eff, w_eff) = if use_ij_pos_encoding {
        (grid_h, grid_w)
    } else {
        (grid_w, grid_h)
    };
    let n = h_eff * w_eff;
    let mut idx4 = Vec::with_capacity(n * 4);
    let mut wt4 = Vec::with_capacity(n * 4);
    let sh_f = pos_emb_h as f32;
    let sw_f = pos_emb_w as f32;
    let sh_i = pos_emb_h as i32;
    let sw_i = pos_emb_w as i32;

    let mut w_taps = Vec::with_capacity(w_eff);
    for c in 0..w_eff {
        let wg = (c as f32 + 0.5) * (sw_f / w_eff as f32) - 0.5;
        let wf = wg.floor() as i32;
        let wc = wf + 1;
        let wfrac = wg - wf as f32;
        let wf_ok = wf >= 0 && wf < sw_i;
        let wc_ok = wc >= 0 && wc < sw_i;
        w_taps.push((
            wf.clamp(0, sw_i - 1),
            wc.clamp(0, sw_i - 1),
            wfrac,
            wf_ok,
            wc_ok,
        ));
    }

    for r in 0..h_eff {
        let hg = (r as f32 + 0.5) * (sh_f / h_eff as f32) - 0.5;
        let hf = hg.floor() as i32;
        let hc = hf + 1;
        let hfrac = hg - hf as f32;
        let hf_ok = hf >= 0 && hf < sh_i;
        let hc_ok = hc >= 0 && hc < sh_i;
        let hfc = hf.clamp(0, sh_i - 1);
        let hcc = hc.clamp(0, sh_i - 1);
        let hf_off = hfc * sw_i;
        let hc_off = hcc * sw_i;
        let h0 = 1.0f32 - hfrac;
        let h1 = hfrac;
        for &(wfc, wcc, wfrac, wf_ok, wc_ok) in &w_taps {
            let w0 = 1.0f32 - wfrac;
            let w1 = wfrac;
            idx4.push(hf_off + wfc);
            idx4.push(hf_off + wcc);
            idx4.push(hc_off + wfc);
            idx4.push(hc_off + wcc);
            wt4.push(if hf_ok && wf_ok { h0 * w0 } else { 0.0 });
            wt4.push(if hf_ok && wc_ok { h0 * w1 } else { 0.0 });
            wt4.push(if hc_ok && wf_ok { h1 * w0 } else { 0.0 });
            wt4.push(if hc_ok && wc_ok { h1 * w1 } else { 0.0 });
        }
    }
    (idx4, wt4)
}

/// Build `window_index`, `reverse_index`, `cu_window_seqlens`, and window-ordered 1-indexed
/// `(w + 1, h + 1)` 2D RoPE coordinates for one image of unmerged patch grid `(grid_h, grid_w)`.
pub(crate) fn build_muse_glimmer_window_plan(
    grid_h: usize,
    grid_w: usize,
    window_h: usize,
    window_w: usize,
) -> (Vec<i32>, Vec<i32>, Vec<usize>, Vec<i32>) {
    let n = grid_h * grid_w;
    let mut window_index = Vec::with_capacity(n);
    let mut reverse_index = vec![0i32; n];
    let mut cu_window_seqlens = vec![0usize];
    let mut pos_wh = Vec::with_capacity(n * 2);

    let nw_h = (grid_h + window_h - 1) / window_h;
    let nw_w = (grid_w + window_w - 1) / window_w;
    for wh in 0..nw_h {
        let r0 = wh * window_h;
        let r1 = (r0 + window_h).min(grid_h);
        for ww in 0..nw_w {
            let c0 = ww * window_w;
            let c1 = (c0 + window_w).min(grid_w);
            for r in r0..r1 {
                for c in c0..c1 {
                    let orig = r * grid_w + c;
                    let win_pos = window_index.len();
                    window_index.push(orig as i32);
                    reverse_index[orig] = win_pos as i32;
                    // Exact match to `get_vision_position_ids(grid_thw, 1).flip(-1) + 1`: (w+1, h+1)
                    pos_wh.push((c + 1) as i32);
                    pos_wh.push((r + 1) as i32);
                }
            }
            if window_index.len() > *cu_window_seqlens.last().unwrap() {
                cu_window_seqlens.push(window_index.len());
            }
        }
    }
    debug_assert_eq!(window_index.len(), n);
    (window_index, reverse_index, cu_window_seqlens, pos_wh)
}

struct PreparedMgImage {
    grid_h: usize,
    grid_w: usize,
    n_patches: usize,
    n_tokens: usize,
    content_sha256: [u8; 32],
    pv_bf16: Vec<u16>,
    idx4_h: Vec<i32>,
    wt4_h: Vec<f32>,
    win_idx_h: Vec<i32>,
    rev_idx_h: Vec<i32>,
    cu_win: Vec<usize>,
    pos_wh_h: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_muse_glimmer_images(
    cfg: &MuseGlimmerVisionConfig,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    linear: &LinearKernels,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    images: &[DecodedImage],
) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let mg = MuseGlimmerKernels::load(ctx)?;
    let d = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let attn_scale = (hd as f32).sqrt().recip();
    let patch_dim = cfg.patch_temporal * 3 * cfg.patch_size * cfg.patch_size;
    let patch_dim_pad = round_up_64(patch_dim);
    let out_d = cfg.out_hidden_size;
    let proj_d = cfg.projector_hidden_size;
    let text_d = cfg.text_hidden_size;

    // Preprocess all images on CPU so we can partition into VRAM-bounded batches and stream
    // shard 4 weights once per batch with the 50-layer loop outermost.
    let mut prepared: Vec<PreparedMgImage> = Vec::with_capacity(images.len());
    for img in images {
        let pre = preprocess_muse_glimmer_image(
            img,
            cfg.patch_size as u32,
            cfg.merge_size as u32,
            cfg.patch_temporal as u32,
            cfg.max_image_tokens,
            cfg.rescale_factor,
            cfg.image_mean,
            cfg.image_std,
        )?;
        let grid_h = pre.grid_h;
        let grid_w = pre.grid_w;
        let n_patches = grid_h * grid_w;
        let n_tokens = pre.token_count;
        let (idx4_h, wt4_h) = build_muse_glimmer_pos_embed_interp(
            grid_h,
            grid_w,
            cfg.pos_emb_height,
            cfg.pos_emb_width,
            cfg.use_ij_pos_encoding,
        );
        let (win_idx_h, rev_idx_h, cu_win, pos_wh_h) =
            build_muse_glimmer_window_plan(grid_h, grid_w, cfg.pos_emb_height, cfg.pos_emb_width);
        let mut pv_bf16 = vec![0u16; pre.pixel_values_patches.len()];
        f32_slice_to_bf16(&pre.pixel_values_patches, &mut pv_bf16);
        prepared.push(PreparedMgImage {
            grid_h,
            grid_w,
            n_patches,
            n_tokens,
            content_sha256: img.content_sha256(),
            pv_bf16,
            idx4_h,
            wt4_h,
            win_idx_h,
            rev_idx_h,
            cu_win,
            pos_wh_h,
        });
    }

    let mut results = Vec::with_capacity(prepared.len());
    let mut batch_start = 0usize;

    while batch_start < prepared.len() {
        // Pack as many images as fit inside `MAX_BATCH_X_BYTES` (always at least 1).
        let mut batch_end = batch_start;
        let mut batch_x_bytes = 0usize;
        while batch_end < prepared.len() {
            let need = prepared[batch_end].n_patches * d * 2;
            if batch_end > batch_start && batch_x_bytes + need > MAX_BATCH_X_BYTES {
                break;
            }
            batch_x_bytes += need;
            batch_end += 1;
        }
        let batch = &prepared[batch_start..batch_end];
        let b_len = batch.len();
        let max_patches = batch.iter().map(|b| b.n_patches).max().unwrap();
        let max_tokens = batch.iter().map(|b| b.n_tokens).max().unwrap();

        // Per-image hidden states `xs[bi]` (`[n_patches, d]`) + shared scratch (`xn`)
        let mut xs: Vec<DeviceBuf> = Vec::with_capacity(b_len);
        for item in batch {
            xs.push(ctx.alloc_device(item.n_patches * d * 2)?);
        }
        let xn = ctx.alloc_device(max_patches * d * 2)?;

        // 1. Patch embedding + bilinear learned pos_embed + ln_pre + window gather
        //    (each shared weight is read once from shard 4 for the whole batch).
        {
            let d_pw_raw = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.patch_embedder.patch_embedding.weight",
                d * patch_dim,
            )?;
            let d_pw = if patch_dim_pad == patch_dim {
                d_pw_raw
            } else {
                let padded = ctx.alloc_device(d * patch_dim_pad * 2)?;
                vis.pad_rows_bf16(
                    stream,
                    d_pw_raw.ptr(),
                    padded.ptr(),
                    d,
                    patch_dim,
                    patch_dim_pad,
                )?;
                stream.synchronize()?;
                padded
            };
            let d_pos_tbl = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.patch_embedder.position_embedding_table.weight",
                cfg.pos_emb_height * cfg.pos_emb_width * d,
            )?;
            let d_ln_w = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.ln_pre.weight",
                d,
            )?;
            let d_ln_b = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.ln_pre.bias",
                d,
            )?;

            for (bi, item) in batch.iter().enumerate() {
                let n_p = item.n_patches;
                let d_pv_raw = ctx.alloc_device(item.pv_bf16.len() * 2)?;
                unsafe {
                    stream.htod_async(
                        d_pv_raw.ptr(),
                        item.pv_bf16.as_ptr() as *const u8,
                        item.pv_bf16.len() * 2,
                    )?;
                }
                let d_pv = if patch_dim_pad == patch_dim {
                    d_pv_raw
                } else {
                    let padded = ctx.alloc_device(n_p * patch_dim_pad * 2)?;
                    vis.pad_rows_bf16(
                        stream,
                        d_pv_raw.ptr(),
                        padded.ptr(),
                        n_p,
                        patch_dim,
                        patch_dim_pad,
                    )?;
                    stream.synchronize()?;
                    padded
                };
                linear.linear_bf16(
                    stream,
                    d_pv.ptr(),
                    patch_dim_pad,
                    d_pw.ptr(),
                    xn.ptr(),
                    d,
                    n_p,
                    d,
                    patch_dim_pad,
                    false,
                )?;
                let d_idx4 = ctx.alloc_device(item.idx4_h.len() * 4)?;
                let d_wt4 = ctx.alloc_device(item.wt4_h.len() * 4)?;
                let d_win_idx = ctx.alloc_device(item.win_idx_h.len() * 4)?;
                unsafe {
                    stream.htod_async(
                        d_idx4.ptr(),
                        item.idx4_h.as_ptr() as *const u8,
                        item.idx4_h.len() * 4,
                    )?;
                    stream.htod_async(
                        d_wt4.ptr(),
                        item.wt4_h.as_ptr() as *const u8,
                        item.wt4_h.len() * 4,
                    )?;
                    stream.htod_async(
                        d_win_idx.ptr(),
                        item.win_idx_h.as_ptr() as *const u8,
                        item.win_idx_h.len() * 4,
                    )?;
                }
                vis.pos_embed_bilinear_add_bf16(
                    stream,
                    xn.ptr(),
                    d_pos_tbl.ptr(),
                    d_idx4.ptr(),
                    d_wt4.ptr(),
                    n_p,
                    d,
                )?;
                // `ln_pre` runs in-place on `xn`, then rows are gathered into window order in `xs[bi]`.
                vis.layernorm_bf16(
                    stream,
                    xn.ptr(),
                    d_ln_w.ptr(),
                    d_ln_b.ptr(),
                    xn.ptr(),
                    n_p,
                    d,
                    cfg.layer_norm_eps,
                )?;
                mg.gather_rows_bf16(stream, xn.ptr(), d_win_idx.ptr(), xs[bi].ptr(), n_p, n_p, d)?;
                stream.synchronize()?;
            }
        }

        // 2. Upload per-image 2D RoPE coordinates and allocate reusable per-block buffers
        let mut d_pos_whs: Vec<DeviceBuf> = Vec::with_capacity(b_len);
        for item in batch {
            let d_pos = ctx.alloc_device(item.pos_wh_h.len() * 4)?;
            unsafe {
                stream.htod_async(
                    d_pos.ptr(),
                    item.pos_wh_h.as_ptr() as *const u8,
                    item.pos_wh_h.len() * 4,
                )?;
            }
            d_pos_whs.push(d_pos);
        }
        stream.synchronize()?;

        let staging = MgWeightStaging::alloc(ctx, d, ff)?;
        let w_q = ctx.alloc_device(d * d * 2)?;
        let w_k = ctx.alloc_device(d * d * 2)?;
        let w_v = ctx.alloc_device(d * d * 2)?;
        let w_proj = ctx.alloc_device(d * d * 2)?;
        let w_fc1 = ctx.alloc_device(ff * d * 2)?;
        let w_fc2 = ctx.alloc_device(d * ff * 2)?;
        let n1_w = ctx.alloc_device(d * 2)?;
        let n1_b = ctx.alloc_device(d * 2)?;
        let b_q = ctx.alloc_device(d * 2)?;
        let b_k = ctx.alloc_device(d * 2)?;
        let b_v = ctx.alloc_device(d * 2)?;
        let b_proj = ctx.alloc_device(d * 2)?;
        let n2_w = ctx.alloc_device(d * 2)?;
        let n2_b = ctx.alloc_device(d * 2)?;
        let b_fc1 = ctx.alloc_device(ff * 2)?;
        let b_fc2 = ctx.alloc_device(d * 2)?;

        let q = ctx.alloc_device(max_patches * d * 2)?;
        let k = ctx.alloc_device(max_patches * d * 2)?;
        let v = ctx.alloc_device(max_patches * d * 2)?;
        let mlp_tile = max_patches.min(MLP_TILE_ROWS);
        let mlp_h = ctx.alloc_device(mlp_tile * ff * 2)?;

        // 3. Stream 50 ViT-G/14 blocks once per batch (layer outermost, images innermost)
        for layer in 0..cfg.num_hidden_layers {
            let p = format!("model.vision_tower.layers.{layer}");

            // Load & dequantize this layer's weights once for all `b_len` images
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm1.weight"), &n1_w, d)?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm1.bias"), &n1_b, d)?;
            load_mg_vision_linear_into_bf16(
                ctx, stream, vis, &mg, &staging, st, &format!("{p}.attn.q_proj"), &w_q, d, d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.q_proj.bias"), &b_q, d)?;
            load_mg_vision_linear_into_bf16(
                ctx, stream, vis, &mg, &staging, st, &format!("{p}.attn.k_proj"), &w_k, d, d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.k_proj.bias"), &b_k, d)?;
            load_mg_vision_linear_into_bf16(
                ctx, stream, vis, &mg, &staging, st, &format!("{p}.attn.v_proj"), &w_v, d, d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.v_proj.bias"), &b_v, d)?;
            load_mg_vision_linear_into_bf16(
                ctx, stream, vis, &mg, &staging, st, &format!("{p}.attn.proj"), &w_proj, d, d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.proj.bias"), &b_proj, d)?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm2.weight"), &n2_w, d)?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm2.bias"), &n2_b, d)?;
            load_mg_vision_linear_into_bf16(
                ctx, stream, vis, &mg, &staging, st, &format!("{p}.mlp.fc1"), &w_fc1, ff, d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.mlp.fc1.bias"), &b_fc1, ff)?;
            load_mg_vision_linear_into_bf16(
                ctx, stream, vis, &mg, &staging, st, &format!("{p}.mlp.fc2"), &w_fc2, d, ff,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.mlp.fc2.bias"), &b_fc2, d)?;

            let is_window = cfg.layer_is_window[layer];
            for (bi, item) in batch.iter().enumerate() {
                let n_p = item.n_patches;
                let x = &xs[bi];

                // 3a. norm1 -> Q, K, V -> 2D axial RoPE -> window/full attention -> proj -> residual
                vis.layernorm_bf16(
                    stream,
                    x.ptr(),
                    n1_w.ptr(),
                    n1_b.ptr(),
                    xn.ptr(),
                    n_p,
                    d,
                    cfg.layer_norm_eps,
                )?;
                linear.linear_bf16(stream, xn.ptr(), d, w_q.ptr(), q.ptr(), d, n_p, d, d, false)?;
                vis.bias_act_pad_bf16(stream, q.ptr(), b_q.ptr(), n_p, d, d, VisionAct::None)?;
                linear.linear_bf16(stream, xn.ptr(), d, w_k.ptr(), k.ptr(), d, n_p, d, d, false)?;
                vis.bias_act_pad_bf16(stream, k.ptr(), b_k.ptr(), n_p, d, d, VisionAct::None)?;
                linear.linear_bf16(stream, xn.ptr(), d, w_v.ptr(), v.ptr(), d, n_p, d, d, false)?;
                vis.bias_act_pad_bf16(stream, v.ptr(), b_v.ptr(), n_p, d, d, VisionAct::None)?;

                mg.vision_rope_2d_bf16(
                    stream,
                    q.ptr(),
                    k.ptr(),
                    d_pos_whs[bi].ptr(),
                    n_p,
                    nh,
                    hd,
                    cfg.rope_theta,
                )?;

                let full_seqlens = [0usize, n_p];
                let segs: &[usize] = if is_window {
                    &item.cu_win
                } else {
                    &full_seqlens
                };
                for pair in segs.windows(2) {
                    let s0 = pair[0];
                    let len = pair[1] - s0;
                    if len > 0 {
                        vis.attn_bidir_bf16(
                            stream,
                            q.ptr(),
                            k.ptr(),
                            v.ptr(),
                            xn.ptr(),
                            s0,
                            len,
                            nh,
                            hd,
                            attn_scale,
                        )?;
                    }
                }

                linear.linear_bf16(stream, xn.ptr(), d, w_proj.ptr(), q.ptr(), d, n_p, d, d, false)?;
                vis.bias_act_pad_bf16(stream, q.ptr(), b_proj.ptr(), n_p, d, d, VisionAct::None)?;
                vis.residual_add_bf16(stream, x.ptr(), q.ptr(), n_p * d)?;

                // 3b. norm2 -> tiled MLP (fc1 -> gelu -> fc2 -> residual)
                vis.layernorm_bf16(
                    stream,
                    x.ptr(),
                    n2_w.ptr(),
                    n2_b.ptr(),
                    xn.ptr(),
                    n_p,
                    d,
                    cfg.layer_norm_eps,
                )?;
                let mut t0 = 0usize;
                while t0 < n_p {
                    let rows = (n_p - t0).min(mlp_tile);
                    let byte_off = t0 * d * 2;
                    linear.linear_bf16(
                        stream,
                        xn.at(byte_off),
                        d,
                        w_fc1.ptr(),
                        mlp_h.ptr(),
                        ff,
                        rows,
                        ff,
                        d,
                        false,
                    )?;
                    vis.bias_act_pad_bf16(
                        stream,
                        mlp_h.ptr(),
                        b_fc1.ptr(),
                        rows,
                        ff,
                        ff,
                        cfg.hidden_act,
                    )?;
                    linear.linear_bf16(
                        stream,
                        mlp_h.ptr(),
                        ff,
                        w_fc2.ptr(),
                        q.at(byte_off),
                        d,
                        rows,
                        d,
                        ff,
                        false,
                    )?;
                    vis.bias_act_pad_bf16(
                        stream,
                        q.at(byte_off),
                        b_fc2.ptr(),
                        rows,
                        d,
                        d,
                        VisionAct::None,
                    )?;
                    vis.residual_add_bf16(stream, x.at(byte_off), q.at(byte_off), rows * d)?;
                    t0 += rows;
                }
            }
            stream.synchronize()?;
        }

        // Release all per-block scratch before projector allocations
        drop((
            d_pos_whs, staging, w_q, w_k, w_v, w_proj, w_fc1, w_fc2, n1_w, n1_b, b_q, b_k, b_v,
            b_proj, n2_w, n2_b, b_fc1, b_fc2, q, k, v, mlp_h,
        ));

        // 4. Un-window (`xs[bi] -> xn`) -> `ln_post` (`xn -> xn`) -> `pixel_shuffle` (`xn -> xs[bi]`,
        //    same byte size `n_patches * d * 2 == n_tokens * out_d * 2`).
        {
            let d_ln_w = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.ln_post.weight",
                d,
            )?;
            let d_ln_b = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.ln_post.bias",
                d,
            )?;
            for (bi, item) in batch.iter().enumerate() {
                let n_p = item.n_patches;
                debug_assert_eq!(xs[bi].len(), item.n_tokens * out_d * 2);
                let d_rev_idx = ctx.alloc_device(item.rev_idx_h.len() * 4)?;
                unsafe {
                    stream.htod_async(
                        d_rev_idx.ptr(),
                        item.rev_idx_h.as_ptr() as *const u8,
                        item.rev_idx_h.len() * 4,
                    )?;
                }
                mg.gather_rows_bf16(stream, xs[bi].ptr(), d_rev_idx.ptr(), xn.ptr(), n_p, n_p, d)?;
                vis.layernorm_bf16(
                    stream,
                    xn.ptr(),
                    d_ln_w.ptr(),
                    d_ln_b.ptr(),
                    xn.ptr(),
                    n_p,
                    d,
                    cfg.layer_norm_eps,
                )?;
                mg.pixel_shuffle_bf16(
                    stream,
                    xn.ptr(),
                    xs[bi].ptr(),
                    item.grid_h,
                    item.grid_w,
                    d,
                    cfg.merge_size,
                )?;
                stream.synchronize()?;
            }
        }
        drop(xn);

        // 5. vision_adapter (`fc1 -> gelu -> fc2 -> gelu`) -> vision_projection -> perception_emb_norm
        //    (each projector weight is read once for the whole batch).
        let mut proj1s: Vec<DeviceBuf> = Vec::with_capacity(b_len);
        {
            let w1 = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_adapter.fc1.weight",
                proj_d * out_d,
            )?;
            for (bi, item) in batch.iter().enumerate() {
                let n_tok = item.n_tokens;
                let proj1 = ctx.alloc_device(n_tok * proj_d * 2)?;
                linear.linear_bf16(
                    stream,
                    xs[bi].ptr(),
                    out_d,
                    w1.ptr(),
                    proj1.ptr(),
                    proj_d,
                    n_tok,
                    proj_d,
                    out_d,
                    false,
                )?;
                vis.bias_act_pad_bf16(
                    stream,
                    proj1.ptr(),
                    0,
                    n_tok,
                    proj_d,
                    proj_d,
                    cfg.projector_hidden_act,
                )?;
                proj1s.push(proj1);
            }
            stream.synchronize()?;
        }
        drop(xs);

        let mut proj2s: Vec<DeviceBuf> = Vec::with_capacity(b_len);
        {
            let w2 = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_adapter.fc2.weight",
                proj_d * proj_d,
            )?;
            for (bi, item) in batch.iter().enumerate() {
                let n_tok = item.n_tokens;
                let proj2 = ctx.alloc_device(n_tok * proj_d * 2)?;
                linear.linear_bf16(
                    stream,
                    proj1s[bi].ptr(),
                    proj_d,
                    w2.ptr(),
                    proj2.ptr(),
                    proj_d,
                    n_tok,
                    proj_d,
                    proj_d,
                    false,
                )?;
                vis.bias_act_pad_bf16(
                    stream,
                    proj2.ptr(),
                    0,
                    n_tok,
                    proj_d,
                    proj_d,
                    cfg.projector_hidden_act,
                )?;
                proj2s.push(proj2);
            }
            stream.synchronize()?;
        }
        drop(proj1s);

        let vis_out = ctx.alloc_device(max_tokens * text_d * 2)?;
        {
            let wp = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_projection.weight",
                text_d * proj_d,
            )?;
            for (bi, item) in batch.iter().enumerate() {
                let n_tok = item.n_tokens;
                linear.linear_bf16(
                    stream,
                    proj2s[bi].ptr(),
                    proj_d,
                    wp.ptr(),
                    vis_out.ptr(),
                    text_d,
                    n_tok,
                    text_d,
                    proj_d,
                    false,
                )?;
                mg.rmsnorm_weightless_bf16(
                    stream,
                    vis_out.ptr(),
                    vis_out.ptr(),
                    n_tok,
                    text_d,
                    cfg.text_rms_norm_eps,
                )?;
                let mut embeds_bf16 = vec![0u16; n_tok * text_d];
                unsafe {
                    stream.dtoh_async(
                        embeds_bf16.as_mut_ptr() as *mut u8,
                        vis_out.ptr(),
                        embeds_bf16.len() * 2,
                    )?;
                }
                stream.synchronize()?;
                results.push(EncodedImage {
                    grid_thw: [1, item.grid_h, item.grid_w],
                    token_count: n_tok,
                    hidden_size: text_d,
                    embeds_bf16,
                    content_sha256: item.content_sha256,
                });
            }
        }
        drop((proj2s, vis_out));

        batch_start = batch_end;
    }

    Ok(results)
}
