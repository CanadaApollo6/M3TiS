//! On-demand streaming ViT-G/14 Vision Encoder for Meta Muse-Glimmer-1.5 (`muse_glimmer_vision`).
//!
//! Architecture invariants:
//! - **0 MiB idle VRAM**: all vision weights stream one ViT block at a time from shard 4
//!   safetensors into reusable single-block GPU staging buffers (`~52 MiB`) and are dropped
//!   before returning. MLP runs in 2048-row tiles (`~35 MiB` intermediate), keeping peak VRAM
//!   under ~360 MiB even at maximum 4096-token (16,384-patch) resolution.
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

    let mut results = Vec::with_capacity(images.len());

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

        // 1. Patch embedding + bilinear learned pos_embed + ln_pre + permute to window order
        let x = ctx.alloc_device(n_patches * d * 2)?;
        let xn = ctx.alloc_device(n_patches * d * 2)?;
        {
            // Convert f32 patches -> BF16 on host to halve H2D bandwidth.
            let mut pv_bf16 = Vec::with_capacity(pre.pixel_values_patches.len());
            for &v in &pre.pixel_values_patches {
                pv_bf16.push(f32_to_bf16(v));
            }
            let d_pv_raw = ctx.alloc_device(pv_bf16.len() * 2)?;
            unsafe {
                stream.htod_async(
                    d_pv_raw.ptr(),
                    pv_bf16.as_ptr() as *const u8,
                    pv_bf16.len() * 2,
                )?;
            }
            stream.synchronize()?;

            let d_pv = if patch_dim_pad == patch_dim {
                d_pv_raw
            } else {
                let padded = ctx.alloc_device(n_patches * patch_dim_pad * 2)?;
                vis.pad_rows_bf16(
                    stream,
                    d_pv_raw.ptr(),
                    padded.ptr(),
                    n_patches,
                    patch_dim,
                    patch_dim_pad,
                )?;
                stream.synchronize()?;
                padded
            };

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
                vis.pad_rows_bf16(stream, d_pw_raw.ptr(), padded.ptr(), d, patch_dim, patch_dim_pad)?;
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
                n_patches,
                d,
                patch_dim_pad,
                false,
            )?;
            stream.synchronize()?;
            drop((d_pv, d_pw));

            // Bilinear zero-padded pos_embed add
            let d_pos_tbl = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_tower.patch_embedder.position_embedding_table.weight",
                cfg.pos_emb_height * cfg.pos_emb_width * d,
            )?;
            let d_idx4 = ctx.alloc_device(idx4_h.len() * 4)?;
            let d_wt4 = ctx.alloc_device(wt4_h.len() * 4)?;
            unsafe {
                stream.htod_async(d_idx4.ptr(), idx4_h.as_ptr() as *const u8, idx4_h.len() * 4)?;
                stream.htod_async(d_wt4.ptr(), wt4_h.as_ptr() as *const u8, wt4_h.len() * 4)?;
            }
            vis.pos_embed_bilinear_add_bf16(
                stream,
                xn.ptr(),
                d_pos_tbl.ptr(),
                d_idx4.ptr(),
                d_wt4.ptr(),
                n_patches,
                d,
            )?;
            stream.synchronize()?;
            drop((d_pos_tbl, d_idx4, d_wt4));

            // `ln_pre` runs in-place on `xn`, then rows are gathered into window order in `x`.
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
            vis.layernorm_bf16(
                stream,
                xn.ptr(),
                d_ln_w.ptr(),
                d_ln_b.ptr(),
                xn.ptr(),
                n_patches,
                d,
                cfg.layer_norm_eps,
            )?;
            stream.synchronize()?;
            drop((d_ln_w, d_ln_b));

            // Gather raster-order `xn` into window-order `x`
            let d_win_idx = ctx.alloc_device(win_idx_h.len() * 4)?;
            unsafe {
                stream.htod_async(
                    d_win_idx.ptr(),
                    win_idx_h.as_ptr() as *const u8,
                    win_idx_h.len() * 4,
                )?;
            }
            mg.gather_rows_bf16(stream, xn.ptr(), d_win_idx.ptr(), x.ptr(), n_patches, n_patches, d)?;
            stream.synchronize()?;
        }

        // 2. Upload 2D RoPE coordinates and allocate reusable per-block buffers
        let d_pos_wh = ctx.alloc_device(pos_wh_h.len() * 4)?;
        unsafe {
            stream.htod_async(
                d_pos_wh.ptr(),
                pos_wh_h.as_ptr() as *const u8,
                pos_wh_h.len() * 4,
            )?;
        }
        stream.synchronize()?;

        let staging = MgWeightStaging::alloc(ctx, d, ff)?;
        let w_dd = ctx.alloc_device(d * d * 2)?;
        let w_fc1 = ctx.alloc_device(ff * d * 2)?;
        let w_fc2 = ctx.alloc_device(d * ff * 2)?;
        let vec_d0 = ctx.alloc_device(d * 2)?;
        let vec_d1 = ctx.alloc_device(d * 2)?;
        let vec_ff = ctx.alloc_device(ff * 2)?;

        let q = ctx.alloc_device(n_patches * d * 2)?;
        let k = ctx.alloc_device(n_patches * d * 2)?;
        let v = ctx.alloc_device(n_patches * d * 2)?;
        let mlp_tile = n_patches.min(MLP_TILE_ROWS);
        let mlp_h = ctx.alloc_device(mlp_tile * ff * 2)?;

        let full_seqlens = [0usize, n_patches];

        // 3. Stream 50 ViT-G/14 blocks one at a time
        for layer in 0..cfg.num_hidden_layers {
            let p = format!("model.vision_tower.layers.{layer}");

            // 3a. norm1 -> Q, K, V -> 2D axial RoPE -> window/full attention -> proj -> residual
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm1.weight"), &vec_d0, d)?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm1.bias"), &vec_d1, d)?;
            vis.layernorm_bf16(
                stream,
                x.ptr(),
                vec_d0.ptr(),
                vec_d1.ptr(),
                xn.ptr(),
                n_patches,
                d,
                cfg.layer_norm_eps,
            )?;

            // Q
            load_mg_vision_linear_into_bf16(
                ctx,
                stream,
                vis,
                &mg,
                &staging,
                st,
                &format!("{p}.attn.q_proj"),
                &w_dd,
                d,
                d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.q_proj.bias"), &vec_d0, d)?;
            linear.linear_bf16(stream, xn.ptr(), d, w_dd.ptr(), q.ptr(), d, n_patches, d, d, false)?;
            vis.bias_act_pad_bf16(stream, q.ptr(), vec_d0.ptr(), n_patches, d, d, VisionAct::None)?;

            // K
            load_mg_vision_linear_into_bf16(
                ctx,
                stream,
                vis,
                &mg,
                &staging,
                st,
                &format!("{p}.attn.k_proj"),
                &w_dd,
                d,
                d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.k_proj.bias"), &vec_d0, d)?;
            linear.linear_bf16(stream, xn.ptr(), d, w_dd.ptr(), k.ptr(), d, n_patches, d, d, false)?;
            vis.bias_act_pad_bf16(stream, k.ptr(), vec_d0.ptr(), n_patches, d, d, VisionAct::None)?;

            // V
            load_mg_vision_linear_into_bf16(
                ctx,
                stream,
                vis,
                &mg,
                &staging,
                st,
                &format!("{p}.attn.v_proj"),
                &w_dd,
                d,
                d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.v_proj.bias"), &vec_d0, d)?;
            linear.linear_bf16(stream, xn.ptr(), d, w_dd.ptr(), v.ptr(), d, n_patches, d, d, false)?;
            vis.bias_act_pad_bf16(stream, v.ptr(), vec_d0.ptr(), n_patches, d, d, VisionAct::None)?;

            // 2D axial RoPE on Q and K (in-place)
            mg.vision_rope_2d_bf16(
                stream,
                q.ptr(),
                k.ptr(),
                d_pos_wh.ptr(),
                n_patches,
                nh,
                hd,
                cfg.rope_theta,
            )?;

            // Bidirectional attention into `xn` (`xn` is no longer needed after Q/K/V)
            let segs: &[usize] = if cfg.layer_is_window[layer] {
                &cu_win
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

            // Output projection `xn -> q` + bias + residual `x += q`
            load_mg_vision_linear_into_bf16(
                ctx,
                stream,
                vis,
                &mg,
                &staging,
                st,
                &format!("{p}.attn.proj"),
                &w_dd,
                d,
                d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.attn.proj.bias"), &vec_d0, d)?;
            linear.linear_bf16(stream, xn.ptr(), d, w_dd.ptr(), q.ptr(), d, n_patches, d, d, false)?;
            vis.bias_act_pad_bf16(stream, q.ptr(), vec_d0.ptr(), n_patches, d, d, VisionAct::None)?;
            vis.residual_add_bf16(stream, x.ptr(), q.ptr(), n_patches * d)?;

            // 3b. norm2 -> tiled MLP (fc1 -> gelu -> fc2 -> residual)
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm2.weight"), &vec_d0, d)?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.norm2.bias"), &vec_d1, d)?;
            vis.layernorm_bf16(
                stream,
                x.ptr(),
                vec_d0.ptr(),
                vec_d1.ptr(),
                xn.ptr(),
                n_patches,
                d,
                cfg.layer_norm_eps,
            )?;

            load_mg_vision_linear_into_bf16(
                ctx,
                stream,
                vis,
                &mg,
                &staging,
                st,
                &format!("{p}.mlp.fc1"),
                &w_fc1,
                ff,
                d,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.mlp.fc1.bias"), &vec_ff, ff)?;
            load_mg_vision_linear_into_bf16(
                ctx,
                stream,
                vis,
                &mg,
                &staging,
                st,
                &format!("{p}.mlp.fc2"),
                &w_fc2,
                d,
                ff,
            )?;
            load_vec_into_bf16(stream, vis, &staging, st, &format!("{p}.mlp.fc2.bias"), &vec_d0, d)?;

            let mut t0 = 0usize;
            while t0 < n_patches {
                let rows = (n_patches - t0).min(mlp_tile);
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
                    vec_ff.ptr(),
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
                    vec_d0.ptr(),
                    rows,
                    d,
                    d,
                    VisionAct::None,
                )?;
                vis.residual_add_bf16(stream, x.at(byte_off), q.at(byte_off), rows * d)?;
                t0 += rows;
            }
            stream.synchronize()?;
        }

        // Release all per-block scratch before projector allocations
        drop((d_pos_wh, staging, w_dd, w_fc1, w_fc2, vec_d0, vec_d1, vec_ff, q, k, v, mlp_h));

        // 4. Un-window (`x -> xn`) -> `ln_post` (`xn -> xn`) -> `pixel_shuffle` (`xn -> shuffled`)
        {
            let d_rev_idx = ctx.alloc_device(rev_idx_h.len() * 4)?;
            unsafe {
                stream.htod_async(
                    d_rev_idx.ptr(),
                    rev_idx_h.as_ptr() as *const u8,
                    rev_idx_h.len() * 4,
                )?;
            }
            mg.gather_rows_bf16(stream, x.ptr(), d_rev_idx.ptr(), xn.ptr(), n_patches, n_patches, d)?;
            stream.synchronize()?;
        }
        drop(x);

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
            vis.layernorm_bf16(
                stream,
                xn.ptr(),
                d_ln_w.ptr(),
                d_ln_b.ptr(),
                xn.ptr(),
                n_patches,
                d,
                cfg.layer_norm_eps,
            )?;
            stream.synchronize()?;
        }

        let shuffled = ctx.alloc_device(n_tokens * out_d * 2)?;
        mg.pixel_shuffle_bf16(stream, xn.ptr(), shuffled.ptr(), grid_h, grid_w, d, cfg.merge_size)?;
        stream.synchronize()?;
        drop(xn);

        // 5. vision_adapter (`fc1 -> gelu -> fc2 -> gelu`) -> vision_projection -> perception_emb_norm
        let proj1 = ctx.alloc_device(n_tokens * proj_d * 2)?;
        {
            let w1 = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_adapter.fc1.weight",
                proj_d * out_d,
            )?;
            linear.linear_bf16(
                stream,
                shuffled.ptr(),
                out_d,
                w1.ptr(),
                proj1.ptr(),
                proj_d,
                n_tokens,
                proj_d,
                out_d,
                false,
            )?;
            vis.bias_act_pad_bf16(
                stream,
                proj1.ptr(),
                0,
                n_tokens,
                proj_d,
                proj_d,
                cfg.projector_hidden_act,
            )?;
            stream.synchronize()?;
        }
        drop(shuffled);

        let proj2 = ctx.alloc_device(n_tokens * proj_d * 2)?;
        {
            let w2 = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_adapter.fc2.weight",
                proj_d * proj_d,
            )?;
            linear.linear_bf16(
                stream,
                proj1.ptr(),
                proj_d,
                w2.ptr(),
                proj2.ptr(),
                proj_d,
                n_tokens,
                proj_d,
                proj_d,
                false,
            )?;
            vis.bias_act_pad_bf16(
                stream,
                proj2.ptr(),
                0,
                n_tokens,
                proj_d,
                proj_d,
                cfg.projector_hidden_act,
            )?;
            stream.synchronize()?;
        }
        drop(proj1);

        let vis_out = ctx.alloc_device(n_tokens * text_d * 2)?;
        {
            let wp = load_tensor_as_bf16_checked(
                ctx,
                stream,
                vis,
                st,
                "model.vision_projection.weight",
                text_d * proj_d,
            )?;
            linear.linear_bf16(
                stream,
                proj2.ptr(),
                proj_d,
                wp.ptr(),
                vis_out.ptr(),
                text_d,
                n_tokens,
                text_d,
                proj_d,
                false,
            )?;
            mg.rmsnorm_weightless_bf16(
                stream,
                vis_out.ptr(),
                vis_out.ptr(),
                n_tokens,
                text_d,
                cfg.text_rms_norm_eps,
            )?;
            stream.synchronize()?;
        }
        drop(proj2);

        let mut embeds_bf16 = vec![0u16; n_tokens * text_d];
        unsafe {
            stream.dtoh_async(
                embeds_bf16.as_mut_ptr() as *mut u8,
                vis_out.ptr(),
                embeds_bf16.len() * 2,
            )?;
        }
        stream.synchronize()?;
        drop(vis_out);

        results.push(EncodedImage {
            grid_thw: [1, grid_h, grid_w],
            token_count: n_tokens,
            hidden_size: text_d,
            embeds_bf16,
            content_sha256: img.content_sha256(),
        });
    }

    Ok(results)
}
