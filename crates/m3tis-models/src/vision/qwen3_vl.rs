//! Qwen3.5 / Qwen3.8 Vision Tower (`Qwen3_5VisionModel`) + 3D Interleaved M-RoPE position indexing.
//!
//! Supports all local Qwen3.5 / Qwen3.8 checkpoints transparently:
//! - `Qwen3.8-27B` (BF16 ViT, `out_hidden_size=5120`, `intermediate_size=4304`)
//! - `Ornith-1.5-122B` (BF16 ViT, `out_hidden_size=3072`, `intermediate_size=4304`)
//! - `Ornith-1.5-35B` (EXL3 6-bit `mul1` + F16 + BF16 mixed ViT, `out_hidden_size=2048`, `intermediate_size=4352`)
//!
//! Streams one ViT block at a time from safetensors into reusable single-block GPU buffers so idle
//! VRAM overhead is 0 MiB and peak VRAM during encoding stays <180 MiB.

use crate::vision::{
    bilinear_pos_taps, f32_to_bf16, load_linear_as_bf16_checked, load_opt_bias_bf16_checked,
    load_tensor_as_bf16_checked, round_up_64, EncodedImage, VisionEmbedSpan, VisionExl3Scratch,
    VisionImageLayout,
};
use m3tis_cuda::exl3::Exl3MoeKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::vision::{VisionAct, VisionKernels};
use m3tis_cuda::{CudaContext, Stream};
use m3tis_format::image::{qwen3_smart_resize, resize_rgb_bicubic, DecodedImage};
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Qwen3VlVisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub pos_grid_side: usize,
    pub out_hidden_size: usize,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub image_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
}

impl Qwen3VlVisionConfig {
    pub fn from_dir(
        ckpt_dir: &Path,
        root: &JsonVal,
        vc: &JsonVal,
    ) -> Result<Self, Box<dyn Error>> {
        let get_u = |obj: &JsonVal, k: &str, def: usize| -> usize {
            obj.get_i64(k).map(|v| v as usize).unwrap_or(def)
        };
        let depth = get_u(vc, "depth", 27);
        let hidden_size = get_u(vc, "hidden_size", 1152);
        let intermediate_size = get_u(vc, "intermediate_size", 4304);
        let num_heads = get_u(vc, "num_heads", 16);
        let head_dim = hidden_size / num_heads;
        let patch_size = get_u(vc, "patch_size", 16);
        let temporal_patch_size = get_u(vc, "temporal_patch_size", 2);
        let spatial_merge_size = get_u(vc, "spatial_merge_size", 2);
        let num_position_embeddings = get_u(vc, "num_position_embeddings", 2304);
        let pos_grid_side = (num_position_embeddings as f64).sqrt().round() as usize;
        let out_hidden_size = vc
            .get_i64("out_hidden_size")
            .or_else(|| root.get("text_config").and_then(|t| t.get_i64("hidden_size")))
            .unwrap_or(2048) as usize;
        let rope_theta = vc
            .get("rope_parameters")
            .and_then(|r| r.get_f64("rope_theta"))
            .or_else(|| vc.get_f64("rope_theta"))
            .unwrap_or(10_000.0) as f32;

        let mut min_pixels = 65_536u64;
        let mut max_pixels = 16_777_216u64;
        let mut image_mean = [0.5f32; 3];
        let mut image_std = [0.5f32; 3];

        let pp_path = ckpt_dir.join("preprocessor_config.json");
        if pp_path.exists() {
            if let Ok(raw) = fs::read(&pp_path) {
                if let Ok(pp) = parse_json(&raw) {
                    if let Some(sz) = pp.get("size") {
                        if let Some(s) = sz.get_i64("shortest_edge") {
                            min_pixels = s.max(1024) as u64;
                        }
                        if let Some(l) = sz.get_i64("longest_edge") {
                            max_pixels = l.max(min_pixels as i64) as u64;
                        }
                    }
                    if let Some(m) = pp.get("min_pixels").and_then(JsonVal::as_f64) {
                        min_pixels = m.max(1024.0) as u64;
                    }
                    if let Some(m) = pp.get("max_pixels").and_then(JsonVal::as_f64) {
                        max_pixels = m.max(min_pixels as f64) as u64;
                    }
                    if let Some(arr) = pp.get("image_mean").and_then(JsonVal::as_arr) {
                        if arr.len() == 3 {
                            for c in 0..3 {
                                if let Some(v) = arr[c].as_f64() {
                                    image_mean[c] = v as f32;
                                }
                            }
                        }
                    }
                    if let Some(arr) = pp.get("image_std").and_then(JsonVal::as_arr) {
                        if arr.len() == 3 {
                            for c in 0..3 {
                                if let Some(v) = arr[c].as_f64() {
                                    image_std[c] = v as f32;
                                }
                            }
                        }
                    }
                }
            }
        }

        let image_token_id = root.get_i64("image_token_id").unwrap_or(248_056) as i32;
        let vision_start_token_id = root.get_i64("vision_start_token_id").unwrap_or(248_053) as i32;
        let vision_end_token_id = root.get_i64("vision_end_token_id").unwrap_or(248_054) as i32;

        Ok(Self {
            depth,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size,
            temporal_patch_size,
            spatial_merge_size,
            num_position_embeddings,
            pos_grid_side,
            out_hidden_size,
            rope_theta,
            layer_norm_eps: 1e-6,
            min_pixels,
            max_pixels,
            image_mean,
            image_std,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        })
    }

    /// Compute the resized `(grid_h, grid_w)` and LLM token count for one image.
    pub fn plan_image(&self, img: &DecodedImage) -> Result<VisionImageLayout, String> {
        let factor = (self.patch_size * self.spatial_merge_size) as u32;
        let (rh, rw) = qwen3_smart_resize(
            img.height(),
            img.width(),
            factor,
            self.min_pixels,
            self.max_pixels,
        )?;
        let grid_h = (rh as usize) / self.patch_size;
        let grid_w = (rw as usize) / self.patch_size;
        let m = self.spatial_merge_size;
        let token_count = (grid_h / m) * (grid_w / m);
        Ok(VisionImageLayout {
            token_count,
            grid_thw: [1, grid_h, grid_w],
        })
    }
}

/// Validate Qwen3-VL / Qwen3.5 / Qwen3.8-Flash-Next image grid geometry against `token_len`
/// before prefix cache lookup or M-RoPE position calculation.
pub fn validate_qwen3_vision_span_grids(
    spans: &[VisionEmbedSpan<'_>],
    spatial_merge_size: usize,
) -> std::result::Result<(), String> {
    if spatial_merge_size == 0 {
        return Err("vision spatial_merge_size must be positive".to_owned());
    }
    for (i, sp) in spans.iter().enumerate() {
        let [t, h, w] = sp.grid_thw;
        if t == 0 || h == 0 || w == 0 {
            return Err(format!(
                "vision span {i} has non-positive grid_thw [{t}, {h}, {w}]"
            ));
        }
        if h % spatial_merge_size != 0 || w % spatial_merge_size != 0 {
            return Err(format!(
                "vision span {i} grid_thw [{t}, {h}, {w}] is not divisible by spatial_merge_size {spatial_merge_size}"
            ));
        }
        let expected = t
            .checked_mul(h / spatial_merge_size)
            .and_then(|v| v.checked_mul(w / spatial_merge_size));
        if expected != Some(sp.token_len) {
            return Err(format!(
                "vision span {i} grid_thw [{t}, {h}, {w}] with spatial_merge_size {spatial_merge_size} implies {:?} tokens, got token_len {}",
                expected, sp.token_len
            ));
        }
    }
    Ok(())
}

/// Exact match to HuggingFace `Qwen3_5Model.get_rope_index`:
/// returns `(mrope_pos [prompt_len * 3] i32, rope_delta: i32)`.
///
/// - Text tokens (including `<|vision_start|>` and `<|vision_end|>`): `(cur, cur, cur)`, `cur += 1`.
/// - Image tokens of a `[1, grid_h, grid_w]` span (`llm_h = grid_h / m`, `llm_w = grid_w / m`):
///   for `ih in 0..llm_h`, `iw in 0..llm_w`: `(cur, cur + ih, cur + iw)`, then `cur += max(llm_h, llm_w)`.
/// - `rope_delta = max_pos + 1 - prompt_len`, applied to every subsequent decode step so
///   `rope_pos = kv_slot + rope_delta`.
pub fn compute_qwen3_mrope_positions(
    prompt_len: usize,
    spans: &[VisionEmbedSpan<'_>],
    spatial_merge_size: usize,
) -> (Vec<i32>, i32) {
    let mut pos = vec![0i32; prompt_len * 3];
    if spans.is_empty() {
        for i in 0..prompt_len {
            let p = i as i32;
            pos[i * 3] = p;
            pos[i * 3 + 1] = p;
            pos[i * 3 + 2] = p;
        }
        return (pos, 0);
    }

    let mut cur_tok = 0usize;
    let mut cur_pos = 0i32;
    let mut max_pos = -1i32;

    for sp in spans {
        // Text tokens before this image
        while cur_tok < sp.token_start && cur_tok < prompt_len {
            pos[cur_tok * 3] = cur_pos;
            pos[cur_tok * 3 + 1] = cur_pos;
            pos[cur_tok * 3 + 2] = cur_pos;
            max_pos = max_pos.max(cur_pos);
            cur_pos += 1;
            cur_tok += 1;
        }
        let llm_t = sp.grid_thw[0].max(1);
        let llm_h = sp.grid_thw[1] / spatial_merge_size;
        let llm_w = sp.grid_thw[2] / spatial_merge_size;
        let mut emitted = 0usize;
        for it in 0..llm_t {
            for ih in 0..llm_h {
                for iw in 0..llm_w {
                    if emitted >= sp.token_len || cur_tok >= prompt_len {
                        break;
                    }
                    let pt = cur_pos + it as i32;
                    let ph = cur_pos + ih as i32;
                    let pw = cur_pos + iw as i32;
                    pos[cur_tok * 3] = pt;
                    pos[cur_tok * 3 + 1] = ph;
                    pos[cur_tok * 3 + 2] = pw;
                    max_pos = max_pos.max(pt).max(ph).max(pw);
                    cur_tok += 1;
                    emitted += 1;
                }
            }
        }
        cur_pos += (llm_h.max(llm_w)) as i32;
    }

    // Trailing text tokens after last image
    while cur_tok < prompt_len {
        pos[cur_tok * 3] = cur_pos;
        pos[cur_tok * 3 + 1] = cur_pos;
        pos[cur_tok * 3 + 2] = cur_pos;
        max_pos = max_pos.max(cur_pos);
        cur_pos += 1;
        cur_tok += 1;
    }

    let rope_delta = (max_pos + 1) - (prompt_len as i32);
    (pos, rope_delta)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen3_vl_images(
    cfg: &Qwen3VlVisionConfig,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    linear: &LinearKernels,
    exl3: Option<&Exl3MoeKernels>,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    images: &[DecodedImage],
) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
    let p = cfg.patch_size;
    let t_p = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    let d = cfg.hidden_size;
    let nh = cfg.num_heads;
    let hd = cfg.head_dim;
    let patch_dim = 3 * t_p * p * p; // 1536 (divisible by 64!)
    let patch_dim_pad = round_up_64(patch_dim);

    // 1. CPU preprocessing: smart_resize -> bicubic RGB -> rescale/normalize -> merge-block patchify
    let mut layouts = Vec::with_capacity(images.len());
    let mut seg_ranges: Vec<(usize, usize)> = Vec::with_capacity(images.len());
    let mut all_patches_bf16: Vec<u16> = Vec::new();
    let mut all_pos_hw: Vec<i32> = Vec::new();
    let mut all_interp_idx: Vec<i32> = Vec::new();
    let mut all_interp_wt: Vec<f32> = Vec::new();

    for img in images {
        let lay = cfg.plan_image(img)?;
        let grid_h = lay.grid_thw[1];
        let grid_w = lay.grid_thw[2];
        let rh = (grid_h * p) as u32;
        let rw = (grid_w * p) as u32;
        let rgb_src = img.to_rgb_on_white();
        let rgb = resize_rgb_bicubic(&rgb_src, img.width(), img.height(), rw, rh);
        let rw_u = rw as usize;

        let n_patches = grid_h * grid_w;
        let start = all_pos_hw.len() / 2;
        seg_ranges.push((start, n_patches));
        all_patches_bf16.reserve(n_patches * patch_dim_pad);
        all_pos_hw.reserve(n_patches * 2);
        all_interp_idx.reserve(n_patches * 4);
        all_interp_wt.reserve(n_patches * 4);

        let inv255 = 1.0f32 / 255.0;
        let bh = grid_h / m;
        let bw = grid_w / m;

        // Spatial-merge-block-major order matching `Qwen2VLImageProcessor.patchify`:
        // (block_r, block_c, in_r, in_c) -> inside each patch: (c, t, ph, pw).
        for br in 0..bh {
            for bc in 0..bw {
                for mr in 0..m {
                    for mc in 0..m {
                        let row = br * m + mr;
                        let col = bc * m + mc;
                        all_pos_hw.push(row as i32);
                        all_pos_hw.push(col as i32);
                        let (idx4, wt4) =
                            bilinear_pos_taps(row, col, grid_h, grid_w, cfg.pos_grid_side, true);
                        all_interp_idx.extend_from_slice(&idx4);
                        all_interp_wt.extend_from_slice(&wt4);

                        let y0 = row * p;
                        let x0 = col * p;
                        for c in 0..3 {
                            let mean = cfg.image_mean[c];
                            let inv_std = 1.0f32 / cfg.image_std[c];
                            // Duplicate single image across `temporal_patch_size` frames
                            let base_len = all_patches_bf16.len();
                            for ph in 0..p {
                                let y = y0 + ph;
                                for pw in 0..p {
                                    let x = x0 + pw;
                                    let px = rgb[(y * rw_u + x) * 3 + c] as f32;
                                    let norm = (px * inv255 - mean) * inv_std;
                                    all_patches_bf16.push(f32_to_bf16(norm));
                                }
                            }
                            for _ in 1..t_p {
                                let slice_end = all_patches_bf16.len();
                                all_patches_bf16.extend_from_within(base_len..base_len + p * p);
                                let _ = slice_end;
                            }
                        }
                        if patch_dim_pad > patch_dim {
                            all_patches_bf16.resize(all_patches_bf16.len() + (patch_dim_pad - patch_dim), 0);
                        }
                    }
                }
            }
        }
        layouts.push(lay);
    }

    let total_patches = all_pos_hw.len() / 2;
    let total_merged = total_patches / (m * m);

    // Check if any vision weight uses EXL3 so we only allocate EXL3 dequant scratch when needed
    let has_exl3_vis = st.tensors.contains_key("model.visual.blocks.0.attn.proj.trellis")
        || st.tensors.contains_key("model.visual.merger.linear_fc1.trellis");
    let exl3_scratch = if has_exl3_vis {
        Some(VisionExl3Scratch::new(ctx, 4608, 1024)?)
    } else {
        None
    };

    // 2. Patch embedding + bilinear learned position embedding
    if d == 0 || d != nh * hd || d % 2 != 0 {
        return Err(format!("invalid Qwen3-VL vision hidden config: d={d} nh={nh} hd={hd}").into());
    }
    let pos_tbl_elems = cfg.pos_grid_side * cfg.pos_grid_side * d;
    let d_hidden = ctx.alloc_device(total_patches * d * 2)?;
    {
        let d_patches = ctx.alloc_device(all_patches_bf16.len() * 2)?;
        unsafe {
            stream.htod_async(
                d_patches.ptr(),
                all_patches_bf16.as_ptr() as *const u8,
                all_patches_bf16.len() * 2,
            )?;
        }
        let d_pw = load_linear_as_bf16_checked(
            ctx,
            stream,
            vis,
            exl3,
            exl3_scratch.as_ref(),
            st,
            "model.visual.patch_embed.proj",
            true,
            d,
            patch_dim,
        )?;
        let d_pb = load_opt_bias_bf16_checked(ctx, stream, vis, st, "model.visual.patch_embed.proj.bias", d)?;
        linear.linear_bf16(
            stream,
            d_patches.ptr(),
            patch_dim_pad,
            d_pw.ptr(),
            d_hidden.ptr(),
            d,
            total_patches,
            d,
            patch_dim_pad,
            false,
        )?;
        if let Some(ref b) = d_pb {
            vis.bias_act_pad_bf16(stream, d_hidden.ptr(), b.ptr(), total_patches, d, d, VisionAct::None)?;
        }

        let d_pos_tbl = load_tensor_as_bf16_checked(
            ctx,
            stream,
            vis,
            st,
            "model.visual.pos_embed.weight",
            pos_tbl_elems,
        )?;
        let d_idx4 = ctx.alloc_device(all_interp_idx.len() * 4)?;
        let d_wt4 = ctx.alloc_device(all_interp_wt.len() * 4)?;
        unsafe {
            stream.htod_async(d_idx4.ptr(), all_interp_idx.as_ptr() as *const u8, all_interp_idx.len() * 4)?;
            stream.htod_async(d_wt4.ptr(), all_interp_wt.as_ptr() as *const u8, all_interp_wt.len() * 4)?;
        }
        vis.pos_embed_bilinear_add_bf16(
            stream,
            d_hidden.ptr(),
            d_pos_tbl.ptr(),
            d_idx4.ptr(),
            d_wt4.ptr(),
            total_patches,
            d,
        )?;
        stream.synchronize()?;
    }

    // Upload 2D RoPE coordinates once for all 27 blocks
    let d_pos_hw = ctx.alloc_device(all_pos_hw.len() * 4)?;
    unsafe {
        stream.htod_async(d_pos_hw.ptr(), all_pos_hw.as_ptr() as *const u8, all_pos_hw.len() * 4)?;
    }

    // Determine actual MLP intermediate width from block 0 (4304 on BF16 models, 4352 on Ornith-35B EXL3)
    let fc1_n = if let Ok(loc) = st.get("model.visual.blocks.0.mlp.linear_fc1.weight") {
        loc.shape[0]
    } else if let Ok(loc) = st.get("model.visual.blocks.0.mlp.linear_fc1.trellis") {
        loc.shape[1] * 16
    } else {
        cfg.intermediate_size
    };
    let fc1_pad = round_up_64(fc1_n);
    if fc1_n == 0 || fc1_pad < fc1_n {
        return Err(format!("invalid Qwen3-VL vision fc1_n={fc1_n}").into());
    }

    // Allocate reusable activation scratch buffers for the 27 blocks
    {
        let d_norm = ctx.alloc_device(total_patches * d * 2)?;
        let d_qkv = ctx.alloc_device(total_patches * 3 * d * 2)?;
        let d_q = ctx.alloc_device(total_patches * d * 2)?;
        let d_k = ctx.alloc_device(total_patches * d * 2)?;
        let d_v = ctx.alloc_device(total_patches * d * 2)?;
        let d_attn_out = ctx.alloc_device(total_patches * d * 2)?;
        let d_sub = ctx.alloc_device(total_patches * d * 2)?;
        let d_mlp_h = ctx.alloc_device(total_patches * fc1_pad * 2)?;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        // 3. Stream all ViT blocks 1-by-1 (peak weight VRAM = ~30 MiB!)
        for bi in 0..cfg.depth {
            let pfx = format!("model.visual.blocks.{bi}");

            // 3a. norm1 + attention
            {
                let d_n1w = load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.norm1.weight"), d)?;
                let d_n1b = load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.norm1.bias"), d)?;
                vis.layernorm_bf16(
                    stream,
                    d_hidden.ptr(),
                    d_n1w.ptr(),
                    d_n1b.ptr(),
                    d_norm.ptr(),
                    total_patches,
                    d,
                    cfg.layer_norm_eps,
                )?;
            }

            {
                let qkv_base = format!("{pfx}.attn.qkv");
                let has_fused_qkv = st.tensors.contains_key(&format!("{qkv_base}.weight"))
                    || st.tensors.contains_key(&format!("{qkv_base}.trellis"));
                if has_fused_qkv {
                    let d_qkv_w = load_linear_as_bf16_checked(
                        ctx,
                        stream,
                        vis,
                        exl3,
                        exl3_scratch.as_ref(),
                        st,
                        &qkv_base,
                        true,
                        3 * d,
                        d,
                    )?;
                    let d_qkv_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{qkv_base}.bias"), 3 * d)?;
                    linear.linear_bf16(
                        stream,
                        d_norm.ptr(),
                        d,
                        d_qkv_w.ptr(),
                        d_qkv.ptr(),
                        3 * d,
                        total_patches,
                        3 * d,
                        d,
                        false,
                    )?;
                    vis.qkv_rope_qwen_bf16(
                        stream,
                        d_qkv.ptr(),
                        d_qkv_b.as_ref().map_or(0, |b| b.ptr()),
                        d_pos_hw.ptr(),
                        d_q.ptr(),
                        d_k.ptr(),
                        d_v.ptr(),
                        total_patches,
                        nh,
                        hd,
                        cfg.rope_theta,
                    )?;
                } else {
                    // Fallback for checkpoints that only ship split q_proj/k_proj/v_proj
                    let d_qkv_b = ctx.alloc_device(3 * d * 2)?;
                    stream.memset_d32_async(d_qkv_b.ptr(), 0, (3 * d * 2) / 4)?;
                    let mut any_b = false;
                    for (slot, sub_name) in [(0usize, "q_proj"), (1, "k_proj"), (2, "v_proj")] {
                        let base = format!("{pfx}.attn.{sub_name}");
                        let d_w = load_linear_as_bf16_checked(
                            ctx,
                            stream,
                            vis,
                            exl3,
                            exl3_scratch.as_ref(),
                            st,
                            &base,
                            true,
                            d,
                            d,
                        )?;
                        linear.linear_bf16(
                            stream,
                            d_norm.ptr(),
                            d,
                            d_w.ptr(),
                            d_qkv.at(slot * d * 2),
                            3 * d,
                            total_patches,
                            d,
                            d,
                            false,
                        )?;
                        if let Some(b) = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{base}.bias"), d)? {
                            stream.dtod_async(d_qkv_b.at(slot * d * 2), b.ptr(), d * 2)?;
                            any_b = true;
                        }
                    }
                    vis.qkv_rope_qwen_bf16(
                        stream,
                        d_qkv.ptr(),
                        if any_b { d_qkv_b.ptr() } else { 0 },
                        d_pos_hw.ptr(),
                        d_q.ptr(),
                        d_k.ptr(),
                        d_v.ptr(),
                        total_patches,
                        nh,
                        hd,
                        cfg.rope_theta,
                    )?;
                }

                // Bidirectional attention per image segment (zero cross-image leakage!)
                for &(seg_start, seg_len) in &seg_ranges {
                    vis.attn_bidir_bf16(
                        stream,
                        d_q.ptr(),
                        d_k.ptr(),
                        d_v.ptr(),
                        d_attn_out.ptr(),
                        seg_start,
                        seg_len,
                        nh,
                        hd,
                        attn_scale,
                    )?;
                }

                let d_proj_w = load_linear_as_bf16_checked(
                    ctx,
                    stream,
                    vis,
                    exl3,
                    exl3_scratch.as_ref(),
                    st,
                    &format!("{pfx}.attn.proj"),
                    true,
                    d,
                    d,
                )?;
                let d_proj_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.attn.proj.bias"), d)?;
                linear.linear_bf16(
                    stream,
                    d_attn_out.ptr(),
                    d,
                    d_proj_w.ptr(),
                    d_sub.ptr(),
                    d,
                    total_patches,
                    d,
                    d,
                    false,
                )?;
                if let Some(ref b) = d_proj_b {
                    vis.bias_act_pad_bf16(stream, d_sub.ptr(), b.ptr(), total_patches, d, d, VisionAct::None)?;
                }
                vis.residual_add_bf16(stream, d_hidden.ptr(), d_sub.ptr(), total_patches * d)?;
                stream.synchronize()?;
            }

            // 3b. norm2 + MLP (`gelu_pytorch_tanh`)
            {
                let d_n2w = load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.norm2.weight"), d)?;
                let d_n2b = load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.norm2.bias"), d)?;
                vis.layernorm_bf16(
                    stream,
                    d_hidden.ptr(),
                    d_n2w.ptr(),
                    d_n2b.ptr(),
                    d_norm.ptr(),
                    total_patches,
                    d,
                    cfg.layer_norm_eps,
                )?;

                let d_fc1_w = load_linear_as_bf16_checked(
                    ctx,
                    stream,
                    vis,
                    exl3,
                    exl3_scratch.as_ref(),
                    st,
                    &format!("{pfx}.mlp.linear_fc1"),
                    true,
                    fc1_n,
                    d,
                )?;
                let d_fc1_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.mlp.linear_fc1.bias"), fc1_n)?;
                linear.linear_bf16(
                    stream,
                    d_norm.ptr(),
                    d,
                    d_fc1_w.ptr(),
                    d_mlp_h.ptr(),
                    fc1_pad,
                    total_patches,
                    fc1_n,
                    d,
                    false,
                )?;
                vis.bias_act_pad_bf16(
                    stream,
                    d_mlp_h.ptr(),
                    d_fc1_b.as_ref().map_or(0, |b| b.ptr()),
                    total_patches,
                    fc1_n,
                    fc1_pad,
                    VisionAct::GeluPytorchTanh,
                )?;

                let d_fc2_w = load_linear_as_bf16_checked(
                    ctx,
                    stream,
                    vis,
                    exl3,
                    exl3_scratch.as_ref(),
                    st,
                    &format!("{pfx}.mlp.linear_fc2"),
                    true,
                    d,
                    fc1_n,
                )?;
                let d_fc2_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.mlp.linear_fc2.bias"), d)?;
                linear.linear_bf16(
                    stream,
                    d_mlp_h.ptr(),
                    fc1_pad,
                    d_fc2_w.ptr(),
                    d_sub.ptr(),
                    d,
                    total_patches,
                    d,
                    fc1_pad,
                    false,
                )?;
                if let Some(ref b) = d_fc2_b {
                    vis.bias_act_pad_bf16(stream, d_sub.ptr(), b.ptr(), total_patches, d, d, VisionAct::None)?;
                }
                vis.residual_add_bf16(stream, d_hidden.ptr(), d_sub.ptr(), total_patches * d)?;
                stream.synchronize()?;
            }
        }
    }

    // 4. Patch Merger (`use_postshuffle_norm=false`: LayerNorm(1152) -> reshape [N/4, 4608] -> fc1 -> exact GELU -> fc2)
    let merge_dim = d * m * m; // 4608
    let out_d = cfg.out_hidden_size;
    let mut all_out_bf16 = vec![0u16; total_merged * out_d];
    {
        let d_normed = ctx.alloc_device(total_patches * d * 2)?;
        {
            let d_mnw = load_tensor_as_bf16_checked(ctx, stream, vis, st, "model.visual.merger.norm.weight", d)?;
            let d_mnb = load_tensor_as_bf16_checked(ctx, stream, vis, st, "model.visual.merger.norm.bias", d)?;
            vis.layernorm_bf16(
                stream,
                d_hidden.ptr(),
                d_mnw.ptr(),
                d_mnb.ptr(),
                d_normed.ptr(),
                total_patches,
                d,
                cfg.layer_norm_eps,
            )?;
        }
        // `d_normed` is already in 2x2 merge-block order -> reinterpreting as [total_merged, 4608] is zero-copy!
        let d_m1 = ctx.alloc_device(total_merged * merge_dim * 2)?;
        {
            let d_w1 = load_linear_as_bf16_checked(
                ctx,
                stream,
                vis,
                exl3,
                exl3_scratch.as_ref(),
                st,
                "model.visual.merger.linear_fc1",
                true,
                merge_dim,
                merge_dim,
            )?;
            let d_b1 = load_opt_bias_bf16_checked(ctx, stream, vis, st, "model.visual.merger.linear_fc1.bias", merge_dim)?;
            linear.linear_bf16(
                stream,
                d_normed.ptr(),
                merge_dim,
                d_w1.ptr(),
                d_m1.ptr(),
                merge_dim,
                total_merged,
                merge_dim,
                merge_dim,
                false,
            )?;
            // `Qwen3_5VisionPatchMerger` uses exact `nn.GELU()`!
            vis.bias_act_pad_bf16(
                stream,
                d_m1.ptr(),
                d_b1.as_ref().map_or(0, |b| b.ptr()),
                total_merged,
                merge_dim,
                merge_dim,
                VisionAct::GeluExact,
            )?;
            stream.synchronize()?;
        }

        let d_out = ctx.alloc_device(total_merged * out_d * 2)?;
        {
            let d_w2 = load_linear_as_bf16_checked(
                ctx,
                stream,
                vis,
                exl3,
                exl3_scratch.as_ref(),
                st,
                "model.visual.merger.linear_fc2",
                true,
                out_d,
                merge_dim,
            )?;
            let d_b2 = load_opt_bias_bf16_checked(ctx, stream, vis, st, "model.visual.merger.linear_fc2.bias", out_d)?;
            linear.linear_bf16(
                stream,
                d_m1.ptr(),
                merge_dim,
                d_w2.ptr(),
                d_out.ptr(),
                out_d,
                total_merged,
                out_d,
                merge_dim,
                false,
            )?;
            if let Some(ref b) = d_b2 {
                vis.bias_act_pad_bf16(stream, d_out.ptr(), b.ptr(), total_merged, out_d, out_d, VisionAct::None)?;
            }
            unsafe {
                stream.dtoh_async(
                    all_out_bf16.as_mut_ptr() as *mut u8,
                    d_out.ptr(),
                    all_out_bf16.len() * 2,
                )?;
            }
            stream.synchronize()?;
        }
    }

    // 5. Split flat output into per-image EncodedImage payloads (all GPU buffers already dropped!)
    let mut results = Vec::with_capacity(images.len());
    let mut off = 0usize;
    for (img, lay) in images.iter().zip(layouts.into_iter()) {
        let end = off + lay.token_count;
        let embeds_bf16 = all_out_bf16[off * out_d..end * out_d].to_vec();
        let content_sha256 = super::encoded_vision_sha256(
            &img.content_sha256(),
            lay.grid_thw,
            &embeds_bf16,
        );
        results.push(EncodedImage {
            grid_thw: lay.grid_thw,
            token_count: lay.token_count,
            hidden_size: out_d,
            embeds_bf16,
            content_sha256,
        });
        off = end;
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_mrope_positions_match_hf_get_rope_index() {
        // 3 text tokens, then a 2x3 merged image (grid_thw = [1, 4, 6] -> 6 tokens), then 2 text tokens
        let dummy = vec![0u16; 6];
        let spans = vec![VisionEmbedSpan {
            token_start: 3,
            token_len: 6,
            grid_thw: [1, 4, 6],
            embeds_bf16: &dummy,
            content_sha256: [0u8; 32],
        }];
        let (pos, delta) = compute_qwen3_mrope_positions(11, &spans, 2);
        // Text 0..3 -> (0,0,0), (1,1,1), (2,2,2)
        assert_eq!(&pos[0..9], &[0, 0, 0, 1, 1, 1, 2, 2, 2]);
        // Image 2x3 starting at cur_pos=3:
        // (3,3,3), (3,3,4), (3,3,5), (3,4,3), (3,4,4), (3,4,5)
        assert_eq!(
            &pos[9..27],
            &[3, 3, 3, 3, 3, 4, 3, 3, 5, 3, 4, 3, 3, 4, 4, 3, 4, 5]
        );
        // After image, cur_pos = 3 + max(2, 3) = 6 -> trailing text (6,6,6), (7,7,7)
        assert_eq!(&pos[27..33], &[6, 6, 6, 7, 7, 7]);
        // max_pos = 7, prompt_len = 11 -> rope_delta = 8 - 11 = -3!
        assert_eq!(delta, -3);
    }

    #[test]
    fn validate_qwen3_vision_span_grids_rejects_mismatched_geometry() {
        let dummy4 = vec![0u16; 4];
        let ok_span = VisionEmbedSpan {
            token_start: 1,
            token_len: 4,
            grid_thw: [1, 4, 4],
            embeds_bf16: &dummy4,
            content_sha256: [0u8; 32],
        };
        assert!(validate_qwen3_vision_span_grids(&[ok_span], 2).is_ok());

        // [1, 2, 4] with merge=2 implies 2 tokens, not 4.
        let bad_count = VisionEmbedSpan {
            grid_thw: [1, 2, 4],
            ..ok_span
        };
        assert!(validate_qwen3_vision_span_grids(&[bad_count], 2).is_err());

        // Non-divisible height.
        let bad_div = VisionEmbedSpan {
            grid_thw: [1, 3, 4],
            ..ok_span
        };
        assert!(validate_qwen3_vision_span_grids(&[bad_div], 2).is_err());

        // Zero dimension.
        let bad_zero = VisionEmbedSpan {
            grid_thw: [0, 4, 4],
            ..ok_span
        };
        assert!(validate_qwen3_vision_span_grids(&[bad_zero], 2).is_err());
    }
}
