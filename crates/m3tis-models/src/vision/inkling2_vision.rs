//! Inkling-2 Native Vision Encoder (`Inkling2VisionModel` / Perception-Encoder ViT).
//!
//! Exact match to `thinkingmachines/Inkling-2-Mini` (`huggingface/transformers` `Inkling2VisionModel`
//! + `Inkling2ImageProcessor`):
//! - RGBA alpha composited onto an 8x8 `(204, 153)` checkerboard
//! - Padded bottom/right to a multiple of `cell = native_patch_size * adapter_merge_size` (40px)
//!   with `-1.0` on the `[0, 255]` scale before `(px / 255.0 - mean) / std`
//! - 2x2 merge-block ordered `20x20x3` HWC patches -> `patch_embedding` (no bias)
//! - Bilinear (`align_corners=false`) interpolation of `32x32` learned `position_embedding`
//! - Per-image prepended CLS token (`class_embedding + cls_position_embedding`) + `ln_pre` (`eps=1e-5`)
//! - 23 ViT blocks with 1-indexed `(W, H)` `rotate_pairwise` 2D RoPE (CLS at `(0, 0)`),
//!   LayerScale `ls_1.gamma`/`ls_2.gamma`, exact GELU MLP
//! - Drop CLS, 2x2 concat `[4096]` -> `proj_in` -> exact GELU -> `proj_out` `[2304]`
//!
//! Streams one ViT block at a time so idle VRAM overhead is 0 MiB and peak VRAM is <120 MiB.

use crate::vision::{
    bilinear_pos_taps, f32_to_bf16, load_linear_as_bf16_checked, load_opt_bias_bf16_checked,
    load_tensor_as_bf16_checked, round_up_64, EncodedImage, VisionImageLayout,
};
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::vision::{VisionAct, VisionKernels};
use m3tis_cuda::{CudaContext, Stream};
use m3tis_format::image::DecodedImage;
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Inkling2VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub cell_height: usize,
    pub cell_width: usize,
    pub posemb_grid_size: usize,
    pub projection_hidden_dim: usize,
    pub text_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub image_token_id: i32,
}

impl Inkling2VisionConfig {
    pub fn from_dir(
        ckpt_dir: &Path,
        root: &JsonVal,
        vc: &JsonVal,
    ) -> Result<Self, Box<dyn Error>> {
        let get_u = |obj: &JsonVal, k: &str, def: usize| -> usize {
            obj.get_i64(k).map(|v| v as usize).unwrap_or(def)
        };
        let num_hidden_layers = get_u(vc, "num_hidden_layers", 23);
        let hidden_size = get_u(vc, "hidden_size", 1024);
        let mlp_ratio = vc.get_f64("mlp_ratio").unwrap_or(4.0);
        let intermediate_size = (hidden_size as f64 * mlp_ratio).round() as usize;
        let num_attention_heads = get_u(vc, "num_attention_heads", 16);
        let head_dim = hidden_size / num_attention_heads;
        let patch_size = vc
            .get_i64("native_patch_size")
            .or_else(|| vc.get_i64("patch_size"))
            .unwrap_or(20) as usize;
        let merge_size = vc
            .get_i64("adapter_merge_size")
            .or_else(|| vc.get_i64("spatial_merge_size"))
            .unwrap_or(2) as usize;
        let posemb_grid_size = get_u(vc, "posemb_grid_size", 32);
        let projection_hidden_dim = get_u(vc, "projection_hidden_dim", 4096);
        let text_hidden_size = vc
            .get_i64("text_hidden_size")
            .or_else(|| root.get("text_config").and_then(|t| t.get_i64("hidden_size")))
            .unwrap_or(2304) as usize;
        let layer_norm_eps = vc.get_f64("layer_norm_eps").unwrap_or(1e-5) as f32;
        let rope_theta = vc
            .get("rope_parameters")
            .and_then(|r| r.get_f64("rope_theta"))
            .or_else(|| vc.get_f64("rope_theta"))
            .unwrap_or(10_000.0) as f32;

        let mut cell_height = patch_size * merge_size;
        let mut cell_width = patch_size * merge_size;
        let mut image_mean = [0.5f32; 3];
        let mut image_std = [0.5f32; 3];

        let pc_path = ckpt_dir.join("processor_config.json");
        if pc_path.exists() {
            if let Ok(raw) = fs::read(&pc_path) {
                if let Ok(pc) = parse_json(&raw) {
                    let ip = pc.get("image_processor").unwrap_or(&pc);
                    if let Some(sz) = ip.get("size") {
                        if let Some(h) = sz.get_i64("height") {
                            cell_height = h as usize;
                        }
                        if let Some(w) = sz.get_i64("width") {
                            cell_width = w as usize;
                        }
                    }
                    if let Some(arr) = ip.get("image_mean").and_then(JsonVal::as_arr) {
                        if arr.len() == 3 {
                            for c in 0..3 {
                                if let Some(v) = arr[c].as_f64() {
                                    image_mean[c] = v as f32;
                                }
                            }
                        }
                    }
                    if let Some(arr) = ip.get("image_std").and_then(JsonVal::as_arr) {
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

        let image_token_id = root.get_i64("image_token_id").unwrap_or(200_054) as i32;

        Ok(Self {
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            head_dim,
            patch_size,
            merge_size,
            cell_height,
            cell_width,
            posemb_grid_size,
            projection_hidden_dim,
            text_hidden_size,
            layer_norm_eps,
            rope_theta,
            image_mean,
            image_std,
            image_token_id,
        })
    }

    pub fn plan_image(&self, img: &DecodedImage) -> Result<VisionImageLayout, String> {
        if img.width() == 0 || img.height() == 0 {
            return Err("empty image".to_owned());
        }
        let rows = (img.height() as usize + self.cell_height - 1) / self.cell_height;
        let cols = (img.width() as usize + self.cell_width - 1) / self.cell_width;
        let token_count = rows
            .checked_mul(cols)
            .ok_or_else(|| "image token count overflow".to_owned())?;
        Ok(VisionImageLayout {
            token_count,
            grid_thw: [1, rows, cols],
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_inkling2_images(
    cfg: &Inkling2VisionConfig,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    linear: &LinearKernels,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    images: &[DecodedImage],
) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
    let p = cfg.patch_size; // 20
    let m = cfg.merge_size; // 2
    let d = cfg.hidden_size; // 1024
    let ff = cfg.intermediate_size; // 4096
    let nh = cfg.num_attention_heads; // 16
    let hd = cfg.head_dim; // 64
    let patch_dim = p * p * 3; // 1200
    let patch_dim_pad = round_up_64(patch_dim); // 1216 -> hits Ampere tc64!

    // 1. CPU preprocessing: checkerboard alpha composite -> pad with -1.0 -> normalize -> 2x2 merge-block 20x20x3 HWC patches
    let mut layouts = Vec::with_capacity(images.len());
    let mut seg_ranges: Vec<(usize, usize)> = Vec::with_capacity(images.len());
    let mut all_patches_bf16: Vec<u16> = Vec::new(); // only patch rows (no CLS rows in patch_embedding matmul)
    let mut all_pos_hw: Vec<i32> = Vec::new();       // includes CLS=(0,0) + 1-indexed patches
    let mut all_interp_idx: Vec<i32> = Vec::new();   // includes CLS=-1 sentinel + 4-tap bilinear indices
    let mut all_interp_wt: Vec<f32> = Vec::new();

    let inv255 = 1.0f32 / 255.0;
    let pad_norm: [u16; 3] = [
        f32_to_bf16(((-1.0 * inv255) - cfg.image_mean[0]) / cfg.image_std[0]),
        f32_to_bf16(((-1.0 * inv255) - cfg.image_mean[1]) / cfg.image_std[1]),
        f32_to_bf16(((-1.0 * inv255) - cfg.image_mean[2]) / cfg.image_std[2]),
    ];

    for img in images {
        let lay = cfg.plan_image(img)?;
        let rows_m = lay.grid_thw[1];
        let cols_m = lay.grid_thw[2];
        let patch_h = rows_m * m;
        let patch_w = cols_m * m;
        let n_patches = patch_h * patch_w;
        let seg_start = all_pos_hw.len() / 2;
        let seg_len = 1 + n_patches;
        seg_ranges.push((seg_start, seg_len));

        // CLS token entry at start of image segment
        all_pos_hw.push(0);
        all_pos_hw.push(0);
        all_interp_idx.extend_from_slice(&[-1, 0, 0, 0]);
        all_interp_wt.extend_from_slice(&[0.0; 4]);

        let rgb = img.to_rgb_checkerboard();
        let img_w = img.width() as usize;
        let img_h = img.height() as usize;

        all_patches_bf16.reserve(n_patches * patch_dim_pad);
        all_pos_hw.reserve(n_patches * 2);
        all_interp_idx.reserve(n_patches * 4);
        all_interp_wt.reserve(n_patches * 4);

        for br in 0..rows_m {
            for bc in 0..cols_m {
                for mr in 0..m {
                    for mc in 0..m {
                        let r = br * m + mr;
                        let c = bc * m + mc;
                        // Patches are 1-indexed for Inkling-2 RoPE (CLS is (0, 0))!
                        all_pos_hw.push((r + 1) as i32);
                        all_pos_hw.push((c + 1) as i32);
                        // Inkling-2 learned position interpolation uses `align_corners = false`!
                        let (idx4, wt4) = bilinear_pos_taps(
                            r,
                            c,
                            patch_h,
                            patch_w,
                            cfg.posemb_grid_size,
                            false,
                        );
                        all_interp_idx.extend_from_slice(&idx4);
                        all_interp_wt.extend_from_slice(&wt4);

                        let y0 = r * p;
                        let x0 = c * p;
                        for ph in 0..p {
                            let y = y0 + ph;
                            for pw in 0..p {
                                let x = x0 + pw;
                                if y < img_h && x < img_w {
                                    let base = (y * img_w + x) * 3;
                                    for ch in 0..3 {
                                        let v = ((rgb[base + ch] as f32) * inv255 - cfg.image_mean[ch])
                                            / cfg.image_std[ch];
                                        all_patches_bf16.push(f32_to_bf16(v));
                                    }
                                } else {
                                    all_patches_bf16.extend_from_slice(&pad_norm);
                                }
                            }
                        }
                        if patch_dim_pad > patch_dim {
                            all_patches_bf16.resize(
                                all_patches_bf16.len() + (patch_dim_pad - patch_dim),
                                0,
                            );
                        }
                    }
                }
            }
        }
        layouts.push(lay);
    }

    let total_tokens = all_pos_hw.len() / 2; // includes 1 CLS per image
    let total_patches = total_tokens - images.len();
    let total_merged: usize = layouts.iter().map(|l| l.token_count).sum();

    // 2. Patch embedding + scatter into [total_tokens, D] with CLS rows + bilinear pos_embed + ln_pre
    if d == 0 || d != nh * hd {
        return Err(format!("invalid Inkling-2 vision hidden config: d={d} nh={nh} hd={hd}").into());
    }
    let pos_tbl_elems = cfg.posemb_grid_size * cfg.posemb_grid_size * d;
    let d_hidden = ctx.alloc_device(total_tokens * d * 2)?;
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
            None,
            None,
            st,
            "model.visual.backbone.embeddings.patch_embedding",
            true,
            d,
            patch_dim,
        )?;
        let d_patch_emb = ctx.alloc_device(total_patches * d * 2)?;
        linear.linear_bf16(
            stream,
            d_patches.ptr(),
            patch_dim_pad,
            d_pw.ptr(),
            d_patch_emb.ptr(),
            d,
            total_patches,
            d,
            patch_dim_pad,
            false,
        )?;

        // Prepare CLS vector = class_embedding + cls_position_embedding
        let d_cls = load_tensor_as_bf16_checked(
            ctx,
            stream,
            vis,
            st,
            "model.visual.backbone.embeddings.class_embedding",
            d,
        )?;
        let d_cls_pos = load_tensor_as_bf16_checked(
            ctx,
            stream,
            vis,
            st,
            "model.visual.backbone.embeddings.cls_position_embedding",
            d,
        )?;
        vis.residual_add_bf16(stream, d_cls.ptr(), d_cls_pos.ptr(), d)?;

        // Copy each image's CLS + patch slice into `d_hidden`
        let mut p_off = 0usize;
        for &(seg_start, seg_len) in &seg_ranges {
            let n_p = seg_len - 1;
            stream.dtod_async(d_hidden.at(seg_start * d * 2), d_cls.ptr(), d * 2)?;
            stream.dtod_async(
                d_hidden.at((seg_start + 1) * d * 2),
                d_patch_emb.at(p_off * d * 2),
                n_p * d * 2,
            )?;
            p_off += n_p;
        }

        // Add bilinear learned position embedding (skips CLS rows via idx4[0] == -1!)
        let d_pos_tbl = load_tensor_as_bf16_checked(
            ctx,
            stream,
            vis,
            st,
            "model.visual.backbone.embeddings.position_embedding",
            pos_tbl_elems,
        )?;
        let d_idx4 = ctx.alloc_device(all_interp_idx.len() * 4)?;
        let d_wt4 = ctx.alloc_device(all_interp_wt.len() * 4)?;
        unsafe {
            stream.htod_async(
                d_idx4.ptr(),
                all_interp_idx.as_ptr() as *const u8,
                all_interp_idx.len() * 4,
            )?;
            stream.htod_async(
                d_wt4.ptr(),
                all_interp_wt.as_ptr() as *const u8,
                all_interp_wt.len() * 4,
            )?;
        }
        vis.pos_embed_bilinear_add_bf16(
            stream,
            d_hidden.ptr(),
            d_pos_tbl.ptr(),
            d_idx4.ptr(),
            d_wt4.ptr(),
            total_tokens,
            d,
        )?;

        // ln_pre
        let d_lnw =
            load_tensor_as_bf16_checked(ctx, stream, vis, st, "model.visual.backbone.ln_pre.weight", d)?;
        let d_lnb =
            load_tensor_as_bf16_checked(ctx, stream, vis, st, "model.visual.backbone.ln_pre.bias", d)?;
        let d_tmp = ctx.alloc_device(total_tokens * d * 2)?;
        vis.layernorm_bf16(
            stream,
            d_hidden.ptr(),
            d_lnw.ptr(),
            d_lnb.ptr(),
            d_tmp.ptr(),
            total_tokens,
            d,
            cfg.layer_norm_eps,
        )?;
        stream.dtod_async(d_hidden.ptr(), d_tmp.ptr(), total_tokens * d * 2)?;
        stream.synchronize()?;
    }

    // Upload 2D RoPE coordinates once for all 23 layers
    let d_pos_hw = ctx.alloc_device(all_pos_hw.len() * 4)?;
    unsafe {
        stream.htod_async(
            d_pos_hw.ptr(),
            all_pos_hw.as_ptr() as *const u8,
            all_pos_hw.len() * 4,
        )?;
    }

    // 3. Stream all 23 Vision Transformer layers 1-by-1 (~25 MiB weight VRAM peak!)
    {
        let d_norm = ctx.alloc_device(total_tokens * d * 2)?;
        let d_q = ctx.alloc_device(total_tokens * d * 2)?;
        let d_k = ctx.alloc_device(total_tokens * d * 2)?;
        let d_v = ctx.alloc_device(total_tokens * d * 2)?;
        let d_attn_out = ctx.alloc_device(total_tokens * d * 2)?;
        let d_sub = ctx.alloc_device(total_tokens * d * 2)?;
        let d_mlp_h = ctx.alloc_device(total_tokens * ff * 2)?;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        for li in 0..cfg.num_hidden_layers {
            let pfx = format!("model.visual.backbone.layers.{li}");

            // 3a. ln_1 + self_attn + ls_1
            {
                let d_n1w =
                    load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.ln_1.weight"), d)?;
                let d_n1b =
                    load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.ln_1.bias"), d)?;
                vis.layernorm_bf16(
                    stream,
                    d_hidden.ptr(),
                    d_n1w.ptr(),
                    d_n1b.ptr(),
                    d_norm.ptr(),
                    total_tokens,
                    d,
                    cfg.layer_norm_eps,
                )?;

                for (name, dst) in [
                    ("q_proj", d_q.ptr()),
                    ("k_proj", d_k.ptr()),
                    ("v_proj", d_v.ptr()),
                ] {
                    let base = format!("{pfx}.self_attn.{name}");
                    let d_w =
                        load_linear_as_bf16_checked(ctx, stream, vis, None, None, st, &base, true, d, d)?;
                    let d_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{base}.bias"), d)?;
                    linear.linear_bf16(
                        stream,
                        d_norm.ptr(),
                        d,
                        d_w.ptr(),
                        dst,
                        d,
                        total_tokens,
                        d,
                        d,
                        false,
                    )?;
                    if let Some(ref b) = d_b {
                        vis.bias_act_pad_bf16(
                            stream,
                            dst,
                            b.ptr(),
                            total_tokens,
                            d,
                            d,
                            VisionAct::None,
                        )?;
                    }
                }

                vis.rope_inkling2_bf16(
                    stream,
                    d_q.ptr(),
                    d_k.ptr(),
                    d_pos_hw.ptr(),
                    total_tokens,
                    nh,
                    hd,
                    cfg.rope_theta,
                )?;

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

                let out_base = format!("{pfx}.self_attn.out_proj");
                let d_ow =
                    load_linear_as_bf16_checked(ctx, stream, vis, None, None, st, &out_base, true, d, d)?;
                let d_ob = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{out_base}.bias"), d)?;
                linear.linear_bf16(
                    stream,
                    d_attn_out.ptr(),
                    d,
                    d_ow.ptr(),
                    d_sub.ptr(),
                    d,
                    total_tokens,
                    d,
                    d,
                    false,
                )?;
                if let Some(ref b) = d_ob {
                    vis.bias_act_pad_bf16(
                        stream,
                        d_sub.ptr(),
                        b.ptr(),
                        total_tokens,
                        d,
                        d,
                        VisionAct::None,
                    )?;
                }
                let d_g1 =
                    load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.ls_1.gamma"), d)?;
                vis.layerscale_add_bf16(stream, d_hidden.ptr(), d_sub.ptr(), d_g1.ptr(), total_tokens, d)?;
                stream.synchronize()?;
            }

            // 3b. ln_2 + MLP (exact GELU) + ls_2
            {
                let d_n2w =
                    load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.ln_2.weight"), d)?;
                let d_n2b =
                    load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.ln_2.bias"), d)?;
                vis.layernorm_bf16(
                    stream,
                    d_hidden.ptr(),
                    d_n2w.ptr(),
                    d_n2b.ptr(),
                    d_norm.ptr(),
                    total_tokens,
                    d,
                    cfg.layer_norm_eps,
                )?;

                let fc_base = format!("{pfx}.mlp.c_fc");
                let d_w1 =
                    load_linear_as_bf16_checked(ctx, stream, vis, None, None, st, &fc_base, true, ff, d)?;
                let d_b1 = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{fc_base}.bias"), ff)?;
                linear.linear_bf16(
                    stream,
                    d_norm.ptr(),
                    d,
                    d_w1.ptr(),
                    d_mlp_h.ptr(),
                    ff,
                    total_tokens,
                    ff,
                    d,
                    false,
                )?;
                vis.bias_act_pad_bf16(
                    stream,
                    d_mlp_h.ptr(),
                    d_b1.as_ref().map_or(0, |b| b.ptr()),
                    total_tokens,
                    ff,
                    ff,
                    VisionAct::GeluExact,
                )?;

                let proj_base = format!("{pfx}.mlp.c_proj");
                let d_w2 =
                    load_linear_as_bf16_checked(ctx, stream, vis, None, None, st, &proj_base, true, d, ff)?;
                let d_b2 = load_opt_bias_bf16_checked(ctx, stream, vis, st, &format!("{proj_base}.bias"), d)?;
                linear.linear_bf16(
                    stream,
                    d_mlp_h.ptr(),
                    ff,
                    d_w2.ptr(),
                    d_sub.ptr(),
                    d,
                    total_tokens,
                    d,
                    ff,
                    false,
                )?;
                if let Some(ref b) = d_b2 {
                    vis.bias_act_pad_bf16(
                        stream,
                        d_sub.ptr(),
                        b.ptr(),
                        total_tokens,
                        d,
                        d,
                        VisionAct::None,
                    )?;
                }
                let d_g2 =
                    load_tensor_as_bf16_checked(ctx, stream, vis, st, &format!("{pfx}.ls_2.gamma"), d)?;
                vis.layerscale_add_bf16(stream, d_hidden.ptr(), d_sub.ptr(), d_g2.ptr(), total_tokens, d)?;
                stream.synchronize()?;
            }
        }
    }

    // 4. Drop CLS rows -> contiguous [total_merged, 4096] -> proj_in -> exact GELU -> proj_out [2304]
    let merge_dim = m * m * d; // 4096
    let proj_h = cfg.projection_hidden_dim; // 4096
    let out_d = cfg.text_hidden_size; // 2304
    let mut all_out_bf16 = vec![0u16; total_merged * out_d];
    {
        let d_patches_only = ctx.alloc_device(total_patches * d * 2)?;
        let mut dst_p = 0usize;
        for &(seg_start, seg_len) in &seg_ranges {
            let n_p = seg_len - 1;
            stream.dtod_async(
                d_patches_only.at(dst_p * d * 2),
                d_hidden.at((seg_start + 1) * d * 2),
                n_p * d * 2,
            )?;
            dst_p += n_p;
        }

        let d_mid = ctx.alloc_device(total_merged * proj_h * 2)?;
        {
            let d_pin = load_linear_as_bf16_checked(
                ctx,
                stream,
                vis,
                None,
                None,
                st,
                "model.visual.proj_in",
                true,
                proj_h,
                merge_dim,
            )?;
            let d_pin_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, "model.visual.proj_in.bias", proj_h)?;
            linear.linear_bf16(
                stream,
                d_patches_only.ptr(),
                merge_dim,
                d_pin.ptr(),
                d_mid.ptr(),
                proj_h,
                total_merged,
                proj_h,
                merge_dim,
                false,
            )?;
            vis.bias_act_pad_bf16(
                stream,
                d_mid.ptr(),
                d_pin_b.as_ref().map_or(0, |b| b.ptr()),
                total_merged,
                proj_h,
                proj_h,
                VisionAct::GeluExact,
            )?;
            stream.synchronize()?;
        }

        let d_out = ctx.alloc_device(total_merged * out_d * 2)?;
        {
            let d_pout = load_linear_as_bf16_checked(
                ctx,
                stream,
                vis,
                None,
                None,
                st,
                "model.visual.proj_out",
                true,
                out_d,
                proj_h,
            )?;
            let d_pout_b = load_opt_bias_bf16_checked(ctx, stream, vis, st, "model.visual.proj_out.bias", out_d)?;
            linear.linear_bf16(
                stream,
                d_mid.ptr(),
                proj_h,
                d_pout.ptr(),
                d_out.ptr(),
                out_d,
                total_merged,
                out_d,
                proj_h,
                false,
            )?;
            if let Some(ref b) = d_pout_b {
                vis.bias_act_pad_bf16(
                    stream,
                    d_out.ptr(),
                    b.ptr(),
                    total_merged,
                    out_d,
                    out_d,
                    VisionAct::None,
                )?;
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
