//! On-demand streaming Pixtral Vision Encoder for Mistral 5 (`NemoChonk`).
//!
//! Architecture invariants:
//! - **0 MiB idle VRAM**: all vision weights stream one ViT block at a time from safetensors and
//!   are dropped before returning.
//! - **Exact Mistral 5 / `mistral_common` preprocessing**: `INTER_AREA` downscale + CLIP mean/std
//!   normalization (`preprocess_pixtral_image`), 14x14 `patch_conv`, `ln_pre` RMSNorm (`eps=1e-5`),
//!   30 ViT blocks with 2D interleaved RoPE (`theta=10000`) and SwiGLU (`w2(silu(w1(x))*w3(x))`),
//!   `pre_mm_projector_norm`, channel-major `PatchMerger` (`F.unfold`), and `VisionLanguageAdapter`
//!   (`w_in -> gelu(tanh) -> w_out`).
//! - **Uniform `VisionEmbedSpan` layout**: returns `token_count = (w_tok + 1) * h_tok` with visual
//!   embeddings at columns `0..w_tok` and zero sentinel rows at `[IMG_BREAK]`/`[IMG_END]` column
//!   `w_tok` (never spliced by `Mistral5Engine`, which only replaces `prompt[t] == image_token_id`).

use crate::mistral5::config::Mistral5VisionConfig;
use crate::vision::{EncodedImage, VisionImageLayout, load_tensor_as_bf16};
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::mistral5_ops::Mistral5Ops;
use m3tis_cuda::vision::VisionKernels;
use m3tis_cuda::{CudaContext, Stream};
use m3tis_format::image::{DecodedImage, pixtral_image_to_num_tokens, preprocess_pixtral_image};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct PixtralVisionConfig {
    pub image_token_id: i32,
    pub image_break_token_id: i32,
    pub image_end_token_id: i32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub max_image_size: usize,
    pub rope_theta: f32,
    pub text_hidden_size: usize,
    pub add_pre_mm_projector_layer_norm: bool,
    pub projector_gelu_tanh_approximate: bool,
}

impl PixtralVisionConfig {
    pub fn from_mistral5(v: &Mistral5VisionConfig, text_hidden_size: usize) -> Self {
        Self {
            image_token_id: v.image_token_id as i32,
            image_break_token_id: v.image_break_token_id as i32,
            image_end_token_id: v.image_end_token_id as i32,
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads,
            head_dim: v.hidden_size / v.num_attention_heads,
            patch_size: v.patch_size,
            spatial_merge_size: v.spatial_merge_size,
            max_image_size: v.max_image_size,
            rope_theta: v.rope_theta,
            text_hidden_size,
            add_pre_mm_projector_layer_norm: v.add_pre_mm_projector_layer_norm,
            projector_gelu_tanh_approximate: v.projector_gelu_tanh_approximate,
        }
    }

    pub fn plan_image(&self, img: &DecodedImage) -> Result<VisionImageLayout, String> {
        if img.width() == 0 || img.height() == 0 {
            return Err("empty image".to_owned());
        }
        let (w_tok, h_tok) = pixtral_image_to_num_tokens(
            img.width(),
            img.height(),
            self.patch_size as u32,
            self.spatial_merge_size as u32,
            self.max_image_size as u32,
        )?;
        let token_count = (w_tok + 1)
            .checked_mul(h_tok)
            .ok_or_else(|| "Pixtral image token count overflow".to_owned())?;
        Ok(VisionImageLayout {
            token_count,
            grid_thw: [1, h_tok, w_tok],
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_pixtral_images(
    cfg: &PixtralVisionConfig,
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
    let ops = Mistral5Ops::load(ctx)?;
    let glm = GlmOpsKernels::load(ctx)?;
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let merge = cfg.spatial_merge_size;
    let text_d = cfg.text_hidden_size;
    let eps = 1e-5f32;

    let mut results = Vec::with_capacity(images.len());
    for img in images {
        let pre = preprocess_pixtral_image(
            img,
            cfg.patch_size as u32,
            cfg.spatial_merge_size as u32,
            cfg.max_image_size as u32,
        )?;
        let h_patches = pre.height / cfg.patch_size;
        let w_patches = pre.width / cfg.patch_size;
        let n_patches = h_patches * w_patches;
        let h_tokens = pre.height_tokens;
        let w_tokens = pre.width_tokens;
        let n_vis = h_tokens * w_tokens;

        // 1. Patch convolution + ln_pre
        let x = ctx.alloc_device(n_patches * d * 2)?;
        {
            let img_dev = ctx.alloc_device(pre.pixel_values_chw.len() * 4)?;
            unsafe {
                stream.htod_async(
                    img_dev.ptr(),
                    pre.pixel_values_chw.as_ptr() as *const u8,
                    pre.pixel_values_chw.len() * 4,
                )?;
            }
            let (patch_w, _) =
                load_tensor_as_bf16(ctx, stream, vis, st, "vision_encoder.patch_conv.weight")?;
            ops.pixtral_patch_conv(
                stream,
                img_dev.ptr(),
                patch_w.ptr(),
                x.ptr(),
                h_patches,
                w_patches,
                cfg.patch_size,
                d,
            )?;
            let (ln_pre_w, _) =
                load_tensor_as_bf16(ctx, stream, vis, st, "vision_encoder.ln_pre.weight")?;
            glm.rmsnorm_bf16(stream, x.ptr(), d, ln_pre_w.ptr(), x.ptr(), d, n_patches, d, eps)?;
            stream.synchronize()?;
        }

        // Reusable per-block activations
        let xn = ctx.alloc_device(n_patches * d * 2)?;
        let q = ctx.alloc_device(n_patches * d * 2)?;
        let k = ctx.alloc_device(n_patches * d * 2)?;
        let v = ctx.alloc_device(n_patches * d * 2)?;
        let attn_out = ctx.alloc_device(n_patches * d * 2)?;
        let tmp = ctx.alloc_device(n_patches * d * 2)?;
        let gate = ctx.alloc_device(n_patches * inter * 2)?;
        let up = ctx.alloc_device(n_patches * inter * 2)?;

        // 2. Stream ViT blocks one at a time
        for layer in 0..cfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{layer}");
            {
                let (an_w, _) =
                    load_tensor_as_bf16(ctx, stream, vis, st, &format!("{p}.attention_norm.weight"))?;
                glm.rmsnorm_bf16(stream, x.ptr(), d, an_w.ptr(), xn.ptr(), d, n_patches, d, eps)?;
                let (wq, _) =
                    load_tensor_as_bf16(ctx, stream, vis, st, &format!("{p}.attention.wq.weight"))?;
                linear.linear_bf16(stream, xn.ptr(), d, wq.ptr(), q.ptr(), d, n_patches, d, d, false)?;
                let (wk, _) =
                    load_tensor_as_bf16(ctx, stream, vis, st, &format!("{p}.attention.wk.weight"))?;
                linear.linear_bf16(stream, xn.ptr(), d, wk.ptr(), k.ptr(), d, n_patches, d, d, false)?;
                let (wv, _) =
                    load_tensor_as_bf16(ctx, stream, vis, st, &format!("{p}.attention.wv.weight"))?;
                linear.linear_bf16(stream, xn.ptr(), d, wv.ptr(), v.ptr(), d, n_patches, d, d, false)?;
                ops.pixtral_rope_2d(
                    stream,
                    q.ptr(),
                    k.ptr(),
                    h_patches,
                    w_patches,
                    nh,
                    hd,
                    cfg.rope_theta,
                )?;
                ops.pixtral_attend(stream, q.ptr(), k.ptr(), v.ptr(), attn_out.ptr(), n_patches, nh)?;
                let (wo, _) =
                    load_tensor_as_bf16(ctx, stream, vis, st, &format!("{p}.attention.wo.weight"))?;
                linear.linear_bf16(
                    stream,
                    attn_out.ptr(),
                    d,
                    wo.ptr(),
                    tmp.ptr(),
                    d,
                    n_patches,
                    d,
                    d,
                    false,
                )?;
                ops.add_bf16(stream, x.ptr(), tmp.ptr(), x.ptr(), n_patches * d)?;
                stream.synchronize()?;
            }
            {
                let (fn_w, _) =
                    load_tensor_as_bf16(ctx, stream, vis, st, &format!("{p}.ffn_norm.weight"))?;
                glm.rmsnorm_bf16(stream, x.ptr(), d, fn_w.ptr(), xn.ptr(), d, n_patches, d, eps)?;
                let (w1, _) = load_tensor_as_bf16(
                    ctx,
                    stream,
                    vis,
                    st,
                    &format!("{p}.feed_forward.w1.weight"),
                )?;
                linear.linear_bf16(
                    stream,
                    xn.ptr(),
                    d,
                    w1.ptr(),
                    gate.ptr(),
                    inter,
                    n_patches,
                    inter,
                    d,
                    false,
                )?;
                let (w3, _) = load_tensor_as_bf16(
                    ctx,
                    stream,
                    vis,
                    st,
                    &format!("{p}.feed_forward.w3.weight"),
                )?;
                linear.linear_bf16(
                    stream,
                    xn.ptr(),
                    d,
                    w3.ptr(),
                    up.ptr(),
                    inter,
                    n_patches,
                    inter,
                    d,
                    false,
                )?;
                linear.swiglu_bf16(stream, gate.ptr(), up.ptr(), gate.ptr(), n_patches, inter, 0.0)?;
                let (w2, _) = load_tensor_as_bf16(
                    ctx,
                    stream,
                    vis,
                    st,
                    &format!("{p}.feed_forward.w2.weight"),
                )?;
                linear.linear_bf16(
                    stream,
                    gate.ptr(),
                    inter,
                    w2.ptr(),
                    tmp.ptr(),
                    d,
                    n_patches,
                    d,
                    inter,
                    false,
                )?;
                ops.add_bf16(stream, x.ptr(), tmp.ptr(), x.ptr(), n_patches * d)?;
                stream.synchronize()?;
            }
        }
        drop((xn, q, k, v, attn_out, tmp, gate, up));

        // 3. pre_mm_projector_norm -> patch_merger -> vision_language_adapter
        if cfg.add_pre_mm_projector_layer_norm
            && st.tensors.contains_key("pre_mm_projector_norm.weight")
        {
            let (pre_norm, _) =
                load_tensor_as_bf16(ctx, stream, vis, st, "pre_mm_projector_norm.weight")?;
            glm.rmsnorm_bf16(stream, x.ptr(), d, pre_norm.ptr(), x.ptr(), d, n_patches, d, eps)?;
            stream.synchronize()?;
        }

        let merged_dim = d * merge * merge;
        let merged = ctx.alloc_device(n_vis * merged_dim * 2)?;
        ops.pixtral_patch_merge(
            stream,
            x.ptr(),
            merged.ptr(),
            h_patches,
            w_patches,
            d,
            merge,
        )?;
        drop(x);

        let proj_mid = ctx.alloc_device(n_vis * d * 2)?;
        {
            let (merge_w, _) =
                load_tensor_as_bf16(ctx, stream, vis, st, "patch_merger.merging_layer.weight")?;
            linear.linear_bf16(
                stream,
                merged.ptr(),
                merged_dim,
                merge_w.ptr(),
                proj_mid.ptr(),
                d,
                n_vis,
                d,
                merged_dim,
                false,
            )?;
            stream.synchronize()?;
        }
        drop(merged);

        let vis_out = ctx.alloc_device(n_vis * text_d * 2)?;
        {
            let act_buf = ctx.alloc_device(n_vis * text_d * 2)?;
            let (w_in, _) =
                load_tensor_as_bf16(ctx, stream, vis, st, "vision_language_adapter.w_in.weight")?;
            linear.linear_bf16(
                stream,
                proj_mid.ptr(),
                d,
                w_in.ptr(),
                act_buf.ptr(),
                text_d,
                n_vis,
                text_d,
                d,
                false,
            )?;
            if cfg.projector_gelu_tanh_approximate {
                ops.gelu_tanh_bf16(stream, act_buf.ptr(), act_buf.ptr(), n_vis * text_d)?;
            } else {
                // Exact GELU fallback via VisionKernels
                vis.bias_act_pad_bf16(
                    stream,
                    act_buf.ptr(),
                    0,
                    n_vis,
                    text_d,
                    text_d,
                    m3tis_cuda::vision::VisionAct::GeluExact,
                )?;
            }
            let (w_out, _) =
                load_tensor_as_bf16(ctx, stream, vis, st, "vision_language_adapter.w_out.weight")?;
            linear.linear_bf16(
                stream,
                act_buf.ptr(),
                text_d,
                w_out.ptr(),
                vis_out.ptr(),
                text_d,
                n_vis,
                text_d,
                text_d,
                false,
            )?;
            stream.synchronize()?;
        }
        drop(proj_mid);

        // 4. Download visual embeddings and unpack into (w_tok + 1) * h_tok span layout
        let mut dense_vis = vec![0u16; n_vis * text_d];
        unsafe {
            stream.dtoh_async(
                dense_vis.as_mut_ptr() as *mut u8,
                vis_out.ptr(),
                dense_vis.len() * 2,
            )?;
        }
        stream.synchronize()?;
        drop(vis_out);

        let token_count = (w_tokens + 1) * h_tokens;
        let mut embeds_bf16 = vec![0u16; token_count * text_d];
        for r in 0..h_tokens {
            for c in 0..w_tokens {
                let src = (r * w_tokens + c) * text_d;
                let dst = (r * (w_tokens + 1) + c) * text_d;
                embeds_bf16[dst..dst + text_d].copy_from_slice(&dense_vis[src..src + text_d]);
            }
        }

        results.push(EncodedImage {
            grid_thw: [1, h_tokens, w_tokens],
            token_count,
            hidden_size: text_d,
            embeds_bf16,
            content_sha256: img.content_sha256(),
        });
    }
    Ok(results)
}
