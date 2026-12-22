//! V4.1 has full-image attention. Only Q/K/V and the residuals need the whole grid.
use super::*;
use crate::nemotron_h::weights::{read_tensor_as_bf16, upload_slice};
use m3tis_cuda::{
    deepseek_v4_ops::{Bf16, DeepseekV4Ops},
    glm_ops::GlmOpsKernels,
    vision::VisionAct,
};
use m3tis_format::image::{self, DeepseekV41ImageConfig};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Debug)]
pub struct DeepseekV41VisionConfig {
    pub image_token_id: i32,
    layers: usize,
    dim: usize,
    heads: usize,
    inter: usize,
    theta: f32,
    text: usize,
    image: DeepseekV41ImageConfig,
}
impl DeepseekV41VisionConfig {
    pub(super) fn parse(root: &JsonVal, vc: &JsonVal) -> Result<Self> {
        let size = |o: &JsonVal, key: &str| -> Result<usize> {
            Ok(o.get_f64(key)
                .filter(|v| v.fract() == 0. && (1.0..=65535.).contains(v))
                .ok_or_else(|| format!("invalid vision {key}"))? as usize)
        };
        let text = root.get("text_config").unwrap_or(root);
        let cfg = Self {
            image_token_id: root
                .get_i64("image_token_id")
                .unwrap_or(129264)
                .try_into()?,
            layers: size(vc, "num_hidden_layers")?,
            dim: size(vc, "hidden_size")?,
            heads: size(vc, "num_attention_heads")?,
            inter: size(vc, "intermediate_size")?,
            text: size(text, "hidden_size")?,
            theta: vc.get_f64("rope_theta").unwrap_or(10000.) as f32,
            image: DeepseekV41ImageConfig {
                patch_size: size(vc, "patch_size")? as u32,
                downsample_ratio: size(vc, "downsample_ratio")? as u32,
                max_n_token: size(vc, "max_image_tokens")? as u32,
                min_pixels: vc.get_i64("min_pixels").unwrap_or(295936).try_into()?,
                max_wh_ratio: vc.get_f64("max_wh_ratio"),
            },
        };
        if cfg.dim % (4 * cfg.heads) != 0
            || cfg.dim / cfg.heads > 128
            || !cfg.theta.is_finite()
            || cfg.theta <= 0.
            || cfg.image_token_id < 0
            || text
                .get_i64("vocab_size")
                .is_some_and(|v| i64::from(cfg.image_token_id) >= v)
            || cfg.image.downsample_ratio > 32
            || cfg.image.patch_size > 256
        {
            return Err("invalid DeepSeek vision geometry".into());
        }
        Ok(cfg)
    }
    pub fn plan_image(&self, img: &DecodedImage) -> std::result::Result<VisionImageLayout, String> {
        let p = image::plan_deepseek_v41_image_grid(img.width(), img.height(), &self.image)?;
        Ok(VisionImageLayout {
            token_count: p.token_count,
            grid_thw: [1, p.n_llm_h, p.n_llm_w],
        })
    }
}

fn read(st: &SafetensorsIndex, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
    if st.get(name)?.shape != shape {
        return Err(format!("expected {name} {shape:?}").into());
    }
    let v = read_tensor_as_bf16(st, name)?;
    if v.len() != shape.iter().product::<usize>() {
        return Err(format!("invalid size for {name}").into());
    }
    Ok(v)
}
fn padded(v: Vec<u16>, k: usize) -> Vec<u16> {
    let stride = round_up_64(k);
    if k == stride {
        return v;
    }
    let mut out = vec![0; v.len() / k * stride];
    for (x, y) in v.chunks_exact(k).zip(out.chunks_exact_mut(stride)) {
        y[..k].copy_from_slice(x)
    }
    out
}

pub(super) fn encode_deepseek_v41_images(
    c: &DeepseekV41VisionConfig,
    ctx: &Arc<CudaContext>,
    s: &Stream,
    linear: &LinearKernels,
    vis: &VisionKernels,
    st: &SafetensorsIndex,
    images: &[DecodedImage],
) -> Result<Vec<EncodedImage>> {
    let glm = GlmOpsKernels::load(ctx)?;
    let ops = DeepseekV4Ops::load(ctx)?;
    let (d, i, h, r) = (c.dim, c.inter, c.text, c.image.downsample_ratio as usize);
    let hd = d / c.heads;
    let alloc = |elems: usize| -> Result<DeviceBuf> {
        if elems > i32::MAX as usize {
            return Err("vision tensor too large".into());
        }
        Ok(ctx.alloc_device(2 * elems)?)
    };
    let load = |name: &str, len| upload_slice(ctx, s, &read(st, name, &[len])?);
    // Only unaligned synthetic widths require a temporary activation copy.
    let gemm = |x: u64, w: &DeviceBuf, y: u64, rows: usize, out: usize, k: usize| -> Result<()> {
        let stride = round_up_64(k);
        let tmp;
        let x = if k != stride {
            tmp = alloc(rows * stride)?;
            s.memset_d32_async(tmp.ptr(), 0, tmp.len() / 4)?;
            for j in 0..rows {
                s.dtod_async(tmp.at(j * stride * 2), x + (j * k * 2) as u64, k * 2)?
            }
            tmp.ptr()
        } else {
            x
        };
        linear.linear_bf16(s, x, stride, w.ptr(), y, out, rows, out, stride, false)?;
        Ok(())
    };
    let dense = |name: &str, x: &DeviceBuf, y: &DeviceBuf, rows, n, k, act| -> Result<()> {
        let w = upload_slice(
            ctx,
            s,
            &padded(read(st, &format!("{name}.weight"), &[n, k])?, k),
        )?;
        let bias = load(&format!("{name}.bias"), n)?;
        gemm(x.ptr(), &w, y.ptr(), rows, n, k)?;
        vis.bias_act_pad_bf16(s, y.ptr(), bias.ptr(), rows, n, n, act)?;
        s.synchronize()?;
        Ok(())
    };
    let start = read(st, "image_start", &[h])?;
    let newline = read(st, "image_newline", &[h])?;
    let end = read(st, "image_end", &[h])?;
    let mut results = Vec::with_capacity(images.len());
    for img in images {
        let pre = image::preprocess_deepseek_v41_image(img, &c.image)?;
        let p = pre.plan;
        let n = p.n_vit_h * p.n_vit_w;
        let tiles = p.n_llm_h * p.n_llm_w;
        let x = alloc(n * d)?;
        let patch = 3 * (c.image.patch_size as usize).pow(2);
        dense(
            "vision.patch_embed.proj",
            &upload_slice(ctx, s, &pre.patches_bf16)?,
            &x,
            n,
            d,
            patch,
            VisionAct::None,
        )?;
        let xn = alloc(n * d)?;
        {
            let pos = upload_slice(
                ctx,
                s,
                &(0..n)
                    .map(|j| [(j / p.n_vit_w) as i32, (j % p.n_vit_w) as i32])
                    .collect::<Vec<_>>(),
            )?;
            let (q, k, v) = (alloc(n * d)?, alloc(n * d)?, alloc(n * d)?);
            let step = n.min(512);
            let tmp = alloc(step * (3 * d).max(2 * i))?;
            let mid = alloc(step * i)?;
            let norm = alloc(d)?;
            let bias = alloc(3 * d)?;
            let qkv = alloc(3 * d * round_up_64(d))?;
            let wo = alloc(d * round_up_64(d))?;
            let w1 = alloc(2 * i * round_up_64(d))?;
            let w2 = alloc(d * round_up_64(i))?;
            for l in 0..c.layers {
                let put = |buf: &DeviceBuf, key: &str, shape: &[usize]| -> Result<()> {
                    let mut data = read(st, &format!("vision.blocks.{l}.{key}"), shape)?;
                    if shape.len() == 2 {
                        data = padded(data, shape[1])
                    }
                    if data.len() * 2 > buf.len() {
                        return Err("vision block size mismatch".into());
                    }
                    unsafe { s.htod_async(buf.ptr(), data.as_ptr().cast(), data.len() * 2)? }
                    s.synchronize()?;
                    Ok(())
                };
                let normalize = |key| -> Result<()> {
                    put(&norm, key, &[d])?;
                    glm.rmsnorm_bf16(s, x.ptr(), d, norm.ptr(), xn.ptr(), d, n, d, 1e-6)?;
                    Ok(())
                };
                normalize("norm1.weight")?;
                put(&qkv, "attn.wqkv.weight", &[3 * d, d])?;
                put(&bias, "attn.wqkv.bias", &[3 * d])?;
                for j in (0..n).step_by(step) {
                    let rows = (n - j).min(step);
                    let off = j * d * 2;
                    gemm(xn.at(off), &qkv, tmp.ptr(), rows, 3 * d, d)?;
                    vis.qkv_rope_qwen_bf16(
                        s,
                        tmp.ptr(),
                        bias.ptr(),
                        pos.at(j * 8),
                        q.at(off),
                        k.at(off),
                        v.at(off),
                        rows,
                        c.heads,
                        hd,
                        c.theta,
                    )?;
                }
                vis.attn_bidir_bf16(
                    s,
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    xn.ptr(),
                    0,
                    n,
                    c.heads,
                    hd,
                    1. / (hd as f32).sqrt(),
                )?;
                put(&wo, "attn.wo.weight", &[d, d])?;
                put(&bias, "attn.wo.bias", &[d])?;
                gemm(xn.ptr(), &wo, q.ptr(), n, d, d)?;
                vis.bias_act_pad_bf16(s, q.ptr(), bias.ptr(), n, d, d, VisionAct::None)?;
                vis.residual_add_bf16(s, x.ptr(), q.ptr(), n * d)?;
                normalize("norm2.weight")?;
                put(&w1, "mlp.w1.weight", &[2 * i, d])?;
                put(&w2, "mlp.w2.weight", &[d, i])?;
                for j in (0..n).step_by(step) {
                    let rows = (n - j).min(step);
                    gemm(xn.at(j * d * 2), &w1, tmp.ptr(), rows, 2 * i, d)?;
                    ops.swiglu_split_bf16(
                        s,
                        Bf16::new(&tmp)?,
                        Bf16::new(&mid)?,
                        rows as u32,
                        i as u32,
                    )?;
                    gemm(mid.ptr(), &w2, q.ptr(), rows, d, i)?;
                    vis.residual_add_bf16(s, x.at(j * d * 2), q.ptr(), rows * d)?;
                }
            }
            let final_norm = load("vision.norm.weight", d)?;
            glm.rmsnorm_bf16(s, x.ptr(), d, final_norm.ptr(), xn.ptr(), d, n, d, 1e-6)?;
            s.synchronize()?;
        }
        drop(x);
        let width = d * r * r;
        let unfolded = alloc(tiles * width)?;
        ops.aligner_unfold_bf16(
            s,
            Bf16::new(&xn)?,
            Bf16::new(&unfolded)?,
            p.n_vit_h as u32,
            p.n_vit_w as u32,
            d as u32,
            r as u32,
        )?;
        drop(xn);
        let hidden = alloc(tiles * h)?;
        dense(
            "aligner.w1",
            &unfolded,
            &hidden,
            tiles,
            h,
            width,
            VisionAct::GeluExact,
        )?;
        drop(unfolded);
        let out = alloc(tiles * h)?;
        dense("aligner.w2", &hidden, &out, tiles, h, h, VisionAct::None)?;
        let mut aligned = vec![0u16; tiles * h];
        unsafe { s.dtoh_async(aligned.as_mut_ptr().cast(), out.ptr(), out.len())? }
        s.synchronize()?;
        let mut rows = aligned.chunks_exact(h);
        let mut embeds_bf16 = Vec::with_capacity(p.token_count * h);
        for kind in pre.token_types {
            embeds_bf16.extend_from_slice(match kind {
                image::DEEPSEEK_V41_TOKEN_IMAGE_START => &start,
                image::DEEPSEEK_V41_TOKEN_IMAGE => rows.next().ok_or("missing aligner row")?,
                image::DEEPSEEK_V41_TOKEN_IMAGE_NEW_LINE => &newline,
                image::DEEPSEEK_V41_TOKEN_IMAGE_END => &end,
                _ => return Err("invalid DeepSeek image token".into()),
            })
        }
        results.push(EncodedImage {
            grid_thw: [1, p.n_llm_h, p.n_llm_w],
            token_count: p.token_count,
            hidden_size: h,
            embeds_bf16,
            content_sha256: img.content_sha256(),
        });
    }
    Ok(results)
}

#[cfg(test)]
#[test]
#[ignore = "requires original DeepSeek-V4.1 vision shards, PyTorch and CUDA"]
fn real_deepseek_v41_vision() -> Result<()> {
    use std::{env, process::Command};
    let dir = Path::new("/mnt/models/m3tis/DeepSeek-V4.1-Flash-1214");
    let spec = detect_vision_spec(dir)?.ok_or("missing tower")?;
    assert!(matches!(&spec,VisionSpec::DeepseekV41(c) if c.layers==32));
    let rgb = (0usize..560 * 546)
        .flat_map(|i| {
            let channel = |j: usize| (j * 17 + j / 73) as u8;
            [channel(3 * i), channel(3 * i + 1), channel(3 * i + 2), 255]
        })
        .collect();
    let img = DecodedImage::from_rgba(560, 546, rgb, false)?;
    let layout = spec.plan_image(&img)?;
    let path = env::temp_dir().join(format!("v41-vision-{}.bin", std::process::id()));
    let py = env::var_os("M3TIS_TEST_PYTHON").unwrap_or_else(|| "python3".into());
    let status = Command::new(py)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-B",
            concat!(env!("CARGO_MANIFEST_DIR"), "/src/deepseek_v4/reference.py"),
        ])
        .arg(env::var_os("M3TIS_DS4_SPEC").unwrap_or_else(|| "/tmp/ds4c_spec".into()))
        .arg(&path)
        .arg("real_vision")
        .arg(dir)
        .status()?;
    assert!(status.success());
    let reference = fs::read(&path)?;
    fs::remove_file(path)?;
    let ctx = CudaContext::new(0)?;
    let s = ctx.stream()?;
    let linear = LinearKernels::load(&ctx)?;
    let before = ctx.mem_info()?.0;
    let out = encode_images_on_demand(&spec, &ctx, &s, &linear, None, dir, &[img])?.remove(0);
    s.synchronize()?;
    let delta = before as i64 - ctx.mem_info()?.0 as i64;
    assert_eq!(out.embeds_bf16.len(), layout.token_count * 5120);
    assert_eq!(reference.len(), out.embeds_bf16.len() * 4);
    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
    for (&x, y) in out.embeds_bf16.iter().zip(reference.chunks_exact(4)) {
        let a = bf16_to_f32(x) as f64;
        let b = f32::from_le_bytes(y.try_into().unwrap()) as f64;
        aa += a * a;
        ab += a * b;
        bb += b * b;
    }
    let cosine = ab / (aa * bb).sqrt();
    eprintln!(
        "real ViT/aligner [{},5120] cosine={cosine:.10} retained_bytes={delta}",
        layout.token_count
    );
    assert!(cosine > 0.99);
    assert!(delta <= 0);
    Ok(())
}
