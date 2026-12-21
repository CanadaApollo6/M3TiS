//! Zero-repack `fractional_q4` (gs=256) GPU weight loader for Muse-Glimmer-1.5 and its DFlash-2 assistant.

use super::config::MuseGlimmerConfig;
use m3tis_cuda::muse_glimmer::{Fq4Weight, MuseGlimmerKernels};
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

fn read_bf16_vec(st: &SafetensorsIndex, name: &str) -> Result<Vec<u16>, Box<dyn Error>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    match loc.dtype.as_str() {
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect()),
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        other => Err(format!("unsupported BF16 tensor dtype '{other}' for {name}").into()),
    }
}

fn load_bf16_buf(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    name: &str,
    expected_len: usize,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let bf16 = read_bf16_vec(st, name)?;
    if bf16.len() != expected_len {
        return Err(format!(
            "tensor {name} len {} != expected {expected_len}",
            bf16.len()
        )
        .into());
    }
    let d = ctx.alloc_device(bf16.len() * 2)?;
    unsafe {
        stream.htod_async(d.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
    }
    stream.synchronize()?;
    Ok(d)
}

/// Validate one `fractional_q4` module (`<prefix>.weight_{packed,scale,offset}`) and return `(N, K)`.
pub(crate) fn inspect_fq4_shape(
    st: &SafetensorsIndex,
    prefix: &str,
) -> Result<(usize, usize), Box<dyn Error>> {
    let p_name = format!("{prefix}.weight_packed");
    let s_name = format!("{prefix}.weight_scale");
    let o_name = format!("{prefix}.weight_offset");
    let p = st.get(&p_name)?;
    let s = st.get(&s_name)?;
    let o = st.get(&o_name)?;
    if p.dtype != "U8" {
        return Err(format!("{p_name} dtype '{}' != U8", p.dtype).into());
    }
    if s.dtype != "F16" || o.dtype != "F16" {
        return Err(format!(
            "{prefix} scale/offset dtypes ({}/{}) != F16/F16",
            s.dtype, o.dtype
        )
        .into());
    }
    if p.shape.len() != 2 || s.shape.len() != 2 || o.shape.len() != 2 {
        return Err(format!("{prefix} fractional_q4 tensors must be 2D").into());
    }
    let n = p.shape[0];
    let k_half = p.shape[1];
    let k = k_half * 2;
    if k == 0 || k % 256 != 0 {
        return Err(format!("{prefix} K={k} must be a non-zero multiple of 256").into());
    }
    let groups = k / 256;
    if s.shape != [n, groups] || o.shape != [n, groups] {
        return Err(format!(
            "{prefix} scale/offset shapes {:?}/{:?} != expected [{n}, {groups}]",
            s.shape, o.shape
        )
        .into());
    }
    Ok((n, k))
}

fn zip_f16_scale_offset_bytes(scale_bytes: &[u8], offset_bytes: &[u8]) -> Vec<u8> {
    assert_eq!(scale_bytes.len(), offset_bytes.len());
    assert_eq!(scale_bytes.len() % 2, 0);
    let n_elem = scale_bytes.len() / 2;
    let mut zipped = Vec::with_capacity(n_elem * 4);
    for i in 0..n_elem {
        let j = i * 2;
        zipped.push(scale_bytes[j]);
        zipped.push(scale_bytes[j + 1]);
        zipped.push(offset_bytes[j]);
        zipped.push(offset_bytes[j + 1]);
    }
    zipped
}

/// Load a single `fractional_q4` (gs=256) matrix directly into GPU VRAM with zero repacking.
pub(crate) fn load_fq4_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    prefix: &str,
) -> Result<Fq4Weight, Box<dyn Error>> {
    load_fq4_stacked(ctx, stream, st, &[prefix])
}

/// Load and row-concatenate one or more `fractional_q4` (gs=256) matrices sharing `K` directly into VRAM.
pub(crate) fn load_fq4_stacked(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    prefixes: &[&str],
) -> Result<Fq4Weight, Box<dyn Error>> {
    if prefixes.is_empty() {
        return Err("load_fq4_stacked requires at least one prefix".into());
    }
    let mut total_n = 0usize;
    let mut k = 0usize;
    let mut shapes = Vec::with_capacity(prefixes.len());
    for &prefix in prefixes {
        let (n_i, k_i) = inspect_fq4_shape(st, prefix)?;
        if k == 0 {
            k = k_i;
        } else if k_i != k {
            return Err(format!(
                "load_fq4_stacked K mismatch: {prefix} has K={k_i}, expected {k}"
            )
            .into());
        }
        total_n += n_i;
        shapes.push((prefix, n_i));
    }

    let q_row_bytes = k / 2;
    let groups = k / 256;
    let s_row_bytes = groups * 4; // half2 = 4 bytes per group
    let qdata = ctx.alloc_device(total_n * q_row_bytes)?;
    let scales = ctx.alloc_device(total_n * s_row_bytes)?;

    let mut row_off = 0usize;
    for (prefix, n_i) in shapes {
        let packed = st.read_vec(&format!("{prefix}.weight_packed"))?;
        let sc = st.read_vec(&format!("{prefix}.weight_scale"))?;
        let off = st.read_vec(&format!("{prefix}.weight_offset"))?;
        if packed.len() != n_i * q_row_bytes {
            return Err(format!(
                "{prefix}.weight_packed bytes {} != expected {}",
                packed.len(),
                n_i * q_row_bytes
            )
            .into());
        }
        let zipped = zip_f16_scale_offset_bytes(&sc, &off);
        if zipped.len() != n_i * s_row_bytes {
            return Err(format!(
                "{prefix} zipped scales bytes {} != expected {}",
                zipped.len(),
                n_i * s_row_bytes
            )
            .into());
        }
        unsafe {
            stream.htod_async(
                qdata.at(row_off * q_row_bytes),
                packed.as_ptr(),
                packed.len(),
            )?;
            stream.htod_async(
                scales.at(row_off * s_row_bytes),
                zipped.as_ptr(),
                zipped.len(),
            )?;
        }
        stream.synchronize()?;
        row_off += n_i;
    }

    Ok(Fq4Weight {
        qdata,
        scales,
        sc_off_gm: None,
        n: total_n,
        k,
    })
}

pub struct MuseGlimmerLayerWeights {
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub pre_feedforward_layernorm: DeviceBuf,
    pub post_feedforward_layernorm: DeviceBuf,
    /// Stacked `[q_proj; k_proj; v_proj; gate_proj]` -> `[2*Q_DIM + 2*KV_DIM, H]`.
    pub qkvg_proj: Fq4Weight,
    /// `[H, Q_DIM]`
    pub o_proj: Fq4Weight,
    /// Stacked `[mlp.gate_proj; mlp.up_proj]` -> `[2*FF, H]`.
    pub gate_up_proj: Fq4Weight,
    /// `[H, FF]`
    pub down_proj: Fq4Weight,
}

impl MuseGlimmerLayerWeights {
    pub fn vram_bytes(&self) -> usize {
        self.input_layernorm.len()
            + self.post_attention_layernorm.len()
            + self.pre_feedforward_layernorm.len()
            + self.post_feedforward_layernorm.len()
            + self.qkvg_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }
}

pub struct MuseGlimmerWeights {
    pub embed_tokens: Fq4Weight,
    pub layers: Vec<MuseGlimmerLayerWeights>,
    pub norm: DeviceBuf,
    pub lm_head: Fq4Weight,
    pub vram_bytes: usize,
    pub load_secs: f64,
}

impl MuseGlimmerWeights {
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        st: &SafetensorsIndex,
        cfg: &MuseGlimmerConfig,
    ) -> Result<Self, Box<dyn Error>> {
        Self::load_with_verify(ctx, stream, st, cfg, None)
    }

    pub(super) fn load_with_verify(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        st: &SafetensorsIndex,
        cfg: &MuseGlimmerConfig,
        w4a8: Option<&MuseGlimmerKernels>,
    ) -> Result<Self, Box<dyn Error>> {
        let t0 = Instant::now();
        let wp = &cfg.weight_prefix;
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let qkvg_dim = cfg.qkvg_dim();

        let embed_tokens = load_fq4_weight(ctx, stream, st, &format!("{wp}.embed_tokens"))?;
        if embed_tokens.n != cfg.vocab_size || embed_tokens.k != h {
            return Err(format!(
                "embed_tokens shape [{}, {}] != expected [{}, {h}]",
                embed_tokens.n, embed_tokens.k, cfg.vocab_size
            )
            .into());
        }
        let norm = load_bf16_buf(ctx, stream, st, &format!("{wp}.norm.weight"), h)?;
        let mut lm_head = load_fq4_weight(ctx, stream, st, "lm_head")?;
        if lm_head.n != cfg.vocab_size || lm_head.k != h {
            return Err(format!(
                "lm_head shape [{}, {}] != expected [{}, {h}]",
                lm_head.n, lm_head.k, cfg.vocab_size
            )
            .into());
        }

        if let Some(mg) = w4a8 {
            mg.transpose_fq4_scales(stream, &mut lm_head)?;
        }
        let mut vram_bytes = embed_tokens.vram_bytes() + norm.len() + lm_head.vram_bytes();
        let mut layers = Vec::with_capacity(cfg.num_layers);

        for l in 0..cfg.num_layers {
            let lp = format!("{wp}.layers.{l}");
            let input_layernorm =
                load_bf16_buf(ctx, stream, st, &format!("{lp}.input_layernorm.weight"), h)?;
            let post_attention_layernorm = load_bf16_buf(
                ctx,
                stream,
                st,
                &format!("{lp}.post_attention_layernorm.weight"),
                h,
            )?;
            let pre_feedforward_layernorm = load_bf16_buf(
                ctx,
                stream,
                st,
                &format!("{lp}.pre_feedforward_layernorm.weight"),
                h,
            )?;
            let post_feedforward_layernorm = load_bf16_buf(
                ctx,
                stream,
                st,
                &format!("{lp}.post_feedforward_layernorm.weight"),
                h,
            )?;

            let q_p = format!("{lp}.self_attn.q_proj");
            let k_p = format!("{lp}.self_attn.k_proj");
            let v_p = format!("{lp}.self_attn.v_proj");
            let g_p = format!("{lp}.self_attn.gate_proj");
            let qkvg_proj = load_fq4_stacked(ctx, stream, st, &[&q_p, &k_p, &v_p, &g_p])?;
            if qkvg_proj.n != qkvg_dim || qkvg_proj.k != h {
                return Err(format!(
                    "layer {l} qkvg_proj shape [{}, {}] != [{qkvg_dim}, {h}]",
                    qkvg_proj.n, qkvg_proj.k
                )
                .into());
            }

            let o_proj = load_fq4_weight(ctx, stream, st, &format!("{lp}.self_attn.o_proj"))?;
            if o_proj.n != h || o_proj.k != q_dim {
                return Err(format!(
                    "layer {l} o_proj shape [{}, {}] != [{h}, {q_dim}]",
                    o_proj.n, o_proj.k
                )
                .into());
            }

            let mg_p = format!("{lp}.mlp.gate_proj");
            let mu_p = format!("{lp}.mlp.up_proj");
            let gate_up_proj = load_fq4_stacked(ctx, stream, st, &[&mg_p, &mu_p])?;
            if gate_up_proj.n != 2 * ff || gate_up_proj.k != h {
                return Err(format!(
                    "layer {l} gate_up_proj shape [{}, {}] != [{}, {h}]",
                    gate_up_proj.n,
                    gate_up_proj.k,
                    2 * ff
                )
                .into());
            }

            let down_proj = load_fq4_weight(ctx, stream, st, &format!("{lp}.mlp.down_proj"))?;
            if down_proj.n != h || down_proj.k != ff {
                return Err(format!(
                    "layer {l} down_proj shape [{}, {}] != [{h}, {ff}]",
                    down_proj.n, down_proj.k
                )
                .into());
            }

            let mut lw = MuseGlimmerLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                qkvg_proj,
                o_proj,
                gate_up_proj,
                down_proj,
            };
            if let Some(mg) = w4a8 {
                for w in [&mut lw.qkvg_proj, &mut lw.o_proj, &mut lw.gate_up_proj, &mut lw.down_proj] {
                    mg.transpose_fq4_scales(stream, w)?;
                }
            }
            vram_bytes += lw.vram_bytes();
            layers.push(lw);
        }

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            vram_bytes,
            load_secs: t0.elapsed().as_secs_f64(),
        })
    }
}
