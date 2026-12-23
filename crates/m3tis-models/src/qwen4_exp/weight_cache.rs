//! Persistent `M3TISWGT` v1 weight cache for `qwen4_exp` (Qwen3.8-Flash-Next).
//!
//! Caches all GPU-resident dense weights (post-INT8-quantized or pre-packed HC sites, pre-packed
//! GDN `a`/`b` and `shared_expert_gate` projections, dense EXL3 trellises/scales, `lm_head`,
//! optional MTP head + 512 MTP experts) AND the 6 pinned host-RAM `Exl3ScaleBank` slabs (~450 MiB,
//! replacing 147,456 scattered safetensors reads with 6 sequential `O_DIRECT` chunks).
//!
//! Layout in `.m3tiswgt` (single sequential `O_DIRECT` pass):
//! 1. `"q4.meta"` (`HostBlob`): magic + depth + flags (`int8`, `has_mtp`) + ordered `k2` byte table
//!    for every `Exl3Weight`.
//! 2. Dense GPU buffers: `layers[0..depth]`, `ple`, `final_site`, `head`, optional `mtp`.
//! 3. Host expert scales (`scales.ram.0..5` as `HostBlob`s) — placed last so warm load computes
//!    the exact same free-VRAM expert budget before opening `TieredExpertPool` and allocating
//!    `Exl3ScaleBank`.

use super::{
    mtp::MtpHead, Attn, Device, Gdn, HcSite, HcWeights, Indexer, Layer, Mixer, Moe, Ple,
    Qwen4Dims, Result, VOCAB,
};
use crate::weight_cache::{
    compute_weight_fingerprint, weight_cache_data_err, WeightCacheReader, WeightCacheStore,
    WeightCacheWriter,
};
use m3tis_cache::scales::{Exl3ScaleBank, NUM_SCALES};
use m3tis_cuda::exl3::Codebook;
use m3tis_cuda::exl3_dense::Exl3Weight;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use std::path::Path;
use std::sync::Arc;

const META_MAGIC: [u8; 4] = *b"Q4M1";
const FLAG_INT8: u32 = 1 << 0;
const FLAG_MTP: u32 = 1 << 1;

pub(super) fn env_enabled() -> bool {
    std::env::var("M3TIS_QWEN4_WEIGHT_CACHE").map_or(true, |v| v != "0")
}

/// Open the `WeightCacheStore` for a Qwen4 variant when `weight_cache_dir` is configured and
/// enabled, using the pre-parsed `config_digest`, `idx_digest`, and `st_meta_pre` captured before
/// any checkpoint tensor read.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_store(
    dims: Qwen4Dims,
    config_digest: u64,
    idx_digest: Option<u64>,
    st_meta_pre: u64,
    depth: usize,
    int8: bool,
    with_mtp: bool,
    weight_cache_dir: Option<&Path>,
    weight_cache_max_gib: f64,
) -> Option<WeightCacheStore> {
    if !env_enabled() {
        return None;
    }
    let wdir = weight_cache_dir?;
    let Some(idx_digest) = idx_digest else {
        eprintln!(
            "[weight-cache] warning: missing model.safetensors.index.json digest; disabling weight cache"
        );
        return None;
    };
    let arch = dims.arch.as_str();
    let fp = compute_weight_fingerprint(&[
        b"qwen4_exp_wgt_v2",
        arch.as_bytes(),
        &(dims.d as u64).to_le_bytes(),
        &config_digest.to_le_bytes(),
        &idx_digest.to_le_bytes(),
        &st_meta_pre.to_le_bytes(),
        &(depth as u64).to_le_bytes(),
        &[u8::from(int8), u8::from(with_mtp)],
    ]);
    match WeightCacheStore::open(wdir, arch, fp, weight_cache_max_gib) {
        Ok(store) => store,
        Err(e) => {
            eprintln!("[weight-cache] warning: could not open {}: {e}", wdir.display());
            None
        }
    }
}

pub(super) struct CachedDense {
    pub layers: Vec<Layer>,
    pub ple: Ple,
    pub final_site: HcSite,
    pub head: Exl3Weight,
    pub mtp: Option<MtpHead>,
    pub dense_bytes: usize,
    pub mtp_bytes: usize,
}

fn collect_layer_k2(layer: &Layer, out: &mut Vec<u8>) {
    match &layer.mixer {
        Mixer::Gdn(g) => {
            out.push(g.qkv.k2 as u8);
            out.push(g.z.k2 as u8);
            out.push(g.out.k2 as u8);
        }
        Mixer::Attn(a) => {
            out.push(a.indexer.projection.k2 as u8);
            out.push(a.q.k2 as u8);
            out.push(a.k.k2 as u8);
            out.push(a.v.k2 as u8);
            out.push(a.out.k2 as u8);
        }
    }
    out.push(layer.moe.gate.k2 as u8);
    out.push(layer.moe.up.k2 as u8);
    out.push(layer.moe.down.k2 as u8);
}

fn encode_meta(
    depth: usize,
    int8: bool,
    layers: &[Layer],
    head: &Exl3Weight,
    mtp: Option<&MtpHead>,
) -> Vec<u8> {
    let mut k2s = Vec::with_capacity(if mtp.is_some() { 1900 } else { 320 });
    for layer in layers {
        collect_layer_k2(layer, &mut k2s);
    }
    k2s.push(head.k2 as u8);
    if let Some(m) = mtp {
        k2s.push(m.fc_hidden.k2 as u8);
        k2s.push(m.fc_embedding.k2 as u8);
        collect_layer_k2(&m.layer, &mut k2s);
        for e in &m.experts {
            k2s.push(e[0].k2 as u8);
            k2s.push(e[1].k2 as u8);
            k2s.push(e[2].k2 as u8);
        }
    }
    let flags = (if int8 { FLAG_INT8 } else { 0 }) | (if mtp.is_some() { FLAG_MTP } else { 0 });
    let mut blob = Vec::with_capacity(16 + k2s.len());
    blob.extend_from_slice(&META_MAGIC);
    blob.extend_from_slice(&(depth as u32).to_le_bytes());
    blob.extend_from_slice(&flags.to_le_bytes());
    blob.extend_from_slice(&(k2s.len() as u32).to_le_bytes());
    blob.extend_from_slice(&k2s);
    blob
}

struct K2Cursor {
    k2s: Vec<u8>,
    pos: usize,
}

impl K2Cursor {
    fn next(&mut self, label: &str) -> Result<i32> {
        let Some(&v) = self.k2s.get(self.pos) else {
            return Err(weight_cache_data_err(format!(
                "M3TISWGT q4.meta k2 table exhausted at '{label}'"
            )));
        };
        self.pos += 1;
        let k2 = v as i32;
        if !(2..=16).contains(&k2) {
            return Err(weight_cache_data_err(format!(
                "M3TISWGT invalid k2={k2} for '{label}'"
            )));
        }
        Ok(k2)
    }

    fn finish(&self) -> Result<()> {
        if self.pos != self.k2s.len() {
            return Err(weight_cache_data_err(format!(
                "M3TISWGT q4.meta has {} trailing k2 entries",
                self.k2s.len() - self.pos
            )));
        }
        Ok(())
    }
}

fn decode_meta(blob: &[u8], expect_depth: usize, expect_int8: bool, expect_mtp: bool) -> Result<K2Cursor> {
    if blob.len() < 16 || blob[0..4] != META_MAGIC {
        return Err(weight_cache_data_err("invalid q4.meta header"));
    }
    let depth = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(blob[8..12].try_into().unwrap());
    let n_k2 = u32::from_le_bytes(blob[12..16].try_into().unwrap()) as usize;
    let got_int8 = (flags & FLAG_INT8) != 0;
    let got_mtp = (flags & FLAG_MTP) != 0;
    if depth != expect_depth || got_int8 != expect_int8 || got_mtp != expect_mtp {
        return Err(weight_cache_data_err(format!(
            "q4.meta mismatch: got depth={depth} int8={got_int8} mtp={got_mtp}, expected depth={expect_depth} int8={expect_int8} mtp={expect_mtp}"
        )));
    }
    if blob.len() != 16 + n_k2 {
        return Err(weight_cache_data_err(format!(
            "q4.meta length {} != {}",
            blob.len(),
            16 + n_k2
        )));
    }
    Ok(K2Cursor {
        k2s: blob[16..].to_vec(),
        pos: 0,
    })
}

fn write_exl3(w: &mut WeightCacheWriter<'_>, s: &Stream, key: &str, x: &Exl3Weight) -> Result<()> {
    w.write_raw_buf(s, &format!("{key}.tr"), &x.trellis)?;
    w.write_raw_buf(s, &format!("{key}.suh"), &x.suh)?;
    w.write_raw_buf(s, &format!("{key}.svh"), &x.svh)?;
    Ok(())
}

fn read_exl3(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    s: &Stream,
    key: &str,
    n: usize,
    k: usize,
    k2c: &mut K2Cursor,
    bytes: &mut usize,
) -> Result<Exl3Weight> {
    let k2 = k2c.next(key)?;
    let exp_tr = (k / 16)
        .checked_mul(n / 16)
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| v.checked_mul(k2 as usize))
        .ok_or_else(|| weight_cache_data_err(format!("trellis size overflow for '{key}'")))?;
    let trellis = r.read_raw_buf(ctx, s, &format!("{key}.tr"), Some(exp_tr))?;
    let suh = r.read_raw_buf(ctx, s, &format!("{key}.suh"), Some(k * 2))?;
    let svh = r.read_raw_buf(ctx, s, &format!("{key}.svh"), Some(n * 2))?;
    let w = Exl3Weight {
        trellis,
        suh,
        svh,
        n,
        k,
        k2,
        cb: Codebook::Mul1,
    };
    *bytes += w.vram_bytes();
    Ok(w)
}

fn read_buf(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    s: &Stream,
    key: &str,
    expect_bytes: usize,
    bytes: &mut usize,
) -> Result<DeviceBuf> {
    let b = r.read_raw_buf(ctx, s, key, Some(expect_bytes))?;
    *bytes += b.len();
    Ok(b)
}

fn write_site(w: &mut WeightCacheWriter<'_>, s: &Stream, pfx: &str, site: &HcSite) -> Result<()> {
    match &site.weights {
        HcWeights::Int8 {
            down,
            down_scales,
            up,
            up_scales,
        } => {
            w.write_raw_buf(s, &format!("{pfx}.d"), down)?;
            w.write_raw_buf(s, &format!("{pfx}.ds"), down_scales)?;
            w.write_raw_buf(s, &format!("{pfx}.u"), up)?;
            w.write_raw_buf(s, &format!("{pfx}.us"), up_scales)?;
        }
        HcWeights::Half { down, up } => {
            w.write_raw_buf(s, &format!("{pfx}.d"), down)?;
            w.write_raw_buf(s, &format!("{pfx}.u"), up)?;
        }
    }
    if let Some(ref inj) = site.inject {
        w.write_raw_buf(s, &format!("{pfx}.inj"), inj)?;
    }
    w.write_raw_buf(s, &format!("{pfx}.norm"), &site.norm)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_site(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    s: &Stream,
    dims: Qwen4Dims,
    pfx: &str,
    int8: bool,
    has_inject: bool,
    bytes: &mut usize,
) -> Result<HcSite> {
    let lr = dims.hc_lowrank;
    let hd = dims.hd;
    let weights = if int8 {
        HcWeights::Int8 {
            down: read_buf(r, ctx, s, &format!("{pfx}.d"), lr * hd, bytes)?,
            down_scales: read_buf(r, ctx, s, &format!("{pfx}.ds"), lr * (hd / 64) * 2, bytes)?,
            up: read_buf(r, ctx, s, &format!("{pfx}.u"), hd * lr, bytes)?,
            up_scales: read_buf(r, ctx, s, &format!("{pfx}.us"), hd * (lr / 64) * 2, bytes)?,
        }
    } else {
        HcWeights::Half {
            down: read_buf(r, ctx, s, &format!("{pfx}.d"), lr * hd * 2, bytes)?,
            up: read_buf(r, ctx, s, &format!("{pfx}.u"), hd * lr * 2, bytes)?,
        }
    };
    let inject = if has_inject {
        Some(read_buf(r, ctx, s, &format!("{pfx}.inj"), 4 * hd * 2, bytes)?)
    } else {
        None
    };
    let norm = read_buf(r, ctx, s, &format!("{pfx}.norm"), hd * 4, bytes)?;
    Ok(HcSite {
        weights,
        inject,
        norm,
    })
}

fn write_layer(w: &mut WeightCacheWriter<'_>, s: &Stream, pfx: &str, layer: &Layer) -> Result<()> {
    write_site(w, s, &format!("{pfx}.as"), &layer.attn_site)?;
    match &layer.mixer {
        Mixer::Gdn(g) => {
            write_exl3(w, s, &format!("{pfx}.g.qkv"), &g.qkv)?;
            write_exl3(w, s, &format!("{pfx}.g.z"), &g.z)?;
            w.write_raw_buf(s, &format!("{pfx}.g.a"), &g.a)?;
            w.write_raw_buf(s, &format!("{pfx}.g.b"), &g.b)?;
            w.write_raw_buf(s, &format!("{pfx}.g.conv"), &g.conv)?;
            w.write_raw_buf(s, &format!("{pfx}.g.alog"), &g.a_log)?;
            w.write_raw_buf(s, &format!("{pfx}.g.dt"), &g.dt)?;
            w.write_raw_buf(s, &format!("{pfx}.g.norm"), &g.norm)?;
            write_exl3(w, s, &format!("{pfx}.g.out"), &g.out)?;
        }
        Mixer::Attn(a) => {
            write_exl3(w, s, &format!("{pfx}.a.idx.p"), &a.indexer.projection)?;
            w.write_raw_buf(s, &format!("{pfx}.a.idx.qn"), &a.indexer.query_norm)?;
            w.write_raw_buf(s, &format!("{pfx}.a.idx.kn"), &a.indexer.key_norm)?;
            write_exl3(w, s, &format!("{pfx}.a.q"), &a.q)?;
            write_exl3(w, s, &format!("{pfx}.a.k"), &a.k)?;
            write_exl3(w, s, &format!("{pfx}.a.v"), &a.v)?;
            w.write_raw_buf(s, &format!("{pfx}.a.qn"), &a.qn)?;
            w.write_raw_buf(s, &format!("{pfx}.a.kn"), &a.kn)?;
            write_exl3(w, s, &format!("{pfx}.a.out"), &a.out)?;
        }
    }
    write_site(w, s, &format!("{pfx}.ms"), &layer.mlp_site)?;
    w.write_raw_buf(s, &format!("{pfx}.m.r"), &layer.moe.router)?;
    w.write_raw_buf(s, &format!("{pfx}.m.sg"), &layer.moe.sg)?;
    write_exl3(w, s, &format!("{pfx}.m.g"), &layer.moe.gate)?;
    write_exl3(w, s, &format!("{pfx}.m.u"), &layer.moe.up)?;
    write_exl3(w, s, &format!("{pfx}.m.d"), &layer.moe.down)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_layer(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    s: &Stream,
    dims: Qwen4Dims,
    pfx: &str,
    is_attn: bool,
    int8: bool,
    k2c: &mut K2Cursor,
    bytes: &mut usize,
) -> Result<Layer> {
    let attn_site = read_site(r, ctx, s, dims, &format!("{pfx}.as"), int8, true, bytes)?;
    let mixer = if is_attn {
        Mixer::Attn(Attn {
            indexer: Indexer {
                projection: read_exl3(r, ctx, s, &format!("{pfx}.a.idx.p"), 640, dims.d, k2c, bytes)?,
                query_norm: read_buf(r, ctx, s, &format!("{pfx}.a.idx.qn"), 128 * 4, bytes)?,
                key_norm: read_buf(r, ctx, s, &format!("{pfx}.a.idx.kn"), 128 * 4, bytes)?,
            },
            q: read_exl3(r, ctx, s, &format!("{pfx}.a.q"), dims.qg_dim, dims.d, k2c, bytes)?,
            k: read_exl3(r, ctx, s, &format!("{pfx}.a.k"), 512, dims.d, k2c, bytes)?,
            v: read_exl3(r, ctx, s, &format!("{pfx}.a.v"), 512, dims.d, k2c, bytes)?,
            qn: read_buf(r, ctx, s, &format!("{pfx}.a.qn"), 256 * 2, bytes)?,
            kn: read_buf(r, ctx, s, &format!("{pfx}.a.kn"), 256 * 2, bytes)?,
            out: read_exl3(r, ctx, s, &format!("{pfx}.a.out"), dims.d, dims.q_dim, k2c, bytes)?,
            lora: None,
        })
    } else {
        Mixer::Gdn(Gdn {
            qkv: read_exl3(r, ctx, s, &format!("{pfx}.g.qkv"), dims.hd, dims.d, k2c, bytes)?,
            z: read_exl3(r, ctx, s, &format!("{pfx}.g.z"), dims.gdn_v_dim, dims.d, k2c, bytes)?,
            a: read_buf(r, ctx, s, &format!("{pfx}.g.a"), dims.gdn_v_heads * dims.d * 2, bytes)?,
            b: read_buf(r, ctx, s, &format!("{pfx}.g.b"), dims.gdn_v_heads * dims.d * 2, bytes)?,
            conv: read_buf(r, ctx, s, &format!("{pfx}.g.conv"), dims.hd * 4 * 2, bytes)?,
            a_log: read_buf(r, ctx, s, &format!("{pfx}.g.alog"), dims.gdn_v_heads * 4, bytes)?,
            dt: read_buf(r, ctx, s, &format!("{pfx}.g.dt"), dims.gdn_v_heads * 4, bytes)?,
            norm: read_buf(r, ctx, s, &format!("{pfx}.g.norm"), 128 * 2, bytes)?,
            out: read_exl3(r, ctx, s, &format!("{pfx}.g.out"), dims.d, dims.gdn_v_dim, k2c, bytes)?,
        })
    };
    let mlp_site = read_site(r, ctx, s, dims, &format!("{pfx}.ms"), int8, true, bytes)?;
    let moe = Moe {
        router: read_buf(r, ctx, s, &format!("{pfx}.m.r"), dims.num_experts * dims.d * 2, bytes)?,
        sg: read_buf(r, ctx, s, &format!("{pfx}.m.sg"), dims.d * 2, bytes)?,
        gate: read_exl3(r, ctx, s, &format!("{pfx}.m.g"), dims.shared_inter, dims.d, k2c, bytes)?,
        up: read_exl3(r, ctx, s, &format!("{pfx}.m.u"), dims.shared_inter, dims.d, k2c, bytes)?,
        down: read_exl3(r, ctx, s, &format!("{pfx}.m.d"), dims.d, dims.shared_inter, k2c, bytes)?,
    };
    Ok(Layer {
        attn_site,
        mixer,
        mlp_site,
        moe,
    })
}

/// Phase 1 of warm load: stream all GPU-resident dense weights + optional MTP weights from `reader`.
/// Leaves `reader` positioned right before `scales.ram.0..5`.
pub(super) fn read_dense(
    reader: &mut WeightCacheReader,
    dev: &Device,
    depth: usize,
    int8: bool,
    with_mtp: bool,
) -> Result<CachedDense> {
    let dims = dev.dims;
    let meta = reader.read_host_bytes("q4.meta", 64 * 1024)?;
    let mut k2c = decode_meta(&meta, depth, int8, with_mtp)?;
    let ctx = &dev.ctx;
    let s = &dev.s;
    let mut dense_bytes = 0usize;

    let mut layers = Vec::with_capacity(depth);
    for i in 0..depth {
        layers.push(read_layer(
            reader,
            ctx,
            s,
            dims,
            &format!("l{i}"),
            i % 4 == 3,
            int8,
            &mut k2c,
            &mut dense_bytes,
        )?);
    }

    let ple = Ple {
        key: read_buf(reader, ctx, s, "ple.k", dims.hd * dims.d * 2, &mut dense_bytes)?,
        value: read_buf(reader, ctx, s, "ple.v", dims.d * dims.d * 2, &mut dense_bytes)?,
        nk: read_buf(reader, ctx, s, "ple.nk", dims.hd * 4, &mut dense_bytes)?,
        nq: read_buf(reader, ctx, s, "ple.nq", dims.hd * 4, &mut dense_bytes)?,
        nc: read_buf(reader, ctx, s, "ple.nc", dims.hd * 4, &mut dense_bytes)?,
        conv: read_buf(reader, ctx, s, "ple.conv", dims.hd * 4 * 2, &mut dense_bytes)?,
        bias: read_buf(reader, ctx, s, "ple.bias", 16 * dims.ngram_head_dim * 2, &mut dense_bytes)?,
    };
    let final_site = read_site(reader, ctx, s, dims, "final", int8, false, &mut dense_bytes)?;
    let head = read_exl3(reader, ctx, s, "head", VOCAB, dims.d, &mut k2c, &mut dense_bytes)?;

    let mut mtp_bytes = 0usize;
    let mtp = if with_mtp {
        let norm_hidden = read_buf(reader, ctx, s, "mtp.nh", dims.hd * 4, &mut mtp_bytes)?;
        let norm_embed = read_buf(reader, ctx, s, "mtp.ne", dims.hd * 4, &mut mtp_bytes)?;
        let fc_hidden = read_exl3(reader, ctx, s, "mtp.fch", dims.d, dims.d, &mut k2c, &mut mtp_bytes)?;
        let fc_embedding = read_exl3(reader, ctx, s, "mtp.fce", dims.d, dims.d, &mut k2c, &mut mtp_bytes)?;
        let layer = read_layer(reader, ctx, s, dims, "mtp.l0", true, int8, &mut k2c, &mut mtp_bytes)?;
        let mtp_final = read_site(reader, ctx, s, dims, "mtp.final", int8, false, &mut mtp_bytes)?;
        let mut experts = Vec::with_capacity(dims.num_experts);
        for e in 0..dims.num_experts {
            experts.push([
                read_exl3(reader, ctx, s, &format!("mtp.e{e}.g"), dims.shared_inter, dims.d, &mut k2c, &mut mtp_bytes)?,
                read_exl3(reader, ctx, s, &format!("mtp.e{e}.u"), dims.shared_inter, dims.d, &mut k2c, &mut mtp_bytes)?,
                read_exl3(reader, ctx, s, &format!("mtp.e{e}.d"), dims.d, dims.shared_inter, &mut k2c, &mut mtp_bytes)?,
            ]);
        }
        Some(MtpHead::from_cached(
            norm_hidden,
            norm_embed,
            fc_hidden,
            fc_embedding,
            layer,
            mtp_final,
            experts,
        ))
    } else {
        None
    };

    k2c.finish()?;
    Ok(CachedDense {
        layers,
        ple,
        final_site,
        head,
        mtp,
        dense_bytes,
        mtp_bytes,
    })
}

/// Phase 2 of warm load: stream the 6 host-resident `Exl3ScaleBank` slabs sequentially from `reader`.
pub(super) fn read_scales(reader: &mut WeightCacheReader, scales: &mut Exl3ScaleBank) -> Result<()> {
    for s in 0..NUM_SCALES {
        reader.read_host_bytes_into(&format!("scales.ram.{s}"), scales.ram_slice_mut(s))?;
    }
    Ok(())
}

/// Persist all GPU-resident dense weights + optional MTP weights + host expert scale slabs into
/// `store` atomically. Returns `Ok((published, total_bytes))`.
#[allow(clippy::too_many_arguments)]
pub(super) fn save(
    store: &WeightCacheStore,
    dev: &Device,
    depth: usize,
    int8: bool,
    layers: &[Layer],
    ple: &Ple,
    final_site: &HcSite,
    head: &Exl3Weight,
    mtp: Option<&MtpHead>,
    scales: &Exl3ScaleBank,
    st_meta_digest: u64,
) -> Result<(bool, u64)> {
    let mut w = store.begin_writer(&dev.ctx)?;
    let s = &dev.s;
    let meta = encode_meta(depth, int8, layers, head, mtp);
    w.write_host_bytes("q4.meta", &meta)?;

    for (i, layer) in layers.iter().enumerate() {
        write_layer(&mut w, s, &format!("l{i}"), layer)?;
    }

    w.write_raw_buf(s, "ple.k", &ple.key)?;
    w.write_raw_buf(s, "ple.v", &ple.value)?;
    w.write_raw_buf(s, "ple.nk", &ple.nk)?;
    w.write_raw_buf(s, "ple.nq", &ple.nq)?;
    w.write_raw_buf(s, "ple.nc", &ple.nc)?;
    w.write_raw_buf(s, "ple.conv", &ple.conv)?;
    w.write_raw_buf(s, "ple.bias", &ple.bias)?;
    write_site(&mut w, s, "final", final_site)?;
    write_exl3(&mut w, s, "head", head)?;

    if let Some(m) = mtp {
        w.write_raw_buf(s, "mtp.nh", &m.norm_hidden)?;
        w.write_raw_buf(s, "mtp.ne", &m.norm_embed)?;
        write_exl3(&mut w, s, "mtp.fch", &m.fc_hidden)?;
        write_exl3(&mut w, s, "mtp.fce", &m.fc_embedding)?;
        write_layer(&mut w, s, "mtp.l0", &m.layer)?;
        write_site(&mut w, s, "mtp.final", &m.final_site)?;
        for (e, ex) in m.experts.iter().enumerate() {
            write_exl3(&mut w, s, &format!("mtp.e{e}.g"), &ex[0])?;
            write_exl3(&mut w, s, &format!("mtp.e{e}.u"), &ex[1])?;
            write_exl3(&mut w, s, &format!("mtp.e{e}.d"), &ex[2])?;
        }
    }

    for sc in 0..NUM_SCALES {
        w.write_host_bytes(&format!("scales.ram.{sc}"), scales.ram_slice(sc))?;
    }

    let flags = (if int8 { FLAG_INT8 } else { 0 }) | (if mtp.is_some() { FLAG_MTP } else { 0 });
    w.finish(st_meta_digest, 0, flags)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_cache::is_cache_data_error;

    fn pattern_dev(ctx: &Arc<CudaContext>, s: &Stream, len: usize, seed: u8) -> DeviceBuf {
        let host: Vec<u8> = (0..len)
            .map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 5)) as u8))
            .collect();
        let buf = ctx.alloc_device(len).unwrap();
        unsafe { s.htod_async(buf.ptr(), host.as_ptr(), len).unwrap() };
        s.synchronize().unwrap();
        buf
    }

    fn read_dev(s: &Stream, buf: &DeviceBuf) -> Vec<u8> {
        let mut out = vec![0u8; buf.len()];
        unsafe { s.dtoh_async(out.as_mut_ptr(), buf.ptr(), buf.len()).unwrap() };
        s.synchronize().unwrap();
        out
    }

    fn synth_exl3(ctx: &Arc<CudaContext>, s: &Stream, n: usize, k: usize, k2: i32, seed: u8) -> Exl3Weight {
        let tr_len = (k / 16) * (n / 16) * 16 * (k2 as usize);
        Exl3Weight {
            trellis: pattern_dev(ctx, s, tr_len, seed),
            suh: pattern_dev(ctx, s, k * 2, seed.wrapping_add(1)),
            svh: pattern_dev(ctx, s, n * 2, seed.wrapping_add(2)),
            n,
            k,
            k2,
            cb: Codebook::Mul1,
        }
    }

    #[test]
    fn qwen4_weight_cache_meta_exl3_site_and_scales_roundtrip() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let s = ctx.stream().unwrap();
        let dir = std::env::temp_dir().join(format!("m3tis_q4_wgt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let fp = compute_weight_fingerprint(&[b"qwen4_exp_test", b"v1"]);
        let store = WeightCacheStore::open(&dir, "qwen4_exp", fp, 1.0)
            .unwrap()
            .expect("store enabled");

        let dims = Qwen4Dims::EXP_125B;
        // Build synthetic INT8 HC site, EXL3 weight, and 4-expert scale bank.
        let site = HcSite {
            weights: HcWeights::Int8 {
                down: pattern_dev(&ctx, &s, dims.hc_lowrank * dims.hd, 11),
                down_scales: pattern_dev(&ctx, &s, dims.hc_lowrank * (dims.hd / 64) * 2, 12),
                up: pattern_dev(&ctx, &s, dims.hd * dims.hc_lowrank, 13),
                up_scales: pattern_dev(&ctx, &s, dims.hd * (dims.hc_lowrank / 64) * 2, 14),
            },
            inject: Some(pattern_dev(&ctx, &s, 4 * dims.hd * 2, 15)),
            norm: pattern_dev(&ctx, &s, dims.hd * 4, 16),
        };
        let exl = synth_exl3(&ctx, &s, dims.moe_inter, dims.d, 6, 33);
        let mut scales = Exl3ScaleBank::alloc(&ctx, 4, 2, dims.d, dims.moe_inter).unwrap();
        for sc in 0..NUM_SCALES {
            let sl = scales.ram_slice_mut(sc);
            for (i, b) in sl.iter_mut().enumerate() {
                *b = ((sc * 37 + i * 13) & 0xff) as u8;
            }
        }

        // Write via WeightCacheWriter using qwen4_exp helpers.
        let mut w = store.begin_writer(&ctx).unwrap();
        let mut meta = Vec::new();
        meta.extend_from_slice(&META_MAGIC);
        meta.extend_from_slice(&1u32.to_le_bytes());
        meta.extend_from_slice(&FLAG_INT8.to_le_bytes());
        meta.extend_from_slice(&1u32.to_le_bytes());
        meta.push(6u8);
        w.write_host_bytes("q4.meta", &meta).unwrap();
        write_site(&mut w, &s, "site0", &site).unwrap();
        write_exl3(&mut w, &s, "exl0", &exl).unwrap();
        for sc in 0..NUM_SCALES {
            w.write_host_bytes(&format!("scales.ram.{sc}"), scales.ram_slice(sc)).unwrap();
        }
        let (published, _bytes) = w.finish(0x1234, 0, FLAG_INT8).unwrap();
        assert!(published);

        // Read back and assert bit-exact equality on GPU buffers + host scale slabs.
        let mut reader = store.open_reader(&ctx).unwrap().expect("cache hit");
        let meta_read = reader.read_host_bytes("q4.meta", 4096).unwrap();
        let mut k2c = decode_meta(&meta_read, 1, true, false).unwrap();
        let mut got_bytes = 0usize;
        let site2 = read_site(&mut reader, &ctx, &s, dims, "site0", true, true, &mut got_bytes).unwrap();
        let exl2 = read_exl3(&mut reader, &ctx, &s, "exl0", dims.moe_inter, dims.d, &mut k2c, &mut got_bytes).unwrap();
        k2c.finish().unwrap();
        let mut scales2 = Exl3ScaleBank::alloc(&ctx, 4, 2, dims.d, dims.moe_inter).unwrap();
        read_scales(&mut reader, &mut scales2).unwrap();
        reader.finish_verify(&s).unwrap();

        assert_eq!(got_bytes, site.bytes() + site.inject.as_ref().unwrap().len() + site.norm.len() + exl.vram_bytes());
        match (&site.weights, &site2.weights) {
            (
                HcWeights::Int8 { down: d1, down_scales: ds1, up: u1, up_scales: us1 },
                HcWeights::Int8 { down: d2, down_scales: ds2, up: u2, up_scales: us2 },
            ) => {
                assert_eq!(read_dev(&s, d1), read_dev(&s, d2));
                assert_eq!(read_dev(&s, ds1), read_dev(&s, ds2));
                assert_eq!(read_dev(&s, u1), read_dev(&s, u2));
                assert_eq!(read_dev(&s, us1), read_dev(&s, us2));
            }
            _ => panic!("expected Int8 weights"),
        }
        assert_eq!(read_dev(&s, &site.norm), read_dev(&s, &site2.norm));
        assert_eq!(read_dev(&s, &exl.trellis), read_dev(&s, &exl2.trellis));
        assert_eq!(read_dev(&s, &exl.suh), read_dev(&s, &exl2.suh));
        assert_eq!(read_dev(&s, &exl.svh), read_dev(&s, &exl2.svh));
        for sc in 0..NUM_SCALES {
            assert_eq!(scales.ram_slice(sc), scales2.ram_slice(sc));
        }

        // Verify meta flag mismatch returns WeightCacheDataError (never panics).
        let err = decode_meta(&meta_read, 1, false, false).err().unwrap();
        assert!(is_cache_data_error(err.as_ref()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
