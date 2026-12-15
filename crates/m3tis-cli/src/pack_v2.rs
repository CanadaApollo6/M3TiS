//! `.m3tis` v2 Mixed-Bitwidth (`3b` hot / `2b` cold) Zipf Packer (`m3tis pack-v2`).
//!
//! Supports two modes:
//! 1. Dual-pack stitch (`--cold-pack <2b.m3tis>`): combines official 3b hot + official 2b cold packs.
//! 2. On-GPU 3b -> 2b MCG beam-Viterbi requantizer (`--requant-cold-2b`): keeps the hottest
//!    `--hot-frac` (default 0.30) experts at untouched 3.0 bpw and requantizes the cold 70% tail
//!    directly to 2.0 bpw on the RTX 3090 in 4K-aligned `M3TISPK2` layout (33% smaller cold NVMe reads!).

use m3tis_cuda::exl3::Codebook;
use m3tis_cuda::exl3_requant::Exl3RequantKernels;
use m3tis_cuda::CudaContext;
use m3tis_format::moe_guardrail::MoEAddressGuardrail;
use m3tis_format::safetensors::drop_page_cache;
use m3tis_format::{align_4k, PackCatalog, MAGIC_V2, SECTOR_BYTES};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

pub struct PackV2Opts {
    pub hot_pack: std::path::PathBuf,
    pub cold_pack: Option<std::path::PathBuf>,
    pub out_path: std::path::PathBuf,
    pub zipf_path: Option<std::path::PathBuf>,
    pub hot_frac: f64,
    pub requant_cold_2b: bool,
    pub codebook: Codebook,
    /// Pin Encode (L0) + mid-late Address layers (`arXiv:2611.01909`) at full hot precision.
    pub protect_address_layers: bool,
    /// Number of leading dense layers absent from the MoE pack (e.g. `3` for GLM-5.3, `1` for ERNIE-5.5).
    pub dense_prefix: usize,
    /// Replace a file already at `out_path`.
    pub force: bool,
}

/// Load raw `[u64; total]` routing hit counts saved via `--save-zipf` and return
/// `(ranks, is_hot, protected_experts)` where `ranks[key]` is global popularity rank (`0` = hottest)
/// and `is_hot[key]` marks protected Encode/Address experts plus top Zipf experts up to `hot_frac`.
fn build_zipf_plan(
    layer_of: &[u16],
    zipf_path: Option<&Path>,
    hot_frac: f64,
    guardrail: Option<&MoEAddressGuardrail>,
    dense_prefix: usize,
) -> Result<(Vec<u32>, Vec<bool>, usize), Box<dyn Error>> {
    let total = layer_of.len();
    let hot_n = ((total as f64) * hot_frac.clamp(0.0, 1.0)).round() as usize;
    let mut counts = vec![0u64; total];
    if let Some(zp) = zipf_path {
        let raw = std::fs::read(zp)?;
        if raw.len() != total * 8 {
            return Err(format!("zipf profile {} has {} bytes, expected {}", zp.display(), raw.len(), total * 8).into());
        }
        for (i, ch) in raw.chunks_exact(8).enumerate() {
            counts[i] = u64::from_le_bytes(ch.try_into().unwrap());
        }
    } else {
        // Default deterministic fallback when no profile given: lowest expert indices per layer treated as hot
        for i in 0..total {
            counts[i] = (total - i) as u64;
        }
    }

    let mut order: Vec<usize> = (0..total).collect();
    order.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));

    let mut ranks = vec![0u32; total];
    let mut is_hot = vec![false; total];
    let mut protected_experts = 0usize;
    if let Some(g) = guardrail {
        for (key, &layer) in layer_of.iter().enumerate() {
            let model_layer = (layer as usize).saturating_add(dense_prefix);
            if g.is_layer_protected(model_layer) {
                is_hot[key] = true;
                protected_experts += 1;
            }
        }
    }
    let mut remaining_hot = hot_n.saturating_sub(protected_experts);
    for (rank, &key) in order.iter().enumerate() {
        ranks[key] = rank as u32;
        if !is_hot[key] && remaining_hot > 0 {
            is_hot[key] = true;
            remaining_hot -= 1;
        }
    }
    Ok((ranks, is_hot, protected_experts))
}

pub fn run_pack_v2(opts: &PackV2Opts) -> Result<(), Box<dyn Error>> {
    let t0 = Instant::now();
    // Like `m3tis pack`: never replace a file without --force, and never one this run reads.
    if let Ok(out) = std::fs::metadata(&opts.out_path) {
        let input = [Some(&opts.hot_pack), opts.cold_pack.as_ref()].into_iter().flatten().any(|p| {
            std::fs::metadata(p).is_ok_and(|m| (m.dev(), m.ino()) == (out.dev(), out.ino()))
        });
        if input {
            return Err(format!("{} is an input of this pack-v2 run: write the output elsewhere.", opts.out_path.display()).into());
        }
        if !opts.force {
            return Err(format!("{} already exists. Pass --force to replace it, or delete it first.", opts.out_path.display()).into());
        }
    }
    let hot_cat = PackCatalog::open_exl3(&opts.hot_pack)?;
    let total = hot_cat.total_experts();
    let layers = hot_cat.layers;
    let e_per = hot_cat.experts_per_layer;

    if opts.cold_pack.is_none() && !opts.requant_cold_2b {
        return Err("pack-v2 requires either --cold-pack <2b.m3tis> or --requant-cold-2b".into());
    }

    let cold_cat = match &opts.cold_pack {
        Some(p) => {
            let c = PackCatalog::open_exl3(p)?;
            if c.total_experts() != total {
                return Err(format!("cold pack expert count {} != hot {}", c.total_experts(), total).into());
            }
            Some(c)
        }
        None => None,
    };

    if std::iter::once(&hot_cat).chain(cold_cat.iter()).any(|cat|
        cat.entries.iter().any(|entry| entry.components.iter().any(|c| c.k2 % 2 != 0))) {
        return Err("pack-v2 requires whole-bit widths; use m3tis_pack.py for half-bit packs".into());
    }

    let guardrail = opts
        .protect_address_layers
        .then(|| MoEAddressGuardrail::for_num_layers(layers.saturating_add(opts.dense_prefix)));
    // Validate that every protected Encode/Address expert in the hot source actually has >2-bit
    // precision before claiming protection or writing output (S2).
    if let Some(g) = guardrail.as_ref() {
        for (key, entry) in hot_cat.entries.iter().enumerate() {
            let model_layer = (entry.layer as usize).saturating_add(opts.dense_prefix);
            if !g.is_layer_protected(model_layer) {
                continue;
            }
            for (p, c) in entry.components.iter().enumerate() {
                if c.k2 <= 4 {
                    return Err(format!(
                        "pack-v2 guardrail cannot protect Encode/Address model layer {model_layer} (pack layer {}, expert {}, proj {p}): hot source {} already has {}-bit width (provide a >=3-bit hot source or pass --no-protect-address-layers)",
                        entry.layer,
                        entry.expert,
                        opts.hot_pack.display(),
                        c.k2 / 2
                    )
                    .into());
                }
                if let Some(cc) = cold_cat.as_ref()
                    && c.len < cc.entries[key].components[p].len
                {
                    return Err(format!(
                        "pack-v2 guardrail cannot protect Encode/Address model layer {model_layer} (pack layer {}, expert {}, proj {p}): hot source payload ({} B) is smaller than cold source ({} B)",
                        entry.layer,
                        entry.expert,
                        c.len,
                        cc.entries[key].components[p].len
                    )
                    .into());
                }
            }
        }
    }
    let layer_of: Vec<u16> = hot_cat.entries.iter().map(|e| e.layer).collect();
    let (ranks, is_hot, protected_experts) = build_zipf_plan(
        &layer_of,
        opts.zipf_path.as_deref(),
        opts.hot_frac,
        guardrail.as_ref(),
        opts.dense_prefix,
    )?;
    if let Some(g) = guardrail.as_ref() {
        println!(
            "[pack-v2] MoE Address-Block precision guardrail: {} ({protected_experts}/{total} MoE experts pinned at full hot precision, dense_prefix={})",
            g.summary_label(),
            opts.dense_prefix
        );
    }
    let hot_count = is_hot.iter().filter(|&&h| h).count();
    let cold_count = total - hot_count;
    if let Some(zp) = opts.zipf_path.as_deref() {
        if let Ok(raw) = std::fs::read(zp) {
            if raw.len() == total * 8 {
                let mut tot_hits = 0u64;
                let mut hot_hits = 0u64;
                for (i, ch) in raw.chunks_exact(8).enumerate() {
                    let c = u64::from_le_bytes(ch.try_into().unwrap());
                    tot_hits += c;
                    if is_hot[i] {
                        hot_hits += c;
                    }
                }
                if tot_hits > 0 {
                    println!(
                        "[pack-v2] Zipf profile {}: top {:.0}% ({hot_count}/{total}) covers {:.1}% of routed token mass ({hot_hits}/{tot_hits} picks)",
                        zp.display(),
                        100.0 * hot_count as f64 / total as f64,
                        100.0 * hot_hits as f64 / tot_hits as f64
                    );
                }
            }
        }
    }

    // Verify source tile counts & bitwidths before creating/modifying `out_path` (S2).
    let mut needs_gpu_requant = false;
    let mut max_gpu_in = 0usize;
    let mut max_gpu_out = 0usize;
    if cold_cat.is_none() {
        let mut expected_tiles = [None::<usize>; 3];
        for (key, entry) in hot_cat.entries.iter().enumerate() {
            for (p, c) in entry.components.iter().enumerate() {
                let bits = (c.k2 / 2) as usize;
                let tile_bytes = bits.checked_mul(32).unwrap_or(0);
                if bits == 0 || c.len == 0 || c.len % tile_bytes != 0 {
                    return Err(format!(
                        "pack-v2 --requant-cold-2b invalid source trellis at layer {} expert {} proj {p}: len={} not divisible by {tile_bytes} ({bits}-bit EXL3 tile)",
                        entry.layer, entry.expert, c.len
                    )
                    .into());
                }
                let tiles = c.len / tile_bytes;
                if let Some(exp) = expected_tiles[p] {
                    if tiles != exp {
                        return Err(format!(
                            "pack-v2 --requant-cold-2b inconsistent tile count at layer {} expert {} proj {p}: got {tiles} tiles (len={}, {bits}-bit), expected {exp}",
                            entry.layer, entry.expert, c.len
                        )
                        .into());
                    }
                } else {
                    expected_tiles[p] = Some(tiles);
                }

                if !is_hot[key] {
                    match c.k2 {
                        6 => {
                            let out_len = tiles * 64;
                            needs_gpu_requant = true;
                            max_gpu_in = max_gpu_in.max(c.len);
                            max_gpu_out = max_gpu_out.max(out_len);
                        }
                        4 => {
                            // Already 2-bit in an indexed V2 source pack: copy payload verbatim.
                        }
                        _ => {
                            return Err(format!(
                                "pack-v2 --requant-cold-2b requires 3-bit (or already 2-bit) cold source projections, got {bits}-bit at layer {} expert {} proj {p}",
                                entry.layer, entry.expert
                            )
                            .into());
                        }
                    }
                }
            }
        }
    }

    // Build v2 TOC layout in memory upfront (4K-aligned offsets & strides)
    const REC_BYTES: usize = 64;
    let toc_offset = SECTOR_BYTES as u64;
    let toc_bytes = (total * REC_BYTES) as u64;
    let data_start = align_4k((toc_offset + toc_bytes) as usize) as u64;

    let mut max_strides = [0usize; 3];
    let mut toc = vec![0u8; toc_bytes as usize];
    let mut cursor = data_start;

    for key in 0..total {
        let rec = &mut toc[key * REC_BYTES..(key + 1) * REC_BYTES];
        let he = &hot_cat.entries[key];
        for p in 0..3 {
            let (len, bits) = if is_hot[key] {
                (he.components[p].len, he.components[p].k2 / 2)
            } else if let Some(cc) = &cold_cat {
                let c = cc.entries[key].components[p];
                let inferred_bits = if cc.version == m3tis_format::PackVersion::V1Uniform
                    && he.components[p].len > 0
                    && (c.len * (he.components[p].k2 / 2) as usize) % he.components[p].len == 0
                {
                    ((c.len * (he.components[p].k2 / 2) as usize) / he.components[p].len) as u8
                } else {
                    c.k2 / 2
                };
                (c.len, inferred_bits)
            } else {
                let c = he.components[p];
                if c.k2 == 4 {
                    (c.len, 2u8)
                } else {
                    ((c.len / 96) * 64, 2u8)
                }
            };
            let al = align_4k(len);
            max_strides[p] = max_strides[p].max(al);
            rec[p * 8..(p + 1) * 8].copy_from_slice(&cursor.to_le_bytes());
            rec[24 + p * 4..28 + p * 4].copy_from_slice(&(len as u32).to_le_bytes());
            rec[36 + p * 4..40 + p * 4].copy_from_slice(&(al as u32).to_le_bytes());
            rec[52 + p] = bits;
            cursor += al as u64;
        }
        rec[48..52].copy_from_slice(&ranks[key].to_le_bytes());
    }

    let mut hdr = [0u8; SECTOR_BYTES];
    hdr[0..8].copy_from_slice(MAGIC_V2);
    hdr[8..12].copy_from_slice(&(layers as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(e_per as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&toc_offset.to_le_bytes());
    hdr[24..32].copy_from_slice(&toc_bytes.to_le_bytes());
    for p in 0..3 {
        hdr[32 + p * 8..40 + p * 8].copy_from_slice(&(max_strides[p] as u64).to_le_bytes());
    }

    let mode_label = if cold_cat.is_some() {
        "dual-pack"
    } else {
        match opts.codebook {
            Codebook::Mcg => "gpu-requant-3b-to-2b(mcg)",
            Codebook::Mul1 => "gpu-requant-3b-to-2b(mul1)",
        }
    };
    println!(
        "[pack-v2] {} layers x {} experts ({} total) | hot={} (3b) cold={} (2b) | mode={} | output={:.2} GiB (vs {:.2} GiB v1)",
        layers,
        e_per,
        total,
        hot_count,
        cold_count,
        mode_label,
        cursor as f64 / (1u64 << 30) as f64,
        hot_cat.file_bytes as f64 / (1u64 << 30) as f64
    );

    // Pre-create file and apply btrfs chattr +C (nodatacow) before writing!
    if let Some(parent) = opts.out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if opts.out_path.exists() {
        std::fs::remove_file(&opts.out_path)?;
    }
    File::create(&opts.out_path)?;
    let _ = Command::new("chattr").arg("+C").arg(&opts.out_path).status();

    let out_file = OpenOptions::new().write(true).open(&opts.out_path)?;
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, out_file);
    out.write_all(&hdr)?;
    out.write_all(&toc)?;
    let pad_toc = (data_start - (toc_offset + toc_bytes)) as usize;
    if pad_toc > 0 {
        out.write_all(&vec![0u8; pad_toc])?;
    }

    let mut hot_f = File::open(&opts.hot_pack)?;
    let mut cold_f = match &opts.cold_pack {
        Some(p) => Some(File::open(p)?),
        None => None,
    };

    // Optional GPU requantizer context & reusable staging buffers (holds 1 full projection at a time)
    let gpu = if cold_cat.is_none() && needs_gpu_requant {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let kern = Exl3RequantKernels::load(&ctx)?;
        let d_in = ctx.alloc_device(max_gpu_in)?;
        let d_out = ctx.alloc_device(max_gpu_out)?;
        Some((ctx, stream, kern, d_in, d_out))
    } else {
        None
    };

    let max_comp = hot_cat
        .max_strides
        .iter()
        .copied()
        .chain(cold_cat.iter().flat_map(|c| c.max_strides))
        .max()
        .unwrap();
    let mut read_buf = vec![0u8; max_comp];
    let mut out_buf = vec![0u8; max_comp];
    let zero_page = [0u8; SECTOR_BYTES];
    let mut written_bytes = data_start;

    for key in 0..total {
        let he = &hot_cat.entries[key];
        for p in 0..3 {
            if is_hot[key] {
                let c = he.components[p];
                hot_f.seek(SeekFrom::Start(c.offset))?;
                hot_f.read_exact(&mut read_buf[..c.len])?;
                out.write_all(&read_buf[..c.len])?;
                let pad = align_4k(c.len) - c.len;
                if pad > 0 {
                    out.write_all(&zero_page[..pad])?;
                }
                written_bytes += align_4k(c.len) as u64;
            } else if let (Some(cc), Some(cf)) = (&cold_cat, cold_f.as_mut()) {
                let c = cc.entries[key].components[p];
                cf.seek(SeekFrom::Start(c.offset))?;
                cf.read_exact(&mut read_buf[..c.len])?;
                out.write_all(&read_buf[..c.len])?;
                let pad = align_4k(c.len) - c.len;
                if pad > 0 {
                    out.write_all(&zero_page[..pad])?;
                }
                written_bytes += align_4k(c.len) as u64;
            } else {
                let c = he.components[p];
                hot_f.seek(SeekFrom::Start(c.offset))?;
                hot_f.read_exact(&mut read_buf[..c.len])?;
                if c.k2 == 4 {
                    // Existing 2-bit projection from a mixed V2 source pack: preserve bytes verbatim (S2).
                    out.write_all(&read_buf[..c.len])?;
                    let pad = align_4k(c.len) - c.len;
                    if pad > 0 {
                        out.write_all(&zero_page[..pad])?;
                    }
                    written_bytes += align_4k(c.len) as u64;
                } else {
                    let (_ctx, stream, kern, d_in, d_out) = gpu.as_ref().unwrap();
                    let n_tiles = c.len / 96;
                    let out_len = n_tiles * 64;
                    unsafe {
                        stream.htod_async(d_in.ptr(), read_buf.as_ptr(), c.len)?;
                    }
                    kern.requant_3b_to_2b_cb(stream, d_in.ptr(), d_out.ptr(), n_tiles, opts.codebook)?;
                    unsafe {
                        stream.dtoh_async(out_buf.as_mut_ptr(), d_out.ptr(), out_len)?;
                    }
                    stream.synchronize()?;
                    out.write_all(&out_buf[..out_len])?;
                    let pad = align_4k(out_len) - out_len;
                    if pad > 0 {
                        out.write_all(&zero_page[..pad])?;
                    }
                    written_bytes += align_4k(out_len) as u64;
                }
            }
        }
        if (key + 1) % e_per == 0 || key + 1 == total {
            out.flush()?;
            let _ = out.get_ref().sync_data();
            drop_page_cache(&hot_f);
            if let Some(cf) = cold_f.as_ref() {
                drop_page_cache(cf);
            }
            drop_page_cache(out.get_ref());
            let done_layers = (key + 1) / e_per;
            if done_layers % 3 == 0 || key + 1 == total {
                let dt = t0.elapsed().as_secs_f64();
                let gb = written_bytes as f64 / 1e9;
                println!(
                    "  [pack-v2] layer {done_layers}/{layers} ({}/{total} experts) | {gb:.2} GB in {dt:.1}s ({:.2} GB/s)",
                    key + 1,
                    gb / dt.max(1e-6)
                );
            }
        }
    }
    out.flush()?;
    drop(out);

    // Self-verify written M3TISPK2 container header & TOC immediately!
    let verify_cat = PackCatalog::open(&opts.out_path)?;
    println!(
        "[pack-v2 DONE] {} | {:?} | {:.2} GiB | max_strides={:?} | verified {} entries in {:.1}s",
        opts.out_path.display(),
        verify_cat.version,
        verify_cat.file_bytes as f64 / (1u64 << 30) as f64,
        verify_cat.max_strides,
        verify_cat.total_experts(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::{PackVersion, MAGIC_V1};

    fn write_tiny_v1_pack(path: &Path, layers: usize, e_per: usize, comp_len: usize, fill: u8) {
        let total = layers * e_per;
        let al = align_4k(comp_len);
        let mut hdr = [0u8; SECTOR_BYTES];
        hdr[0..8].copy_from_slice(MAGIC_V1);
        hdr[8..12].copy_from_slice(&(layers as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(e_per as u32).to_le_bytes());
        for p in 0..3 {
            hdr[16 + p * 8..24 + p * 8].copy_from_slice(&(al as u64).to_le_bytes());
            hdr[40 + p * 8..48 + p * 8].copy_from_slice(&(comp_len as u64).to_le_bytes());
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        let mut blk = vec![0u8; al];
        blk[..comp_len].fill(fill);
        for _ in 0..(total * 3) {
            f.write_all(&blk).unwrap();
        }
    }

    #[test]
    fn dual_pack_v2_stitch_respects_zipf_hot_cold_layout() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let hot_p = dir.join(format!("m3tis_hot_{pid}.m3tis"));
        let cold_p = dir.join(format!("m3tis_cold_{pid}.m3tis"));
        let zipf_p = dir.join(format!("m3tis_zipf_{pid}.bin"));
        let out_p = dir.join(format!("m3tis_out_{pid}.m3tis"));

        // 2 layers x 4 experts = 8 experts; hot len=3072 (3b), cold len=2048 (2b)
        write_tiny_v1_pack(&hot_p, 2, 4, 3072, 0x3B);
        write_tiny_v1_pack(&cold_p, 2, 4, 2048, 0x2B);

        // Experts 5 and 2 are hottest (top 25% of 8 = 2 hot experts)
        let hits: [u64; 8] = [1, 2, 90, 3, 4, 100, 5, 6];
        let mut zbytes = Vec::new();
        for h in hits {
            zbytes.extend_from_slice(&h.to_le_bytes());
        }
        std::fs::write(&zipf_p, &zbytes).unwrap();

        let opts = |out_path: &Path, force: bool| PackV2Opts {
            hot_pack: hot_p.clone(),
            cold_pack: Some(cold_p.clone()),
            out_path: out_path.to_path_buf(),
            zipf_path: Some(zipf_p.clone()),
            hot_frac: 0.25,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: false,
            dense_prefix: 0,
            force,
        };
        run_pack_v2(&opts(&out_p, false)).unwrap();
        // Like `m3tis pack`: an existing output is replaced only with --force, an input never.
        let built = std::fs::read(&out_p).unwrap();
        let err = run_pack_v2(&opts(&out_p, false)).unwrap_err().to_string();
        assert!(err.contains("already exists. Pass --force"), "{err}");
        assert_eq!(std::fs::read(&out_p).unwrap(), built);
        let hot = std::fs::read(&hot_p).unwrap();
        let err = run_pack_v2(&opts(&hot_p, true)).unwrap_err().to_string();
        assert!(err.contains("is an input of this pack-v2 run"), "{err}");
        assert_eq!(std::fs::read(&hot_p).unwrap(), hot);
        run_pack_v2(&opts(&out_p, true)).unwrap();
        assert_eq!(std::fs::read(&out_p).unwrap(), built);

        let cat = PackCatalog::open(&out_p).unwrap();
        assert_eq!(cat.version, PackVersion::V2MixedZipf);
        assert_eq!(cat.total_experts(), 8);
        assert_eq!(cat.entries[5].zipf_rank, 0);
        assert_eq!(cat.entries[2].zipf_rank, 1);
        assert_eq!(cat.entries[5].components[0].len, 3072);
        assert_eq!(cat.entries[5].components[0].k2, 6);
        assert_eq!(cat.entries[2].components[0].len, 3072);
        assert_eq!(cat.entries[2].components[0].k2, 6);
        assert_eq!(cat.entries[0].components[0].len, 2048);
        assert_eq!(cat.entries[0].components[0].k2, 4);

        let _ = std::fs::remove_file(&hot_p);
        let _ = std::fs::remove_file(&cold_p);
        let _ = std::fs::remove_file(&zipf_p);
        let _ = std::fs::remove_file(&out_p);
    }

    #[test]
    fn dual_pack_v2_guardrail_protects_encode_and_address_layers() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let hot_p = dir.join(format!("m3tis_guard_hot_{pid}.m3tis"));
        let cold_p = dir.join(format!("m3tis_guard_cold_{pid}.m3tis"));
        let zipf_p = dir.join(format!("m3tis_guard_zipf_{pid}.bin"));
        let out_guard = dir.join(format!("m3tis_guard_on_{pid}.m3tis"));
        let out_small = dir.join(format!("m3tis_guard_small_{pid}.m3tis"));
        let out_off = dir.join(format!("m3tis_guard_off_{pid}.m3tis"));

        // 40 layers x 2 experts = 80 experts (Ornith-35B depth preset: L0 + L24..=34 protected = 24 experts).
        write_tiny_v1_pack(&hot_p, 40, 2, 3072, 0x3B);
        write_tiny_v1_pack(&cold_p, 40, 2, 2048, 0x2B);

        let guardrail = MoEAddressGuardrail::for_num_layers(40);
        // Assign ZERO Zipf hits to every protected Encode/Address expert and huge hits to unprotected experts.
        let mut hits = vec![0u64; 80];
        for l in 0..40 {
            for e in 0..2 {
                let key = l * 2 + e;
                hits[key] = if guardrail.is_layer_protected(l) {
                    0
                } else {
                    1000 + (key as u64)
                };
            }
        }
        let mut zbytes = Vec::with_capacity(80 * 8);
        for h in &hits {
            zbytes.extend_from_slice(&h.to_le_bytes());
        }
        std::fs::write(&zipf_p, &zbytes).unwrap();

        // 1. hot_frac=0.35 (28 hot slots): all 24 protected experts stay 3b + top 4 unprotected stay 3b.
        run_pack_v2(&PackV2Opts {
            hot_pack: hot_p.clone(),
            cold_pack: Some(cold_p.clone()),
            out_path: out_guard.clone(),
            zipf_path: Some(zipf_p.clone()),
            hot_frac: 0.35,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .unwrap();
        let cat = PackCatalog::open(&out_guard).unwrap();
        let mut hot_total = 0usize;
        for entry in &cat.entries {
            let is_3b = entry.components[0].len == 3072 && entry.components[0].k2 == 6;
            if is_3b {
                hot_total += 1;
            }
            if guardrail.is_layer_protected(entry.layer as usize) {
                assert!(is_3b, "protected Encode/Address layer {} downgraded to 2b", entry.layer);
            }
        }
        assert_eq!(hot_total, 28, "expected 24 protected + 4 top unprotected hot experts");
        // True Zipf rank is preserved even when protected layers are pinned hot
        assert!(cat.entries[79].zipf_rank < cat.entries[0].zipf_rank);
        // Highest-Zipf unprotected expert (L39 e1, key 79) stays 3b
        assert_eq!(cat.entries[79].components[0].k2, 6);
        // Effective protection on catalog matches the full preset!
        assert_eq!(
            guardrail.effective_protected_layers(&cat, 0),
            guardrail.protected_layers()
        );

        // 2. hot_frac=0.10 (8 < 24 protected): all 24 protected experts still stay 3b, 0 unprotected hot.
        run_pack_v2(&PackV2Opts {
            hot_pack: hot_p.clone(),
            cold_pack: Some(cold_p.clone()),
            out_path: out_small.clone(),
            zipf_path: Some(zipf_p.clone()),
            hot_frac: 0.10,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .unwrap();
        let cat_small = PackCatalog::open(&out_small).unwrap();
        let hot_small = cat_small
            .entries
            .iter()
            .filter(|e| e.components[0].k2 == 6)
            .count();
        assert_eq!(hot_small, 24);
        assert_eq!(cat_small.entries[0].components[0].k2, 6);
        assert_eq!(cat_small.entries[79].components[0].k2, 4);

        // 3. protect_address_layers=false follows pure Zipf ranking (zero-hit L0/L24..=34 become 2b).
        run_pack_v2(&PackV2Opts {
            hot_pack: hot_p.clone(),
            cold_pack: Some(cold_p.clone()),
            out_path: out_off.clone(),
            zipf_path: Some(zipf_p.clone()),
            hot_frac: 0.35,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: false,
            dense_prefix: 0,
            force: true,
        })
        .unwrap();
        let cat_off = PackCatalog::open(&out_off).unwrap();
        assert_eq!(cat_off.entries[0].components[0].k2, 4);
        assert_eq!(cat_off.entries[24 * 2].components[0].k2, 4);
        assert_eq!(cat_off.entries[79].components[0].k2, 6);
        assert!(guardrail.effective_protected_layers(&cat_off, 0).is_empty());

        // 4. Repacking an existing mixed V2 pack whose protected layers are already 2-bit MUST fail (S2)
        //    before creating or overwriting the output file.
        let out_bad = dir.join(format!("m3tis_guard_bad_{pid}.m3tis"));
        let _ = std::fs::remove_file(&out_bad);
        let err = run_pack_v2(&PackV2Opts {
            hot_pack: out_off.clone(),
            cold_pack: Some(cold_p.clone()),
            out_path: out_bad.clone(),
            zipf_path: Some(zipf_p.clone()),
            hot_frac: 0.35,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("2-bit width"), "{err}");
        assert!(!out_bad.exists(), "must not create output file on guardrail width error");

        // 5. Inverted V1 hot/cold sources (2b hot, 3b cold) also fail under guardrail (S2).
        let err_inv = run_pack_v2(&PackV2Opts {
            hot_pack: cold_p.clone(),
            cold_pack: Some(hot_p.clone()),
            out_path: out_bad.clone(),
            zipf_path: Some(zipf_p.clone()),
            hot_frac: 0.35,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .unwrap_err()
        .to_string();
        assert!(err_inv.contains("smaller than cold source"), "{err_inv}");
        assert!(!out_bad.exists());

        // 6. GLM-style dense_prefix=3 on 42 MoE pack layers protects model L27..=38 (pack L24..=35)
        //    and yields exact effective_protected_layers(&cat, 3) == [0, 27..=38] (S3).
        let hot_glm = dir.join(format!("m3tis_glm_hot_{pid}.m3tis"));
        let cold_glm = dir.join(format!("m3tis_glm_cold_{pid}.m3tis"));
        let out_glm = dir.join(format!("m3tis_glm_out_{pid}.m3tis"));
        write_tiny_v1_pack(&hot_glm, 42, 2, 3072, 0x3B);
        write_tiny_v1_pack(&cold_glm, 42, 2, 2048, 0x2B);
        run_pack_v2(&PackV2Opts {
            hot_pack: hot_glm.clone(),
            cold_pack: Some(cold_glm.clone()),
            out_path: out_glm.clone(),
            zipf_path: None,
            hot_frac: 0.0,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 3,
            force: true,
        })
        .unwrap();
        let cat_glm = PackCatalog::open(&out_glm).unwrap();
        let g45 = MoEAddressGuardrail::for_num_layers(45);
        assert_eq!(
            g45.effective_protected_layers(&cat_glm, 3),
            g45.protected_layers()
        );
        // Pack layer 0 (model layer 3, unprotected) is 2b when hot_frac=0.0; pack layer 24 (model layer 27) is 3b!
        assert_eq!(cat_glm.entries[0].components[0].k2, 4);
        assert_eq!(cat_glm.entries[24 * 2].components[0].k2, 6);

        for p in [
            &hot_p, &cold_p, &zipf_p, &out_guard, &out_small, &out_off, &out_bad, &hot_glm,
            &cold_glm, &out_glm,
        ] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn requant_cold_2b_preserves_existing_2b_and_rejects_bad_geometry_s2() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let hot_p = dir.join(format!("m3tis_s2_hot_{pid}.m3tis"));
        let cold_p = dir.join(format!("m3tis_s2_cold_{pid}.m3tis"));
        let mixed_p = dir.join(format!("m3tis_s2_mixed_{pid}.m3tis"));
        let repacked_p = dir.join(format!("m3tis_s2_repacked_{pid}.m3tis"));
        let bad_out_p = dir.join(format!("m3tis_s2_bad_out_{pid}.m3tis"));
        let bad_v2_p = dir.join(format!("m3tis_s2_bad_v2_{pid}.m3tis"));

        // 4 layers x 1 expert = 4 experts; L0, L2, L3 are protected (3b, 3072 B = 32 tiles * 96 B),
        // L1 is cold (2b, 2048 B = 32 tiles * 64 B, filled with 0x2B).
        write_tiny_v1_pack(&hot_p, 4, 1, 3072, 0x3B);
        write_tiny_v1_pack(&cold_p, 4, 1, 2048, 0x2B);
        run_pack_v2(&PackV2Opts {
            hot_pack: hot_p.clone(),
            cold_pack: Some(cold_p.clone()),
            out_path: mixed_p.clone(),
            zipf_path: None,
            hot_frac: 0.25,
            requant_cold_2b: false,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .unwrap();

        // 1. Repacking the mixed [3, 2, 3, 3] V2 pack with --requant-cold-2b preserves L1's 2-bit
        //    payload byte-for-byte verbatim (no 1408 trailing zeros corruption!).
        run_pack_v2(&PackV2Opts {
            hot_pack: mixed_p.clone(),
            cold_pack: None,
            out_path: repacked_p.clone(),
            zipf_path: None,
            hot_frac: 0.25,
            requant_cold_2b: true,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .unwrap();
        let cat = PackCatalog::open(&repacked_p).unwrap();
        assert_eq!(cat.entries[0].components[0].k2, 6);
        assert_eq!(cat.entries[1].components[0].k2, 4);
        assert_eq!(cat.entries[1].components[0].len, 2048);
        assert_eq!(cat.entries[2].components[0].k2, 6);
        assert_eq!(cat.entries[3].components[0].k2, 6);
        let mut f = File::open(&repacked_p).unwrap();
        for p in 0..3 {
            let c = cat.entries[1].components[p];
            assert_eq!(c.len, 2048);
            let mut buf = vec![0u8; c.len];
            f.seek(SeekFrom::Start(c.offset)).unwrap();
            f.read_exact(&mut buf).unwrap();
            assert!(
                buf.iter().all(|&b| b == 0x2B),
                "L1 proj {p} 2-bit payload was corrupted during --requant-cold-2b repack"
            );
        }

        // 2. Corrupting L1's TOC width byte in mixed_p to 4-bit (inconsistent with 3b->2b requant)
        //    must fail cleanly BEFORE creating bad_out_p.
        let mut raw = std::fs::read(&mixed_p).unwrap();
        let l1_rec = SECTOR_BYTES + 64;
        raw[l1_rec + 52] = 4; // mark proj 0 as 4-bit (invalid for 3b->2b requant + tile mismatch)
        std::fs::write(&bad_v2_p, &raw).unwrap();
        let _ = std::fs::remove_file(&bad_out_p);
        assert!(run_pack_v2(&PackV2Opts {
            hot_pack: bad_v2_p.clone(),
            cold_pack: None,
            out_path: bad_out_p.clone(),
            zipf_path: None,
            hot_frac: 0.25,
            requant_cold_2b: true,
            codebook: Codebook::Mcg,
            protect_address_layers: true,
            dense_prefix: 0,
            force: true,
        })
        .is_err());
        assert!(!bad_out_p.exists(), "must not create output on invalid cold source geometry");

        for p in [&hot_p, &cold_p, &mixed_p, &repacked_p, &bad_out_p, &bad_v2_p] {
            let _ = std::fs::remove_file(p);
        }
    }
}
