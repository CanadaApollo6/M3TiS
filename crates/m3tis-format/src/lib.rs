//! `.m3tis` 4K-aligned contiguous expert container format (v1 through v5).
//!
//! Design invariants:
//! - Every component offset and aligned stride is a multiple of `SECTOR_BYTES` (4096) so Linux
//!   `O_DIRECT` `io_uring` reads DMA directly into `cuMemHostAlloc` pinned RAM with zero bounce copy.
//! - v1 (`M3TISPK1`) stores uniform-bitwidth 3-component EXL3 trellises (compatible with `tools/m3tis_pack.py`).
//! - v2 (`M3TISPK2`) adds per-expert mixed bitwidth (e.g. 4b/3b hot super-experts + 2b cold NVMe tail),
//!   an optional Zipf frequency rank table for hot-set seeding, and resident scale table offsets.
//! - v3 (`M3TISPK3`) uses the v2 layout and stores half-bit widths in the three TOC width bytes.
//! - v4 (`M3TISPK4`) uses the v3 layout for native MXFP4. Each projection contains packed weights
//!   followed immediately by E8M0 scales, with padding after the scales.
//! - v5 (`M3TISPK5`) stores native MXFP8 using the same layout with a width of 16 half bits.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;

pub mod ark_gdn;
pub mod chat;
mod exl3_blocks;
pub use exl3_blocks::Exl3BlockMap;
pub mod exl3_ref;
pub mod image;
pub mod json;
pub mod lora;
pub mod moe_guardrail;
pub mod mxfp4;
pub mod reap;
pub mod safetensors;
pub mod safetensors_write;
pub mod tokenizer;
pub mod weight_patch;
mod zero_kernels;

pub const SECTOR_BYTES: usize = 4096;
pub const MAGIC_V1: &[u8; 8] = b"M3TISPK1";
pub const MAGIC_V2: &[u8; 8] = b"M3TISPK2";
pub const MAGIC_V3: &[u8; 8] = b"M3TISPK3";
pub const MAGIC_V4: &[u8; 8] = b"M3TISPK4";
pub const MAGIC_V5: &[u8; 8] = b"M3TISPK5";
/// Indexed header flag (bytes `56..60`): pack contains 0-byte pruned expert tombstones.
pub const PACK_FLAG_HAS_PRUNED: u32 = 1 << 0;
/// Indexed header flag (bytes `56..60`): header bytes `64..144` carry unpruned source provenance.
pub const PACK_FLAG_PRUNED_PROVENANCE: u32 = 1 << 1;

/// Cryptographic provenance tying a compacted pruned pack back to its unpruned source pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrunedPackProvenance {
    pub src_file_bytes: u64,
    pub sample_stride: u32,
    pub sample_bytes: u32,
    pub src_sample_sha256: [u8; 32],
    pub live_sample_sha256: [u8; 32],
}

#[inline]
pub const fn align_4k(n: usize) -> usize {
    (n + SECTOR_BYTES - 1) & !(SECTOR_BYTES - 1)
}

#[inline]
pub const fn is_4k_aligned(n: u64) -> bool {
    (n & ((SECTOR_BYTES as u64) - 1)) == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackVersion {
    V1Uniform,
    V2MixedZipf,
    V3HalfBit,
    V4Mxfp4,
    V5Mxfp8,
}

/// Widths of carved EXL3 experts are multiples of this: two 128-point Hadamard blocks.
pub const EXL3_INTER_STEP: usize = 256;

/// Physical location of one 4K-aligned projection in a `.m3tis` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentSpan {
    /// 4K-aligned byte offset from start of `.m3tis` file.
    pub offset: u64,
    /// Logical payload length in bytes (must be <= `aligned_len`).
    pub len: usize,
    /// 4K-aligned read length in bytes (always multiple of 4096).
    pub aligned_len: usize,
    /// Nominal width in half bits (8 for MXFP4). The pack version determines the encoding.
    pub k2: u8,
}

/// Complete disk layout for one routed expert (`[gate, up, down]` projections).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertEntry {
    pub key: usize,
    pub layer: u16,
    pub expert: u16,
    pub zipf_rank: u32,
    pub components: [ComponentSpan; 3],
}

impl ExpertEntry {
    /// True when this expert was structurally pruned (0-byte tombstone in a REAP-pruned pack).
    #[inline]
    pub fn is_pruned(&self) -> bool {
        self.components[0].aligned_len == 0
    }

    /// Total 4K-aligned disk bytes for this expert across all 3 projections.
    #[inline]
    pub fn total_disk_bytes(&self) -> usize {
        self.components[0].aligned_len
            + self.components[1].aligned_len
            + self.components[2].aligned_len
    }

    /// True when all 3 projections are stored back-to-back contiguously in the `.m3tis` file.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        if self.is_pruned() {
            return false;
        }
        let c = &self.components;
        c[0].offset + c[0].aligned_len as u64 == c[1].offset
            && c[1].offset + c[1].aligned_len as u64 == c[2].offset
    }

    /// Intermediate width of this EXL3 expert, from the byte lengths of its trellises. `0` for a
    /// tombstone. A carved expert is a multiple of [`EXL3_INTER_STEP`] wide, at most `max_inter`.
    pub fn exl3_inter(&self, dims: usize, max_inter: usize) -> io::Result<usize> {
        if self.is_pruned() {
            return Ok(0);
        }
        let invalid = |why: String| {
            let msg = format!("EXL3 expert L{} E{}: {why}", self.layer, self.expert);
            io::Error::new(io::ErrorKind::InvalidData, msg)
        };
        // `len = dims * inter * k2 / 16` for gate, up and down alike.
        let widths = self.components.map(|c| {
            let bits = dims.checked_mul(c.k2 as usize)?;
            let total = c.len.checked_mul(16)?;
            (bits > 0 && total.is_multiple_of(bits)).then(|| total / bits)
        });
        let [Some(inter), Some(up), Some(down)] = widths else {
            let lens = self.components.map(|c| (c.len, c.k2));
            return Err(invalid(format!("(bytes, half bits) {lens:?} fit no width at dims={dims}")));
        };
        if inter != up || inter != down {
            return Err(invalid(format!("gate, up and down are {inter}, {up} and {down} wide")));
        }
        let carved = inter > 0 && inter < max_inter && inter.is_multiple_of(EXL3_INTER_STEP);
        if inter != max_inter && !carved {
            return Err(invalid(format!(
                "width {inter} is neither {max_inter} nor a smaller multiple of {EXL3_INTER_STEP}"
            )));
        }
        Ok(inter)
    }
}

/// Parsed `.m3tis` container index kept in host memory (tiny: ~576 KiB for 12,096 experts).
#[derive(Debug, Clone)]
pub struct PackCatalog {
    pub version: PackVersion,
    pub layers: usize,
    pub experts_per_layer: usize,
    /// Maximum 4K-aligned component stride across all live experts (slab slot stride in RAM & VRAM).
    pub max_strides: [usize; 3],
    pub file_bytes: u64,
    pub entries: Vec<ExpertEntry>,
    pub pruned_provenance: Option<PrunedPackProvenance>,
}

impl PackCatalog {
    #[inline]
    pub fn total_experts(&self) -> usize {
        self.entries.len()
    }

    /// Number of non-pruned (live) experts stored in this pack.
    #[inline]
    pub fn live_experts(&self) -> usize {
        self.entries.iter().filter(|e| !e.is_pruned()).count()
    }

    /// True when at least one expert in this pack is structurally pruned.
    #[inline]
    pub fn has_pruned(&self) -> bool {
        self.entries.iter().any(|e| e.is_pruned())
    }

    /// Number of live (non-pruned) experts in `layer`.
    #[inline]
    pub fn layer_live_count(&self, layer: usize) -> usize {
        let base = layer.saturating_mul(self.experts_per_layer);
        let end = base.saturating_add(self.experts_per_layer).min(self.entries.len());
        self.entries[base..end].iter().filter(|e| !e.is_pruned()).count()
    }

    /// Flat `[layers * experts_per_layer]` byte mask (`1` = live, `0` = pruned).
    pub fn live_mask_u8(&self) -> Vec<u8> {
        self.entries
            .iter()
            .map(|e| u8::from(!e.is_pruned()))
            .collect()
    }

    /// Deterministic 64-bit hash of the pruned-expert mask for prefix-cache isolation.
    /// Returns `0` for unpruned packs so existing unpruned `M3TISPFX` v2 hashes are unchanged.
    pub fn pruned_mask_hash(&self) -> u64 {
        if !self.has_pruned() {
            return 0;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, byte: u8| {
            *h ^= byte as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for b in (self.layers as u32).to_le_bytes() {
            mix(&mut h, b);
        }
        for b in (self.experts_per_layer as u32).to_le_bytes() {
            mix(&mut h, b);
        }
        for e in &self.entries {
            mix(&mut h, u8::from(!e.is_pruned()));
        }
        if h == 0 { 1 } else { h }
    }

    /// Validated [`ExpertEntry::exl3_inter`] of every expert, by key.
    pub fn exl3_inters(&self, dims: usize, max_inter: usize) -> io::Result<Vec<u32>> {
        self.require_exl3()?;
        self.entries.iter().map(|e| Ok(e.exl3_inter(dims, max_inter)? as u32)).collect()
    }

    /// Deterministic 64-bit hash of the live mask and every expert's width, for prefix-cache isolation.
    /// A pack whose live experts are all `max_inter` wide keeps its [`Self::pruned_mask_hash`].
    pub fn expert_widths_hash(&self, dims: usize, max_inter: usize) -> io::Result<u64> {
        let inters = self.exl3_inters(dims, max_inter)?;
        if inters.iter().all(|&w| w == 0 || w as usize == max_inter) {
            return Ok(self.pruned_mask_hash());
        }
        let shape = [self.layers, self.experts_per_layer, dims, max_inter].map(|n| n as u32);
        let bytes = b"exl3-widths".iter().copied().chain(shape.iter().chain(&inters).flat_map(|w| w.to_le_bytes()));
        let h = bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3));
        Ok(h.max(1))
    }

    #[inline]
    pub fn max_expert_bytes(&self) -> usize {
        self.max_strides[0] + self.max_strides[1] + self.max_strides[2]
    }

    /// Parse a `.m3tis` header and validate the alignment and bounds of its expert components.
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let file_bytes = f.metadata()?.len();
        if file_bytes < SECTOR_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "m3tis file smaller than 4096-byte header",
            ));
        }
        let mut hdr = [0u8; SECTOR_BYTES];
        f.read_exact(&mut hdr)?;
        if &hdr[0..8] == MAGIC_V1 {
            Self::parse_v1(&hdr, file_bytes)
        } else if &hdr[0..8] == MAGIC_V2 {
            Self::parse_indexed(&mut f, &hdr, file_bytes, PackVersion::V2MixedZipf)
        } else if &hdr[0..8] == MAGIC_V3 {
            Self::parse_indexed(&mut f, &hdr, file_bytes, PackVersion::V3HalfBit)
        } else if &hdr[0..8] == MAGIC_V5 {
            Self::parse_indexed(&mut f, &hdr, file_bytes, PackVersion::V5Mxfp8)
        } else if &hdr[0..8] == MAGIC_V4 {
            Self::parse_indexed(&mut f, &hdr, file_bytes, PackVersion::V4Mxfp4)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unrecognized .m3tis magic (expected M3TISPK1, M3TISPK2, M3TISPK3, M3TISPK4 or M3TISPK5)",
            ))
        }
    }

    /// Open a pack for a reader that decodes EXL3 trellises.
    pub fn open_exl3(path: &Path) -> io::Result<Self> {
        let catalog = Self::open(path)?;
        catalog.require_exl3()?;
        Ok(catalog)
    }

    /// Check the encoding of a catalog already opened by a format-agnostic reader.
    pub fn require_exl3(&self) -> io::Result<()> {
        if matches!(self.version, PackVersion::V4Mxfp4 | PackVersion::V5Mxfp8) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "M3TISPK4/5 contains native MXFP4/MXFP8 experts. This loader requires an EXL3 pack.",
            ));
        }
        Ok(())
    }

    fn parse_v1(hdr: &[u8; SECTOR_BYTES], file_bytes: u64) -> io::Result<Self> {
        let layers = read_u32_le(hdr, 8) as usize;
        let experts_per_layer = read_u32_le(hdr, 12) as usize;
        let s0 = read_u64_le(hdr, 16) as usize;
        let s1 = read_u64_le(hdr, 24) as usize;
        let s2 = read_u64_le(hdr, 32) as usize;
        let l0 = read_u64_le(hdr, 40) as usize;
        let l1 = read_u64_le(hdr, 48) as usize;
        let l2 = read_u64_le(hdr, 56) as usize;

        if layers == 0 || experts_per_layer == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "zero layers/experts"));
        }
        for (s, l) in [(s0, l0), (s1, l1), (s2, l2)] {
            if s == 0 || !is_4k_aligned(s as u64) || l == 0 || l > s {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid or non-4K-aligned v1 strides",
                ));
            }
        }
        let total = layers
            .checked_mul(experts_per_layer)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expert count overflow"))?;
        let per_exp = (s0 + s1 + s2) as u64;
        let needed = (SECTOR_BYTES as u64)
            .checked_add(per_exp.saturating_mul(total as u64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "file size overflow"))?;
        if file_bytes < needed {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("m3tis v1 file truncated: {file_bytes} < {needed}"),
            ));
        }

        let mut entries = Vec::with_capacity(total);
        for li in 0..layers {
            for e in 0..experts_per_layer {
                let key = li * experts_per_layer + e;
                let base = (SECTOR_BYTES as u64) + (key as u64) * per_exp;
                entries.push(ExpertEntry {
                    key,
                    layer: li as u16,
                    expert: e as u16,
                    zipf_rank: key as u32,
                    components: [
                        ComponentSpan {
                            offset: base,
                            len: l0,
                            aligned_len: s0,
                            k2: 6,
                        },
                        ComponentSpan {
                            offset: base + s0 as u64,
                            len: l1,
                            aligned_len: s1,
                            k2: 6,
                        },
                        ComponentSpan {
                            offset: base + (s0 + s1) as u64,
                            len: l2,
                            aligned_len: s2,
                            k2: 6,
                        },
                    ],
                });
            }
        }
        Ok(Self {
            version: PackVersion::V1Uniform,
            layers,
            experts_per_layer,
            max_strides: [s0, s1, s2],
            file_bytes,
            entries,
            pruned_provenance: None,
        })
    }

    /// Indexed layout shared by v2, v3, and v4:
    /// - Bytes 0..4096: Header
    ///   - `[0..8]` version magic
    ///   - `[8..12]` layers (u32), `[12..16]` experts_per_layer (u32)
    ///   - `[16..24]` toc_offset (u64, 4K-aligned), `[24..32]` toc_bytes (u64)
    ///   - `[32..56]` max_strides `[u64; 3]` (each 4K-aligned)
    /// - TOC: `total` fixed 64-byte records (`offset[3]: u64`, `len[3]: u32`, `aligned[3]: u32`,
    ///   `zipf_rank: u32`, `widths: [u8; 3]`, `pad: [u8; 9]`). The layer and expert are implicit
    ///   in the layer-major record order. Widths use whole bits for v2 and half bits for v3 through v5.
    fn parse_indexed(f: &mut File, hdr: &[u8; SECTOR_BYTES], file_bytes: u64, version: PackVersion) -> io::Result<Self> {
        let layers = read_u32_le(hdr, 8) as usize;
        let experts_per_layer = read_u32_le(hdr, 12) as usize;
        let toc_offset = read_u64_le(hdr, 16);
        let toc_bytes = read_u64_le(hdr, 24);
        let max_strides = [
            read_u64_le(hdr, 32) as usize,
            read_u64_le(hdr, 40) as usize,
            read_u64_le(hdr, 48) as usize,
        ];
        let flags = read_u32_le(hdr, 56);
        let allowed_flags = PACK_FLAG_HAS_PRUNED | PACK_FLAG_PRUNED_PROVENANCE;
        if (flags & !allowed_flags) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .m3tis header flags {flags:#x}"),
            ));
        }
        let allow_pruned = (flags & PACK_FLAG_HAS_PRUNED) != 0;
        let has_provenance = (flags & PACK_FLAG_PRUNED_PROVENANCE) != 0;
        if has_provenance && !allow_pruned {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PACK_FLAG_PRUNED_PROVENANCE requires PACK_FLAG_HAS_PRUNED",
            ));
        }
        let pruned_provenance = if has_provenance {
            let src_file_bytes = read_u64_le(hdr, 64);
            let sample_stride = read_u32_le(hdr, 72);
            let sample_bytes = read_u32_le(hdr, 76);
            if src_file_bytes == 0
                || sample_stride == 0
                || sample_bytes == 0
                || sample_bytes > (1 << 20)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid pruned pack provenance header parameters",
                ));
            }
            let mut src_sample_sha256 = [0u8; 32];
            let mut live_sample_sha256 = [0u8; 32];
            src_sample_sha256.copy_from_slice(&hdr[80..112]);
            live_sample_sha256.copy_from_slice(&hdr[112..144]);
            Some(PrunedPackProvenance {
                src_file_bytes,
                sample_stride,
                sample_bytes,
                src_sample_sha256,
                live_sample_sha256,
            })
        } else {
            None
        };
        let total = layers
            .checked_mul(experts_per_layer)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expert count overflow"))?;
        const REC_BYTES: usize = 64;
        let invalid_toc =
            || io::Error::new(io::ErrorKind::InvalidData, "invalid indexed TOC bounds");
        let toc_end = toc_offset.checked_add(toc_bytes).ok_or_else(invalid_toc)?;
        let native_mx = matches!(version, PackVersion::V4Mxfp4 | PackVersion::V5Mxfp8);
        let mx_width = if version == PackVersion::V5Mxfp8 {
            16
        } else {
            8
        };
        if total == 0
            || total.checked_mul(REC_BYTES).map(|n| n as u64) != Some(toc_bytes)
            || toc_end > file_bytes
            || max_strides
                .iter()
                .any(|&s| s == 0 || !is_4k_aligned(s as u64))
            || (native_mx && (toc_offset < SECTOR_BYTES as u64 || !is_4k_aligned(toc_offset)))
        {
            return Err(invalid_toc());
        }
        if native_mx
            && (layers > u16::MAX as usize + 1
                || experts_per_layer > u16::MAX as usize + 1
                || max_strides.iter().any(|&s| s > u32::MAX as usize))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid MX geometry or strides",
            ));
        }
        f.seek(SeekFrom::Start(toc_offset))?;
        let mut toc = vec![0u8; toc_bytes as usize];
        f.read_exact(&mut toc)?;
        let mut entries = Vec::with_capacity(total);
        let mut layer_live = vec![0usize; layers];
        for key in 0..total {
            let rec = &toc[key * REC_BYTES..(key + 1) * REC_BYTES];
            let mut comps = [ComponentSpan {
                offset: 0,
                len: 0,
                aligned_len: 0,
                k2: 0,
            }; 3];
            let mut zero_comps = 0usize;
            for p in 0..3 {
                let offset = read_u64_le(rec, p * 8);
                let len = read_u32_le(rec, 24 + p * 4) as usize;
                let aligned_len = read_u32_le(rec, 36 + p * 4) as usize;
                let width = rec[52 + p];
                if offset == 0 && len == 0 && aligned_len == 0 && width == 0 {
                    zero_comps += 1;
                    continue;
                }
                let k2 = if version == PackVersion::V2MixedZipf {
                    width.saturating_mul(2)
                } else {
                    width
                };
                let end = offset.saturating_add(aligned_len as u64);
                if !(2..=16).contains(&k2)
                    || !is_4k_aligned(offset)
                    || !is_4k_aligned(aligned_len as u64)
                    || len == 0
                    || len > aligned_len
                    || aligned_len > max_strides[p]
                    || end > file_bytes
                    || (native_mx
                        && (k2 != mx_width
                            || offset < SECTOR_BYTES as u64
                            || (offset < toc_end && end > toc_offset)))
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "invalid indexed component width, alignment, or bounds for expert {key} projection {p}"
                        ),
                    ));
                }
                comps[p] = ComponentSpan {
                    offset,
                    len,
                    aligned_len,
                    k2,
                };
            }
            if zero_comps == 3 {
                if !allow_pruned {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("pruned tombstone for expert {key} without PACK_FLAG_HAS_PRUNED"),
                    ));
                }
            } else if zero_comps != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("partially pruned component record for expert {key}"),
                ));
            } else {
                layer_live[key / experts_per_layer] += 1;
            }
            let zipf_rank = read_u32_le(rec, 48);
            entries.push(ExpertEntry {
                key,
                layer: (key / experts_per_layer) as u16,
                expert: (key % experts_per_layer) as u16,
                zipf_rank,
                components: comps,
            });
        }
        if let Some((l, _)) = layer_live.iter().enumerate().find(|&(_, &cnt)| cnt == 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("pack layer {l} has zero live experts"),
            ));
        }
        Ok(Self {
            version,
            layers,
            experts_per_layer,
            max_strides,
            file_bytes,
            entries,
            pruned_provenance,
        })
    }

    /// Stream only the experts marked `true` in `live_mask` from `src_path` into a compact,
    /// 4K-aligned `.m3tis` pack at `dst_path`, encoding pruned experts as 0-byte tombstones
    /// (`PACK_FLAG_HAS_PRUNED`).
    ///
    /// Preserves `M3TISPK2` through `M3TISPK5` verbatim (upgrading `M3TISPK1`
    /// uniform inputs to `M3TISPK2` while preserving exact component widths).
    pub fn write_pruned_copy(
        src_path: &Path,
        dst_path: &Path,
        live_mask: &[bool],
        zipf_ranks: Option<&[u32]>,
    ) -> io::Result<Self> {
        // Create missing destination parents before alias checks so `new_dir/../src.m3tis`
        // resolves to the same inode as `src_path` instead of failing metadata lookup with ENOENT.
        if let Some(parent) = dst_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        if src_path == dst_path {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "write_pruned_copy destination must not alias source path",
            ));
        }
        #[cfg(unix)]
        if let (Ok(sm), Ok(dm)) = (std::fs::metadata(src_path), std::fs::metadata(dst_path)) {
            if sm.dev() == dm.dev() && sm.ino() == dm.ino() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "write_pruned_copy destination aliases source inode",
                ));
            }
        }
        let src_cat = Self::open(src_path)?;
        let total = src_cat.total_experts();
        if live_mask.len() != total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("live_mask length {} != pack total_experts {total}", live_mask.len()),
            ));
        }
        if let Some(ranks) = zipf_ranks {
            if ranks.len() != total {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("zipf_ranks length {} != pack total_experts {total}", ranks.len()),
                ));
            }
        }
        let mut effective_live = vec![false; total];
        let mut layer_live = vec![0usize; src_cat.layers];
        for (key, (&keep, entry)) in live_mask.iter().zip(&src_cat.entries).enumerate() {
            if keep && !entry.is_pruned() {
                effective_live[key] = true;
                layer_live[key / src_cat.experts_per_layer] += 1;
            }
        }
        if let Some((l, _)) = layer_live.iter().enumerate().find(|&(_, &cnt)| cnt == 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("cannot prune all live experts from layer {l}"),
            ));
        }
        let has_pruned = effective_live.iter().any(|&v| !v);
        let (out_magic, width_is_whole_bits) = match src_cat.version {
            PackVersion::V1Uniform | PackVersion::V2MixedZipf => (MAGIC_V2, true),
            PackVersion::V3HalfBit => (MAGIC_V3, false),
            PackVersion::V4Mxfp4 => (MAGIC_V4, false),
            PackVersion::V5Mxfp8 => (MAGIC_V5, false),
        };

        const REC_BYTES: usize = 64;
        let toc_offset = SECTOR_BYTES as u64;
        let toc_bytes = (total * REC_BYTES) as u64;
        let data_start = align_4k((toc_offset + toc_bytes) as usize) as u64;
        let mut toc = vec![0u8; toc_bytes as usize];
        let mut max_strides = [0usize; 3];
        let mut cursor = data_start;

        for (key, entry) in src_cat.entries.iter().enumerate() {
            let rec = &mut toc[key * REC_BYTES..(key + 1) * REC_BYTES];
            let rank = zipf_ranks.map_or(entry.zipf_rank, |r| r[key]);
            rec[48..52].copy_from_slice(&rank.to_le_bytes());
            if !effective_live[key] {
                continue;
            }
            for p in 0..3 {
                let c = entry.components[p];
                if width_is_whole_bits && (c.k2 % 2 != 0) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("cannot encode odd half-bit width k2={} in V2 pack", c.k2),
                    ));
                }
                let width_byte = if width_is_whole_bits { c.k2 / 2 } else { c.k2 };
                max_strides[p] = max_strides[p].max(c.aligned_len);
                rec[p * 8..(p + 1) * 8].copy_from_slice(&cursor.to_le_bytes());
                rec[24 + p * 4..28 + p * 4].copy_from_slice(&(c.len as u32).to_le_bytes());
                rec[36 + p * 4..40 + p * 4].copy_from_slice(&(c.aligned_len as u32).to_le_bytes());
                rec[52 + p] = width_byte;
                cursor = cursor.checked_add(c.aligned_len as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "pruned pack offset overflow")
                })?;
            }
        }

        let mut hdr = [0u8; SECTOR_BYTES];
        hdr[0..8].copy_from_slice(out_magic);
        hdr[8..12].copy_from_slice(&(src_cat.layers as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(src_cat.experts_per_layer as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&toc_offset.to_le_bytes());
        hdr[24..32].copy_from_slice(&toc_bytes.to_le_bytes());
        for p in 0..3 {
            hdr[32 + p * 8..40 + p * 8].copy_from_slice(&(max_strides[p] as u64).to_le_bytes());
        }
        let mut src_f = File::open(src_path)?;
        let mut flags = if has_pruned { PACK_FLAG_HAS_PRUNED } else { 0 };
        if has_pruned && !src_cat.has_pruned() {
            let (sample_stride, sample_bytes) = detect_sibling_sample_params(src_path);
            let mut h_src = crate::image::Sha256::new();
            let mut h_live = crate::image::Sha256::new();
            let mut sbuf = vec![0u8; sample_bytes];
            let mut live_comp_idx = 0usize;
            for (comp_idx, (key, c)) in src_cat
                .entries
                .iter()
                .flat_map(|e| e.components.iter().map(move |c| (e.key, c)))
                .enumerate()
            {
                let in_src_sample = comp_idx % sample_stride == 0;
                let in_live_sample = if effective_live[key] {
                    let take = live_comp_idx % sample_stride == 0;
                    live_comp_idx += 1;
                    take
                } else {
                    false
                };
                if !in_src_sample && !in_live_sample {
                    continue;
                }
                let n = c.len.min(sample_bytes);
                #[cfg(unix)]
                src_f.read_exact_at(&mut sbuf[..n], c.offset)?;
                #[cfg(not(unix))]
                {
                    src_f.seek(SeekFrom::Start(c.offset))?;
                    src_f.read_exact(&mut sbuf[..n])?;
                }
                if in_src_sample {
                    h_src.update(&sbuf[..n]);
                }
                if in_live_sample {
                    h_live.update(&sbuf[..n]);
                }
            }
            let src_sha = h_src.finalize();
            let live_sha = h_live.finalize();
            flags |= PACK_FLAG_PRUNED_PROVENANCE;
            hdr[64..72].copy_from_slice(&src_cat.file_bytes.to_le_bytes());
            hdr[72..76].copy_from_slice(&(sample_stride as u32).to_le_bytes());
            hdr[76..80].copy_from_slice(&(sample_bytes as u32).to_le_bytes());
            hdr[80..112].copy_from_slice(&src_sha);
            hdr[112..144].copy_from_slice(&live_sha);
        }
        hdr[56..60].copy_from_slice(&flags.to_le_bytes());

        let mut dst_f = io::BufWriter::with_capacity(64 * 1024 * 1024, File::create(dst_path)?);
        dst_f.write_all(&hdr)?;
        dst_f.write_all(&toc)?;
        let pad_after_toc = (data_start - (toc_offset + toc_bytes)) as usize;
        if pad_after_toc > 0 {
            dst_f.write_all(&vec![0u8; pad_after_toc])?;
        }
        let mut copy_buf = vec![0u8; 16 * 1024 * 1024];
        let mut key = 0usize;
        while key < total {
            if !effective_live[key] {
                key += 1;
                continue;
            }
            let entry = &src_cat.entries[key];
            if entry.is_contiguous() {
                // Coalesce adjacent live contiguous experts into one sequential read to avoid HDD seeks.
                let start_off = entry.components[0].offset;
                let mut run_bytes = entry.total_disk_bytes();
                let mut next_k = key + 1;
                while next_k < total && effective_live[next_k] {
                    let ne = &src_cat.entries[next_k];
                    if ne.is_contiguous()
                        && ne.components[0].offset == start_off + run_bytes as u64
                        && run_bytes + ne.total_disk_bytes() <= 64 * 1024 * 1024
                    {
                        run_bytes += ne.total_disk_bytes();
                        next_k += 1;
                    } else {
                        break;
                    }
                }
                src_f.seek(SeekFrom::Start(start_off))?;
                let mut left = run_bytes;
                while left > 0 {
                    let take = left.min(copy_buf.len());
                    src_f.read_exact(&mut copy_buf[..take])?;
                    dst_f.write_all(&copy_buf[..take])?;
                    left -= take;
                }
                key = next_k;
            } else {
                for c in &entry.components {
                    src_f.seek(SeekFrom::Start(c.offset))?;
                    let mut left = c.aligned_len;
                    while left > 0 {
                        let take = left.min(copy_buf.len());
                        src_f.read_exact(&mut copy_buf[..take])?;
                        dst_f.write_all(&copy_buf[..take])?;
                        left -= take;
                    }
                }
                key += 1;
            }
        }
        dst_f.flush()?;
        drop(dst_f);
        Self::open(dst_path)
    }

    /// Write a valid `.m3tis` v2 mixed-bitwidth container (used by tests & the future Zipf 3b/2b packer).
    pub fn write_v2(
        path: &Path,
        layers: usize,
        experts_per_layer: usize,
        payloads: &[(u32, [(&[u8], u8); 3])],
    ) -> io::Result<Self> {
        let total = layers * experts_per_layer;
        if payloads.len() != total {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "payload count mismatch"));
        }
        const REC_BYTES: usize = 64;
        let toc_offset = SECTOR_BYTES as u64;
        let toc_bytes = (total * REC_BYTES) as u64;
        let data_start = align_4k((toc_offset + toc_bytes) as usize) as u64;

        let mut max_strides = [0usize; 3];
        let mut cursor = data_start;
        let mut toc = vec![0u8; toc_bytes as usize];

        for (key, (zipf_rank, comps)) in payloads.iter().enumerate() {
            let rec = &mut toc[key * REC_BYTES..(key + 1) * REC_BYTES];
            for p in 0..3 {
                let (bytes, bits) = comps[p];
                let al = align_4k(bytes.len());
                max_strides[p] = max_strides[p].max(al);
                rec[p * 8..(p + 1) * 8].copy_from_slice(&cursor.to_le_bytes());
                rec[24 + p * 4..28 + p * 4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
                rec[36 + p * 4..40 + p * 4].copy_from_slice(&(al as u32).to_le_bytes());
                rec[52 + p] = bits;
                cursor += al as u64;
            }
            rec[48..52].copy_from_slice(&zipf_rank.to_le_bytes());
        }

        let mut hdr = [0u8; SECTOR_BYTES];
        hdr[0..8].copy_from_slice(MAGIC_V2);
        hdr[8..12].copy_from_slice(&(layers as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(experts_per_layer as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&toc_offset.to_le_bytes());
        hdr[24..32].copy_from_slice(&toc_bytes.to_le_bytes());
        for p in 0..3 {
            hdr[32 + p * 8..40 + p * 8].copy_from_slice(&(max_strides[p] as u64).to_le_bytes());
        }

        let mut f = File::create(path)?;
        f.write_all(&hdr)?;
        f.write_all(&toc)?;
        let pad_after_toc = (data_start - (toc_offset + toc_bytes)) as usize;
        if pad_after_toc > 0 {
            f.write_all(&vec![0u8; pad_after_toc])?;
        }
        let zero_page = [0u8; SECTOR_BYTES];
        for (_, comps) in payloads {
            for &(bytes, _) in comps {
                f.write_all(bytes)?;
                let rem = align_4k(bytes.len()) - bytes.len();
                if rem > 0 {
                    f.write_all(&zero_page[..rem])?;
                }
            }
        }
        f.flush()?;
        Self::open(path)
    }
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn detect_sibling_sample_params(src_path: &Path) -> (usize, usize) {
    const DEFAULT_STRIDE: usize = 256;
    const DEFAULT_BYTES: usize = 4096;
    let Some(dir) = src_path.parent() else {
        return (DEFAULT_STRIDE, DEFAULT_BYTES);
    };
    let Ok(raw) = std::fs::read(dir.join("model.safetensors.index.json")) else {
        return (DEFAULT_STRIDE, DEFAULT_BYTES);
    };
    let Ok(parsed) = crate::json::parse_json(&raw) else {
        return (DEFAULT_STRIDE, DEFAULT_BYTES);
    };
    let Some(meta) = parsed.get("metadata") else {
        return (DEFAULT_STRIDE, DEFAULT_BYTES);
    };
    let stride = meta
        .get("m3tis_pack_sample_stride")
        .and_then(|v| v.as_f64())
        .filter(|&v| v >= 1.0 && v.fract() == 0.0)
        .map(|v| v as usize);
    let bytes = meta
        .get("m3tis_pack_sample_bytes")
        .and_then(|v| v.as_f64())
        .filter(|&v| v >= 1.0 && v <= (1 << 20) as f64 && v.fract() == 0.0)
        .map(|v| v as usize);
    match (stride, bytes) {
        (Some(s), Some(b)) => (s, b),
        _ => (DEFAULT_STRIDE, DEFAULT_BYTES),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_v2_mixed_bitwidth_4k_aligned() {
        let tmp = std::env::temp_dir().join(format!("m3tis_fmt_test_{}.m3tis", std::process::id()));
        let hot = vec![0xA5u8; 8192]; // 4-bit hot super-expert (8 KiB)
        let cold = vec![0x3Cu8; 4096]; // 2-bit cold tail expert (4 KiB)
        let payloads = vec![
            (0u32, [(&hot[..], 4u8), (&hot[..], 4), (&hot[..], 4)]),
            (1u32, [(&cold[..], 2u8), (&cold[..], 2), (&cold[..], 2)]),
        ];
        let cat = PackCatalog::write_v2(&tmp, 1, 2, &payloads).expect("write v2");
        assert_eq!(cat.version, PackVersion::V2MixedZipf);
        assert_eq!(cat.max_strides, [8192, 8192, 8192]);
        assert_eq!(cat.entries[0].components[0].k2, 8);
        assert_eq!(cat.entries[0].total_disk_bytes(), 24576);
        assert_eq!(cat.entries[1].components[0].k2, 4);
        assert_eq!(cat.entries[1].total_disk_bytes(), 12288);
        assert!(cat.entries[0].is_contiguous());
        assert!(cat.entries[1].is_contiguous());
        let mut f = std::fs::OpenOptions::new().write(true).open(&tmp).unwrap();
        f.write_all(MAGIC_V3).unwrap();
        f.seek(SeekFrom::Start(4096 + 52)).unwrap();
        f.write_all(&[8; 3]).unwrap();
        f.seek(SeekFrom::Start(4096 + 64 + 52)).unwrap();
        f.write_all(&[5; 3]).unwrap();
        let half = PackCatalog::open(&tmp).unwrap();
        assert_eq!(half.version, PackVersion::V3HalfBit);
        assert_eq!(half.entries[0].components, cat.entries[0].components);
        assert_eq!(half.entries[1].components.map(|c| c.k2), [5; 3]);
        assert_eq!(half.entries[1].total_disk_bytes(), 12288);
        let _ = std::fs::remove_file(&tmp);
    }

    /// A single-layer catalog of EXL3 experts `(inter, k2)`, `inter == 0` for a tombstone.
    fn exl3_catalog(dims: usize, experts: &[(usize, [u8; 3])]) -> PackCatalog {
        let mut offset = SECTOR_BYTES as u64;
        let entries: Vec<_> = experts
            .iter()
            .enumerate()
            .map(|(key, &(inter, k2))| ExpertEntry {
                key,
                layer: 0,
                expert: key as u16,
                zipf_rank: key as u32,
                components: k2.map(|k2| {
                    let len = dims * inter * k2 as usize / 16;
                    let span = ComponentSpan {
                        offset: if inter == 0 { 0 } else { offset },
                        len,
                        aligned_len: align_4k(len),
                        k2: if inter == 0 { 0 } else { k2 },
                    };
                    offset += span.aligned_len as u64;
                    span
                }),
            })
            .collect();
        PackCatalog {
            version: PackVersion::V3HalfBit,
            layers: 1,
            experts_per_layer: entries.len(),
            max_strides: std::array::from_fn(|p| entries.iter().map(|e| e.components[p].aligned_len).max().unwrap()),
            file_bytes: offset,
            entries,
            pruned_provenance: None,
        }
    }

    #[test]
    fn exl3_widths_from_component_lengths() {
        let dims = 3072;
        let experts = [(256, [8; 3]), (0, [8; 3]), (512, [6, 6, 8]), (768, [5, 10, 7]), (1024, [6; 3])];
        let cat = exl3_catalog(dims, &experts);
        assert_eq!(cat.exl3_inters(dims, 1024).unwrap(), [256, 0, 512, 768, 1024]);
        // The width is relative to the config: 1024 is too wide for an expert of 768.
        assert_eq!(cat.exl3_inters(dims, 768).unwrap_err().kind(), io::ErrorKind::InvalidData);

        let rejects = |edit: fn(&mut [ComponentSpan; 3])| {
            let mut bad = cat.clone();
            edit(&mut bad.entries[2].components);
            let err = bad.exl3_inters(dims, 1024).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(err.to_string().contains("L0 E2"), "{err}");
        };
        rejects(|c| c[0].len -= 4); // no whole width
        rejects(|c| c[1].len /= 2); // up is narrower than gate and down
        rejects(|c| c[2].k2 = 4); // so is down, by its width in bits
        rejects(|c| c.iter_mut().for_each(|c| c.len = c.len / 512 * 384)); // not a multiple of 256
        rejects(|c| c.iter_mut().for_each(|c| c.len *= 3)); // wider than the config

        // A full-width expert needs no multiple of 256.
        assert_eq!(exl3_catalog(128, &[(128, [6; 3])]).exl3_inters(128, 128).unwrap(), [128]);
        let mut mx = cat.clone();
        mx.version = PackVersion::V4Mxfp4;
        assert!(mx.exl3_inters(dims, 1024).is_err());
    }

    #[test]
    fn expert_widths_hash_separates_carvings() {
        let hash = |widths: &[usize]| {
            let experts: Vec<_> = widths.iter().map(|&w| (w, [8; 3])).collect();
            exl3_catalog(3072, &experts).expert_widths_hash(3072, 1024).unwrap()
        };
        // Packs without carved experts keep the fingerprint of their existing prefix caches.
        assert_eq!(hash(&[1024, 1024, 1024]), 0);
        let reaped = exl3_catalog(3072, &[(1024, [8; 3]), (0, [8; 3]), (1024, [8; 3])]);
        assert_eq!(hash(&[1024, 0, 1024]), reaped.pruned_mask_hash());
        assert_ne!(reaped.pruned_mask_hash(), 0);
        // Same live mask, other widths.
        let hashes = [
            hash(&[1024, 0, 1024]),
            hash(&[1024, 0, 512]),
            hash(&[512, 0, 1024]),
            hash(&[1024, 0, 768]),
            hash(&[1024, 512, 1024]),
            hash(&[1024, 512, 0]),
        ];
        for (i, a) in hashes.iter().enumerate() {
            assert!(*a != 0 && !hashes[..i].contains(a), "{hashes:x?}");
        }
        assert_eq!(hash(&[1024, 0, 512]), hashes[1]);
    }

    fn v4_fixture() -> Vec<u8> {
        let total = 4;
        let toc_offset = (1 + total * 3) * SECTOR_BYTES;
        let mut bytes = vec![0; toc_offset + total * 64];
        bytes[..8].copy_from_slice(b"M3TISPK4");
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&2u32.to_le_bytes());
        bytes[16..24].copy_from_slice(&(toc_offset as u64).to_le_bytes());
        bytes[24..32].copy_from_slice(&((total * 64) as u64).to_le_bytes());
        for p in 0..3 {
            bytes[32 + p * 8..40 + p * 8].copy_from_slice(&4096u64.to_le_bytes());
        }
        for key in 0..total {
            let rec = toc_offset + key * 64;
            bytes[rec + 48..rec + 52].copy_from_slice(&((total - key - 1) as u32).to_le_bytes());
            for p in 0..3 {
                let offset = (1 + key * 3 + p) * SECTOR_BYTES;
                bytes[offset..offset + 3].copy_from_slice(&[key as u8, p as u8, 0x7f]);
                bytes[rec + p * 8..rec + (p + 1) * 8]
                    .copy_from_slice(&(offset as u64).to_le_bytes());
                bytes[rec + 24 + p * 4..rec + 28 + p * 4].copy_from_slice(&3u32.to_le_bytes());
                bytes[rec + 36 + p * 4..rec + 40 + p * 4].copy_from_slice(&4096u32.to_le_bytes());
                bytes[rec + 52 + p] = 8;
            }
        }
        bytes
    }

    #[test]
    fn roundtrip_v4_mxfp4_4k_aligned() {
        let path =
            std::env::temp_dir().join(format!("m3tis_v4_roundtrip_{}.m3tis", std::process::id()));
        std::fs::write(&path, v4_fixture()).unwrap();
        let catalog = PackCatalog::open(&path).unwrap();
        assert_eq!(catalog.version, PackVersion::V4Mxfp4);
        assert_eq!((catalog.layers, catalog.experts_per_layer), (2, 2));
        assert_eq!(catalog.max_strides, [SECTOR_BYTES; 3]);
        assert_eq!(catalog.total_experts(), 4);
        let mut f = File::open(&path).unwrap();
        for (key, entry) in catalog.entries.iter().enumerate() {
            assert_eq!(
                (entry.key, entry.layer, entry.expert),
                (key, (key / 2) as u16, (key % 2) as u16)
            );
            assert_eq!(entry.zipf_rank, 3 - key as u32);
            assert!(entry.is_contiguous());
            for (p, span) in entry.components.iter().enumerate() {
                assert_eq!(
                    span.offset,
                    (1 + key as u64 * 3 + p as u64) * SECTOR_BYTES as u64
                );
                assert_eq!((span.len, span.aligned_len, span.k2), (3, SECTOR_BYTES, 8));
                let mut data = [0; 3];
                f.seek(SeekFrom::Start(span.offset)).unwrap();
                f.read_exact(&mut data).unwrap();
                assert_eq!(data, [key as u8, p as u8, 0x7f]);
            }
        }
        let err = PackCatalog::open_exl3(&path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("native MXFP4"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn roundtrip_v5_mxfp8_pruned() {
        let path = std::env::temp_dir().join(format!("m3tis_v5_{}.m3tis", std::process::id()));
        let dst = path.with_extension("pruned");
        let mut bytes = v4_fixture();
        bytes[..8].copy_from_slice(MAGIC_V5);
        std::fs::write(&path, &bytes).unwrap();
        assert!(PackCatalog::open(&path).is_err());
        for rec in bytes[13 * SECTOR_BYTES..].chunks_exact_mut(64).take(4) {
            rec[52..55].fill(16);
        }
        std::fs::write(&path, bytes).unwrap();
        assert!(PackCatalog::open_exl3(&path).is_err());
        PackCatalog::write_pruned_copy(&path, &dst, &[true, false, false, true], None).unwrap();
        let cat = PackCatalog::open(&dst).unwrap();
        assert_eq!(cat.version, PackVersion::V5Mxfp8);
        assert_eq!(cat.live_mask_u8(), [1, 0, 0, 1]);
        assert_eq!(cat.entries[3].components[2].k2, 16);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(dst).unwrap();
    }

    #[test]
    fn rejects_malformed_v4() {
        let path =
            std::env::temp_dir().join(format!("m3tis_v4_malformed_{}.m3tis", std::process::id()));
        let toc = 13 * SECTOR_BYTES;
        for (offset, value) in [
            (16, (toc as u64 + 1).to_le_bytes().to_vec()), // unaligned TOC
            (16, u64::MAX.to_le_bytes().to_vec()),         // overflow in TOC end
            (32, 4095u64.to_le_bytes().to_vec()),          // unaligned max stride
            (toc, 0u64.to_le_bytes().to_vec()),            // overlaps header
            (toc, 4097u64.to_le_bytes().to_vec()),         // unaligned component
            (toc, (toc as u64).to_le_bytes().to_vec()),    // overlaps TOC
            (toc, (u64::MAX - 4095).to_le_bytes().to_vec()), // overflow in component end
            (toc + 24, 4097u32.to_le_bytes().to_vec()),    // payload exceeds stride
            (toc + 52, vec![6]),                           // width must be eight half bits
        ] {
            let mut bytes = v4_fixture();
            bytes[offset..offset + value.len()].copy_from_slice(&value);
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(
                PackCatalog::open(&path).unwrap_err().kind(),
                io::ErrorKind::InvalidData,
                "mutated byte {offset}"
            );
        }
        std::fs::write(&path, &v4_fixture()[..toc + 63]).unwrap();
        assert_eq!(
            PackCatalog::open(&path).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn pruned_v4_and_v2_roundtrip_and_rejects_malformed_tombstones() {
        let pid = std::process::id();
        let src_v4 = std::env::temp_dir().join(format!("m3tis_v4_src_{pid}.m3tis"));
        let dst_v4 = std::env::temp_dir().join(format!("m3tis_v4_pruned_{pid}.m3tis"));
        std::fs::write(&src_v4, v4_fixture()).unwrap();

        // Keep expert 0 in layer 0 and expert 3 (local 1) in layer 1; prune keys 1 and 2.
        let pruned = PackCatalog::write_pruned_copy(
            &src_v4,
            &dst_v4,
            &[true, false, false, true],
            Some(&[0, 3, 2, 1]),
        )
        .unwrap();
        assert_eq!(pruned.version, PackVersion::V4Mxfp4);
        assert!(pruned.has_pruned());
        let prov = pruned.pruned_provenance.expect("pruned provenance recorded");
        assert_eq!(prov.src_file_bytes, std::fs::metadata(&src_v4).unwrap().len());
        assert_eq!(prov.sample_stride, 256);
        assert_eq!(prov.sample_bytes, 4096);
        assert_eq!(pruned.total_experts(), 4);
        assert_eq!(pruned.live_experts(), 2);
        assert_eq!(pruned.layer_live_count(0), 1);
        assert_eq!(pruned.layer_live_count(1), 1);
        assert_eq!(pruned.live_mask_u8(), vec![1, 0, 0, 1]);
        assert_ne!(pruned.pruned_mask_hash(), 0);
        assert!(pruned.file_bytes < std::fs::metadata(&src_v4).unwrap().len());
        assert!(pruned.entries[1].is_pruned());
        assert!(pruned.entries[2].is_pruned());
        assert!(!pruned.entries[0].is_pruned());
        assert!(!pruned.entries[3].is_pruned());

        // Verify surviving expert bytes match original verbatim.
        let mut f = File::open(&dst_v4).unwrap();
        for key in [0usize, 3] {
            for p in 0..3 {
                let mut data = [0u8; 3];
                f.seek(SeekFrom::Start(pruned.entries[key].components[p].offset))
                    .unwrap();
                f.read_exact(&mut data).unwrap();
                assert_eq!(data, [key as u8, p as u8, 0x7f]);
            }
        }

        // S7: aliasing source path or symlink must fail WITHOUT truncating source.
        let src_len_before = std::fs::metadata(&src_v4).unwrap().len();
        assert_eq!(
            PackCatalog::write_pruned_copy(&src_v4, &src_v4, &[true, false, false, true], None)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        #[cfg(unix)]
        {
            let link = std::env::temp_dir().join(format!("m3tis_v4_link_{pid}.m3tis"));
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&src_v4, &link).unwrap();
            assert_eq!(
                PackCatalog::write_pruned_copy(&src_v4, &link, &[true, false, false, true], None)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            let _ = std::fs::remove_file(&link);
        }
        // S7: parent-traversal through an initially absent directory (`new_dir/../src`) must also be rejected!
        let new_sub = std::env::temp_dir().join(format!("m3tis_v4_newsub_{pid}"));
        let _ = std::fs::remove_dir_all(&new_sub);
        let traversal = new_sub.join("..").join(src_v4.file_name().unwrap());
        assert_eq!(
            PackCatalog::write_pruned_copy(&src_v4, &traversal, &[true, false, false, true], None)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        let _ = std::fs::remove_dir_all(&new_sub);
        assert_eq!(std::fs::metadata(&src_v4).unwrap().len(), src_len_before);

        // Pruning an entire layer must fail.
        assert!(PackCatalog::write_pruned_copy(&src_v4, &dst_v4, &[false, false, true, true], None).is_err());

        // Clearing PACK_FLAG_HAS_PRUNED while tombstones exist must fail.
        let mut raw = std::fs::read(&dst_v4).unwrap();
        raw[56..60].copy_from_slice(&0u32.to_le_bytes());
        std::fs::write(&dst_v4, &raw).unwrap();
        assert!(PackCatalog::open(&dst_v4).is_err());

        // Provenance flag without HAS_PRUNED must fail.
        raw[56..60].copy_from_slice(&PACK_FLAG_PRUNED_PROVENANCE.to_le_bytes());
        std::fs::write(&dst_v4, &raw).unwrap();
        assert!(PackCatalog::open(&dst_v4).is_err());

        // Unknown header flag bit must fail.
        raw[56..60].copy_from_slice(&(PACK_FLAG_HAS_PRUNED | (1 << 2)).to_le_bytes());
        std::fs::write(&dst_v4, &raw).unwrap();
        assert!(PackCatalog::open(&dst_v4).is_err());

        // Partial tombstone (1 of 3 components zeroed) must fail.
        raw[56..60].copy_from_slice(&PACK_FLAG_HAS_PRUNED.to_le_bytes());
        let toc_off = read_u64_le(&raw, 16) as usize;
        raw[toc_off..toc_off + 8].copy_from_slice(&0u64.to_le_bytes());
        raw[toc_off + 24..toc_off + 28].copy_from_slice(&0u32.to_le_bytes());
        raw[toc_off + 36..toc_off + 40].copy_from_slice(&0u32.to_le_bytes());
        raw[toc_off + 52] = 0;
        std::fs::write(&dst_v4, &raw).unwrap();
        assert!(PackCatalog::open(&dst_v4).is_err());

        let _ = std::fs::remove_file(&src_v4);
        let _ = std::fs::remove_file(&dst_v4);
    }
}
