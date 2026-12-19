//! `.m3tis` 4K-aligned contiguous expert container format (v1 through v4).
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

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub mod ark_gdn;
pub mod chat;
pub mod exl3_ref;
pub mod image;
pub mod json;
pub mod lora;
pub mod moe_guardrail;
pub mod safetensors;
pub mod tokenizer;
mod zero_kernels;

pub const SECTOR_BYTES: usize = 4096;
pub const MAGIC_V1: &[u8; 8] = b"M3TISPK1";
pub const MAGIC_V2: &[u8; 8] = b"M3TISPK2";
pub const MAGIC_V3: &[u8; 8] = b"M3TISPK3";
pub const MAGIC_V4: &[u8; 8] = b"M3TISPK4";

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
}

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
        let c = &self.components;
        c[0].offset + c[0].aligned_len as u64 == c[1].offset
            && c[1].offset + c[1].aligned_len as u64 == c[2].offset
    }
}

/// Parsed `.m3tis` container index kept in host memory (tiny: ~576 KiB for 12,096 experts).
#[derive(Debug, Clone)]
pub struct PackCatalog {
    pub version: PackVersion,
    pub layers: usize,
    pub experts_per_layer: usize,
    /// Maximum 4K-aligned component stride across all experts (slab slot stride in RAM & VRAM).
    pub max_strides: [usize; 3],
    pub file_bytes: u64,
    pub entries: Vec<ExpertEntry>,
}

impl PackCatalog {
    #[inline]
    pub fn total_experts(&self) -> usize {
        self.entries.len()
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
        } else if &hdr[0..8] == MAGIC_V4 {
            Self::parse_indexed(&mut f, &hdr, file_bytes, PackVersion::V4Mxfp4)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unrecognized .m3tis magic (expected M3TISPK1, M3TISPK2, M3TISPK3 or M3TISPK4)",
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
        if self.version == PackVersion::V4Mxfp4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "M3TISPK4 contains native MXFP4 experts. This loader requires an EXL3 pack.",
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
    ///   in the layer-major record order. Widths use whole bits for v2 and half bits for v3 and v4.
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
        let total = layers
            .checked_mul(experts_per_layer)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expert count overflow"))?;
        const REC_BYTES: usize = 64;
        let invalid_toc =
            || io::Error::new(io::ErrorKind::InvalidData, "invalid indexed TOC bounds");
        let toc_end = toc_offset.checked_add(toc_bytes).ok_or_else(invalid_toc)?;
        let mxfp4 = version == PackVersion::V4Mxfp4;
        if total == 0
            || total.checked_mul(REC_BYTES).map(|n| n as u64) != Some(toc_bytes)
            || toc_end > file_bytes
            || (mxfp4 && (toc_offset < SECTOR_BYTES as u64 || !is_4k_aligned(toc_offset)))
        {
            return Err(invalid_toc());
        }
        if mxfp4
            && (layers > u16::MAX as usize + 1
                || experts_per_layer > u16::MAX as usize + 1
                || max_strides
                    .iter()
                    .any(|&s| s > u32::MAX as usize || !is_4k_aligned(s as u64)))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid MXFP4 geometry or strides",
            ));
        }
        f.seek(SeekFrom::Start(toc_offset))?;
        let mut toc = vec![0u8; toc_bytes as usize];
        f.read_exact(&mut toc)?;
        let mut entries = Vec::with_capacity(total);
        for key in 0..total {
            let rec = &toc[key * REC_BYTES..(key + 1) * REC_BYTES];
            let mut comps = [ComponentSpan {
                offset: 0,
                len: 0,
                aligned_len: 0,
                k2: 0,
            }; 3];
            for p in 0..3 {
                let offset = read_u64_le(rec, p * 8);
                let len = read_u32_le(rec, 24 + p * 4) as usize;
                let aligned_len = read_u32_le(rec, 36 + p * 4) as usize;
                let width = rec[52 + p];
                let k2 = if version == PackVersion::V2MixedZipf {
                    width.saturating_mul(2)
                } else {
                    width
                };
                let end = offset.saturating_add(aligned_len as u64);
                if !(2..=16).contains(&k2) || !is_4k_aligned(offset)
                    || !is_4k_aligned(aligned_len as u64)
                    || len == 0
                    || len > aligned_len
                    || aligned_len > max_strides[p]
                    || end > file_bytes
                    || (mxfp4
                        && (k2 != 8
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
            let zipf_rank = read_u32_le(rec, 48);
            entries.push(ExpertEntry {
                key,
                layer: (key / experts_per_layer) as u16,
                expert: (key % experts_per_layer) as u16,
                zipf_rank,
                components: comps,
            });
        }
        Ok(Self {
            version,
            layers,
            experts_per_layer,
            max_strides,
            file_bytes,
            entries,
        })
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
}
