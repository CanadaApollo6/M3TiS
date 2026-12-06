//! Zero-dependency Fast Pre-Packed NVMe Dense Weight Cache (`M3TISWGT` v1) for all M3TiS engines.
//!
//! Persists GPU-packed dense weights (`Q4`, `Q3`, `BF16`, `EXL3`, norms, biases, and row-stacked
//! projections, including fused PEFT LoRA deltas) in a single sequential binary file per
//! `(arch, checkpoint_metadata, lora_metadata, quant_options)` fingerprint.
//!
//! Warm startups stream packed buffers straight from NVMe through double-buffered pinned host RAM
//! (`2 x 32 MiB`) via overlapping `htod_async` DMA directly into VRAM, skipping EXL3 dequant,
//! LoRA fusion, Q4/Q3 packing, and row-stacking copies.
//!
//! Safety guarantees:
//! - Reuses `fs_private` (`0700` owner-only dir, `dir_fd`-pinned `openat`/`unlinkat`/`renameat`,
//!   `O_NOFOLLOW`, `O_NONBLOCK`, `O_PATH` parent traversal, `0600` files, shared `DirLock`).
//! - Whole-file chunk-invariant 64-bit integrity digest over header + every payload byte + TOC.
//! - Stores authenticated `source_content_digest` and `lora_content_digest` so warm weight-cache
//!   loads produce identical `M3TISPFX` v2 disk prefix fingerprints.
//! - Any mismatch, truncation, or corruption unlinks the stale entry and falls back cleanly to cold load.

use crate::fs_private::{
    create_locked_tmp_file_under_dir_lock, is_ascii_digits, is_lower_hex, list_dir_names,
    open_private_dir, openat_nofollow, renameat_name, stat_at_nofollow, try_flock_ex_nb,
    unlinkat_name, validate_regular_private_file, DirLock, O_DIRECT, O_RDONLY, O_RDWR,
};
use crate::prefix_disk::{max_bytes_from_gib, StreamingHasher};
use crate::StagingFence;
use m3tis_cuda::linear::{Q3Weight, Q4Weight};
use m3tis_cuda::{CudaContext, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_format::safetensors::drop_page_cache;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

const MAGIC: [u8; 8] = *b"M3TISWGT";
const VERSION: u32 = 1;
/// Bump whenever packed GPU layout or cached digest semantics change.
pub const WEIGHT_PACK_ABI_VERSION: u32 = 2;
/// Page-aligned header region (`0..80` header, `80..4096` zero pad) so payload streams via `O_DIRECT` at 4 KiB alignment.
const HEADER_BYTES: u64 = 4096;
const MAX_ENTRIES: usize = 65_536;
const MAX_TOC_BYTES: u64 = 64 * 1024 * 1024;
const PINNED_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const UPLOADER_SLOT_BYTES: usize = PINNED_CHUNK_BYTES + 8192;
const LOCK_NAME: &str = ".m3tiswgt.lock";
const LABEL: &str = "weight cache";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WeightEntryKind {
    RawDeviceBuf = 1,
    Q4 = 2,
    Q3 = 3,
    HostBlob = 4,
}

impl WeightEntryKind {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            1 => Ok(Self::RawDeviceBuf),
            2 => Ok(Self::Q4),
            3 => Ok(Self::Q3),
            4 => Ok(Self::HostBlob),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown M3TISWGT entry kind {v}"),
            )),
        }
    }
}

const TOC_ENTRY_FIXED_BYTES: usize = 44;

#[derive(Debug, Clone)]
struct TocEntry {
    key: String,
    kind: WeightEntryKind,
    n: usize,
    k: usize,
    buf0_off: u64,
    buf0_len: u64,
    buf1_off: u64,
    buf1_len: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct WeightCacheHeader {
    pub fingerprint: u64,
    pub source_content_digest: u64,
    pub lora_content_digest: u64,
    pub toc_offset: u64,
    pub toc_bytes: u64,
    pub num_entries: u32,
    pub flags: u32,
    pub whole_digest: u64,
}

fn encode_header(h: &WeightCacheHeader) -> [u8; 80] {
    let mut b = [0u8; 80];
    b[0..8].copy_from_slice(&MAGIC);
    b[8..12].copy_from_slice(&VERSION.to_le_bytes());
    b[12..16].copy_from_slice(&WEIGHT_PACK_ABI_VERSION.to_le_bytes());
    b[16..24].copy_from_slice(&h.fingerprint.to_le_bytes());
    b[24..32].copy_from_slice(&h.source_content_digest.to_le_bytes());
    b[32..40].copy_from_slice(&h.lora_content_digest.to_le_bytes());
    b[40..48].copy_from_slice(&h.toc_offset.to_le_bytes());
    b[48..56].copy_from_slice(&h.toc_bytes.to_le_bytes());
    b[56..60].copy_from_slice(&h.num_entries.to_le_bytes());
    b[60..64].copy_from_slice(&h.flags.to_le_bytes());
    b[64..72].copy_from_slice(&h.whole_digest.to_le_bytes());
    b
}

fn decode_header(b: &[u8; 80]) -> io::Result<WeightCacheHeader> {
    if b[0..8] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad M3TISWGT magic"));
    }
    let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let abi = u32::from_le_bytes(b[12..16].try_into().unwrap());
    if ver != VERSION || abi != WEIGHT_PACK_ABI_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("incompatible M3TISWGT version={ver} abi={abi}"),
        ));
    }
    Ok(WeightCacheHeader {
        fingerprint: u64::from_le_bytes(b[16..24].try_into().unwrap()),
        source_content_digest: u64::from_le_bytes(b[24..32].try_into().unwrap()),
        lora_content_digest: u64::from_le_bytes(b[32..40].try_into().unwrap()),
        toc_offset: u64::from_le_bytes(b[40..48].try_into().unwrap()),
        toc_bytes: u64::from_le_bytes(b[48..56].try_into().unwrap()),
        num_entries: u32::from_le_bytes(b[56..60].try_into().unwrap()),
        flags: u32::from_le_bytes(b[60..64].try_into().unwrap()),
        whole_digest: u64::from_le_bytes(b[64..72].try_into().unwrap()),
    })
}

fn encode_toc(entries: &[TocEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(entries.len() * 80);
    for e in entries {
        let kb = e.key.as_bytes();
        out.extend_from_slice(&(kb.len() as u32).to_le_bytes());
        out.extend_from_slice(kb);
        out.push(e.kind as u8);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(e.n as u32).to_le_bytes());
        out.extend_from_slice(&(e.k as u32).to_le_bytes());
        out.extend_from_slice(&e.buf0_off.to_le_bytes());
        out.extend_from_slice(&e.buf0_len.to_le_bytes());
        out.extend_from_slice(&e.buf1_off.to_le_bytes());
        out.extend_from_slice(&e.buf1_len.to_le_bytes());
    }
    out
}

fn decode_toc(raw: &[u8], expected_count: usize, toc_offset: u64) -> io::Result<Vec<TocEntry>> {
    if expected_count > MAX_ENTRIES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("M3TISWGT entry count {expected_count} exceeds limit"),
        ));
    }
    let mut out = Vec::with_capacity(expected_count);
    let mut p = 0usize;
    let mut expected_cursor = HEADER_BYTES;
    for _ in 0..expected_count {
        if p + 4 > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated M3TISWGT TOC key len"));
        }
        let klen = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        if klen == 0 || klen > 512 || p + klen + TOC_ENTRY_FIXED_BYTES > raw.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid M3TISWGT TOC entry"));
        }
        let key = std::str::from_utf8(&raw[p..p + klen])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 M3TISWGT TOC key"))?
            .to_owned();
        p += klen;
        let kind = WeightEntryKind::from_u8(raw[p])?;
        let n = u32::from_le_bytes(raw[p + 4..p + 8].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(raw[p + 8..p + 12].try_into().unwrap()) as usize;
        let buf0_off = u64::from_le_bytes(raw[p + 12..p + 20].try_into().unwrap());
        let buf0_len = u64::from_le_bytes(raw[p + 20..p + 28].try_into().unwrap());
        let buf1_off = u64::from_le_bytes(raw[p + 28..p + 36].try_into().unwrap());
        let buf1_len = u64::from_le_bytes(raw[p + 36..p + 44].try_into().unwrap());
        p += TOC_ENTRY_FIXED_BYTES;

        if buf0_len == 0 || (matches!(kind, WeightEntryKind::Q4 | WeightEntryKind::Q3) && buf1_len == 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("zero-length buffer in M3TISWGT TOC entry '{key}'"),
            ));
        }

        // Enforce strict sequential contiguous payload layout so every byte in [HEADER_BYTES..toc_offset)
        // is verified exactly once without gaps, overlaps, or out-of-bounds seeks.
        for (off, len) in [(buf0_off, buf0_len), (buf1_off, buf1_len)] {
            if len > 0 {
                if off != expected_cursor {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("non-contiguous M3TISWGT payload offset {off} != {expected_cursor} for {key}"),
                    ));
                }
                expected_cursor = expected_cursor
                    .checked_add(len)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "M3TISWGT offset overflow"))?;
            }
        }
        out.push(TocEntry {
            key,
            kind,
            n,
            k,
            buf0_off,
            buf0_len,
            buf1_off,
            buf1_len,
        });
    }
    if p != raw.len() || expected_cursor != toc_offset {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("M3TISWGT TOC/payload boundary mismatch (cursor={expected_cursor} toc={toc_offset})"),
        ));
    }
    Ok(out)
}

fn valid_arch_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 32
        && tag.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn cache_filename(arch_tag: &str, fingerprint: u64) -> io::Result<String> {
    if !valid_arch_tag(arch_tag) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid weight cache arch tag: {arch_tag:?}"),
        ));
    }
    Ok(format!("wgt_v1_{arch_tag}_{fingerprint:016x}.m3tiswgt"))
}

fn is_weight_cache_filename(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("wgt_v1_").and_then(|s| s.strip_suffix(".m3tiswgt")) else {
        return false;
    };
    let Some((arch, fp_hex)) = rest.rsplit_once('_') else {
        return false;
    };
    valid_arch_tag(arch) && is_lower_hex(fp_hex, 16)
}

fn is_weight_staging_tmp_filename(name: &str) -> bool {
    let Some((base, suffix)) = name.split_once(".m3tiswgt.tmp.") else {
        return false;
    };
    if !is_weight_cache_filename(&format!("{base}.m3tiswgt")) {
        return false;
    }
    let mut sp = suffix.split('.');
    let (Some(pid), Some(seq), Some(nonce), None) = (sp.next(), sp.next(), sp.next(), sp.next())
    else {
        return false;
    };
    is_ascii_digits(pid) && is_ascii_digits(seq) && is_lower_hex(nonce, 32)
}

/// Error specifically indicating corrupt, truncated, or schema-mismatched `M3TISWGT` cache data
/// (distinct from transient CUDA errors or source-checkpoint I/O failures, which must NOT delete a healthy cache).
#[derive(Debug)]
pub struct WeightCacheDataError(pub String);

impl std::fmt::Display for WeightCacheDataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for WeightCacheDataError {}

/// Returns `true` ONLY when an error came from corrupt/incompatible `M3TISWGT` cache data.
pub fn is_cache_data_error(err: &(dyn Error + 'static)) -> bool {
    err.is::<WeightCacheDataError>()
}

/// Construct a typed cache-validation error so callers invalidate corrupt cache entries cleanly.
pub fn weight_cache_data_err(msg: impl Into<String>) -> Box<dyn Error> {
    Box::new(WeightCacheDataError(msg.into()))
}

/// Persistent NVMe store for pre-packed GPU dense weights (`M3TISWGT` v1).
pub struct WeightCacheStore {
    dir: PathBuf,
    dir_file: File,
    fingerprint: u64,
    fname: String,
    max_bytes: u64,
}

impl WeightCacheStore {
    /// Open the weight cache directory for `(arch_tag, fingerprint)` under a strict byte quota.
    /// Returns `Ok(None)` when `max_gib <= 0.0` (consistent with `DiskPrefixStore`).
    pub fn open(
        dir: &Path,
        arch_tag: &str,
        fingerprint: u64,
        max_gib: f64,
    ) -> io::Result<Option<Self>> {
        let Some(max_bytes) = max_bytes_from_gib(max_gib) else {
            return Ok(None);
        };
        let dir_file = open_private_dir(dir, LABEL)?;
        let fname = cache_filename(arch_tag, fingerprint)?;
        let store = Self {
            dir: dir.to_path_buf(),
            dir_file,
            fingerprint,
            fname,
            max_bytes,
        };
        store.reclaim_and_enforce_quota()?;
        Ok(Some(store))
    }

    #[inline]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    #[inline]
    pub fn filename(&self) -> &str {
        &self.fname
    }

    fn reclaim_and_enforce_quota(&self) -> io::Result<()> {
        let _lock = DirLock::acquire_at(self.dir_file.as_raw_fd(), LOCK_NAME, LABEL)?;
        let names = list_dir_names(self.dir_file.as_raw_fd())?;
        let mut fitting: Vec<(String, u64, i64, i64)> = Vec::new();
        let mut total: u64 = 0;
        for name in names {
            if is_weight_staging_tmp_filename(&name) {
                if let Ok(f) = openat_nofollow(self.dir_file.as_raw_fd(), &name, O_RDWR, 0, LABEL) {
                    if validate_regular_private_file(&f, LABEL).is_ok() && try_flock_ex_nb(&f) {
                        let _ = unlinkat_name(self.dir_file.as_raw_fd(), &name);
                    }
                }
            } else if is_weight_cache_filename(&name) {
                let Some(meta) = stat_at_nofollow(self.dir_file.as_raw_fd(), &name)? else {
                    continue;
                };
                if meta.is_file() {
                    let len = meta.len();
                    if len > self.max_bytes {
                        // Evict individually oversized entries before LRU so smaller entries survive.
                        match unlinkat_name(self.dir_file.as_raw_fd(), &name) {
                            Ok(()) => {}
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => return Err(e),
                        }
                    } else {
                        total = total.saturating_add(len);
                        fitting.push((name, len, meta.mtime(), meta.mtime_nsec()));
                    }
                }
            }
        }
        if total > self.max_bytes {
            fitting.sort_by(|a, b| a.2.cmp(&b.2).then(a.3.cmp(&b.3)));
            for (name, len, _, _) in fitting {
                if total <= self.max_bytes {
                    break;
                }
                match unlinkat_name(self.dir_file.as_raw_fd(), &name) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
                total = total.saturating_sub(len);
            }
        }
        Ok(())
    }

    /// Delete the entry for this fingerprint ONLY if it still refers to the same `(dev, ino)`
    /// that failed validation. Callers should keep the failed `WeightCacheReader` (or `File`)
    /// open across this call so the OS cannot recycle its inode number before the check.
    pub fn invalidate_if_same(&self, dev: u64, ino: u64) {
        if let Ok(_lock) = DirLock::acquire_at(self.dir_file.as_raw_fd(), LOCK_NAME, LABEL) {
            if let Ok(f) = openat_nofollow(self.dir_file.as_raw_fd(), &self.fname, O_RDONLY, 0, LABEL) {
                if let Ok(meta) = f.metadata() {
                    if meta.dev() == dev && meta.ino() == ino {
                        let _ = unlinkat_name(self.dir_file.as_raw_fd(), &self.fname);
                    }
                }
            }
        }
    }

    /// Try to open an existing cached weight file for this fingerprint for streaming GPU load.
    /// Returns `Ok(None)` on cache miss (or after invalidating a corrupt/incompatible/oversized entry).
    pub fn open_reader(
        &self,
        ctx: &Arc<CudaContext>,
    ) -> io::Result<Option<WeightCacheReader>> {
        let file = match openat_nofollow(self.dir_file.as_raw_fd(), &self.fname, O_RDONLY, 0, LABEL) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let meta = match validate_regular_private_file(&file, LABEL) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                if let Ok(m) = file.metadata() {
                    self.invalidate_if_same(m.dev(), m.ino());
                }
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let (dev, ino) = (meta.dev(), meta.ino());
        let file_len = meta.len();
        if file_len < HEADER_BYTES {
            self.invalidate_if_same(dev, ino);
            return Ok(None);
        }
        if file_len > self.max_bytes {
            return Ok(None);
        }
        let mut file = file;
        let mut hbuf = [0u8; 80];
        if let Err(e) = file.read_exact(&mut hbuf) {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                self.invalidate_if_same(dev, ino);
                return Ok(None);
            }
            return Err(e);
        }
        let header = match decode_header(&hbuf) {
            Ok(h) => h,
            Err(_) => {
                self.invalidate_if_same(dev, ino);
                return Ok(None);
            }
        };
        if header.fingerprint != self.fingerprint
            || header.toc_offset < HEADER_BYTES
            || header.toc_bytes > MAX_TOC_BYTES
            || header.toc_offset.checked_add(header.toc_bytes) != Some(file_len)
        {
            self.invalidate_if_same(dev, ino);
            return Ok(None);
        }
        file.seek(SeekFrom::Start(header.toc_offset))?;
        let mut toc_raw = vec![0u8; header.toc_bytes as usize];
        if let Err(e) = file.read_exact(&mut toc_raw) {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                self.invalidate_if_same(dev, ino);
                return Ok(None);
            }
            return Err(e);
        }
        let entries = match decode_toc(&toc_raw, header.num_entries as usize, header.toc_offset) {
            Ok(e) => e,
            Err(_) => {
                self.invalidate_if_same(dev, ino);
                return Ok(None);
            }
        };
        file.seek(SeekFrom::Start(HEADER_BYTES))?;
        let mut key_to_idx = HashMap::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            if key_to_idx.insert(e.key.clone(), i).is_some() {
                self.invalidate_if_same(dev, ino);
                return Ok(None);
            }
        }
        let direct_file = openat_nofollow(
            self.dir_file.as_raw_fd(),
            &self.fname,
            O_RDONLY | O_DIRECT,
            0,
            LABEL,
        )
        .ok()
        .filter(|df| {
            df.metadata().ok().is_some_and(|dm| {
                dm.dev() == dev && dm.ino() == ino && dm.is_file()
            })
        });

        let payload_hasher = StreamingHasher::new();

        let pinned = [
            ctx.alloc_pinned(PINNED_CHUNK_BYTES).map_err(|e| io::Error::other(e.to_string()))?,
            ctx.alloc_pinned(PINNED_CHUNK_BYTES).map_err(|e| io::Error::other(e.to_string()))?,
        ];
        let events = [
            ctx.event().map_err(|e| io::Error::other(e.to_string()))?,
            ctx.event().map_err(|e| io::Error::other(e.to_string()))?,
        ];

        Ok(Some(WeightCacheReader {
            file,
            direct_file,
            dev,
            ino,
            header,
            header_pre: hbuf[0..64].try_into().unwrap(),
            toc_raw,
            entries,
            next_idx: 0,
            payload_hasher,
            pinned,
            events,
            fences: [StagingFence::Idle, StagingFence::Idle],
            slot: 1,
            buf_pos: 0,
            buf_len: 0,
            file_pos: HEADER_BYTES,
            payload_rem: header.toc_offset - HEADER_BYTES,
            file_len,
        }))
    }

    /// Begin writing a new atomic `.m3tiswgt` staging file for this fingerprint.
    pub fn begin_writer(
        &self,
        ctx: &Arc<CudaContext>,
    ) -> io::Result<WeightCacheWriter<'_>> {
        if HEADER_BYTES > self.max_bytes {
            return Ok(WeightCacheWriter {
                store: self,
                tmp_name: String::new(),
                writer: None,
                entries: Vec::new(),
                payload_cursor: HEADER_BYTES,
                estimated_toc_bytes: 0,
                required_bytes: HEADER_BYTES,
                exceeded_quota: true,
                payload_hasher: StreamingHasher::new(),
                pinned: None,
                committed: true,
            });
        }
        let (tmp_name, mut file) = {
            let _lock = DirLock::acquire_at(self.dir_file.as_raw_fd(), LOCK_NAME, LABEL)?;
            create_locked_tmp_file_under_dir_lock(self.dir_file.as_raw_fd(), &self.fname, LABEL)?
        };
        let placeholder = [0u8; HEADER_BYTES as usize];
        if let Err(e) = file.write_all(&placeholder) {
            let _ = unlinkat_name(self.dir_file.as_raw_fd(), &tmp_name);
            return Err(e);
        }
        let pinned = match ctx.alloc_pinned(PINNED_CHUNK_BYTES) {
            Ok(p) => p,
            Err(e) => {
                let _ = unlinkat_name(self.dir_file.as_raw_fd(), &tmp_name);
                return Err(io::Error::other(e.to_string()));
            }
        };
        Ok(WeightCacheWriter {
            store: self,
            tmp_name,
            writer: Some(BufWriter::with_capacity(4 * 1024 * 1024, file)),
            entries: Vec::new(),
            payload_cursor: HEADER_BYTES,
            estimated_toc_bytes: 0,
            required_bytes: HEADER_BYTES,
            exceeded_quota: false,
            payload_hasher: StreamingHasher::new(),
            pinned: Some(pinned),
            committed: false,
        })
    }

    fn enforce_quota_and_publish(&self, tmp_name: &str, new_size: u64) -> io::Result<bool> {
        let _lock = DirLock::acquire_at(self.dir_file.as_raw_fd(), LOCK_NAME, LABEL)?;
        if new_size > self.max_bytes {
            let _ = unlinkat_name(self.dir_file.as_raw_fd(), tmp_name);
            return Ok(false);
        }
        let names = list_dir_names(self.dir_file.as_raw_fd())?;
        let mut existing: Vec<(String, u64, i64, i64)> = Vec::new();
        let mut total: u64 = 0;
        for name in names {
            if name == self.fname || !is_weight_cache_filename(&name) {
                continue;
            }
            let Some(meta) = stat_at_nofollow(self.dir_file.as_raw_fd(), &name)? else {
                continue;
            };
            if meta.is_file() {
                let len = meta.len();
                if len > self.max_bytes {
                    match unlinkat_name(self.dir_file.as_raw_fd(), &name) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e),
                    }
                } else {
                    total = total.saturating_add(len);
                    existing.push((name, len, meta.mtime(), meta.mtime_nsec()));
                }
            }
        }
        existing.sort_by(|a, b| a.2.cmp(&b.2).then(a.3.cmp(&b.3)));
        for (name, len, _, _) in existing {
            if total.saturating_add(new_size) <= self.max_bytes {
                break;
            }
            match unlinkat_name(self.dir_file.as_raw_fd(), &name) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
            total = total.saturating_sub(len);
        }
        renameat_name(self.dir_file.as_raw_fd(), tmp_name, &self.fname)?;
        Ok(true)
    }
}

/// Sequential double-buffered `O_DIRECT` pinned-DMA reader for an open `M3TISWGT` v1 file.
pub struct WeightCacheReader {
    file: File,
    direct_file: Option<File>,
    dev: u64,
    ino: u64,
    header: WeightCacheHeader,
    header_pre: [u8; 64],
    toc_raw: Vec<u8>,
    entries: Vec<TocEntry>,
    next_idx: usize,
    payload_hasher: StreamingHasher,
    pinned: [PinnedHostBuf; 2],
    events: [Event; 2],
    fences: [StagingFence; 2],
    slot: usize,
    buf_pos: usize,
    buf_len: usize,
    file_pos: u64,
    payload_rem: u64,
    file_len: u64,
}

impl WeightCacheReader {
    #[inline]
    pub fn header(&self) -> WeightCacheHeader {
        self.header
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    #[inline]
    pub fn file_identity(&self) -> (u64, u64) {
        (self.dev, self.ino)
    }

    fn next_entry(&mut self, expected_key: &str) -> Result<TocEntry, Box<dyn Error>> {
        let Some(ent) = self.entries.get(self.next_idx) else {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT missing expected entry '{expected_key}'"
            ))));
        };
        if ent.key != expected_key {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT key order mismatch at #{}: expected '{expected_key}', got '{}'",
                self.next_idx, ent.key
            ))));
        }
        self.next_idx += 1;
        Ok(ent.clone())
    }

    /// Peek the [`WeightEntryKind`] of the next sequential entry (if its key matches `expected_key`).
    pub fn peek_kind(&self, expected_key: &str) -> Option<WeightEntryKind> {
        self.entries
            .get(self.next_idx)
            .filter(|e| e.key == expected_key)
            .map(|e| e.kind)
    }

    fn refill_chunk(&mut self) -> Result<(), Box<dyn Error>> {
        let want = usize::try_from(self.payload_rem.min(PINNED_CHUNK_BYTES as u64))
            .map_err(|e| WeightCacheDataError(format!("M3TISWGT chunk overflow: {e}")))?;
        if want == 0 {
            return Err(Box::new(WeightCacheDataError(
                "M3TISWGT payload exhausted".to_owned(),
            )));
        }
        let next_slot = self.slot ^ 1;
        self.fences[next_slot].wait_idle(&self.events[next_slot])?;
        let full = self.pinned[next_slot].as_mut_slice();
        let mut used_direct = false;
        if let Some(ref df) = self.direct_file {
            let aligned_want = want.next_multiple_of(4096);
            if aligned_want <= full.len() && (full.as_ptr() as usize) % 4096 == 0 {
                let mut got = 0usize;
                let mut ok = true;
                while got < want {
                    match df.read_at(&mut full[got..aligned_want], self.file_pos + got as u64) {
                        Ok(0) => {
                            return Err(Box::new(WeightCacheDataError(
                                "unexpected EOF during O_DIRECT M3TISWGT read".to_owned(),
                            )));
                        }
                        Ok(n) => got += n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    used_direct = true;
                } else {
                    self.direct_file = None;
                }
            }
        }
        if !used_direct {
            self.file
                .read_exact_at(&mut full[..want], self.file_pos)
                .map_err(|e| -> Box<dyn Error> {
                    if e.kind() == io::ErrorKind::UnexpectedEof {
                        Box::new(WeightCacheDataError(format!(
                            "M3TISWGT payload truncated: {e}"
                        )))
                    } else {
                        Box::new(e)
                    }
                })?;
        }
        self.payload_hasher.update(&full[..want]);
        self.file_pos += want as u64;
        self.payload_rem -= want as u64;
        self.slot = next_slot;
        self.buf_pos = 0;
        self.buf_len = want;
        Ok(())
    }

    fn read_into_device_buf(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        byte_len: u64,
    ) -> Result<DeviceBuf, Box<dyn Error>> {
        if byte_len == 0 {
            return Err(Box::new(WeightCacheDataError(
                "zero-length M3TISWGT device buffer".to_owned(),
            )));
        }
        let len = usize::try_from(byte_len)
            .map_err(|e| WeightCacheDataError(format!("M3TISWGT buffer length overflow: {e}")))?;
        let dst = ctx.alloc_device(len)?;
        let mut off = 0usize;
        while off < len {
            if self.buf_pos == self.buf_len {
                self.refill_chunk()?;
            }
            let s = self.slot;
            let avail = self.buf_len - self.buf_pos;
            let take = (len - off).min(avail);
            let ptr = unsafe { self.pinned[s].as_slice().as_ptr().add(self.buf_pos) };
            let enqueue = unsafe { stream.htod_async(dst.at(off), ptr, take) };
            self.fences[s].record_after_enqueue(stream, &self.events[s], enqueue)?;
            self.buf_pos += take;
            off += take;
        }
        Ok(dst)
    }

    pub fn read_raw_buf(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        expected_key: &str,
        expected_bytes: Option<usize>,
    ) -> Result<DeviceBuf, Box<dyn Error>> {
        let ent = self.next_entry(expected_key)?;
        if ent.kind != WeightEntryKind::RawDeviceBuf || ent.buf1_len != 0 {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' is not RawDeviceBuf"
            ))));
        }
        if let Some(exp) = expected_bytes {
            if ent.buf0_len as usize != exp {
                return Err(Box::new(WeightCacheDataError(format!(
                    "M3TISWGT '{expected_key}' size mismatch: got {}, expected {exp}",
                    ent.buf0_len
                ))));
            }
        }
        self.read_into_device_buf(ctx, stream, ent.buf0_len)
    }

    pub fn read_q4(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        expected_key: &str,
        expect_n: usize,
        expect_k: usize,
    ) -> Result<Q4Weight, Box<dyn Error>> {
        let ent = self.next_entry(expected_key)?;
        if ent.kind != WeightEntryKind::Q4 || ent.n != expect_n || ent.k != expect_k {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' Q4 shape/kind mismatch"
            ))));
        }
        let exp_q = (expect_n * (expect_k / 8) * 4) as u64;
        let exp_s = (expect_n * (expect_k / 64) * 4) as u64;
        if ent.buf0_len != exp_q || ent.buf1_len != exp_s {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' Q4 byte length mismatch"
            ))));
        }
        let qdata = self.read_into_device_buf(ctx, stream, ent.buf0_len)?;
        let scales = self.read_into_device_buf(ctx, stream, ent.buf1_len)?;
        Ok(Q4Weight {
            qdata,
            scales,
            n: expect_n,
            k: expect_k,
        })
    }

    pub fn read_q3(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        expected_key: &str,
        expect_n: usize,
        expect_k: usize,
    ) -> Result<Q3Weight, Box<dyn Error>> {
        let ent = self.next_entry(expected_key)?;
        if ent.kind != WeightEntryKind::Q3 || ent.n != expect_n || ent.k != expect_k {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' Q3 shape/kind mismatch"
            ))));
        }
        let exp_q = (expect_n * (expect_k / 64) * 6 * 4) as u64;
        let exp_s = (expect_n * (expect_k / 64) * 4) as u64;
        if ent.buf0_len != exp_q || ent.buf1_len != exp_s {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' Q3 byte length mismatch"
            ))));
        }
        let qdata = self.read_into_device_buf(ctx, stream, ent.buf0_len)?;
        let scales = self.read_into_device_buf(ctx, stream, ent.buf1_len)?;
        Ok(Q3Weight {
            qdata,
            scales,
            n: expect_n,
            k: expect_k,
        })
    }

    pub fn read_host_bytes(
        &mut self,
        expected_key: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let ent = self.next_entry(expected_key)?;
        if ent.kind != WeightEntryKind::HostBlob || ent.buf1_len != 0 {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' is not HostBlob"
            ))));
        }
        let len = usize::try_from(ent.buf0_len)
            .map_err(|e| WeightCacheDataError(format!("M3TISWGT host blob length overflow: {e}")))?;
        if len == 0 || len > max_bytes {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT host blob '{expected_key}' length {len} out of bounds (1..={max_bytes})"
            ))));
        }
        let mut out = vec![0u8; len];
        let mut off = 0usize;
        while off < len {
            if self.buf_pos == self.buf_len {
                self.refill_chunk()?;
            }
            let s = self.slot;
            let avail = self.buf_len - self.buf_pos;
            let take = (len - off).min(avail);
            out[off..off + take]
                .copy_from_slice(&self.pinned[s].as_slice()[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            off += take;
        }
        Ok(out)
    }

    /// Stream an exact-sized `HostBlob` entry straight into caller-provided memory (e.g., pinned RAM
    /// scale slabs) without intermediate heap allocation.
    pub fn read_host_bytes_into(
        &mut self,
        expected_key: &str,
        dst: &mut [u8],
    ) -> Result<(), Box<dyn Error>> {
        let ent = self.next_entry(expected_key)?;
        if ent.kind != WeightEntryKind::HostBlob || ent.buf1_len != 0 {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT entry '{expected_key}' is not HostBlob"
            ))));
        }
        let len = usize::try_from(ent.buf0_len)
            .map_err(|e| WeightCacheDataError(format!("M3TISWGT host blob length overflow: {e}")))?;
        if len != dst.len() {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT host blob '{expected_key}' length mismatch: got {len}, expected {}",
                dst.len()
            ))));
        }
        let mut off = 0usize;
        while off < len {
            if self.buf_pos == self.buf_len {
                self.refill_chunk()?;
            }
            let s = self.slot;
            let avail = self.buf_len - self.buf_pos;
            let take = (len - off).min(avail);
            dst[off..off + take]
                .copy_from_slice(&self.pinned[s].as_slice()[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            off += take;
        }
        Ok(())
    }

    /// Drain all pending DMA transfers, verify every TOC entry was consumed, verify the whole-file
    /// streaming integrity digest, refresh LRU mtime, and release OS page cache.
    /// Borrows `&mut self` so callers keep the underlying `File` open across `invalidate_if_same`
    /// on failure (preventing inode reuse before invalidation checks `(dev, ino)`).
    pub fn finish_verify(&mut self, stream: &Stream) -> Result<(), Box<dyn Error>> {
        self.fences[0].wait_idle(&self.events[0])?;
        self.fences[1].wait_idle(&self.events[1])?;
        stream.synchronize()?;
        drop_page_cache(&self.file);
        if self.next_idx != self.entries.len() || self.buf_pos != self.buf_len || self.payload_rem != 0 {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT unconsumed trailing entries/bytes (entries_left={}, buf_rem={}, file_rem={})",
                self.entries.len() - self.next_idx,
                self.buf_len - self.buf_pos,
                self.payload_rem
            ))));
        }
        let payload_digest = self.payload_hasher.finish();
        let mut final_h = StreamingHasher::new();
        final_h.update(&self.header_pre);
        final_h.update(&payload_digest.to_le_bytes());
        final_h.update(&self.toc_raw);
        let got = final_h.finish();
        if got != self.header.whole_digest {
            return Err(Box::new(WeightCacheDataError(format!(
                "M3TISWGT integrity digest mismatch (got {got:#018x}, expected {:#018x})",
                self.header.whole_digest
            ))));
        }
        let _ = self.file.set_modified(SystemTime::now());
        Ok(())
    }
}

impl Drop for WeightCacheReader {
    fn drop(&mut self) {
        // Ensure any in-flight htod_async reading `self.pinned` finishes before pinned memory drops.
        let _ = self.fences[0].wait_idle(&self.events[0]);
        let _ = self.fences[1].wait_idle(&self.events[1]);
    }
}

/// Streaming atomic writer for creating an `M3TISWGT` v1 file from GPU-resident packed weights.
pub struct WeightCacheWriter<'a> {
    store: &'a WeightCacheStore,
    tmp_name: String,
    writer: Option<BufWriter<File>>,
    entries: Vec<TocEntry>,
    payload_cursor: u64,
    estimated_toc_bytes: u64,
    required_bytes: u64,
    exceeded_quota: bool,
    payload_hasher: StreamingHasher,
    pinned: Option<PinnedHostBuf>,
    committed: bool,
}

impl WeightCacheWriter<'_> {
    fn reserve_budget(&mut self, key: &str, payload_bytes: u64) -> bool {
        let toc_add = 4u64
            .saturating_add(key.len() as u64)
            .saturating_add(TOC_ENTRY_FIXED_BYTES as u64);
        self.required_bytes = self
            .required_bytes
            .saturating_add(payload_bytes)
            .saturating_add(toc_add);
        if self.exceeded_quota {
            return false;
        }
        let next_toc = self.estimated_toc_bytes.saturating_add(toc_add);
        let next_total = self
            .payload_cursor
            .saturating_add(payload_bytes)
            .saturating_add(next_toc);
        if next_total > self.store.max_bytes {
            self.exceeded_quota = true;
            self.writer.take();
            self.pinned.take();
            if !self.tmp_name.is_empty() {
                let _ = unlinkat_name(self.store.dir_file.as_raw_fd(), &self.tmp_name);
                self.tmp_name.clear();
            }
            self.committed = true;
            return false;
        }
        self.estimated_toc_bytes = next_toc;
        true
    }

    fn write_device_buf(
        &mut self,
        stream: &Stream,
        src: &DeviceBuf,
    ) -> Result<(u64, u64), Box<dyn Error>> {
        let start = self.payload_cursor;
        let len = src.len();
        let w = self.writer.as_mut().ok_or("writer already closed")?;
        let pinned = self.pinned.as_mut().ok_or("writer pinned staging closed")?;
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(PINNED_CHUNK_BYTES);
            let slice = &mut pinned.as_mut_slice()[..chunk];
            unsafe {
                stream.dtoh_async(slice.as_mut_ptr(), src.at(off), chunk)?;
            }
            stream.synchronize()?;
            w.write_all(slice)?;
            self.payload_hasher.update(slice);
            off += chunk;
        }
        self.payload_cursor = self
            .payload_cursor
            .checked_add(len as u64)
            .ok_or("M3TISWGT payload length overflow")?;
        Ok((start, len as u64))
    }

    pub fn write_raw_buf(
        &mut self,
        stream: &Stream,
        key: &str,
        buf: &DeviceBuf,
    ) -> Result<(), Box<dyn Error>> {
        if !self.reserve_budget(key, buf.len() as u64) {
            return Ok(());
        }
        let (off0, len0) = self.write_device_buf(stream, buf)?;
        self.entries.push(TocEntry {
            key: key.to_owned(),
            kind: WeightEntryKind::RawDeviceBuf,
            n: 0,
            k: 0,
            buf0_off: off0,
            buf0_len: len0,
            buf1_off: 0,
            buf1_len: 0,
        });
        Ok(())
    }

    pub fn write_q4(
        &mut self,
        stream: &Stream,
        key: &str,
        w: &Q4Weight,
    ) -> Result<(), Box<dyn Error>> {
        let total = (w.qdata.len() as u64).saturating_add(w.scales.len() as u64);
        if !self.reserve_budget(key, total) {
            return Ok(());
        }
        let (off0, len0) = self.write_device_buf(stream, &w.qdata)?;
        let (off1, len1) = self.write_device_buf(stream, &w.scales)?;
        self.entries.push(TocEntry {
            key: key.to_owned(),
            kind: WeightEntryKind::Q4,
            n: w.n,
            k: w.k,
            buf0_off: off0,
            buf0_len: len0,
            buf1_off: off1,
            buf1_len: len1,
        });
        Ok(())
    }

    pub fn write_q3(
        &mut self,
        stream: &Stream,
        key: &str,
        w: &Q3Weight,
    ) -> Result<(), Box<dyn Error>> {
        let total = (w.qdata.len() as u64).saturating_add(w.scales.len() as u64);
        if !self.reserve_budget(key, total) {
            return Ok(());
        }
        let (off0, len0) = self.write_device_buf(stream, &w.qdata)?;
        let (off1, len1) = self.write_device_buf(stream, &w.scales)?;
        self.entries.push(TocEntry {
            key: key.to_owned(),
            kind: WeightEntryKind::Q3,
            n: w.n,
            k: w.k,
            buf0_off: off0,
            buf0_len: len0,
            buf1_off: off1,
            buf1_len: len1,
        });
        Ok(())
    }

    pub fn write_host_bytes(&mut self, key: &str, data: &[u8]) -> Result<(), Box<dyn Error>> {
        if data.is_empty() {
            return Err("zero-length M3TISWGT host blob".into());
        }
        if !self.reserve_budget(key, data.len() as u64) {
            return Ok(());
        }
        let start = self.payload_cursor;
        let w = self.writer.as_mut().ok_or("writer already closed")?;
        w.write_all(data)?;
        self.payload_hasher.update(data);
        self.payload_cursor = self
            .payload_cursor
            .checked_add(data.len() as u64)
            .ok_or("M3TISWGT payload length overflow")?;
        self.entries.push(TocEntry {
            key: key.to_owned(),
            kind: WeightEntryKind::HostBlob,
            n: 0,
            k: 0,
            buf0_off: start,
            buf0_len: data.len() as u64,
            buf1_off: 0,
            buf1_len: 0,
        });
        Ok(())
    }

    /// Finalize TOC + authenticated header, flush & fsync, enforce quota, and atomically publish.
    /// Returns `Ok((published, total_bytes))`.
    pub fn finish(
        mut self,
        source_content_digest: u64,
        lora_content_digest: u64,
        flags: u32,
    ) -> Result<(bool, u64), Box<dyn Error>> {
        if self.exceeded_quota {
            self.committed = true;
            return Ok((false, self.required_bytes));
        }
        let toc_offset = self.payload_cursor;
        let toc_raw = encode_toc(&self.entries);
        let toc_bytes = toc_raw.len() as u64;
        let total_bytes = toc_offset
            .checked_add(toc_bytes)
            .ok_or("M3TISWGT total size overflow")?;

        let mut header = WeightCacheHeader {
            fingerprint: self.store.fingerprint,
            source_content_digest,
            lora_content_digest,
            toc_offset,
            toc_bytes,
            num_entries: u32::try_from(self.entries.len())?,
            flags,
            whole_digest: 0,
        };
        // Two-stage whole-file digest matches WeightCacheReader::finish_verify identically
        // without re-reading the payload from disk:
        // whole_digest = StreamingHasher(header[0..64] || payload_digest.to_le_bytes() || toc_raw).
        let payload_digest = self.payload_hasher.finish();
        let h_pre = encode_header(&header);
        let mut final_h = StreamingHasher::new();
        final_h.update(&h_pre[0..64]);
        final_h.update(&payload_digest.to_le_bytes());
        final_h.update(&toc_raw);
        header.whole_digest = final_h.finish();

        let mut w = self.writer.take().ok_or("writer already closed")?;
        w.write_all(&toc_raw)?;
        w.flush()?;
        let mut file = w.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&encode_header(&header))?;
        file.sync_all()?;
        drop_page_cache(&file);

        // Hold `file` (and its exclusive staging flock) across publication so a concurrent opener
        // cannot reclaim the completed tmp file before `renameat` publishes it.
        let published = self
            .store
            .enforce_quota_and_publish(&self.tmp_name, total_bytes)?;
        drop(file);
        self.committed = true;
        Ok((published, total_bytes))
    }
}

impl Drop for WeightCacheWriter<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.writer.take();
            if !self.tmp_name.is_empty() {
                let _ = unlinkat_name(self.store.dir_file.as_raw_fd(), &self.tmp_name);
            }
        }
    }
}

/// Reusable 64 MiB pinned host uploader for fast cold safetensors -> VRAM streaming (zero bounce copies).
pub struct PinnedUploader {
    pinned: [PinnedHostBuf; 2],
    events: [Event; 2],
    fences: [StagingFence; 2],
    slot: usize,
}

impl PinnedUploader {
    pub fn new(ctx: &Arc<CudaContext>) -> m3tis_cuda::Result<Self> {
        Ok(Self {
            pinned: [
                ctx.alloc_pinned(UPLOADER_SLOT_BYTES)?,
                ctx.alloc_pinned(UPLOADER_SLOT_BYTES)?,
            ],
            events: [ctx.event()?, ctx.event()?],
            fences: [StagingFence::Idle, StagingFence::Idle],
            slot: 0,
        })
    }

    /// Stream a safetensors tensor straight from NVMe into a newly allocated GPU buffer via
    /// overlapping double-buffered `O_DIRECT` pinned DMA (chunking tensors larger than 32 MiB cleanly
    /// while preserving exact whole-tensor `SafetensorsIndex::content_digest()` parity with `read_vec`).
    pub fn upload_tensor(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        st: &m3tis_format::safetensors::SafetensorsIndex,
        name: &str,
    ) -> Result<DeviceBuf, Box<dyn Error>> {
        let loc = st.get(name)?;
        let total = loc.nbytes;
        let dst = ctx.alloc_device(total)?;
        let mut digest = st.begin_tensor_digest(name, total);
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(PINNED_CHUNK_BYTES);
            let s = self.slot;
            self.fences[s].wait_idle(&self.events[s])?;
            let (head, end) = st.read_tensor_direct_raw(name, off, chunk, self.pinned[s].as_mut_slice())?;
            let slice = &self.pinned[s].as_slice()[head..end];
            digest.update(slice);
            let enqueue = unsafe { stream.htod_async(dst.at(off), slice.as_ptr(), chunk) };
            self.fences[s].record_after_enqueue(stream, &self.events[s], enqueue)?;
            self.slot ^= 1;
            off += chunk;
        }
        st.finish_tensor_digest(digest);
        Ok(dst)
    }

    /// Stream an in-memory host byte slice into a newly allocated GPU buffer via the
    /// double-buffered pinned DMA ring without stalling the stream or retaining a borrow on `data`.
    pub fn upload_bytes(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        data: &[u8],
    ) -> m3tis_cuda::Result<DeviceBuf> {
        let total = data.len();
        let dst = ctx.alloc_device(total)?;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(PINNED_CHUNK_BYTES);
            let s = self.slot;
            self.fences[s].wait_idle(&self.events[s])?;
            let slice = &mut self.pinned[s].as_mut_slice()[..chunk];
            slice.copy_from_slice(&data[off..off + chunk]);
            let enqueue = unsafe { stream.htod_async(dst.at(off), slice.as_ptr(), chunk) };
            self.fences[s].record_after_enqueue(stream, &self.events[s], enqueue)?;
            self.slot ^= 1;
            off += chunk;
        }
        Ok(dst)
    }

    pub fn sync(&mut self, stream: &Stream) -> m3tis_cuda::Result<()> {
        self.fences[0].wait_idle(&self.events[0])?;
        self.fences[1].wait_idle(&self.events[1])?;
        stream.synchronize()
    }
}

impl Drop for PinnedUploader {
    fn drop(&mut self) {
        let _ = self.fences[0].wait_idle(&self.events[0]);
        let _ = self.fences[1].wait_idle(&self.events[1]);
    }
}

/// Compute a 64-bit weight cache fingerprint from arbitrary ordered components.
pub fn compute_weight_fingerprint(parts: &[&[u8]]) -> u64 {
    let mut h = StreamingHasher::new();
    h.update(&MAGIC);
    h.update(&VERSION.to_le_bytes());
    h.update(&WEIGHT_PACK_ABI_VERSION.to_le_bytes());
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn weight_cache_roundtrip_corruption_quota_and_security() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();

        let dir = std::env::temp_dir().join(format!("m3tis_wgt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // 1. Zero cap disables cache cleanly (consistent with DiskPrefixStore).
        let fp = compute_weight_fingerprint(&[b"qwen3_5", b"ckpt-a", b"lora-b", b"q4"]);
        assert!(WeightCacheStore::open(&dir, "qwen3_5", fp, 0.0).unwrap().is_none());

        // 2. Roundtrip Q4 + Q3 + RawDeviceBuf with authenticated source/lora digests.
        let store = WeightCacheStore::open(&dir, "qwen3_5", fp, 1.0)
            .unwrap()
            .expect("positive quota enables cache");
        assert!(store.open_reader(&ctx).unwrap().is_none());

        let raw_h: Vec<u8> = (0..4096u32).flat_map(|v| v.to_le_bytes()).collect();
        let d_raw = ctx.alloc_device(raw_h.len()).unwrap();
        let q4_q = ctx.alloc_device(128 * (256 / 8) * 4).unwrap();
        let q4_s = ctx.alloc_device(128 * (256 / 64) * 4).unwrap();
        let q3_q = ctx.alloc_device(128 * (256 / 64) * 6 * 4).unwrap();
        let q3_s = ctx.alloc_device(128 * (256 / 64) * 4).unwrap();
        let q4_qh: Vec<u8> = (0..q4_q.len()).map(|i| (i.wrapping_mul(37) & 0xff) as u8).collect();
        let q4_sh: Vec<u8> = (0..q4_s.len()).map(|i| (i.wrapping_mul(13) & 0xff) as u8).collect();
        unsafe {
            stream.htod_async(d_raw.ptr(), raw_h.as_ptr(), raw_h.len()).unwrap();
            stream.htod_async(q4_q.ptr(), q4_qh.as_ptr(), q4_qh.len()).unwrap();
            stream.htod_async(q4_s.ptr(), q4_sh.as_ptr(), q4_sh.len()).unwrap();
        }
        stream.synchronize().unwrap();

        let q4_w = Q4Weight { qdata: q4_q, scales: q4_s, n: 128, k: 256 };
        let q3_w = Q3Weight { qdata: q3_q, scales: q3_s, n: 128, k: 256 };

        let mut writer = store.begin_writer(&ctx).unwrap();
        writer.write_raw_buf(&stream, "norm0", &d_raw).unwrap();
        writer.write_q4(&stream, "l0.gate_up", &q4_w).unwrap();
        writer.write_q3(&stream, "l0.down_q3", &q3_w).unwrap();
        let (published, bytes) = writer.finish(0x1111_2222_3333_4444, 0xAAAA_BBBB_CCCC_DDDD, 256).unwrap();
        assert!(published && bytes > HEADER_BYTES);

        // Verify 0700 dir and 0600 file permissions, and backdate mtime to test LRU refresh on hit.
        let dmode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dmode, 0o700);
        let fpath = dir.join(store.filename());
        let fmode = std::fs::metadata(&fpath).unwrap().permissions().mode() & 0o777;
        assert_eq!(fmode, 0o600);
        {
            let f = std::fs::OpenOptions::new().write(true).open(&fpath).unwrap();
            f.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000))
                .unwrap();
        }
        let mtime_before = std::fs::metadata(&fpath).unwrap().mtime();

        // Read back and verify exact byte parity + restored digests + LRU mtime refresh!
        let mut reader = store.open_reader(&ctx).unwrap().expect("weight cache hit");
        let (dev0, ino0) = reader.file_identity();
        assert_eq!(reader.header().source_content_digest, 0x1111_2222_3333_4444);
        assert_eq!(reader.header().lora_content_digest, 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(reader.header().flags, 256);
        let d_raw2 = reader.read_raw_buf(&ctx, &stream, "norm0", Some(raw_h.len())).unwrap();
        let q4_w2 = reader.read_q4(&ctx, &stream, "l0.gate_up", 128, 256).unwrap();
        let _q3_w2 = reader.read_q3(&ctx, &stream, "l0.down_q3", 128, 256).unwrap();
        reader.finish_verify(&stream).unwrap();
        let mtime_after = std::fs::metadata(&fpath).unwrap().mtime();
        assert!(
            mtime_after > mtime_before,
            "verified hit must refresh LRU mtime (before={mtime_before}, after={mtime_after})"
        );

        let mut raw_got = vec![0u8; raw_h.len()];
        let mut q4_qgot = vec![0u8; q4_qh.len()];
        unsafe {
            stream.dtoh_async(raw_got.as_mut_ptr(), d_raw2.ptr(), raw_got.len()).unwrap();
            stream.dtoh_async(q4_qgot.as_mut_ptr(), q4_w2.qdata.ptr(), q4_qgot.len()).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(raw_got, raw_h);
        assert_eq!(q4_qgot, q4_qh);

        // 3. Zero-length TOC entry rejected cleanly during decode_toc (before any GPU alloc).
        let zero_toc = encode_toc(&[TocEntry {
            key: "bad_zero".to_owned(),
            kind: WeightEntryKind::RawDeviceBuf,
            n: 0,
            k: 0,
            buf0_off: HEADER_BYTES,
            buf0_len: 0,
            buf1_off: 0,
            buf1_len: 0,
        }]);
        assert!(decode_toc(&zero_toc, 1, HEADER_BYTES).is_err());

        // 4. Oversized entry rejected incrementally before copying/writing full payload, and
        // lowering cap evicts individually oversized entries before older smaller entries (S15).
        let fp_small = compute_weight_fingerprint(&[b"qwen3_5", b"small_fits"]);
        let store_small = WeightCacheStore::open(&dir, "qwen3_5", fp_small, 1.0)
            .unwrap()
            .unwrap();
        let mut w_small = store_small.begin_writer(&ctx).unwrap();
        w_small.write_raw_buf(&stream, "norm0", &d_raw).unwrap();
        w_small.write_host_bytes("meta_blob", b"replay_v2_payload").unwrap();
        let (pub_small, small_bytes) = w_small.finish(1, 2, 0).unwrap();
        assert!(pub_small);
        {
            let mut rs = store_small.open_reader(&ctx).unwrap().expect("small hit");
            let _ = rs.read_raw_buf(&ctx, &stream, "norm0", Some(raw_h.len())).unwrap();
            let blob = rs.read_host_bytes("meta_blob", 64).unwrap();
            assert_eq!(blob, b"replay_v2_payload");
            rs.finish_verify(&stream).unwrap();
        }
        {
            // Make small_fits older than the larger `store` entry; lowering cap to `small_bytes + 4096`
            // must evict the oversized entry first and keep the older fitting `small_fits` entry!
            let spath = dir.join(store_small.filename());
            let f = std::fs::OpenOptions::new().write(true).open(&spath).unwrap();
            f.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(500_000))
                .unwrap();
            // Even an unreadable (0000) regular cache entry must still be counted under quota and evicted (S3).
            std::fs::set_permissions(&fpath, std::fs::Permissions::from_mode(0o000)).unwrap();
        }
        let mid_cap_gib = (small_bytes as f64 + 4096.0) / ((1u64 << 30) as f64);
        let fp_big = compute_weight_fingerprint(&[b"qwen3_5", b"oversized"]);
        let mid_store = WeightCacheStore::open(&dir, "qwen3_5", fp_big, mid_cap_gib)
            .unwrap()
            .unwrap();
        assert!(store.open_reader(&ctx).unwrap().is_none(), "oversized entry must be evicted");
        assert!(store_small.open_reader(&ctx).unwrap().is_some(), "older fitting entry must survive");

        let tiny_cap_gib = (HEADER_BYTES as f64 + 1024.0) / ((1u64 << 30) as f64);
        let tiny_store = WeightCacheStore::open(&dir, "qwen3_5", fp_big, tiny_cap_gib)
            .unwrap()
            .unwrap();
        assert!(store_small.open_reader(&ctx).unwrap().is_none());
        let mut w_big = tiny_store.begin_writer(&ctx).unwrap();
        w_big.write_raw_buf(&stream, "norm0", &d_raw).unwrap();
        let (pub_big, req_big) = w_big.finish(1, 2, 0).unwrap();
        assert!(!pub_big && req_big > HEADER_BYTES + d_raw.len() as u64);
        let _ = mid_store;

        // 5. Re-publish, check invalidate_if_same ignores mismatched inode, is_cache_data_error distinguishes
        // cache corruption from non-cache IO errors, and verify 1-bit corruption rejection.
        let io_err: Box<dyn Error> = Box::new(io::Error::new(io::ErrorKind::BrokenPipe, "shard io"));
        assert!(!is_cache_data_error(io_err.as_ref()));
        let mut w2 = store.begin_writer(&ctx).unwrap();
        w2.write_raw_buf(&stream, "norm0", &d_raw).unwrap();
        w2.write_q4(&stream, "l0.gate_up", &q4_w).unwrap();
        w2.write_q3(&stream, "l0.down_q3", &q3_w).unwrap();
        let (pub2, _) = w2.finish(1, 2, 0).unwrap();
        assert!(pub2);
        let cur_meta = std::fs::metadata(&fpath).unwrap();
        if (cur_meta.dev(), cur_meta.ino()) != (dev0, ino0) {
            store.invalidate_if_same(dev0, ino0);
            assert!(fpath.exists());
        }
        store.invalidate_if_same(cur_meta.dev(), cur_meta.ino().wrapping_add(1));
        assert!(fpath.exists());

        {
            let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&fpath).unwrap();
            f.seek(SeekFrom::Start(HEADER_BYTES + 123)).unwrap();
            let mut b = [0u8; 1];
            f.read_exact(&mut b).unwrap();
            b[0] ^= 0x01;
            f.seek(SeekFrom::Start(HEADER_BYTES + 123)).unwrap();
            f.write_all(&b).unwrap();
        }
        let mut bad_reader = store.open_reader(&ctx).unwrap().expect("header still intact");
        let (bdev, bino) = bad_reader.file_identity();
        let _ = bad_reader.read_raw_buf(&ctx, &stream, "norm0", Some(raw_h.len())).unwrap();
        let _ = bad_reader.read_q4(&ctx, &stream, "l0.gate_up", 128, 256).unwrap();
        let _ = bad_reader.read_q3(&ctx, &stream, "l0.down_q3", 128, 256).unwrap();
        let verify_err = bad_reader.finish_verify(&stream).expect_err("corrupted payload must fail digest");
        assert!(is_cache_data_error(verify_err.as_ref()));
        // Keep `bad_reader` alive across invalidation so the failed inode cannot be reused!
        store.invalidate_if_same(bdev, bino);
        drop(bad_reader);
        assert!(store.open_reader(&ctx).unwrap().is_none());

        // 6. Symlinked directory must be rejected.
        let link = std::env::temp_dir().join(format!("m3tis_wgt_sym_{}", std::process::id()));
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert!(WeightCacheStore::open(&link, "qwen3_5", fp, 1.0).is_err());
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
