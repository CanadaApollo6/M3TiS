//! Zero-dependency Persistent NVMe Disk Prefix Cache (`M3TISPFX` v2) for all M3TiS engines.
//!
//! Persists committed prompt/turn prefix states across server restarts and CLI invocations across
//! `Glm53` (MLA/KDA/DSA/DFlash2), `Qwen35` (GDN/conv1d/TieredKv/M-RoPE/DFlash/DFlash2/vision), and
//! `Inkling2` (48-visit SWA+Global TieredKv/SConv/DSpark+DFlash2/vision).
//!
//! Safety guarantees:
//! - Atomic write-then-rename (`.tmp.<pid>.<seq>` -> `.m3tispfx`) so crashes never leave partial files.
//! - 64-bit model/pack/quant/LoRA/drafter/KV-layout/vision compatibility fingerprint checked on open & load.
//! - Header-only startup scan (reads `64 + 4*num_tokens + 48*num_vision_spans` bytes/file -> 0 RAM on cold payloads).
//! - Chunk-invariant 64-bit payload integrity digest + exact byte-length check on every reload.
//! - Zero-clone streaming serialization/deserialization through bounded staging buffers and a buffered reader.
//! - Bounded per-fingerprint disk quota with LRU eviction by last-used timestamp.

use crate::fs_private::{
    self, is_ascii_digits, is_lower_hex, list_dir_names, renameat_name, unlinkat_name,
    O_RDONLY, O_RDWR,
};
#[cfg(unix)]
use crate::fs_private::{flock, LOCK_EX, LOCK_NB, LOCK_UN};
use crate::vision::{
    validate_vision_span_keys, vision_prefix_keys_compatible, VisionEmbedSpan, VisionSpanKey,
};
use m3tis_cuda::tiered_kv::TieredKvSnapshot;
use m3tis_format::safetensors::fast_digest_bytes;
use m3tis_format::PackCatalog;
use m3tis_io::{BoundedWriteRing, MAX_WRITE_INFLIGHT, SECTOR_BYTES, WriteOp};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, RawFd};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const PFX_LABEL: &str = "prefix cache";
const PFX_LOCK_NAME: &str = ".m3tispfx.lock";

fn openat_nofollow(dir_fd: RawFd, name: &str, flags: i32, mode: u32) -> io::Result<File> {
    fs_private::openat_nofollow(dir_fd, name, flags, mode, PFX_LABEL)
}

fn open_private_dir(dir: &Path) -> io::Result<File> {
    fs_private::open_private_dir(dir, PFX_LABEL)
}

fn create_locked_tmp_file_under_dir_lock(dir_fd: RawFd, fname: &str) -> io::Result<(String, File)> {
    fs_private::create_locked_tmp_file_under_dir_lock(dir_fd, fname, PFX_LABEL)
}

struct DirLock(#[allow(dead_code)] fs_private::DirLock);

impl DirLock {
    fn acquire_at(dir_fd: RawFd) -> io::Result<Self> {
        fs_private::DirLock::acquire_at(dir_fd, PFX_LOCK_NAME, PFX_LABEL).map(Self)
    }
}

/// Match ONLY our exact staging filename format:
/// `pfx_v2_<engine>_<16hex_fp>_<16hex_kh>_<digits_len>.m3tispfx.tmp.<pid>.<seq>.<32hex_nonce>`
fn is_staging_tmp_filename(name: &str) -> bool {
    let Some((base, suffix)) = name.split_once(".m3tispfx.tmp.") else {
        return false;
    };
    let Some(rest) = base.strip_prefix("pfx_v2_") else {
        return false;
    };
    let mut bp = rest.split('_');
    let (Some(tag), Some(fp_hex), Some(kh_hex), Some(len_dec), None) =
        (bp.next(), bp.next(), bp.next(), bp.next(), bp.next())
    else {
        return false;
    };
    if !matches!(
        tag,
        "glm53" | "qwen35" | "inkling2" | "qwen4exp" | "ernie55" | "mistral5" | "nemotron_h" | "deepseek_v4"
    )
        || !is_lower_hex(fp_hex, 16)
        || !is_lower_hex(kh_hex, 16)
        || !is_ascii_digits(len_dec)
    {
        return false;
    }
    let mut sp = suffix.split('.');
    let (Some(pid), Some(seq), Some(nonce), None) = (sp.next(), sp.next(), sp.next(), sp.next())
    else {
        return false;
    };
    is_ascii_digits(pid) && is_ascii_digits(seq) && is_lower_hex(nonce, 32)
}

const MAGIC: [u8; 8] = *b"M3TISPFX";
const VERSION: u32 = 2;
const HEADER_BYTES: u64 = 64;
const VISION_SPAN_BYTES: u64 = 48;
const MAX_TOKENS: usize = 1_048_576;
const MAX_VISION_SPANS: usize = 4096;
pub const MAX_DISK_BLOB_BYTES: usize = 2 * 1024 * 1024 * 1024;

const FLAG_HAS_LOGITS: u32 = 1 << 0;
const FLAG_HAS_DRAFTER: u32 = 1 << 1;
const FLAG_HAS_TIERED_KV: u32 = 1 << 2;
const FLAG_HAS_VISION: u32 = 1 << 3;
const FLAG_HAS_OP_SEQ_HASH: u32 = 1 << 4;
const OP_SEQ_HASH_BYTES: u64 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DiskEngineKind {
    Glm53 = 1,
    Qwen35 = 2,
    Inkling2 = 3,
    Qwen4Exp = 4,
    Ernie55 = 5,
    Mistral5 = 6,
    NemotronH = 7,
    DeepseekV4 = 8,
}

impl DiskEngineKind {
    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Glm53),
            2 => Some(Self::Qwen35),
            3 => Some(Self::Inkling2),
            4 => Some(Self::Qwen4Exp),
            5 => Some(Self::Ernie55),
            6 => Some(Self::Mistral5),
            7 => Some(Self::NemotronH),
            8 => Some(Self::DeepseekV4),
            _ => None,
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Glm53 => "glm53",
            Self::Qwen35 => "qwen35",
            Self::Inkling2 => "inkling2",
            Self::Qwen4Exp => "qwen4exp",
            Self::Ernie55 => "ernie55",
            Self::Mistral5 => "mistral5",
            Self::NemotronH => "nemotron_h",
            Self::DeepseekV4 => "deepseek_v4",
        }
    }
}

/// Index metadata written in the v2 envelope header + index section before the engine payload.
pub struct DiskPrefixMeta<'a> {
    pub tokens: &'a [i32],
    pub vision_spans: &'a [VisionSpanKey],
    pub pos: usize,
    pub has_logits: bool,
    pub has_drafter: bool,
    pub has_tiered_kv: bool,
}

/// Index metadata returned alongside the decoded payload from [`DiskPrefixStore::load_stream`].
#[derive(Debug)]
pub struct LoadedDiskMeta {
    pub tokens: Vec<i32>,
    pub vision_spans: Vec<VisionSpanKey>,
    pub op_seq_hash: u64,
    pub pos: usize,
    pub has_logits: bool,
    pub has_drafter: bool,
    pub has_tiered_kv: bool,
    pub file_size: u64,
}

struct DiskEntry {
    name: String,
    tokens: Vec<i32>,
    vision_spans: Vec<VisionSpanKey>,
    op_seq_hash: u64,
    pos: usize,
    has_logits: bool,
    has_drafter: bool,
    file_size: u64,
    last_used: u64,
}

/// Chunk-boundary-invariant 64-bit streaming digest (processes 8-byte LE words at >10 GB/s).
#[derive(Clone)]
pub struct StreamingHasher {
    state: u64,
    total_len: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl StreamingHasher {
    pub fn new() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
            total_len: 0,
            tail: [0u8; 8],
            tail_len: 0,
        }
    }

    #[inline]
    fn mix_word(state: u64, w: u64) -> u64 {
        state.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.tail_len > 0 {
            let need = 8 - self.tail_len;
            if data.len() < need {
                self.tail[self.tail_len..self.tail_len + data.len()].copy_from_slice(data);
                self.tail_len += data.len();
                return;
            }
            self.tail[self.tail_len..8].copy_from_slice(&data[..need]);
            self.state = Self::mix_word(self.state, u64::from_le_bytes(self.tail));
            self.tail_len = 0;
            data = &data[need..];
        }
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            self.state = Self::mix_word(self.state, w);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    pub fn finish(&self) -> u64 {
        let mut h = self.state;
        if self.tail_len > 0 {
            let mut pad = [0u8; 8];
            pad[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
            h = Self::mix_word(h, u64::from_le_bytes(pad));
        }
        let mut x = h ^ self.total_len;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

const WRITE_SLOTS: usize = MAX_WRITE_INFLIGHT;
const CHUNK_BYTES: usize = 256 * 1024;

#[repr(align(4096))]
struct StagingChunk([u8; CHUNK_BYTES]);

#[repr(align(4096))]
struct FirstSector([u8; SECTOR_BYTES]);

struct IoUringBoundedWriter<'a> {
    ring: BoundedWriteRing,
    file: BorrowedFd<'a>,
    chunks: Vec<Box<StagingChunk>>,
    first_sector: Option<Box<FirstSector>>,
    slot: usize,
    filled: usize,
    offset: u64,
}

impl<'a> IoUringBoundedWriter<'a> {
    fn new(file: BorrowedFd<'a>, ring: BoundedWriteRing) -> Self {
        // Allocate directly on the heap. Every bit pattern is valid for this byte array.
        let chunks =
            (0..WRITE_SLOTS).map(|_| unsafe { Box::<StagingChunk>::new_zeroed().assume_init() }).collect();
        Self { ring, file, chunks, first_sector: None, slot: 0, filled: 0, offset: 0 }
    }

    fn submit_slot(&mut self, len: usize) -> io::Result<()> {
        debug_assert!(len > 0 && len.is_multiple_of(SECTOR_BYTES));
        debug_assert!(self.offset.is_multiple_of(SECTOR_BYTES as u64));
        let op = WriteOp {
            fd: self.file.as_raw_fd(),
            offset: self.offset,
            src: self.chunks[self.slot].0.as_ptr(),
            len,
            user_data: self.slot as u64,
            fixed_buf_idx: -1,
        };
        unsafe { self.ring.submit_or_drain(op) }
    }

    fn submit_full_sectors(&mut self) -> io::Result<()> {
        let len = self.filled & !(SECTOR_BYTES - 1);
        if len == 0 {
            return Ok(());
        }
        if self.offset == 0 {
            let mut sector = Box::new(FirstSector([0; SECTOR_BYTES]));
            sector.0.copy_from_slice(&self.chunks[self.slot].0[..SECTOR_BYTES]);
            self.first_sector = Some(sector);
        }
        let next = (self.slot + 1) % WRITE_SLOTS;
        let tail = self.filled - len;
        if tail > 0 {
            self.ring.drain_until(next as u64)?;
            let [current, dest] = self.chunks.get_disjoint_mut([self.slot, next]).unwrap();
            dest.0[..tail].copy_from_slice(&current.0[len..self.filled]);
        }
        self.submit_slot(len)?;
        self.offset += len as u64;
        self.filled = tail;
        self.slot = next;
        Ok(())
    }

    fn finish_and_patch_header(
        &mut self,
        file: &File,
        payload_bytes: u64,
        content_digest: u64,
    ) -> io::Result<u64> {
        let total_len = self.offset + self.filled as u64;
        let patch = |bytes: &mut [u8]| {
            bytes[48..56].copy_from_slice(&payload_bytes.to_le_bytes());
            bytes[56..64].copy_from_slice(&content_digest.to_le_bytes());
        };
        if self.filled != 0 {
            self.ring.drain_until(self.slot as u64)?;
            let bytes = &mut self.chunks[self.slot].0;
            if self.offset == 0 {
                patch(bytes);
            }
            let padded = self.filled.next_multiple_of(SECTOR_BYTES);
            bytes[self.filled..padded].fill(0);
            self.submit_slot(padded)?;
        }
        self.ring.flush()?;
        if let Some(sector) = &mut self.first_sector {
            patch(&mut sector.0);
            let op = WriteOp {
                fd: self.file.as_raw_fd(),
                offset: 0,
                src: sector.0.as_ptr(),
                len: SECTOR_BYTES,
                user_data: WRITE_SLOTS as u64,
                fixed_buf_idx: -1,
            };
            unsafe {
                self.ring.submit_or_drain(op)?;
            }
            self.ring.flush()?;
        }
        file.set_len(total_len)?;
        Ok(total_len)
    }
}

impl Write for IoUringBoundedWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.filled == 0 {
            self.ring.drain_until(self.slot as u64)?;
        }
        let n = (CHUNK_BYTES - self.filled).min(buf.len());
        self.chunks[self.slot].0[self.filled..self.filled + n].copy_from_slice(&buf[..n]);
        self.filled += n;
        if self.filled == CHUNK_BYTES {
            self.submit_full_sectors()?;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.submit_full_sectors()?;
        self.ring.flush()
    }
}

impl Drop for IoUringBoundedWriter<'_> {
    fn drop(&mut self) {
        // Serialization can fail or unwind with writes still running.
        if self.ring.flush().is_err() && self.ring.inflight() != 0 {
            // A transport failure prevented CQE confirmation. Retain the allocations
            // the kernel might still read, even after the ring fd is closed.
            std::mem::forget(std::mem::take(&mut self.chunks));
            std::mem::forget(self.first_sector.take());
        }
    }
}

struct HashingCountingWriter<'a> {
    inner: &'a mut dyn Write,
    hasher: StreamingHasher,
    bytes: u64,
}

impl<'a> HashingCountingWriter<'a> {
    fn with_hasher(inner: &'a mut dyn Write, hasher: StreamingHasher) -> Self {
        Self {
            inner,
            hasher,
            bytes: 0,
        }
    }
}

impl Write for HashingCountingWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes = self.bytes.wrapping_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Bounded streaming payload reader exposing exact remaining payload bytes before allocations
/// and incrementally verifying the whole-record integrity digest.
pub struct PayloadReader<'a> {
    inner: &'a mut dyn Read,
    hasher: StreamingHasher,
    remaining: u64,
}

impl<'a> PayloadReader<'a> {
    fn new(inner: &'a mut dyn Read, hasher: StreamingHasher, expected_bytes: u64) -> Self {
        Self {
            inner,
            hasher,
            remaining: expected_bytes,
        }
    }

    /// Number of unread payload bytes remaining in the verified file section.
    #[inline]
    pub fn remaining(&self) -> u64 {
        self.remaining
    }
}

impl Read for PayloadReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 || buf.is_empty() {
            return Ok(0);
        }
        let take = (buf.len() as u64).min(self.remaining) as usize;
        let n = self.inner.read(&mut buf[..take])?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
            self.remaining -= n as u64;
        }
        Ok(n)
    }
}

/// FNV-1a 64-bit hash (deterministic across runs & platforms, zero external deps).
pub fn fnv1a_u64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn hash_tokens(tokens: &[i32]) -> u64 {
    let mut h = StreamingHasher::new();
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.finish()
}

pub fn hash_prefix_key(tokens: &[i32], vision_spans: &[VisionSpanKey]) -> u64 {
    let mut h = StreamingHasher::new();
    h.update(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.update(&(vision_spans.len() as u64).to_le_bytes());
    for sp in vision_spans {
        h.update(&(sp.token_start as u64).to_le_bytes());
        h.update(&(sp.token_len as u64).to_le_bytes());
        h.update(&sp.content_sha256);
    }
    h.finish()
}

/// Prefix filename key incorporating an AKV `op_seq_hash` (`0` preserves exact legacy v2 hashes).
pub fn hash_prefix_key_with_op_hash(
    tokens: &[i32],
    vision_spans: &[VisionSpanKey],
    op_seq_hash: u64,
) -> u64 {
    if op_seq_hash == 0 {
        return hash_prefix_key(tokens, vision_spans);
    }
    let mut h = StreamingHasher::new();
    h.update(b"M3AKVOP1");
    h.update(&op_seq_hash.to_le_bytes());
    h.update(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.update(&(vision_spans.len() as u64).to_le_bytes());
    for sp in vision_spans {
        h.update(&(sp.token_start as u64).to_le_bytes());
        h.update(&(sp.token_len as u64).to_le_bytes());
        h.update(&sp.content_sha256);
    }
    h.finish()
}

/// Convert a `--prefix-cache-max-gib` value into a byte quota (`None` if `<= 0` or non-finite).
pub fn max_bytes_from_gib(gib: f64) -> Option<u64> {
    if !gib.is_finite() || gib <= 0.0 {
        return None;
    }
    let bytes = gib * ((1u64 << 30) as f64);
    if bytes >= u64::MAX as f64 {
        Some(u64::MAX)
    } else {
        Some((bytes as u64).max(1))
    }
}

/// Full-file 64-bit content digest (for small JSON configs / safetensors index files).
pub fn digest_file_full(path: &Path) -> io::Result<u64> {
    let mut f = File::open(path)?;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut buf = vec![0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h = fast_digest_bytes(h, &buf[..n]);
    }
    Ok(h)
}

/// TOCTOU-checked pack identity digest shared by MoE engines (`Glm53`, `Qwen35Moe`).
pub fn digest_pack_identity(
    path: &Path,
    pool_fd: RawFd,
    initial_meta: &fs::Metadata,
    catalog: &PackCatalog,
) -> io::Result<u64> {
    let fd_path = format!("/proc/self/fd/{pool_fd}");
    let same_file = |a: &fs::Metadata, b: &fs::Metadata| {
        a.dev() == b.dev()
            && a.ino() == b.ino()
            && a.len() == b.len()
            && a.mtime() == b.mtime()
            && a.mtime_nsec() == b.mtime_nsec()
            && a.ctime() == b.ctime()
            && a.ctime_nsec() == b.ctime_nsec()
    };
    let pool_meta = fs::metadata(&fd_path)?;
    let mut f = File::open(path)?;
    let meta = f.metadata()?;
    if !same_file(&pool_meta, initial_meta) || !same_file(&meta, initial_meta) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "pack file replaced or modified since expert pool open",
        ));
    }
    let len = meta.len();
    let mut meta_bytes = [0u8; 56];
    meta_bytes[0..8].copy_from_slice(&meta.dev().to_le_bytes());
    meta_bytes[8..16].copy_from_slice(&meta.ino().to_le_bytes());
    meta_bytes[16..24].copy_from_slice(&len.to_le_bytes());
    meta_bytes[24..32].copy_from_slice(&meta.mtime().to_le_bytes());
    meta_bytes[32..40].copy_from_slice(&meta.mtime_nsec().to_le_bytes());
    meta_bytes[40..48].copy_from_slice(&meta.ctime().to_le_bytes());
    meta_bytes[48..56].copy_from_slice(&meta.ctime_nsec().to_le_bytes());
    let mut h = fast_digest_bytes(0x8422_2325_cbf2_9ce4u64, &meta_bytes);
    for entry in &catalog.entries {
        let mut eb = [0u8; 64];
        eb[0..4].copy_from_slice(&(entry.key as u32).to_le_bytes());
        eb[4..8].copy_from_slice(&entry.zipf_rank.to_le_bytes());
        for p in 0..3 {
            eb[8 + p * 16..16 + p * 16].copy_from_slice(&entry.components[p].offset.to_le_bytes());
            eb[16 + p * 16..24 + p * 16]
                .copy_from_slice(&(entry.components[p].len as u64).to_le_bytes());
            eb[56 + p] = if catalog.version == m3tis_format::PackVersion::V3HalfBit {
                entry.components[p].k2
            } else {
                entry.components[p].k2 / 2
            };
        }
        h = fast_digest_bytes(h, &eb);
    }
    const FULL_PACK_DIGEST_LIMIT: u64 = 256 * 1024 * 1024;
    if len <= FULL_PACK_DIGEST_LIMIT {
        let mut buf = vec![0u8; 65536];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h = fast_digest_bytes(h, &buf[..n]);
        }
    } else {
        let mut buf = vec![0u8; 65536];
        f.read_exact(&mut buf)?;
        h = fast_digest_bytes(h, &buf);
        f.seek(SeekFrom::End(-65536))?;
        f.read_exact(&mut buf)?;
        h = fast_digest_bytes(h, &buf);
        let mut page = [0u8; 4096];
        let samples = 64u64;
        let stride = (len - 4096) / samples;
        for i in 1..samples {
            f.seek(SeekFrom::Start(i * stride))?;
            f.read_exact(&mut page)?;
            h = fast_digest_bytes(h, &page);
        }
    }
    let post_meta = f.metadata()?;
    let post_pool_meta = fs::metadata(&fd_path)?;
    if !same_file(&post_meta, initial_meta) || !same_file(&post_pool_meta, initial_meta) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "pack file modified while computing fingerprint",
        ));
    }
    Ok(h)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------- Shared little-endian binary codec helpers ----------

pub fn write_u8<W: Write + ?Sized>(w: &mut W, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}

pub fn read_u8<R: Read + ?Sized>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

pub fn write_u32_le<W: Write + ?Sized>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn read_u32_le<R: Read + ?Sized>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

pub fn write_i32_le<W: Write + ?Sized>(w: &mut W, v: i32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn read_i32_le<R: Read + ?Sized>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

pub fn write_u64_le<W: Write + ?Sized>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn read_u64_le<R: Read + ?Sized>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

pub fn write_i64_le<W: Write + ?Sized>(w: &mut W, v: i64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn read_i64_le<R: Read + ?Sized>(r: &mut R) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

pub fn write_blob<W: Write + ?Sized>(w: &mut W, data: &[u8]) -> io::Result<()> {
    write_u64_le(w, data.len() as u64)?;
    if !data.is_empty() {
        w.write_all(data)?;
    }
    Ok(())
}

pub fn read_blob(r: &mut PayloadReader<'_>, max_len: usize) -> io::Result<Vec<u8>> {
    let len_u64 = read_u64_le(r)?;
    let len = usize::try_from(len_u64).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "disk prefix blob length overflow")
    })?;
    if len > max_len || len_u64 > r.remaining() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "disk prefix blob len {len_u64} exceeds cap {max_len} or remaining {}",
                r.remaining()
            ),
        ));
    }
    let mut buf = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut buf)?;
    }
    Ok(buf)
}

pub fn write_u16_slice<W: Write + ?Sized>(w: &mut W, data: &[u16]) -> io::Result<()> {
    write_u64_le(w, data.len() as u64)?;
    if !data.is_empty() {
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2);
            w.write_all(bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}

pub fn read_u16_vec(r: &mut PayloadReader<'_>, max_elems: usize) -> io::Result<Vec<u16>> {
    let n_u64 = read_u64_le(r)?;
    let n = usize::try_from(n_u64).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "disk prefix u16 length overflow")
    })?;
    let byte_len = n_u64.checked_mul(2).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "disk prefix u16 byte size overflow")
    })?;
    if n > max_elems || byte_len > r.remaining() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "disk prefix u16 len {n} ({byte_len} bytes) exceeds cap {max_elems} or remaining {}",
                r.remaining()
            ),
        ));
    }
    let mut out = vec![0u16; n];
    if n > 0 {
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 2);
            r.read_exact(bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut raw = vec![0u8; n * 2];
            r.read_exact(&mut raw)?;
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = u16::from_le_bytes([ch[0], ch[1]]);
            }
        }
    }
    Ok(out)
}

pub fn write_f32_slice<W: Write + ?Sized>(w: &mut W, data: &[f32]) -> io::Result<()> {
    write_u64_le(w, data.len() as u64)?;
    if !data.is_empty() {
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4);
            w.write_all(bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}

pub fn read_f32_vec(r: &mut PayloadReader<'_>, max_elems: usize) -> io::Result<Vec<f32>> {
    let n_u64 = read_u64_le(r)?;
    let n = usize::try_from(n_u64).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "disk prefix f32 length overflow")
    })?;
    let byte_len = n_u64.checked_mul(4).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "disk prefix f32 byte size overflow")
    })?;
    if n > max_elems || byte_len > r.remaining() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "disk prefix f32 len {n} ({byte_len} bytes) exceeds cap {max_elems} or remaining {}",
                r.remaining()
            ),
        ));
    }
    let mut out = vec![0.0f32; n];
    if n > 0 {
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4);
            r.read_exact(bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut raw = vec![0u8; n * 4];
            r.read_exact(&mut raw)?;
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
    }
    Ok(out)
}

const TIERED_SNAP_HAS_REF_BIT: u64 = 1u64 << 63;

/// Serialize one `TieredKvSnapshot` losslessly (preserving WHT-Q4/INT8/KVarN2Nested quantized cold archive).
/// Sets bit 63 of `cold_end` only when `cold_{k,v}_ref` are non-empty, keeping legacy wire bytes bit-identical.
pub fn write_tiered_kv_snapshot<W: Write + ?Sized>(
    w: &mut W,
    kv: &TieredKvSnapshot,
) -> io::Result<()> {
    let has_ref = !kv.cold_k_ref.is_empty() || !kv.cold_v_ref.is_empty();
    let cold_end_u64 = u64::try_from(kv.cold_end).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "tiered KV cold_end overflow")
    })?;
    if cold_end_u64 & TIERED_SNAP_HAS_REF_BIT != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "tiered KV cold_end exceeds 63-bit wire limit",
        ));
    }
    let header = if has_ref {
        cold_end_u64 | TIERED_SNAP_HAS_REF_BIT
    } else {
        cold_end_u64
    };
    write_u64_le(w, header)?;
    write_blob(w, &kv.hot_k)?;
    write_blob(w, &kv.hot_v)?;
    write_blob(w, &kv.sink_k)?;
    write_blob(w, &kv.sink_v)?;
    write_blob(w, &kv.cold_k_q)?;
    write_blob(w, &kv.cold_k_s)?;
    write_blob(w, &kv.cold_v_q)?;
    write_blob(w, &kv.cold_v_s)?;
    if has_ref {
        write_blob(w, &kv.cold_k_ref)?;
        write_blob(w, &kv.cold_v_ref)?;
    }
    Ok(())
}

/// Deserialize one `TieredKvSnapshot` with explicit byte-length and remaining-bytes checks.
pub fn read_tiered_kv_snapshot(r: &mut PayloadReader<'_>) -> io::Result<TieredKvSnapshot> {
    let raw_header = read_u64_le(r)?;
    let has_ref = (raw_header & TIERED_SNAP_HAS_REF_BIT) != 0;
    let cold_end = usize::try_from(raw_header & !TIERED_SNAP_HAS_REF_BIT).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "tiered KV cold_end overflow")
    })?;
    let hot_k = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let hot_v = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let sink_k = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let sink_v = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let cold_k_q = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let cold_k_s = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let cold_v_q = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let cold_v_s = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let (cold_k_ref, cold_v_ref) = if has_ref {
        (
            read_blob(r, MAX_DISK_BLOB_BYTES)?,
            read_blob(r, MAX_DISK_BLOB_BYTES)?,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(TieredKvSnapshot {
        cold_end,
        hot_k,
        hot_v,
        sink_k,
        sink_v,
        cold_k_q,
        cold_k_s,
        cold_v_q,
        cold_v_s,
        cold_k_ref,
        cold_v_ref,
    })
}

// ---------- Envelope v2 header + index section ----------

struct ParsedEnvelope {
    engine_kind: DiskEngineKind,
    flags: u32,
    num_vision_spans: usize,
    fingerprint: u64,
    pos: usize,
    num_tokens: usize,
    payload_bytes: u64,
    content_digest: u64,
    header_prefix: [u8; 48],
}

fn read_envelope<R: Read>(r: &mut R) -> io::Result<ParsedEnvelope> {
    let mut raw = [0u8; 64];
    r.read_exact(&mut raw)?;
    if raw[0..8] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad M3TISPFX magic"));
    }
    let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported M3TISPFX version {version}"),
        ));
    }
    let kind_raw = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let engine_kind = DiskEngineKind::from_u32(kind_raw).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown M3TISPFX engine kind {kind_raw}"),
        )
    })?;
    let flags = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let num_vision_spans = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
    let fingerprint = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    let pos = usize::try_from(u64::from_le_bytes(raw[32..40].try_into().unwrap())).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "M3TISPFX pos overflow")
    })?;
    let num_tokens =
        usize::try_from(u64::from_le_bytes(raw[40..48].try_into().unwrap())).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "M3TISPFX num_tokens overflow")
        })?;
    let payload_bytes = u64::from_le_bytes(raw[48..56].try_into().unwrap());
    let content_digest = u64::from_le_bytes(raw[56..64].try_into().unwrap());
    let mut header_prefix = [0u8; 48];
    header_prefix.copy_from_slice(&raw[0..48]);
    Ok(ParsedEnvelope {
        engine_kind,
        flags,
        num_vision_spans,
        fingerprint,
        pos,
        num_tokens,
        payload_bytes,
        content_digest,
        header_prefix,
    })
}

fn expected_file_size(
    num_tokens: usize,
    num_vision_spans: usize,
    has_op_seq_hash: bool,
    payload_bytes: u64,
) -> Option<u64> {
    let tok_bytes = (num_tokens as u64).checked_mul(4)?;
    let vis_bytes = (num_vision_spans as u64).checked_mul(VISION_SPAN_BYTES)?;
    let op_bytes = if has_op_seq_hash { OP_SEQ_HASH_BYTES } else { 0 };
    HEADER_BYTES
        .checked_add(tok_bytes)?
        .checked_add(vis_bytes)?
        .checked_add(op_bytes)?
        .checked_add(payload_bytes)
}

fn read_op_seq_hash<R: Read>(
    r: &mut R,
    has_op_seq_hash: bool,
    mut hasher: Option<&mut StreamingHasher>,
) -> io::Result<u64> {
    if !has_op_seq_hash {
        return Ok(0);
    }
    let mut raw = [0u8; OP_SEQ_HASH_BYTES as usize];
    r.read_exact(&mut raw)?;
    if let Some(ref mut h) = hasher {
        h.update(&raw);
    }
    let op_hash = u64::from_le_bytes(raw);
    if op_hash == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt M3TISPFX: FLAG_HAS_OP_SEQ_HASH set with zero op_seq_hash",
        ));
    }
    Ok(op_hash)
}

fn read_tokens<R: Read>(
    r: &mut R,
    n: usize,
    mut hasher: Option<&mut StreamingHasher>,
) -> io::Result<Vec<i32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    if let Some(ref mut h) = hasher {
        h.update(&raw);
    }
    let mut toks = Vec::with_capacity(n);
    for ch in raw.chunks_exact(4) {
        toks.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(toks)
}

fn read_vision_spans<R: Read>(
    r: &mut R,
    n: usize,
    mut hasher: Option<&mut StreamingHasher>,
) -> io::Result<Vec<VisionSpanKey>> {
    let mut out = Vec::with_capacity(n);
    let mut raw = [0u8; VISION_SPAN_BYTES as usize];
    for _ in 0..n {
        r.read_exact(&mut raw)?;
        if let Some(ref mut h) = hasher {
            h.update(&raw);
        }
        let token_start =
            usize::try_from(u64::from_le_bytes(raw[0..8].try_into().unwrap())).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "vision token_start overflow")
            })?;
        let token_len =
            usize::try_from(u64::from_le_bytes(raw[8..16].try_into().unwrap())).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "vision token_len overflow")
            })?;
        let mut content_sha256 = [0u8; 32];
        content_sha256.copy_from_slice(&raw[16..48]);
        out.push(VisionSpanKey {
            token_start,
            token_len,
            content_sha256,
        });
    }
    Ok(out)
}

pub struct DiskPrefixStore {
    dir: PathBuf,
    dir_fd: File,
    engine_kind: DiskEngineKind,
    fingerprint: u64,
    max_bytes: u64,
    total_bytes: u64,
    clock: u64,
    entries: Vec<DiskEntry>,
    pub disk_hits: u64,
    pub disk_saves: u64,
    /// Fully completed background SQEs from successful staging streams.
    pub writeback_ops: u64,
    direct_bounded_writeback: bool,
}

/// Returns `true` when an existing verified on-disk record `(disk_l, disk_d)` should be kept
/// instead of replaced by `(new_l, new_d)`: either it already satisfies all requested capabilities,
/// or replacing it would discard existing cached logits or drafter state.
#[inline]
fn should_keep_existing_record(disk_l: bool, disk_d: bool, new_l: bool, new_d: bool) -> bool {
    let disk_covers_new = (disk_l || !new_l) && (disk_d || !new_d);
    let would_lose_capability = (disk_l && !new_l) || (disk_d && !new_d);
    disk_covers_new || would_lose_capability
}

impl DiskPrefixStore {
    pub fn open(
        dir: PathBuf,
        engine_kind: DiskEngineKind,
        fingerprint: u64,
        max_bytes: u64,
    ) -> io::Result<Self> {
        let dir_fd = open_private_dir(&dir)?;
        let raw_dir_fd = dir_fd.as_raw_fd();
        let _lock = DirLock::acquire_at(raw_dir_fd)?;
        let mut entries = Vec::new();
        let mut total_bytes = 0u64;

        for name in list_dir_names(raw_dir_fd)? {
            if !name.ends_with(".m3tispfx") {
                continue;
            }
            let f = match openat_nofollow(raw_dir_fd, &name, O_RDONLY, 0) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let meta = match f.metadata() {
                Ok(m) if m.is_file() => m,
                _ => continue,
            };
            let file_size = meta.len();
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let mut r = BufReader::new(f);
            let hdr = match read_envelope(&mut r) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if hdr.engine_kind != engine_kind
                || hdr.fingerprint != fingerprint
                || hdr.num_tokens == 0
                || hdr.num_tokens > MAX_TOKENS
                || hdr.pos != hdr.num_tokens
                || hdr.num_vision_spans > MAX_VISION_SPANS
            {
                continue;
            }
            let has_op_seq_hash = (hdr.flags & FLAG_HAS_OP_SEQ_HASH) != 0;
            if expected_file_size(
                hdr.num_tokens,
                hdr.num_vision_spans,
                has_op_seq_hash,
                hdr.payload_bytes,
            ) != Some(file_size)
            {
                continue;
            }
            let tokens = match read_tokens(&mut r, hdr.num_tokens, None) {
                Ok(t) => t,
                Err(_) => continue,
            };
            let vision_spans = match read_vision_spans(&mut r, hdr.num_vision_spans, None) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let op_seq_hash = match read_op_seq_hash(&mut r, has_op_seq_hash, None) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if validate_vision_span_keys(hdr.pos, &vision_spans).is_err() {
                continue;
            }
            total_bytes = total_bytes.saturating_add(file_size);
            entries.push(DiskEntry {
                name,
                tokens,
                vision_spans,
                op_seq_hash,
                pos: hdr.pos,
                has_logits: (hdr.flags & FLAG_HAS_LOGITS) != 0,
                has_drafter: (hdr.flags & FLAG_HAS_DRAFTER) != 0,
                file_size,
                last_used: mtime,
            });
        }

        let clock = entries
            .iter()
            .map(|e| e.last_used)
            .max()
            .unwrap_or(0)
            .max(now_secs());

        let mut store = Self {
            dir,
            dir_fd,
            engine_kind,
            fingerprint,
            max_bytes,
            total_bytes,
            clock,
            entries,
            disk_hits: 0,
            disk_saves: 0,
            writeback_ops: 0,
            direct_bounded_writeback: false,
        };
        store.cleanup_abandoned_tmp_files_locked();
        if store.max_bytes > 0 && store.total_bytes > store.max_bytes {
            store.enforce_quota_locked(None);
        }
        Ok(store)
    }

    pub fn set_direct_bounded_writeback(&mut self, enabled: bool) {
        self.direct_bounded_writeback = enabled;
    }

    pub fn direct_bounded_writeback(&self) -> bool {
        self.direct_bounded_writeback
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn engine_kind(&self) -> DiskEngineKind {
        self.engine_kind
    }

    #[cfg(test)]
    pub(crate) fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Find the longest vision-compatible on-disk prefix matching `prompt` using precomputed
    /// `req_keys` (`VisionSpanKey`) with `pos <= max_pos`. Returns `(entry_idx, matched_len)`.
    pub fn find_best_keys(
        &self,
        prompt: &[i32],
        req_keys: &[VisionSpanKey],
        max_pos: usize,
        allow_exact_with_logits: bool,
    ) -> Option<(usize, usize)> {
        self.find_best_keys_filtered(prompt, req_keys, max_pos, allow_exact_with_logits, false)
    }

    /// Find the longest vision-compatible on-disk prefix matching `prompt` with optional drafter
    /// requirement (`require_drafter`) for raw (`op_seq_hash == 0`) snapshots.
    pub fn find_best_keys_filtered(
        &self,
        prompt: &[i32],
        req_keys: &[VisionSpanKey],
        max_pos: usize,
        allow_exact_with_logits: bool,
        require_drafter: bool,
    ) -> Option<(usize, usize)> {
        self.find_best_keys_for_op_hash(
            prompt,
            req_keys,
            max_pos,
            allow_exact_with_logits,
            require_drafter,
            0,
        )
    }

    /// Find the longest vision-compatible on-disk prefix matching `(prompt, op_seq_hash)` so AKV
    /// transformed caches (`op_seq_hash != 0`) are strictly isolated from raw snapshots (`0`).
    pub fn find_best_keys_for_op_hash(
        &self,
        prompt: &[i32],
        req_keys: &[VisionSpanKey],
        max_pos: usize,
        allow_exact_with_logits: bool,
        require_drafter: bool,
        op_seq_hash: u64,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if e.op_seq_hash != op_seq_hash || n == 0 || n > prompt.len() || e.pos > max_pos {
                continue;
            }
            if require_drafter && !e.has_drafter {
                continue;
            }
            if n == prompt.len() && (!allow_exact_with_logits || !e.has_logits) {
                continue;
            }
            if prompt[..n] == e.tokens[..]
                && vision_prefix_keys_compatible(n, &e.vision_spans, req_keys)
                && best.map_or(true, |(_, bl)| n > bl)
            {
                best = Some((i, n));
            }
        }
        best
    }

    /// Find the longest vision-compatible on-disk prefix matching `prompt` with `pos <= max_pos`.
    /// Returns `(entry_idx, matched_len)`.
    pub fn find_best(
        &self,
        prompt: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
        max_pos: usize,
        allow_exact_with_logits: bool,
    ) -> Option<(usize, usize)> {
        let req_keys: Vec<VisionSpanKey> =
            vision_spans.iter().map(VisionSpanKey::from_span).collect();
        self.find_best_keys(prompt, &req_keys, max_pos, allow_exact_with_logits)
    }

    /// Remove an index entry (e.g. if engine-level shape validation rejected a corrupt disk file).
    pub fn drop_entry(&mut self, idx: usize) {
        if idx < self.entries.len() {
            let removed = self.entries.swap_remove(idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.file_size);
        }
    }

    /// Update an index entry's cached `has_logits` flag (e.g. after observing a concurrent replace).
    pub fn set_entry_has_logits(&mut self, idx: usize, has_logits: bool) {
        if let Some(e) = self.entries.get_mut(idx) {
            e.has_logits = has_logits;
        }
    }

    /// Update an index entry's cached `has_drafter` flag (e.g. after observing an incompatible entry).
    pub fn set_entry_has_drafter(&mut self, idx: usize, has_drafter: bool) {
        if let Some(e) = self.entries.get_mut(idx) {
            e.has_drafter = has_drafter;
        }
    }

    /// Reclaim abandoned staging files left by crashed writers without touching unrelated files or
    /// files locked by live writers. Must be called while holding `DirLock`.
    fn cleanup_abandoned_tmp_files_locked(&self) {
        let dir_fd = self.dir_fd.as_raw_fd();
        let Ok(names) = list_dir_names(dir_fd) else {
            return;
        };
        for name in names {
            if !is_staging_tmp_filename(&name) {
                continue;
            }
            let Ok(f) = openat_nofollow(dir_fd, &name, O_RDWR, 0) else {
                continue;
            };
            let Ok(meta) = f.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            #[cfg(unix)]
            {
                let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX | LOCK_NB) };
                if rc == 0 {
                    let _ = unlinkat_name(dir_fd, &name);
                    unsafe {
                        let _ = flock(f.as_raw_fd(), LOCK_UN);
                    }
                }
            }
        }
    }

    /// Verify that an existing on-disk record `name` inside `self.dir_fd` matches
    /// `(engine_kind, fingerprint, tokens, vision_spans)`, satisfies `require_logits` and
    /// `require_drafter`, has exact file length, and passes whole-record digest verification
    /// without allocating payload buffers. Returns `Some((file_size, has_logits, has_drafter))`.
    fn verify_existing_record(
        &self,
        name: &str,
        tokens: &[i32],
        vision_spans: &[VisionSpanKey],
        op_seq_hash: u64,
        require_logits: bool,
        require_drafter: bool,
    ) -> Option<(u64, bool, bool)> {
        let f = openat_nofollow(self.dir_fd.as_raw_fd(), name, O_RDONLY, 0).ok()?;
        let meta = f.metadata().ok()?;
        if !meta.is_file() {
            return None;
        }
        let file_size = meta.len();
        let mut r = BufReader::with_capacity(65536, f);
        let hdr = read_envelope(&mut r).ok()?;
        let has_logits = (hdr.flags & FLAG_HAS_LOGITS) != 0;
        let has_drafter = (hdr.flags & FLAG_HAS_DRAFTER) != 0;
        let has_op_seq_hash = (hdr.flags & FLAG_HAS_OP_SEQ_HASH) != 0;
        if hdr.engine_kind != self.engine_kind
            || hdr.fingerprint != self.fingerprint
            || hdr.pos != tokens.len()
            || hdr.num_tokens != tokens.len()
            || hdr.num_vision_spans != vision_spans.len()
            || has_op_seq_hash != (op_seq_hash != 0)
            || (require_logits && !has_logits)
            || (require_drafter && !has_drafter)
        {
            return None;
        }
        if expected_file_size(
            hdr.num_tokens,
            hdr.num_vision_spans,
            has_op_seq_hash,
            hdr.payload_bytes,
        ) != Some(file_size)
        {
            return None;
        }
        let mut hasher = StreamingHasher::new();
        hasher.update(&hdr.header_prefix);
        let etoks = read_tokens(&mut r, hdr.num_tokens, Some(&mut hasher)).ok()?;
        let evis = read_vision_spans(&mut r, hdr.num_vision_spans, Some(&mut hasher)).ok()?;
        let eop = read_op_seq_hash(&mut r, has_op_seq_hash, Some(&mut hasher)).ok()?;
        if etoks != tokens || evis != vision_spans || eop != op_seq_hash {
            return None;
        }
        if validate_vision_span_keys(hdr.pos, &evis).is_err() {
            return None;
        }
        let mut rem = hdr.payload_bytes;
        let mut buf = [0u8; 65536];
        while rem > 0 {
            let take = (buf.len() as u64).min(rem) as usize;
            let n = r.read(&mut buf[..take]).ok()?;
            if n == 0 {
                return None;
            }
            hasher.update(&buf[..n]);
            rem -= n as u64;
        }
        hasher.update(&hdr.payload_bytes.to_le_bytes());
        if hasher.finish() != hdr.content_digest {
            return None;
        }
        Some((file_size, has_logits, has_drafter))
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_entry(
        &mut self,
        name: String,
        meta: &DiskPrefixMeta<'_>,
        op_seq_hash: u64,
        has_logits: bool,
        has_drafter: bool,
        file_size: u64,
        existing_idx: Option<usize>,
    ) {
        self.clock += 1;
        if let Some(idx) = existing_idx {
            let old_sz = self.entries[idx].file_size;
            self.total_bytes = self
                .total_bytes
                .saturating_sub(old_sz)
                .saturating_add(file_size);
            self.entries[idx].name = name;
            self.entries[idx].op_seq_hash = op_seq_hash;
            self.entries[idx].has_logits = has_logits;
            self.entries[idx].has_drafter = has_drafter;
            self.entries[idx].file_size = file_size;
            self.entries[idx].last_used = self.clock;
        } else {
            if let Some(coll_idx) = self.entries.iter().position(|e| e.name == name) {
                let old = self.entries.swap_remove(coll_idx);
                self.total_bytes = self.total_bytes.saturating_sub(old.file_size);
            }
            self.total_bytes = self.total_bytes.saturating_add(file_size);
            self.entries.push(DiskEntry {
                name,
                tokens: meta.tokens.to_vec(),
                vision_spans: meta.vision_spans.to_vec(),
                op_seq_hash,
                pos: meta.pos,
                has_logits,
                has_drafter,
                file_size,
                last_used: self.clock,
            });
        }
    }

    /// Enforce `self.max_bytes` across all matching `(engine_kind, fingerprint)` files inside
    /// `self.dir_fd` while holding `DirLock`. Evicts individually oversized unprotected files first
    /// so an oversized sibling record never causes healthy smaller entries to be collaterally evicted.
    fn enforce_quota_locked(&mut self, protect_name: Option<&str>) {
        self.cleanup_abandoned_tmp_files_locked();
        if self.max_bytes == 0 {
            return;
        }
        let dir_fd = self.dir_fd.as_raw_fd();
        let Ok(names) = list_dir_names(dir_fd) else {
            return;
        };
        let mut disk_files: Vec<(String, u64, u64)> = Vec::new();
        for name in names {
            if !name.ends_with(".m3tispfx") {
                continue;
            }
            let Ok(f) = openat_nofollow(dir_fd, &name, O_RDONLY, 0) else {
                continue;
            };
            let Ok(meta) = f.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            // The protected record was published or verified under this same directory lock.
            // Reading its header again would fault direct-written data into the page cache.
            if !self.direct_bounded_writeback || protect_name != Some(name.as_str()) {
                let Ok(hdr) = read_envelope(&mut BufReader::new(f)) else {
                    continue;
                };
                if hdr.engine_kind != self.engine_kind || hdr.fingerprint != self.fingerprint {
                    continue;
                }
            }
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let last_used = self
                .entries
                .iter()
                .find(|e| e.name == name)
                .map_or(mtime, |e| e.last_used);
            disk_files.push((name, meta.len(), last_used));
        }

        let mut disk_total: u64 = disk_files.iter().map(|(_, sz, _)| *sz).sum();
        let mut failed_unlinks: HashSet<String> = HashSet::new();

        while disk_total > self.max_bytes {
            // Prefer evicting individually oversized unprotected records first, then oldest LRU.
            let victim = disk_files
                .iter()
                .enumerate()
                .filter(|(_, (n, sz, _))| {
                    *sz > self.max_bytes
                        && protect_name.map_or(true, |prot| n.as_str() != prot)
                        && !failed_unlinks.contains(n)
                })
                .min_by_key(|(_, (_, _, lu))| *lu)
                .or_else(|| {
                    disk_files
                        .iter()
                        .enumerate()
                        .filter(|(_, (n, _, _))| {
                            protect_name.map_or(true, |prot| n.as_str() != prot)
                                && !failed_unlinks.contains(n)
                        })
                        .min_by_key(|(_, (_, _, lu))| *lu)
                })
                .map(|(i, _)| i);
            let Some(v_idx) = victim else {
                break;
            };
            let (v_name, v_sz, _) = disk_files[v_idx].clone();
            match unlinkat_name(dir_fd, &v_name) {
                Ok(()) => {
                    disk_files.swap_remove(v_idx);
                    disk_total = disk_total.saturating_sub(v_sz);
                    if let Some(e_idx) = self.entries.iter().position(|e| e.name == v_name) {
                        let old = self.entries.swap_remove(e_idx);
                        self.total_bytes = self.total_bytes.saturating_sub(old.file_size);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    disk_files.swap_remove(v_idx);
                    disk_total = disk_total.saturating_sub(v_sz);
                    if let Some(e_idx) = self.entries.iter().position(|e| e.name == v_name) {
                        let old = self.entries.swap_remove(e_idx);
                        self.total_bytes = self.total_bytes.saturating_sub(old.file_size);
                    }
                }
                Err(_) => {
                    failed_unlinks.insert(v_name);
                }
            }
        }
        self.total_bytes = self.entries.iter().map(|e| e.file_size).sum();
    }

    /// Stream-load a verified payload from disk and bump its LRU timestamp.
    ///
    /// Verifies exact file length, header fingerprint/kind, vision span invariants, metadata match,
    /// exact payload byte count, and whole-record 64-bit integrity digest (header `0..48` + tokens
    /// + vision spans + payload + `payload_bytes`) before returning `Ok`. On failure, drops only
    /// this reader's in-memory index entry without deleting the on-disk file so concurrent healthy
    /// replacements are never clobbered.
    pub fn load_stream<T, F>(&mut self, idx: usize, read_payload: F) -> io::Result<(LoadedDiskMeta, T)>
    where
        F: FnOnce(&mut PayloadReader<'_>) -> io::Result<T>,
    {
        if idx >= self.entries.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "disk prefix index out of range",
            ));
        }
        let name = self.entries[idx].name.clone();
        let dir_fd = self.dir_fd.as_raw_fd();
        let res = (|| -> io::Result<(LoadedDiskMeta, T)> {
            let f = openat_nofollow(dir_fd, &name, O_RDONLY, 0)?;
            let meta = f.metadata()?;
            if !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "prefix cache entry is not a regular file",
                ));
            }
            let file_size = meta.len();
            let mut r = BufReader::with_capacity(1 << 20, f);
            let hdr = read_envelope(&mut r)?;
            if hdr.engine_kind != self.engine_kind {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "prefix engine kind mismatch on disk reload",
                ));
            }
            if hdr.fingerprint != self.fingerprint {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "prefix fingerprint mismatch on disk reload",
                ));
            }
            if hdr.num_tokens == 0
                || hdr.num_tokens > MAX_TOKENS
                || hdr.pos != hdr.num_tokens
                || hdr.num_vision_spans > MAX_VISION_SPANS
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt M3TISPFX header bounds",
                ));
            }
            let has_op_seq_hash = (hdr.flags & FLAG_HAS_OP_SEQ_HASH) != 0;
            if expected_file_size(
                hdr.num_tokens,
                hdr.num_vision_spans,
                has_op_seq_hash,
                hdr.payload_bytes,
            ) != Some(file_size)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "M3TISPFX file length mismatch (truncated or modified)",
                ));
            }
            let mut hasher = StreamingHasher::new();
            hasher.update(&hdr.header_prefix);
            let tokens = read_tokens(&mut r, hdr.num_tokens, Some(&mut hasher))?;
            let vision_spans = read_vision_spans(&mut r, hdr.num_vision_spans, Some(&mut hasher))?;
            let op_seq_hash = read_op_seq_hash(&mut r, has_op_seq_hash, Some(&mut hasher))?;
            validate_vision_span_keys(hdr.pos, &vision_spans).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("corrupt M3TISPFX vision spans: {e}"),
                )
            })?;
            if tokens != self.entries[idx].tokens
                || vision_spans != self.entries[idx].vision_spans
                || op_seq_hash != self.entries[idx].op_seq_hash
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "M3TISPFX metadata changed on disk since open",
                ));
            }

            let mut pr = PayloadReader::new(&mut r, hasher, hdr.payload_bytes);
            let payload = read_payload(&mut pr)?;
            if pr.remaining != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "M3TISPFX payload had {} trailing unread byte(s)",
                        pr.remaining
                    ),
                ));
            }
            pr.hasher.update(&hdr.payload_bytes.to_le_bytes());
            let actual_digest = pr.hasher.finish();
            if actual_digest != hdr.content_digest {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "M3TISPFX content digest mismatch (got {actual_digest:016x}, expected {:016x})",
                        hdr.content_digest
                    ),
                ));
            }
            Ok((
                LoadedDiskMeta {
                    tokens,
                    vision_spans,
                    op_seq_hash,
                    pos: hdr.pos,
                    has_logits: (hdr.flags & FLAG_HAS_LOGITS) != 0,
                    has_drafter: (hdr.flags & FLAG_HAS_DRAFTER) != 0,
                    has_tiered_kv: (hdr.flags & FLAG_HAS_TIERED_KV) != 0,
                    file_size,
                },
                payload,
            ))
        })();

        match res {
            Ok((meta, payload)) => {
                self.clock += 1;
                let old_sz = self.entries[idx].file_size;
                self.total_bytes = self.total_bytes.saturating_sub(old_sz).saturating_add(meta.file_size);
                self.entries[idx].file_size = meta.file_size;
                self.entries[idx].has_logits = meta.has_logits;
                self.entries[idx].has_drafter = meta.has_drafter;
                self.entries[idx].last_used = self.clock;
                self.disk_hits += 1;
                Ok((meta, payload))
            }
            Err(e) => {
                self.drop_entry(idx);
                Err(e)
            }
        }
    }

    /// Persist a snapshot atomically via streaming write (zero payload cloning!) relative to the
    /// validated `dir_fd`, with owner-only permissions (`0700`/`0600`), lock-coordinated publish,
    /// pre-publish quota check, and LRU eviction.
    pub fn save_stream<F>(&mut self, meta: &DiskPrefixMeta<'_>, write_payload: F) -> io::Result<()>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        self.save_stream_with_op_hash(meta, 0, write_payload)
    }

    /// Persist a snapshot keyed by `(tokens, vision_spans, op_seq_hash)` (`op_seq_hash == 0` emits
    /// bit-identical legacy `M3TISPFX` v2 files; non-zero sets `FLAG_HAS_OP_SEQ_HASH` and writes the
    /// 8-byte LE `op_seq_hash` inside the integrity-checked metadata section).
    pub fn save_stream_with_op_hash<F>(
        &mut self,
        meta: &DiskPrefixMeta<'_>,
        op_seq_hash: u64,
        write_payload: F,
    ) -> io::Result<()>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        if self.max_bytes == 0 || meta.tokens.is_empty() || meta.pos != meta.tokens.len() {
            return Ok(());
        }
        if meta.tokens.len() > MAX_TOKENS || meta.vision_spans.len() > MAX_VISION_SPANS {
            return Ok(());
        }
        if validate_vision_span_keys(meta.pos, meta.vision_spans).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid vision spans passed to DiskPrefixStore::save_stream",
            ));
        }
        let dir_fd = self.dir_fd.as_raw_fd();
        let kh = hash_prefix_key_with_op_hash(meta.tokens, meta.vision_spans, op_seq_hash);
        let fname = format!(
            "pfx_v2_{}_{:016x}_{:016x}_{}.m3tispfx",
            self.engine_kind.tag(),
            self.fingerprint,
            kh,
            meta.tokens.len()
        );

        let mut existing_idx = self.entries.iter().position(|e| {
            e.tokens == meta.tokens
                && e.vision_spans == meta.vision_spans
                && e.op_seq_hash == op_seq_hash
        });
        if let Some(idx) = existing_idx {
            if should_keep_existing_record(
                self.entries[idx].has_logits,
                self.entries[idx].has_drafter,
                meta.has_logits,
                meta.has_drafter,
            ) {
                let _lock = DirLock::acquire_at(dir_fd)?;
                if let Some((on_disk_sz, on_disk_logits, on_disk_drafter)) = self
                    .verify_existing_record(
                        &fname,
                        meta.tokens,
                        meta.vision_spans,
                        op_seq_hash,
                        false,
                        false,
                    )
                {
                    if should_keep_existing_record(
                        on_disk_logits,
                        on_disk_drafter,
                        meta.has_logits,
                        meta.has_drafter,
                    ) {
                        if on_disk_sz <= self.max_bytes {
                            self.upsert_entry(
                                fname.clone(),
                                meta,
                                op_seq_hash,
                                on_disk_logits,
                                on_disk_drafter,
                                on_disk_sz,
                                Some(idx),
                            );
                            self.enforce_quota_locked(Some(&fname));
                            return Ok(());
                        }
                        // Verified sibling record exceeds this writer's quota: evict the oversized file,
                        // clear the stale index entry, and fall through to write our within-quota copy!
                        self.drop_entry(idx);
                        self.enforce_quota_locked(None);
                        existing_idx = None;
                    }
                } else {
                    // Evicted or corrupted on disk since we indexed it -> drop stale slot and rewrite!
                    self.drop_entry(idx);
                    existing_idx = None;
                }
            }
        }

        let mut flags = 0u32;
        if meta.has_logits {
            flags |= FLAG_HAS_LOGITS;
        }
        if meta.has_drafter {
            flags |= FLAG_HAS_DRAFTER;
        }
        if meta.has_tiered_kv {
            flags |= FLAG_HAS_TIERED_KV;
        }
        if !meta.vision_spans.is_empty() {
            flags |= FLAG_HAS_VISION;
        }
        if op_seq_hash != 0 {
            flags |= FLAG_HAS_OP_SEQ_HASH;
        }

        let mut hdr_prefix = [0u8; 48];
        hdr_prefix[0..8].copy_from_slice(&MAGIC);
        hdr_prefix[8..12].copy_from_slice(&VERSION.to_le_bytes());
        hdr_prefix[12..16].copy_from_slice(&self.engine_kind.as_u32().to_le_bytes());
        hdr_prefix[16..20].copy_from_slice(&flags.to_le_bytes());
        hdr_prefix[20..24].copy_from_slice(&(meta.vision_spans.len() as u32).to_le_bytes());
        hdr_prefix[24..32].copy_from_slice(&self.fingerprint.to_le_bytes());
        hdr_prefix[32..40].copy_from_slice(&(meta.pos as u64).to_le_bytes());
        hdr_prefix[40..48].copy_from_slice(&(meta.tokens.len() as u64).to_le_bytes());

        // Create and exclusively lock our own unique staging file under `DirLock` (microseconds),
        // then release `DirLock` while streaming the payload so concurrent readers/writers never stall.
        let (tmp_name, mut tmp_file) = {
            let _lock = DirLock::acquire_at(dir_fd)?;
            create_locked_tmp_file_under_dir_lock(dir_fd, &fname)?
        };

        let is_direct = self.direct_bounded_writeback && {
            let _ = m3tis_io::try_set_nocow(tmp_file.as_raw_fd());
            m3tis_io::probe_direct(tmp_file.as_raw_fd()).unwrap_or(false)
        };

        let write_record = |w: &mut dyn Write| -> io::Result<(u64, u64)> {
            let mut hasher = StreamingHasher::new();
            hasher.update(&hdr_prefix);
            w.write_all(&hdr_prefix)?;
            // Placeholders at bytes 48..64 for (payload_bytes, content_digest)
            w.write_all(&[0u8; 16])?;

            for &tok in meta.tokens {
                let b = tok.to_le_bytes();
                hasher.update(&b);
                w.write_all(&b)?;
            }
            for sp in meta.vision_spans {
                let mut sb = [0u8; VISION_SPAN_BYTES as usize];
                sb[0..8].copy_from_slice(&(sp.token_start as u64).to_le_bytes());
                sb[8..16].copy_from_slice(&(sp.token_len as u64).to_le_bytes());
                sb[16..48].copy_from_slice(&sp.content_sha256);
                hasher.update(&sb);
                w.write_all(&sb)?;
            }
            if op_seq_hash != 0 {
                let opb = op_seq_hash.to_le_bytes();
                hasher.update(&opb);
                w.write_all(&opb)?;
            }

            let mut hcw = HashingCountingWriter::with_hasher(w, hasher);
            write_payload(&mut hcw)?;
            hcw.hasher.update(&hcw.bytes.to_le_bytes());
            Ok((hcw.bytes, hcw.hasher.finish()))
        };

        let write_res = (|| -> io::Result<(File, u64)> {
            if is_direct && !m3tis_io::is_tmpfs(tmp_file.as_raw_fd()).unwrap_or(true)
                && let Ok(ring) = BoundedWriteRing::new(WRITE_SLOTS as u32, WRITE_SLOTS)
            {
                let mut w = IoUringBoundedWriter::new(tmp_file.as_fd(), ring);
                let (bytes, digest) = write_record(&mut w)?;
                let size = w.finish_and_patch_header(&tmp_file, bytes, digest)?;
                self.writeback_ops += w.ring.stats().ops;
                drop(w);
                return Ok((tmp_file, size));
            }
            if self.direct_bounded_writeback {
                m3tis_io::disable_direct(tmp_file.as_raw_fd())?;
            }
            let mut writer = BufWriter::with_capacity(1 << 20, &mut tmp_file);
            let (payload_bytes, content_digest) = write_record(&mut writer)?;
            writer.flush()?;
            drop(writer);
            let mut f = tmp_file;
            f.seek(SeekFrom::Start(48))?;
            write_u64_le(&mut f, payload_bytes)?;
            write_u64_le(&mut f, content_digest)?;
            f.flush()?;
            let file_size = f.metadata()?.len();
            Ok((f, file_size))
        })();

        let (locked_tmp_file, file_size) = match write_res {
            Ok(v) => v,
            Err(e) => {
                let _ = unlinkat_name(dir_fd, &tmp_name);
                return Err(e);
            }
        };

        // Never publish a single entry that exceeds the store's disk quota or evict smaller entries for it.
        if file_size > self.max_bytes {
            let _ = unlinkat_name(dir_fd, &tmp_name);
            drop(locked_tmp_file);
            return Ok(());
        }

        let _lock = match DirLock::acquire_at(dir_fd) {
            Ok(l) => l,
            Err(e) => {
                let _ = unlinkat_name(dir_fd, &tmp_name);
                drop(locked_tmp_file);
                return Err(e);
            }
        };

        // Never downgrade or discard capabilities from a verified, within-quota on-disk record
        // (e.g. a drafter-only save must never discard cached logits from a logits-only record,
        // and a scalar save must never discard drafter state from an MTP record).
        // Corrupt, truncated, or over-quota existing files fail this check and are replaced!
        if !meta.has_logits || !meta.has_drafter {
            if let Some((on_disk_sz, on_disk_logits, on_disk_drafter)) = self.verify_existing_record(
                &fname,
                meta.tokens,
                meta.vision_spans,
                op_seq_hash,
                false,
                false,
            ) {
                let would_lose_capability = (on_disk_logits && !meta.has_logits)
                    || (on_disk_drafter && !meta.has_drafter);
                if on_disk_sz <= self.max_bytes && would_lose_capability {
                    let _ = unlinkat_name(dir_fd, &tmp_name);
                    drop(locked_tmp_file);
                    self.upsert_entry(
                        fname.clone(),
                        meta,
                        op_seq_hash,
                        on_disk_logits,
                        on_disk_drafter,
                        on_disk_sz,
                        existing_idx,
                    );
                    self.enforce_quota_locked(Some(&fname));
                    return Ok(());
                }
            }
        }

        if let Err(e) = renameat_name(dir_fd, &tmp_name, &fname) {
            let _ = unlinkat_name(dir_fd, &tmp_name);
            drop(locked_tmp_file);
            return Err(e);
        }
        drop(locked_tmp_file);

        self.disk_saves += 1;
        self.upsert_entry(
            fname.clone(),
            meta,
            op_seq_hash,
            meta.has_logits,
            meta.has_drafter,
            file_size,
            existing_idx,
        );
        self.enforce_quota_locked(Some(&fname));
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../m3tis-io/tests/support/backing.rs"]
mod backing_test;

#[cfg(test)]
mod tests {
    use super::backing_test::{assert_nocow_uncompressed, compress_directory, resident_pages};
    use super::*;
    use crate::fs_private::TMP_SEQ;
    use std::ffi::CString;
    use std::fs::OpenOptions;
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
    use std::sync::atomic::Ordering;

    #[test]
    fn buffered_and_opt_in_saves_match_at_sector_and_chunk_boundaries() {
        let real = std::env::current_exe().unwrap().parent().unwrap().to_owned();
        for parent in [real, std::env::temp_dir()] {
            let dir = parent.join(format!(
                "m3tis-writeback-{}-{}",
                std::process::id(),
                TMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let mut store = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, 17, 1 << 20).unwrap();
            let fstype =
                std::process::Command::new("stat").args(["-f", "-c", "%T"]).arg(&dir).output().unwrap();
            assert!(fstype.status.success());
            let expect_direct = fstype.stdout != b"tmpfs\n" && BoundedWriteRing::new(4, 4).is_ok();
            let meta = DiskPrefixMeta {
                tokens: &[1],
                vision_spans: &[],
                pos: 1,
                has_logits: false,
                has_drafter: false,
                has_tiered_kv: false,
            };
            for (size, direct_ops) in [(127, 1), (SECTOR_BYTES, 1), (CHUNK_BYTES, 2)] {
                let payload = vec![0x7c; size - 68];
                let serialize = |w: &mut dyn Write| {
                    w.write_all(&payload[..13])?;
                    w.flush()?; // The header and these bytes occupy less than a sector.
                    w.write_all(&payload[13..])
                };
                store.set_direct_bounded_writeback(false);
                let before = store.writeback_ops;
                store.save_stream(&meta, serialize).unwrap();
                assert_eq!(store.writeback_ops, before);
                let path = dir.join(&store.entries[0].name);
                let expected = fs::read(&path).unwrap();
                assert_eq!(expected.len(), size);
                fs::remove_file(&path).unwrap();

                store.set_direct_bounded_writeback(true);
                store.save_stream(&meta, serialize).unwrap();
                assert_eq!(store.writeback_ops - before, if expect_direct { direct_ops } else { 0 });
                assert_eq!(fs::read(&path).unwrap(), expected);
                fs::remove_file(path).unwrap();
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn bounded_writeback_publishes_exact_v2_record_with_unaligned_tail() {
        let dir = std::env::current_exe().unwrap().parent().unwrap().join(format!(
            "m3tis-writeback-{}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let fp = 0x1020_3040_5060_7080;
        let payload: Vec<u8> =
            (0..8 * 1024 * 1024 + 131).map(|i| (i ^ (i >> 11) ^ (i >> 18)) as u8).collect();
        let meta = DiskPrefixMeta {
            tokens: &[-7, 42],
            vision_spans: &[VisionSpanKey { token_start: 0, token_len: 1, content_sha256: [0x72; 32] }],
            pos: 2,
            has_logits: true,
            has_drafter: true,
            has_tiered_kv: true,
        };
        let size = 64 + 8 + 48 + payload.len();
        let open_store =
            || DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, size as u64).unwrap();
        let mut store = open_store();
        let compressed = compress_directory(&dir);
        assert!(!store.direct_bounded_writeback());
        store.set_direct_bounded_writeback(true);
        assert!(store.direct_bounded_writeback());
        let early_flush = 12345;
        store
            .save_stream(&meta, |w| {
                w.write_all(&payload[..early_flush])?;
                w.flush()?;
                for part in payload[early_flush..].chunks(13799) {
                    w.write_all(part)?;
                }
                Ok(())
            })
            .unwrap();
        assert!(store.writeback_ops > 0);
        assert_eq!((store.len(), store.total_bytes()), (1, size as u64));
        let path = dir.join(&store.entries[0].name);
        let published = File::open(&path).unwrap();
        assert_eq!(published.metadata().unwrap().len(), size as u64);
        if compressed {
            assert_nocow_uncompressed(published.as_raw_fd());
        }
        assert_eq!(resident_pages(&published), 0, "direct publication warmed the page cache");
        eprintln!(
            "verified {size}-byte v2 record with {} writeback CQEs and zero resident pages",
            store.writeback_ops
        );
        let record = fs::read(&path).unwrap();
        let mut header = b"M3TISPFX".to_vec();
        for value in [2u32, 2, 15, 1] {
            header.extend(value.to_le_bytes());
        }
        for value in [fp, 2, 2] {
            header.extend(value.to_le_bytes());
        }
        let mut index = (-7i32).to_le_bytes().to_vec();
        index.extend(42i32.to_le_bytes());
        index.extend(0u64.to_le_bytes());
        index.extend(1u64.to_le_bytes());
        index.extend([0x72; 32]);
        let payload_len = (payload.len() as u64).to_le_bytes();
        let mut digest = StreamingHasher::new();
        for part in [&header[..], &index, &payload, &payload_len] {
            digest.update(part);
        }
        header.extend(payload_len);
        header.extend(digest.finish().to_le_bytes());
        assert_eq!(&record[..64], &header);
        assert_eq!(&record[64..120], &index);
        assert_eq!(&record[120..], &payload);

        let mut reopened = open_store();
        let (loaded, contents) = reopened
            .load_stream(0, |r| {
                let mut contents = Vec::new();
                r.read_to_end(&mut contents)?;
                Ok(contents)
            })
            .unwrap();
        assert!(loaded.has_logits && loaded.has_drafter && loaded.has_tiered_kv);
        assert_eq!(contents, payload);
        let downgrade = DiskPrefixMeta { has_logits: false, has_drafter: false, ..meta };
        reopened.save_stream(&downgrade, |_| panic!("would downgrade verified record")).unwrap();
        let other = DiskPrefixMeta { tokens: &[9, 42], ..meta };
        reopened
            .save_stream(&other, |w| {
                w.write_all(&payload)?;
                w.write_all(&[1])
            })
            .unwrap();
        assert_eq!((reopened.len(), reopened.total_bytes()), (1, size as u64));
        assert_eq!(fs::read(&path).unwrap(), record);

        assert_eq!(reopened.writeback_ops, 0);
        let err = reopened
            .save_stream(&other, |w| {
                w.write_all(&payload)?;
                Err(io::Error::other("serialization failed"))
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(
            !list_dir_names(reopened.dir_fd.as_raw_fd()).unwrap().iter().any(|n| is_staging_tmp_filename(n))
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ernie55_disk_kind_and_staging_filename() {
        let kind = DiskEngineKind::Ernie55;
        assert_eq!(kind.as_u32(), 5);
        assert_eq!(DiskEngineKind::from_u32(5), Some(kind));
        assert_eq!(kind.tag(), "ernie55");
        let staging = "pfx_v2_ernie55_0000000000000001_0000000000000002_16.m3tispfx.tmp.1.2.00000000000000000000000000000003";
        assert!(is_staging_tmp_filename(staging));
        assert!(!is_staging_tmp_filename(&staging.replace("ernie55", "ernie54")));
    }

    #[test]
    fn streaming_hasher_is_chunk_boundary_invariant() {
        let data: Vec<u8> = (0..137u32).map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8).collect();
        let mut h_all = StreamingHasher::new();
        h_all.update(&data);
        let mut h_byte = StreamingHasher::new();
        for &b in &data {
            h_byte.update(&[b]);
        }
        let mut h_odd = StreamingHasher::new();
        for ch in data.chunks(5) {
            h_odd.update(ch);
        }
        assert_eq!(h_all.finish(), h_byte.finish());
        assert_eq!(h_all.finish(), h_odd.finish());
    }

    #[test]
    fn disk_prefix_store_roundtrip_restart_vision_tiered_kv_corruption_and_lru() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_pfx_v2_test_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let fp = fnv1a_u64(b"qwen35-test-fp-v2");

        let kv_sample = TieredKvSnapshot {
            cold_end: 192,
            hot_k: vec![0x11; 512],
            hot_v: vec![0x22; 512],
            sink_k: vec![0x33; 128],
            sink_v: vec![0x44; 128],
            cold_k_q: vec![0x55; 64],
            cold_k_s: vec![0x66; 16],
            cold_v_q: vec![0x77; 64],
            cold_v_s: vec![0x88; 16],
            cold_k_ref: Vec::new(),
            cold_v_ref: Vec::new(),
        };
        // Verify StrataFlux-KV nested refinement wire roundtrip + truncation guard
        let kv_nested = TieredKvSnapshot {
            cold_k_ref: vec![0x9A; 128],
            cold_v_ref: vec![0xBC; 128],
            ..kv_sample.clone()
        };
        let mut nested_wire = Vec::new();
        write_tiered_kv_snapshot(&mut nested_wire, &kv_nested).unwrap();
        assert_eq!(
            u64::from_le_bytes(nested_wire[..8].try_into().unwrap()),
            192u64 | TIERED_SNAP_HAS_REF_BIT
        );
        let mut cursor = std::io::Cursor::new(&nested_wire[..]);
        let mut pr = PayloadReader::new(&mut cursor, StreamingHasher::new(), nested_wire.len() as u64);
        let decoded = read_tiered_kv_snapshot(&mut pr).unwrap();
        assert_eq!(decoded.cold_end, 192);
        assert_eq!(decoded.cold_k_ref, kv_nested.cold_k_ref);
        assert_eq!(decoded.cold_v_ref, kv_nested.cold_v_ref);
        let mut trunc_cursor = std::io::Cursor::new(&nested_wire[..nested_wire.len() - 4]);
        let mut trunc_pr = PayloadReader::new(
            &mut trunc_cursor,
            StreamingHasher::new(),
            (nested_wire.len() - 4) as u64,
        );
        assert!(read_tiered_kv_snapshot(&mut trunc_pr).is_err());
        let img_a = [0xAAu8; 32];
        let img_b = [0xBBu8; 32];

        // 1. Save text-only, multimodal A, multimodal B (same tokens, different SHA-256!), and no-logits upgrade
        {
            let mut store = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            let toks4 = [10, 20, 30, 40];
            let meta_no_logits = DiskPrefixMeta {
                tokens: &toks4,
                vision_spans: &[],
                pos: 4,
                has_logits: false,
                has_drafter: true,
                has_tiered_kv: true,
            };
            store
                .save_stream(&meta_no_logits, |w| {
                    write_tiered_kv_snapshot(w, &kv_sample)?;
                    write_u16_slice(w, &[1u16, 2, 3, 4])?;
                    write_f32_slice(w, &[])?;
                    Ok(())
                })
                .unwrap();
            assert_eq!(store.len(), 1);
            // Upgrade same key with logits -> replaces atomically in place!
            let meta_with_logits = DiskPrefixMeta {
                has_logits: true,
                ..meta_no_logits
            };
            store
                .save_stream(&meta_with_logits, |w| {
                    write_tiered_kv_snapshot(w, &kv_sample)?;
                    write_u16_slice(w, &[1u16, 2, 3, 4])?;
                    write_f32_slice(w, &[1.25, -0.5, 3.75, 0.0])?;
                    Ok(())
                })
                .unwrap();
            assert_eq!(store.len(), 1);

            let toks6 = [10, 20, 30, 40, 50, 60];
            let meta6 = DiskPrefixMeta {
                tokens: &toks6,
                vision_spans: &[],
                pos: 6,
                has_logits: false,
                has_drafter: false,
                has_tiered_kv: false,
            };
            store
                .save_stream(&meta6, |w| write_blob(w, b"payload6"))
                .unwrap();

            // Two multimodal entries with identical placeholder tokens but distinct image SHA-256!
            let mm_toks = [1, 999, 999, 2];
            let dummy_embeds = [0u16; 8];
            let span_a = [VisionEmbedSpan {
                token_start: 1,
                token_len: 2,
                grid_thw: [1, 2, 2],
                embeds_bf16: &dummy_embeds,
                content_sha256: img_a,
            }];
            let span_b = [VisionEmbedSpan {
                token_start: 1,
                token_len: 2,
                grid_thw: [1, 2, 2],
                embeds_bf16: &dummy_embeds,
                content_sha256: img_b,
            }];
            for (span, tag) in [(&span_a[0], b"imgA" as &[u8]), (&span_b[0], b"imgB")] {
                let vspan = [VisionSpanKey::from_span(span)];
                let meta_mm = DiskPrefixMeta {
                    tokens: &mm_toks,
                    vision_spans: &vspan,
                    pos: 4,
                    has_logits: true,
                    has_drafter: false,
                    has_tiered_kv: false,
                };
                store.save_stream(&meta_mm, |w| write_blob(w, tag)).unwrap();
            }
            assert_eq!(store.len(), 4);

            // Verify owner-only permissions (0700 dir, 0600 files)
            assert_eq!(fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
            for e in &store.entries {
                assert_eq!(fs::metadata(dir.join(&e.name)).unwrap().permissions().mode() & 0o777, 0o600);
            }
        }

        // 2. Reopen in a fresh store (process restart) and verify exact reload, vision disambiguation, and caps
        {
            let mut store = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            assert_eq!(store.len(), 4);

            // Exact match to toks6 has no logits -> falls back to upgraded toks4!
            let (i4, len4) = store
                .find_best(&[10, 20, 30, 40, 50, 60], &[], 128, true)
                .unwrap();
            assert_eq!(len4, 4);
            let (m4, (kv_out, dr_out, logits_out)) = store
                .load_stream(i4, |r| {
                    let kv = read_tiered_kv_snapshot(r)?;
                    let dr = read_u16_vec(r, 1024)?;
                    let lg = read_f32_vec(r, 1024)?;
                    Ok((kv, dr, lg))
                })
                .unwrap();
            assert!(m4.has_logits && m4.has_drafter && m4.has_tiered_kv);
            assert_eq!(kv_out.cold_end, kv_sample.cold_end);
            assert_eq!(kv_out.cold_k_q, kv_sample.cold_k_q);
            assert_eq!(kv_out.sink_v, kv_sample.sink_v);
            assert_eq!(dr_out, vec![1u16, 2, 3, 4]);
            assert_eq!(logits_out, vec![1.25, -0.5, 3.75, 0.0]);

            // Extended prompt matches toks6 (strict prefix)
            let (i6, len6) = store
                .find_best(&[10, 20, 30, 40, 50, 60, 70], &[], 128, true)
                .unwrap();
            assert_eq!(len6, 6);
            let (_, p6) = store.load_stream(i6, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(p6, b"payload6");

            // max_pos cap smaller than 6 falls back to 4
            let (_, len_cap) = store
                .find_best(&[10, 20, 30, 40, 50, 60, 70], &[], 5, true)
                .unwrap();
            assert_eq!(len_cap, 4);

            // Vision disambiguation: img_a and img_b resolve to their exact distinct payloads, text-only misses!
            let dummy_embeds = [0u16; 8];
            let span_a = [VisionEmbedSpan {
                token_start: 1,
                token_len: 2,
                grid_thw: [1, 2, 2],
                embeds_bf16: &dummy_embeds,
                content_sha256: img_a,
            }];
            let span_b = [VisionEmbedSpan {
                token_start: 1,
                token_len: 2,
                grid_thw: [1, 2, 2],
                embeds_bf16: &dummy_embeds,
                content_sha256: img_b,
            }];
            assert!(store.find_best(&[1, 999, 999, 2], &[], 128, true).is_none());
            let (ia, _) = store.find_best(&[1, 999, 999, 2], &span_a, 128, true).unwrap();
            let (_, pa) = store.load_stream(ia, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(pa, b"imgA");
            let (ib, _) = store.find_best(&[1, 999, 999, 2], &span_b, 128, true).unwrap();
            let (_, pb) = store.load_stream(ib, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(pb, b"imgB");
        }

        // 3. Fingerprint and engine-kind isolation
        {
            let other_fp = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp ^ 1, 64 * 1024).unwrap();
            assert_eq!(other_fp.len(), 0);
            let other_eng = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Inkling2, fp, 64 * 1024).unwrap();
            assert_eq!(other_eng.len(), 0);
        }

        // 4. Bit-flip corruption in tokens/header BEFORE restart is caught by whole-record digest,
        //    and load_stream drops only its in-memory entry without unlinking the file on disk.
        {
            let store = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            let (i6, _) = store
                .find_best(&[10, 20, 30, 40, 50, 60, 70], &[], 128, true)
                .unwrap();
            let bad_path = dir.join(&store.entries[i6].name);
            let orig_raw = fs::read(&bad_path).unwrap();
            // Flip a token byte at offset 64 (inside tokens[]) before reopening!
            let mut tok_corrupt = orig_raw.clone();
            tok_corrupt[64] ^= 0x01;
            fs::write(&bad_path, &tok_corrupt).unwrap();
            let mut reopened = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            let (ic, _) = reopened
                .find_best(&[11, 20, 30, 40, 50, 60, 70], &[], 128, true)
                .unwrap();
            let err = reopened.load_stream(ic, |r| read_blob(r, 1024)).unwrap_err();
            assert!(err.to_string().contains("digest mismatch"), "unexpected err: {err}");
            assert!(bad_path.exists(), "load_stream must not unlink files on disk");

            // Also test corrupt oversized blob length inside payload: rejected against remaining() before allocation!
            let mut len_corrupt = orig_raw.clone();
            // Payload starts at 64 + 6*4 = 88; first 8 bytes are blob len
            len_corrupt[88..96].copy_from_slice(&(1024u64 * 1024 * 1024).to_le_bytes());
            fs::write(&bad_path, &len_corrupt).unwrap();
            let mut reopened2 = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            let (ic2, _) = reopened2
                .find_best(&[10, 20, 30, 40, 50, 60, 70], &[], 128, true)
                .unwrap();
            let err2 = reopened2.load_stream(ic2, |r| read_blob(r, MAX_DISK_BLOB_BYTES)).unwrap_err();
            assert!(err2.to_string().contains("remaining"), "expected remaining check err, got: {err2}");

            // Restore orig_raw so quota test below sees clean files
            fs::write(&bad_path, &orig_raw).unwrap();
        }

        // 5. Quota enforcement on open(), pre-publish oversized rejection, and LRU eviction
        {
            // Opening with max_bytes=350 must immediately evict down to <= 350 bytes!
            let mut store = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 350).unwrap();
            assert!(store.total_bytes() <= 350, "open() must enforce max_bytes quota");
            let before_len = store.len();

            // Oversized snapshot (> 350 bytes) must be skipped before publish without evicting existing entries!
            let toks_big = [77, 78, 79, 80];
            let meta_big = DiskPrefixMeta {
                tokens: &toks_big,
                vision_spans: &[],
                pos: 4,
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            store
                .save_stream(&meta_big, |w| write_blob(w, &[0x99; 400]))
                .unwrap();
            assert_eq!(store.len(), before_len, "oversized entry must not evict smaller entries");
            assert!(store.find_best(&toks_big, &[], 128, true).is_none());

            // Saving a 200-byte payload fits within 350 bytes and evicts older entries
            let toks_new = [99, 100, 101, 102];
            let meta_new = DiskPrefixMeta {
                tokens: &toks_new,
                vision_spans: &[],
                pos: 4,
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            store
                .save_stream(&meta_new, |w| write_blob(w, &[0x42; 200]))
                .unwrap();
            assert_eq!(store.len(), 1);
            assert!(store.total_bytes() <= 350);
            assert!(store.find_best(&toks_new, &[], 128, true).is_some());

            // Sibling writer saving no-logits for the same key must NOT downgrade on-disk with-logits!
            let mut sibling = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 350).unwrap();
            let meta_downgrade = DiskPrefixMeta {
                tokens: &toks_new,
                vision_spans: &[],
                pos: 4,
                has_logits: false,
                has_drafter: false,
                has_tiered_kv: false,
            };
            // Drop sibling's local entry so it actually exercises the on-disk lock check!
            sibling.drop_entry(0);
            sibling
                .save_stream(&meta_downgrade, |w| write_blob(w, &[0x11; 100]))
                .unwrap();
            // S14: When a sibling publishes a with-logits record after this process opened,
            // a no-logits save preserves it AND inserts/refreshes it in the local index!
            assert!(
                sibling.find_best(&toks_new, &[], 128, true).is_some(),
                "no-logits save preserving verified sibling record must refresh local index (S14)"
            );
            let mut verify = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 350).unwrap();
            let (iv, _) = verify.find_best(&toks_new, &[], 128, true).unwrap();
            let (mv, pv) = verify.load_stream(iv, |r| read_blob(r, 1024)).unwrap();
            assert!(mv.has_logits, "with-logits snapshot on disk must not be downgraded");
            assert_eq!(pv, vec![0x42; 200]);

            // S7 (oversized sibling upgrade): if a larger-quota sibling writes a >350-byte record
            // for `toks_new`, a 350-byte writer must NOT protect that oversized record or leave
            // disk over quota on either duplicate-save or no-logits-save early returns!
            {
                let mut big_sib = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 4096).unwrap();
                let meta_big_up = DiskPrefixMeta {
                    tokens: &toks_new,
                    vision_spans: &[],
                    pos: 4,
                    has_logits: true,
                    has_drafter: false,
                    has_tiered_kv: false,
                };
                big_sib.drop_entry(0);
                big_sib
                    .save_stream(&meta_big_up, |w| write_blob(w, &[0x66; 500]))
                    .unwrap();
                // Duplicate save by 350-byte `store` (still has `toks_new` locally) must evict the
                // oversized 588-byte sibling file AND write our 288-byte replacement payload (S7 + S19)!
                store
                    .save_stream(&meta_new, |w| write_blob(w, &[0x42; 200]))
                    .unwrap();
                let mut check_q = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
                assert!(
                    check_q.total_bytes() <= 350,
                    "duplicate save must not protect over-quota sibling file (got {} > 350)",
                    check_q.total_bytes()
                );
                let (iq, _) = check_q
                    .find_best(&toks_new, &[], 128, true)
                    .expect("duplicate save must write within-quota replacement payload (S19)");
                let (_, pq) = check_q.load_stream(iq, |r| read_blob(r, 1024)).unwrap();
                assert_eq!(pq, vec![0x42; 200], "reopened store must load replacement payload");

                // Repeat oversized sibling upgrade, then verify no-logits save by 350-byte writer
                // replaces the over-quota file with its within-quota 100-byte payload instead of preserving >350!
                big_sib.drop_entry(0);
                big_sib
                    .save_stream(&meta_big_up, |w| write_blob(w, &[0x66; 500]))
                    .unwrap();
                sibling.drop_entry(0);
                sibling
                    .save_stream(&meta_downgrade, |w| write_blob(w, &[0x11; 100]))
                    .unwrap();
                let mut check_q2 = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
                assert!(
                    check_q2.total_bytes() <= 350,
                    "no-logits save must not protect over-quota sibling file (got {} > 350)",
                    check_q2.total_bytes()
                );
                let (iq2, _) = check_q2
                    .find_best(&[99, 100, 101, 102, 103], &[], 128, true)
                    .expect("no-logits save must replace over-quota sibling file");
                let (_, pq2) = check_q2.load_stream(iq2, |r| read_blob(r, 1024)).unwrap();
                assert_eq!(pq2, vec![0x11; 100]);
                // Restore 200-byte `toks_new` for subsequent assertions
                store
                    .save_stream(&meta_new, |w| write_blob(w, &[0x42; 200]))
                    .unwrap();
            }

            // Sibling writer saving a second key must enforce shared 350-byte on-disk quota under lock!
            let toks_sib = [111, 112, 113, 114];
            let meta_sib = DiskPrefixMeta {
                tokens: &toks_sib,
                vision_spans: &[],
                pos: 4,
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            sibling
                .save_stream(&meta_sib, |w| write_blob(w, &[0x55; 200]))
                .unwrap();
            let after_sib = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            assert!(
                after_sib.total_bytes() <= 350,
                "shared lock eviction must keep on-disk bytes <= 350 (got {})",
                after_sib.total_bytes()
            );
            assert!(after_sib.find_best(&toks_sib, &[], 128, true).is_some());

            // Invalid vision spans must be rejected upfront by save_stream
            let bad_span = [VisionSpanKey {
                token_start: 2,
                token_len: 0,
                content_sha256: [0u8; 32],
            }];
            let bad_meta = DiskPrefixMeta {
                tokens: &toks_sib,
                vision_spans: &bad_span,
                pos: 4,
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            assert!(sibling.save_stream(&bad_meta, |w| write_blob(w, b"x")).is_err());

            // S7: Duplicate save after sibling evicted our file must rewrite the file (not return stale Ok)!
            // `store` still has `toks_new` in its local index even though `sibling` evicted it from disk!
            assert!(store.find_best(&toks_new, &[], 128, true).is_some());
            store
                .save_stream(&meta_new, |w| write_blob(w, &[0x42; 200]))
                .unwrap();
            let mut check_rewritten = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            let (irw, _) = check_rewritten.find_best(&toks_new, &[], 128, true).unwrap();
            let (_, prw) = check_rewritten.load_stream(irw, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(prw, vec![0x42; 200], "duplicate save must recreate sibling-evicted file");

            // S8: Corrupt with-logits file on disk must NOT block a healthy no-logits replacement!
            let p_corrupt = dir.join(&check_rewritten.entries[0].name);
            let mut bad_bytes = fs::read(&p_corrupt).unwrap();
            let last_i = bad_bytes.len() - 1;
            bad_bytes[last_i] ^= 0xFF;
            fs::write(&p_corrupt, &bad_bytes).unwrap();
            let mut replacer = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 350).unwrap();
            replacer.drop_entry(0);
            replacer
                .save_stream(&meta_downgrade, |w| write_blob(w, &[0x77; 100]))
                .unwrap();
            let mut after_rep = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 350).unwrap();
            let (irep, _) = after_rep.find_best(&[99, 100, 101, 102, 103], &[], 128, true).unwrap();
            let (mrep, prep) = after_rep.load_stream(irep, |r| read_blob(r, 1024)).unwrap();
            assert!(!mrep.has_logits);
            assert_eq!(prep, vec![0x77; 100], "healthy no-logits save must replace corrupt with-logits file");

            // S9 & S13: Abandoned unlocked staging file matching the exact staging schema is reclaimed,
            // locked live staging file is preserved, AND unrelated files containing `.m3tispfx.tmp.` survive!
            let abandoned = dir.join(
                "pfx_v2_qwen35_0123456789abcdef_fedcba9876543210_4.m3tispfx.tmp.99999.1.00001111222233334444555566667777",
            );
            fs::write(&abandoned, b"abandoned").unwrap();
            let unrelated1 = dir.join("backup.m3tispfx.tmp.keep");
            // Valid staging basename with only a short nonce (exercises nonce length validation, S21)
            let unrelated2 = dir.join(
                "pfx_v2_qwen35_0123456789abcdef_fedcba9876543210_4.m3tispfx.tmp.99999.1.0000",
            );
            fs::write(&unrelated1, b"user backup").unwrap();
            fs::write(&unrelated2, b"short nonce").unwrap();
            let live_tmp = dir.join(
                "pfx_v2_qwen35_0123456789abcdef_fedcba9876543210_4.m3tispfx.tmp.99999.2.aaaa1111222233334444555566667777",
            );
            let live_f = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&live_tmp)
                .unwrap();
            #[cfg(unix)]
            assert_eq!(unsafe { flock(live_f.as_raw_fd(), LOCK_EX) }, 0);
            let _reclaimed = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 350).unwrap();
            assert!(!abandoned.exists(), "unlocked abandoned staging file must be reclaimed");
            assert!(live_tmp.exists(), "locked live staging file must not be removed");
            assert!(unrelated1.exists(), "unrelated file backup.m3tispfx.tmp.keep must survive cleanup (S13)");
            assert!(unrelated2.exists(), "malformed staging-like filename must survive cleanup (S13)");
            drop(live_f);
            let _ = fs::remove_file(&live_tmp);
            let _ = fs::remove_file(&unrelated1);
            let _ = fs::remove_file(&unrelated2);
        }

        // S5: Shared 0755 dir, symlinked dir, symlinked lockfile rejected; retained dir_fd stays pinned across rename!
        {
            let shared_dir = std::env::temp_dir().join(format!(
                "m3tis_pfx_shared_test_{}_{}",
                std::process::id(),
                TMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&shared_dir);
            fs::create_dir_all(&shared_dir).unwrap();
            fs::set_permissions(&shared_dir, fs::Permissions::from_mode(0o755)).unwrap();
            let err = DiskPrefixStore::open(shared_dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024)
                .err()
                .expect("shared 0755 dir must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            assert_eq!(
                fs::metadata(&shared_dir).unwrap().permissions().mode() & 0o777,
                0o755,
                "existing shared directory permissions must never be mutated"
            );

            let sym_path = std::env::temp_dir().join(format!(
                "m3tis_pfx_sym_test_{}_{}",
                std::process::id(),
                TMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_file(&sym_path);
            std::os::unix::fs::symlink(&dir, &sym_path).unwrap();
            let sym_err = DiskPrefixStore::open(sym_path.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024)
                .err()
                .expect("symlinked cache dir must be rejected");
            assert_eq!(sym_err.kind(), io::ErrorKind::PermissionDenied);
            // Trailing slash AND non-UTF-8 basename + `/.` on a symlinked cache dir must ALSO be rejected (S5)!
            let sym_slash = PathBuf::from(format!("{}/", sym_path.display()));
            let sym_slash_err = DiskPrefixStore::open(sym_slash, DiskEngineKind::Qwen35, fp, 64 * 1024)
                .err()
                .expect("trailing-slash symlinked cache dir must be rejected");
            assert_eq!(sym_slash_err.kind(), io::ErrorKind::PermissionDenied);
            let _ = fs::remove_file(&sym_path);

            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                let non_utf8_name = format!("m3tis_pfx_nonutf8_{}_", std::process::id());
                let mut raw_leaf = non_utf8_name.into_bytes();
                raw_leaf.push(0xff);
                let non_utf8_sym = std::env::temp_dir().join(std::ffi::OsStr::from_bytes(&raw_leaf));
                let _ = fs::remove_file(&non_utf8_sym);
                std::os::unix::fs::symlink(&dir, &non_utf8_sym).unwrap();
                let mut dot_path = non_utf8_sym.as_os_str().as_bytes().to_vec();
                dot_path.extend_from_slice(b"/.");
                let sym_nonutf8_dot = PathBuf::from(std::ffi::OsStr::from_bytes(&dot_path));
                let dot_err = DiskPrefixStore::open(sym_nonutf8_dot, DiskEngineKind::Qwen35, fp, 64 * 1024)
                    .err()
                    .expect("non-UTF-8 symlink + /. must be rejected (S5)");
                assert_eq!(dot_err.kind(), io::ErrorKind::PermissionDenied);
                let _ = fs::remove_file(&non_utf8_sym);
            }

            // S22: Traverse-only (0o100) parent directory with private 0o700 child must succeed via O_PATH!
            {
                let trav_parent = std::env::temp_dir().join(format!(
                    "m3tis_pfx_trav_parent_{}_{}",
                    std::process::id(),
                    TMP_SEQ.fetch_add(1, Ordering::Relaxed)
                ));
                let _ = fs::remove_dir_all(&trav_parent);
                let mut db = fs::DirBuilder::new();
                db.mode(0o700);
                db.create(&trav_parent).unwrap();
                let child_cache = trav_parent.join("private_cache");
                db.create(&child_cache).unwrap();
                fs::set_permissions(&trav_parent, fs::Permissions::from_mode(0o100)).unwrap();
                let mut trav_store =
                    DiskPrefixStore::open(child_cache.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024)
                        .expect("0o700 cache under execute-only 0o100 parent must succeed (S22)");
                let trav_toks = [401, 402, 403, 404];
                let trav_meta = DiskPrefixMeta {
                    tokens: &trav_toks,
                    vision_spans: &[],
                    pos: 4,
                    has_logits: true,
                    has_drafter: false,
                    has_tiered_kv: false,
                };
                trav_store.save_stream(&trav_meta, |w| write_blob(w, b"trav-ok")).unwrap();
                let (it, _) = trav_store.find_best(&trav_toks, &[], 128, true).unwrap();
                let (_, pt) = trav_store.load_stream(it, |r| read_blob(r, 1024)).unwrap();
                assert_eq!(pt, b"trav-ok");
                drop(trav_store);
                fs::set_permissions(&trav_parent, fs::Permissions::from_mode(0o700)).unwrap();
                let _ = fs::remove_dir_all(&trav_parent);
            }

            // S20: A FIFO named `*.m3tispfx` inside the cache dir must not block open() or quota scans!
            #[cfg(target_os = "linux")]
            {
                unsafe extern "C" {
                    fn mkfifo(pathname: *const std::ffi::c_char, mode: u32) -> i32;
                }
                let fifo_path = dir.join("decoy_fifo.m3tispfx");
                let _ = fs::remove_file(&fifo_path);
                let cfifo = CString::new(fifo_path.to_str().unwrap()).unwrap();
                assert_eq!(unsafe { mkfifo(cfifo.as_ptr(), 0o600) }, 0);
                let _no_hang = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
                let _ = fs::remove_file(&fifo_path);
            }

            // Symlinked `.m3tispfx.lock` inside an otherwise private 0700 dir must fail open()!
            let lock_sym_dir = std::env::temp_dir().join(format!(
                "m3tis_pfx_locksym_test_{}_{}",
                std::process::id(),
                TMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&lock_sym_dir);
            let mut db = fs::DirBuilder::new();
            db.mode(0o700);
            db.create(&lock_sym_dir).unwrap();
            let decoy_target = shared_dir.join("decoy_lock");
            fs::write(&decoy_target, b"x").unwrap();
            std::os::unix::fs::symlink(&decoy_target, lock_sym_dir.join(".m3tispfx.lock")).unwrap();
            let lock_err = DiskPrefixStore::open(lock_sym_dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024)
                .err()
                .expect("symlinked .m3tispfx.lock must fail open()");
            assert_eq!(lock_err.kind(), io::ErrorKind::PermissionDenied);
            let _ = fs::remove_dir_all(&lock_sym_dir);
            let _ = fs::remove_dir_all(&shared_dir);

            // Pinning dir_fd: renaming the cache dir and putting a decoy 0755 dir at the old path
            // must NEVER redirect subsequent save/load operations into the decoy directory!
            let pin_dir = std::env::temp_dir().join(format!(
                "m3tis_pfx_pin_test_{}_{}",
                std::process::id(),
                TMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let moved_dir = std::env::temp_dir().join(format!(
                "m3tis_pfx_pin_moved_{}_{}",
                std::process::id(),
                TMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&pin_dir);
            let _ = fs::remove_dir_all(&moved_dir);
            let mut pinned = DiskPrefixStore::open(pin_dir.clone(), DiskEngineKind::Qwen35, fp, 64 * 1024).unwrap();
            fs::rename(&pin_dir, &moved_dir).unwrap();
            fs::create_dir(&pin_dir).unwrap();
            fs::set_permissions(&pin_dir, fs::Permissions::from_mode(0o755)).unwrap();

            let pin_toks = [301, 302, 303, 304];
            let pin_meta = DiskPrefixMeta {
                tokens: &pin_toks,
                vision_spans: &[],
                pos: 4,
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            pinned.save_stream(&pin_meta, |w| write_blob(w, b"pinned-ok")).unwrap();
            assert_eq!(
                fs::read_dir(&pin_dir).unwrap().count(),
                0,
                "replacement decoy dir must remain untouched after dir_fd pinning"
            );
            let (ip, _) = pinned.find_best(&pin_toks, &[], 128, true).unwrap();
            let (_, pp) = pinned.load_stream(ip, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(pp, b"pinned-ok");
            let _ = fs::remove_dir_all(&pin_dir);
            let _ = fs::remove_dir_all(&moved_dir);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drafter_upgrade_filter_and_single_drop_on_corrupt_load() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_pfx_drafter_test_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let fp = 0x5555_0000_0000_0001u64;
        let toks_a = [10, 11, 12, 13];
        let toks_b = [20, 21, 22, 23];

        {
            let mut store =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
            // Save scalar-only A (has_logits=true, has_drafter=false) and healthy B.
            let meta_a_scalar = DiskPrefixMeta {
                tokens: &toks_a,
                vision_spans: &[],
                pos: toks_a.len(),
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            store.save_stream(&meta_a_scalar, |w| write_blob(w, b"scalar-a")).unwrap();
            let meta_b = DiskPrefixMeta {
                tokens: &toks_b,
                vision_spans: &[],
                pos: toks_b.len(),
                has_logits: true,
                has_drafter: true,
                has_tiered_kv: false,
            };
            store.save_stream(&meta_b, |w| write_blob(w, b"mtp-b")).unwrap();

            // MTP query must skip scalar-only A.
            assert!(
                store
                    .find_best_keys_filtered(&toks_a, &[], 128, true, true)
                    .is_none()
            );

            // A drafter-only save (has_logits=false, has_drafter=true) must NOT overwrite a
            // logits-only record and discard exact-hit logits.
            let meta_a_drafter_only = DiskPrefixMeta {
                has_logits: false,
                has_drafter: true,
                ..meta_a_scalar
            };
            store.save_stream(&meta_a_drafter_only, |w| write_blob(w, b"drafter-no-logits")).unwrap();
            let (ia_exact, _) = store
                .find_best(&toks_a, &[], 128, true)
                .expect("exact logits-bearing record must survive drafter-only save");
            let (loaded_exact, payload_exact) = store.load_stream(ia_exact, |r| read_blob(r, 1024)).unwrap();
            assert!(loaded_exact.has_logits);
            assert_eq!(payload_exact, b"scalar-a");

            // Saving MTP-capable A WITH logits must upgrade the existing scalar-only record.
            let meta_a_mtp = DiskPrefixMeta {
                has_drafter: true,
                ..meta_a_scalar
            };
            store.save_stream(&meta_a_mtp, |w| write_blob(w, b"mtp-a")).unwrap();
            let (ia, matched) = store
                .find_best_keys_filtered(&toks_a, &[], 128, true, true)
                .expect("upgraded MTP entry must be selectable");
            assert_eq!(matched, toks_a.len());
            let (loaded, payload) = store.load_stream(ia, |r| read_blob(r, 1024)).unwrap();
            assert!(loaded.has_drafter);
            assert!(loaded.has_logits);
            assert_eq!(payload, b"mtp-a");

            // A later scalar-only save must NOT downgrade the MTP-capable on-disk record.
            store.save_stream(&meta_a_scalar, |w| write_blob(w, b"scalar-downgrade")).unwrap();
        }

        // Reopen across restart: A must still be MTP-capable and retain b"mtp-a".
        let mut reopened =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
        assert_eq!(reopened.len(), 2);
        let (ia, _) = reopened
            .find_best_keys_filtered(&toks_a, &[], 128, true, true)
            .expect("MTP entry must survive restart and resist scalar downgrade");
        let (loaded_a, payload_a) = reopened.load_stream(ia, |r| read_blob(r, 1024)).unwrap();
        assert!(loaded_a.has_drafter);
        assert_eq!(payload_a, b"mtp-a");

        // Corrupt entry 0 on disk; load_stream must drop ONLY entry 0 and keep entry 1 intact.
        let corrupt_name = reopened.entries[0].name.clone();
        let healthy_tokens = reopened.entries[1].tokens.clone();
        fs::write(dir.join(&corrupt_name), b"corrupt-bytes").unwrap();
        assert!(reopened.load_stream(0, |r| read_blob(r, 1024)).is_err());
        assert_eq!(reopened.len(), 1);
        let (ih, _) = reopened
            .find_best_keys_filtered(&healthy_tokens, &[], 128, true, true)
            .expect("unrelated healthy entry must remain indexed after corrupt load_stream");
        assert!(reopened.load_stream(ih, |r| read_blob(r, 1024)).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn akv_op_seq_hash_isolates_disk_entries_and_verifies_digest() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_pfx_akv_op_hash_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let fp = 0x55aa_1234_9988_7766u64;
        let toks = vec![10i32, 20, 30, 40, 50];
        let op_a = crate::akv::AkvCacheOps::normalize(&[(2, 4)], true, false)
            .unwrap()
            .op_seq_hash();
        let op_b = crate::akv::AkvCacheOps::normalize(&[(2, 4)], false, false)
            .unwrap()
            .op_seq_hash();
        assert_ne!(op_a, 0);
        assert_ne!(op_b, 0);
        assert_ne!(op_a, op_b);

        let meta = DiskPrefixMeta {
            tokens: &toks,
            vision_spans: &[],
            pos: toks.len(),
            has_logits: true,
            has_drafter: false,
            has_tiered_kv: false,
        };

        {
            let mut store =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 << 20).unwrap();
            store.save_stream(&meta, |w| write_blob(w, b"raw-kv")).unwrap();
            store
                .save_stream_with_op_hash(&meta, op_a, |w| write_blob(w, b"akv-repos-on"))
                .unwrap();
            store
                .save_stream_with_op_hash(&meta, op_b, |w| write_blob(w, b"akv-repos-off"))
                .unwrap();
            assert_eq!(store.len(), 3, "raw and distinct op_seq_hash entries must coexist");

            // Raw lookup returns ONLY raw-kv.
            let (i_raw, n_raw) = store.find_best(&toks, &[], 128, true).unwrap();
            assert_eq!(n_raw, toks.len());
            let (m_raw, p_raw) = store.load_stream(i_raw, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(m_raw.op_seq_hash, 0);
            assert_eq!(p_raw, b"raw-kv");

            // AKV lookups return only their matching op_seq_hash.
            let (i_a, _) = store
                .find_best_keys_for_op_hash(&toks, &[], 128, true, false, op_a)
                .unwrap();
            let (m_a, p_a) = store.load_stream(i_a, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(m_a.op_seq_hash, op_a);
            assert_eq!(p_a, b"akv-repos-on");

            let (i_b, _) = store
                .find_best_keys_for_op_hash(&toks, &[], 128, true, false, op_b)
                .unwrap();
            let (m_b, p_b) = store.load_stream(i_b, |r| read_blob(r, 1024)).unwrap();
            assert_eq!(m_b.op_seq_hash, op_b);
            assert_eq!(p_b, b"akv-repos-off");

            // Unseen op_seq_hash misses cleanly.
            assert!(store
                .find_best_keys_for_op_hash(&toks, &[], 128, true, false, op_a ^ op_b ^ 1)
                .is_none());
        }

        // Reopen across restart: all 3 entries survive and remain strictly isolated.
        let mut reopened =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 << 20).unwrap();
        assert_eq!(reopened.len(), 3);
        let (i_a, _) = reopened
            .find_best_keys_for_op_hash(&toks, &[], 128, true, false, op_a)
            .unwrap();
        let akv_a_fname = reopened.entries[i_a].name.clone();
        let (m_a, p_a) = reopened.load_stream(i_a, |r| read_blob(r, 1024)).unwrap();
        assert_eq!(m_a.op_seq_hash, op_a);
        assert_eq!(p_a, b"akv-repos-on");

        // Flip a bit inside the stored op_seq_hash (bytes 64 + 4*5 .. +8) -> digest/metadata check rejects it.
        let akv_path = dir.join(&akv_a_fname);
        let mut raw_bytes = fs::read(&akv_path).unwrap();
        let op_off = HEADER_BYTES as usize + toks.len() * 4;
        raw_bytes[op_off] ^= 0x01;
        fs::write(&akv_path, &raw_bytes).unwrap();
        let mut reopened_tampered =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen35, fp, 64 << 20).unwrap();
        let tampered_hash = op_a ^ 0x01;
        let (i_t, _) = reopened_tampered
            .find_best_keys_for_op_hash(&toks, &[], 128, true, false, tampered_hash)
            .expect("header scan indexes tampered hash before load_stream digest verification");
        assert!(
            reopened_tampered
                .load_stream(i_t, |r| read_blob(r, 1024))
                .is_err(),
            "tampered op_seq_hash must fail whole-record digest check on load_stream"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
