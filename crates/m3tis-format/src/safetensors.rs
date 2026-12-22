//! Minimal zero-dependency Safetensors multi-shard index + reader.
//! Parses every `*.safetensors` header in a checkpoint directory in milliseconds without touching
//! payload pages, enabling direct pread of scales (`suh`/`svh`), routers, and dense tensors.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

#[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
const O_DIRECT: i32 = 0o40000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECT: i32 = 0o200000;

struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new(size: usize) -> io::Result<Self> {
        let sz = size.max(4096).next_multiple_of(4096);
        let layout = std::alloc::Layout::from_size_align(sz, 4096)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bad aligned layout"))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "aligned O_DIRECT alloc failed"));
        }
        Ok(Self { ptr, layout })
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

fn open_direct_matching(path: &Path, buffered: &File) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        let bmeta = buffered.metadata().ok()?;
        let df = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path)
            .ok()?;
        let dmeta = df.metadata().ok()?;
        if dmeta.dev() == bmeta.dev() && dmeta.ino() == bmeta.ino() && dmeta.is_file() {
            Some(df)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (path, buffered);
        None
    }
}

fn pread_direct_exact_into_aligned(
    df: &File,
    abs_off: u64,
    chunk_len: usize,
    aligned_buf: &mut [u8],
) -> io::Result<(usize, usize)> {
    debug_assert!((aligned_buf.as_ptr() as usize) % 4096 == 0);
    let aligned_off = abs_off & !4095u64;
    let head_pad = (abs_off - aligned_off) as usize;
    let need_end = head_pad
        .checked_add(chunk_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "O_DIRECT range overflow"))?;
    let read_len = need_end.next_multiple_of(4096);
    if read_len > aligned_buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "O_DIRECT staging buffer too small",
        ));
    }
    let mut got = 0usize;
    while got < need_end {
        let n = match df.read_at(&mut aligned_buf[got..read_len], aligned_off + got as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during O_DIRECT safetensors read",
                ));
            }
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        got += n;
    }
    Ok((head_pad, need_end))
}

#[inline]
fn fast_mix_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
pub fn fast_digest_bytes(mut h: u64, data: &[u8]) -> u64 {
    h = fast_mix_u64(h ^ (data.len() as u64));
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = h.rotate_left(13).wrapping_mul(0x9e3779b97f4a7c15) ^ w;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        h = h.rotate_left(13).wrapping_mul(0x9e3779b97f4a7c15) ^ u64::from_le_bytes(tail);
    }
    fast_mix_u64(h)
}

/// Chunk-exact streaming tensor digest matching `SafetensorsIndex::record_read(name, 0, full_tensor)`
/// bit-for-bit across arbitrary chunk boundaries (as long as all non-final chunks are 8-byte aligned).
pub struct TensorDigestStream {
    active: bool,
    h: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl TensorDigestStream {
    pub fn update(&mut self, mut data: &[u8]) {
        if !self.active || data.is_empty() {
            return;
        }
        if self.tail_len > 0 {
            let need = 8 - self.tail_len;
            if data.len() < need {
                self.tail[self.tail_len..self.tail_len + data.len()].copy_from_slice(data);
                self.tail_len += data.len();
                return;
            }
            self.tail[self.tail_len..8].copy_from_slice(&data[..need]);
            self.h = self
                .h
                .rotate_left(13)
                .wrapping_mul(0x9e3779b97f4a7c15)
                ^ u64::from_le_bytes(self.tail);
            self.tail_len = 0;
            data = &data[need..];
        }
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            self.h = self.h.rotate_left(13).wrapping_mul(0x9e3779b97f4a7c15) ^ w;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    fn finish(mut self) -> Option<u64> {
        if !self.active {
            return None;
        }
        if self.tail_len > 0 {
            let mut tail = [0u8; 8];
            tail[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
            self.h = self
                .h
                .rotate_left(13)
                .wrapping_mul(0x9e3779b97f4a7c15)
                ^ u64::from_le_bytes(tail);
        }
        Some(fast_mix_u64(self.h))
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

/// Ask the Linux kernel to drop cached file pages immediately so multi-gigabyte sequential
/// model/pack reads never bloat cgroup memory or trigger `systemd-oomd`.
pub fn drop_page_cache(file: &File) {
    #[cfg(target_os = "linux")]
    unsafe {
        const POSIX_FADV_DONTNEED: i32 = 4;
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

#[derive(Debug, Clone)]
pub struct TensorLoc {
    pub shard_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub nbytes: usize,
}

pub struct SafetensorsIndex {
    pub shards: Vec<PathBuf>,
    files: Vec<File>,
    direct_files: Vec<Option<File>>,
    pub tensors: HashMap<String, TensorLoc>,
    header_digest: u64,
    track_digest: bool,
    read_digest: AtomicU64,
    read_log: Mutex<Option<Vec<u64>>>,
}

impl SafetensorsIndex {
    const HEADER_SEED: u64 = 0xcbf29ce484222325;

    pub(crate) fn matches_single_header(&self, header: &[u8]) -> bool {
        self.shards.len() == 1 && self.header_digest == fast_digest_bytes(Self::HEADER_SEED, header)
    }

    /// Open a single explicit `.safetensors` file (e.g., `adapter_model.safetensors` or `mtp.safetensors`).
    pub fn open_file(path: &Path) -> io::Result<Self> {
        Self::open_files(vec![path.to_path_buf()], false)
    }

    /// Open all `*.safetensors` files in `dir` except auxiliary standalone files (like `mtp.safetensors`)
    /// when standard model shards are present.
    pub fn open_dir(dir: &Path) -> io::Result<Self> {
        let mut shards: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        if shards.len() > 1 {
            let filtered: Vec<PathBuf> = shards
                .iter()
                .filter(|p| {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    name != "mtp.safetensors" && name != "adapter_model.safetensors"
                })
                .cloned()
                .collect();
            if !filtered.is_empty() {
                shards = filtered;
            }
        }
        if shards.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no *.safetensors found in {}", dir.display()),
            ));
        }
        Self::open_files(shards, true)
    }

    fn open_files(paths: Vec<PathBuf>, checkpoint: bool) -> io::Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        let mut direct_files = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        let mut header_digest = Self::HEADER_SEED;
        for path in paths {
            let mut f = File::open(&path)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            if hdr_len > 256 * 1024 * 1024 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "safetensors header too large"));
            }
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes)?;
            let hdr_str = std::str::from_utf8(&hdr_bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            // A colocated patch or probe may sit in the checkpoint dir. Never include its
            // payload or header in the base weights or their cache identity.
            if checkpoint
                && (hdr_str.contains("\"m3tis_patch_format\"")
                    || hdr_str.contains("\"m3tis_probe_format\""))
                && crate::json::parse_json(&hdr_bytes).is_ok_and(|root| {
                    root.get("__metadata__").is_some_and(|m| {
                        m.get("m3tis_patch_format").is_some()
                            || m.get("m3tis_probe_format").is_some()
                    })
                })
            {
                continue;
            }
            let shard_idx = shards.len();
            header_digest = fast_digest_bytes(header_digest, &hdr_bytes);
            let data_base = 8u64 + hdr_len as u64;
            parse_safetensors_header(hdr_str, shard_idx, data_base, &mut tensors)?;
            let df = open_direct_matching(&path, &f);
            shards.push(path);
            files.push(f);
            direct_files.push(df);
        }
        if shards.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no checkpoint shards found"));
        }
        Ok(Self {
            shards,
            files,
            direct_files,
            tensors,
            header_digest,
            track_digest: false,
            read_digest: AtomicU64::new(header_digest),
            read_log: Mutex::new(None),
        })
    }

    pub fn enable_content_digest(&mut self) {
        self.track_digest = true;
    }

    #[inline]
    pub fn raw_read_digest(&self) -> u64 {
        self.read_digest.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_raw_read_digest(&self, state: u64) {
        self.read_digest.store(state, Ordering::Relaxed);
    }

    /// Start capturing per-read tensor hashes so an out-of-order phase load (e.g. dense before experts)
    /// can replay the exact interleaved base digest order later.
    pub fn begin_read_hash_log(&self) {
        if let Ok(mut g) = self.read_log.lock() {
            *g = Some(Vec::new());
        }
    }

    /// Stop capturing and return all per-read tensor hashes recorded since `begin_read_hash_log`.
    pub fn take_read_hash_log(&self) -> Vec<u64> {
        self.read_log
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_default()
    }

    /// Fold a previously captured list of per-read tensor hashes into the current `read_digest`.
    pub fn replay_read_hashes(&self, hashes: &[u64]) {
        if self.track_digest {
            let mut state = self.read_digest.load(Ordering::Relaxed);
            for &h in hashes {
                state = fast_mix_u64(state.rotate_left(7) ^ h);
            }
            self.read_digest.store(state, Ordering::Relaxed);
        }
    }

    pub fn content_digest(&self) -> u64 {
        fast_mix_u64(self.header_digest ^ self.read_digest.load(Ordering::Relaxed))
    }

    /// Hash filesystem identity metadata `(dev, ino, len, mtime, ctime)` of every open shard fd so
    /// even lazily streamed shards (e.g. on-demand vision towers) invalidate cached prefixes if modified.
    pub fn shards_meta_digest(&self) -> io::Result<u64> {
        use std::os::unix::fs::MetadataExt;
        let mut h = 0x517c_c1b7_2722_0a95u64 ^ self.header_digest;
        for f in &self.files {
            let meta = f.metadata()?;
            let mut mb = [0u8; 56];
            mb[0..8].copy_from_slice(&meta.dev().to_le_bytes());
            mb[8..16].copy_from_slice(&meta.ino().to_le_bytes());
            mb[16..24].copy_from_slice(&meta.len().to_le_bytes());
            mb[24..32].copy_from_slice(&meta.mtime().to_le_bytes());
            mb[32..40].copy_from_slice(&meta.mtime_nsec().to_le_bytes());
            mb[40..48].copy_from_slice(&meta.ctime().to_le_bytes());
            mb[48..56].copy_from_slice(&meta.ctime_nsec().to_le_bytes());
            h = fast_digest_bytes(h, &mb);
        }
        Ok(h)
    }

    #[inline]
    fn fold_tensor_hash(&self, h: u64) {
        let prev = self.read_digest.load(Ordering::Relaxed);
        self.read_digest
            .store(fast_mix_u64(prev.rotate_left(7) ^ h), Ordering::Relaxed);
        if let Ok(mut g) = self.read_log.lock() {
            if let Some(ref mut log) = *g {
                log.push(h);
            }
        }
    }

    #[inline]
    fn record_read(&self, name: &str, byte_offset: usize, data: &[u8]) {
        if self.track_digest {
            let mut h = fast_digest_bytes(0x517cc1b727220a95 ^ (byte_offset as u64), name.as_bytes());
            h = fast_digest_bytes(h, data);
            self.fold_tensor_hash(h);
        }
    }

    pub fn get(&self, name: &str) -> io::Result<&TensorLoc> {
        self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor: {name}"))
        })
    }

    /// Borrow the already-open shard `File` descriptor hashed by `shards_meta_digest()`.
    pub fn shard_file(&self, shard_idx: usize) -> io::Result<&File> {
        self.files.get(shard_idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("safetensors shard_idx {shard_idx} out of range"),
            )
        })
    }

    fn read_exact_fast(&self, shard_idx: usize, abs_off: u64, dst: &mut [u8]) -> io::Result<()> {
        const DIRECT_THRESHOLD: usize = 4 * 1024 * 1024;
        const STAGE_CHUNK: usize = 8 * 1024 * 1024;
        if dst.len() >= DIRECT_THRESHOLD {
            if let Some(df) = self.direct_files[shard_idx].as_ref() {
                if let Ok(mut stage) = AlignedBuf::new(STAGE_CHUNK + 8192) {
                    let sbuf = stage.as_mut_slice();
                    let mut off = 0usize;
                    let mut direct_ok = true;
                    while off < dst.len() {
                        let chunk = (dst.len() - off).min(STAGE_CHUNK);
                        match pread_direct_exact_into_aligned(df, abs_off + off as u64, chunk, sbuf) {
                            Ok((head, end)) => {
                                dst[off..off + chunk].copy_from_slice(&sbuf[head..end]);
                                off += chunk;
                            }
                            Err(_) => {
                                direct_ok = false;
                                break;
                            }
                        }
                    }
                    if direct_ok {
                        return Ok(());
                    }
                }
            }
        }
        self.files[shard_idx].read_exact_at(dst, abs_off)
    }

    /// Begin a chunked whole-tensor digest stream that matches `read_vec(name)` bit-for-bit.
    pub fn begin_tensor_digest(&self, name: &str, total_bytes: usize) -> TensorDigestStream {
        if !self.track_digest {
            return TensorDigestStream {
                active: false,
                h: 0,
                tail: [0u8; 8],
                tail_len: 0,
            };
        }
        let h0 = fast_digest_bytes(0x517cc1b727220a95u64, name.as_bytes());
        TensorDigestStream {
            active: true,
            h: fast_mix_u64(h0 ^ (total_bytes as u64)),
            tail: [0u8; 8],
            tail_len: 0,
        }
    }

    /// Commit a completed [`TensorDigestStream`] into `self`'s cumulative read digest.
    pub fn finish_tensor_digest(&self, stream: TensorDigestStream) {
        if let Some(h) = stream.finish() {
            self.fold_tensor_hash(h);
        }
    }

    /// Read `[byte_offset .. byte_offset + chunk_len)` of `name` directly into `aligned_buf`
    /// using Linux `O_DIRECT` when available, without mutating `read_digest` (caller feeds a
    /// [`TensorDigestStream`] so chunked reads match `read_vec` bit-for-bit).
    pub fn read_tensor_direct_raw(
        &self,
        name: &str,
        byte_offset: usize,
        chunk_len: usize,
        aligned_buf: &mut [u8],
    ) -> io::Result<(usize, usize)> {
        let loc = self.get(name)?;
        if byte_offset.saturating_add(chunk_len) > loc.nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "range out of bounds for {name}: off={byte_offset} len={chunk_len} tensor={}",
                    loc.nbytes
                ),
            ));
        }
        if chunk_len > aligned_buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "destination buffer too small for {name}: dst={} need={chunk_len}",
                    aligned_buf.len()
                ),
            ));
        }
        if chunk_len == 0 {
            return Ok((0, 0));
        }
        if chunk_len >= 4096 && (aligned_buf.as_ptr() as usize) % 4096 == 0 {
            if let Some(df) = self.direct_files[loc.shard_idx].as_ref() {
                if let Ok((head, end)) = pread_direct_exact_into_aligned(
                    df,
                    loc.file_offset + byte_offset as u64,
                    chunk_len,
                    aligned_buf,
                ) {
                    return Ok((head, end));
                }
            }
        }
        self.files[loc.shard_idx]
            .read_exact_at(&mut aligned_buf[..chunk_len], loc.file_offset + byte_offset as u64)?;
        Ok((0, chunk_len))
    }

    /// Read `[byte_offset .. byte_offset + chunk_len)` of `name` directly into a caller-supplied
    /// 4096-byte-aligned buffer (`aligned_buf`, e.g. `PinnedHostBuf` with `>= chunk_len + 8192` bytes)
    /// using Linux `O_DIRECT` when available, falling back seamlessly to buffered `pread` otherwise.
    /// Returns `(start, end)` indices inside `aligned_buf` holding the exact requested bytes.
    pub fn read_tensor_direct(
        &self,
        name: &str,
        byte_offset: usize,
        chunk_len: usize,
        aligned_buf: &mut [u8],
    ) -> io::Result<(usize, usize)> {
        let (head, end) = self.read_tensor_direct_raw(name, byte_offset, chunk_len, aligned_buf)?;
        self.record_read(name, byte_offset, &aligned_buf[head..end]);
        Ok((head, end))
    }

    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let loc = self.get(name)?;
        if dst.len() != loc.nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("size mismatch for {name}: dst={} tensor={}", dst.len(), loc.nbytes),
            ));
        }
        self.read_exact_fast(loc.shard_idx, loc.file_offset, dst)?;
        self.record_read(name, 0, dst);
        Ok(())
    }

    pub fn read_range(&self, name: &str, byte_offset: usize, dst: &mut [u8]) -> io::Result<()> {
        let loc = self.get(name)?;
        if byte_offset.saturating_add(dst.len()) > loc.nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "range out of bounds for {name}: off={byte_offset} len={} tensor={}",
                    dst.len(),
                    loc.nbytes
                ),
            ));
        }
        self.read_exact_fast(loc.shard_idx, loc.file_offset + byte_offset as u64, dst)?;
        self.record_read(name, byte_offset, dst);
        Ok(())
    }

    pub fn read_vec(&self, name: &str) -> io::Result<Vec<u8>> {
        let loc = self.get(name)?;
        let mut out = vec![0u8; loc.nbytes];
        self.read_exact_fast(loc.shard_idx, loc.file_offset, &mut out)?;
        self.record_read(name, 0, &out);
        Ok(out)
    }

    /// Release all read-once safetensors shard pages from the Linux page cache.
    pub fn release_page_cache(&self) {
        for f in &self.files {
            drop_page_cache(f);
        }
    }
}

impl Drop for SafetensorsIndex {
    fn drop(&mut self) {
        self.release_page_cache();
    }
}

// Fast minimal JSON scanner tailored specifically for safetensors header schema:
// { "<name>": { "dtype": "F16", "shape": [a, b], "data_offsets": [b0, b1] }, ... }
fn parse_safetensors_header(
    s: &str,
    shard_idx: usize,
    data_base: u64,
    out: &mut HashMap<String, TensorLoc>,
) -> io::Result<()> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    skip_ws(bytes, &mut i);
    expect_byte(bytes, &mut i, b'{')?;
    loop {
        skip_ws(bytes, &mut i);
        if i >= bytes.len() || bytes[i] == b'}' {
            break;
        }
        let key = parse_json_str(bytes, &mut i)?;
        skip_ws(bytes, &mut i);
        expect_byte(bytes, &mut i, b':')?;
        skip_ws(bytes, &mut i);
        if key == "__metadata__" {
            skip_json_value(bytes, &mut i)?;
        } else {
            expect_byte(bytes, &mut i, b'{')?;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut off_start = 0u64;
            let mut off_end = 0u64;
            loop {
                skip_ws(bytes, &mut i);
                if i >= bytes.len() || bytes[i] == b'}' {
                    i += 1;
                    break;
                }
                let field = parse_json_str(bytes, &mut i)?;
                skip_ws(bytes, &mut i);
                expect_byte(bytes, &mut i, b':')?;
                skip_ws(bytes, &mut i);
                match field.as_str() {
                    "dtype" => dtype = parse_json_str(bytes, &mut i)?,
                    "shape" => {
                        let vals = parse_u64_array(bytes, &mut i)?;
                        shape = vals.into_iter().map(|v| v as usize).collect();
                    }
                    "data_offsets" => {
                        let vals = parse_u64_array(bytes, &mut i)?;
                        if vals.len() != 2 || vals[1] < vals[0] {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad data_offsets"));
                        }
                        off_start = vals[0];
                        off_end = vals[1];
                    }
                    _ => skip_json_value(bytes, &mut i)?,
                }
                skip_ws(bytes, &mut i);
                if i < bytes.len() && bytes[i] == b',' {
                    i += 1;
                }
            }
            out.insert(
                key,
                TensorLoc {
                    shard_idx,
                    dtype,
                    shape,
                    file_offset: data_base.checked_add(off_start).ok_or_else(||
                        io::Error::new(io::ErrorKind::InvalidData, "safetensors offset overflow"))?,
                    nbytes: (off_end - off_start) as usize,
                },
            );
        }
        skip_ws(bytes, &mut i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    Ok(())
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn expect_byte(b: &[u8], i: &mut usize, want: u8) -> io::Result<()> {
    if *i < b.len() && b[*i] == want {
        *i += 1;
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, "malformed safetensors json"))
    }
}

fn parse_json_str(b: &[u8], i: &mut usize) -> io::Result<String> {
    expect_byte(b, i, b'"')?;
    let start = *i;
    *i += crate::zero_kernels::json_scan_delimiter(&b[start..]);
    let mut out = String::new();
    let mut escaped = false;
    while *i < b.len() {
        let ch = b[*i];
        *i += 1;
        if escaped {
            out.push(ch as char);
            escaped = false;
        } else if ch == b'\\' {
            if out.is_empty() && *i - 1 > start {
                out.push_str(std::str::from_utf8(&b[start..*i - 1]).unwrap_or(""));
            }
            escaped = true;
        } else if ch == b'"' {
            if out.is_empty() {
                return Ok(std::str::from_utf8(&b[start..*i - 1])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    .to_string());
            }
            return Ok(out);
        } else if !out.is_empty() {
            out.push(ch as char);
        }
    }
    Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unterminated json string"))
}

fn parse_u64_array(b: &[u8], i: &mut usize) -> io::Result<Vec<u64>> {
    expect_byte(b, i, b'[')?;
    let mut out = Vec::new();
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b']' {
            *i += 1;
            break;
        }
        let mut n = 0u64;
        let mut any = false;
        while *i < b.len() && b[*i].is_ascii_digit() {
            n = n.checked_mul(10).and_then(|n| n.checked_add((b[*i] - b'0') as u64))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "safetensors integer overflow"))?;
            *i += 1;
            any = true;
        }
        if !any {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected int in array"));
        }
        out.push(n);
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' {
            *i += 1;
        }
    }
    Ok(out)
}

fn skip_json_value(b: &[u8], i: &mut usize) -> io::Result<()> {
    skip_ws(b, i);
    if *i >= b.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof skipping json"));
    }
    match b[*i] {
        b'"' => {
            let _ = parse_json_str(b, i)?;
            Ok(())
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            while *i < b.len() {
                match b[*i] {
                    b'"' => {
                        let _ = parse_json_str(b, i)?;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *i += 1;
                        if depth == 0 {
                            return Ok(());
                        }
                    }
                    _ => *i += 1,
                }
            }
            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unclosed json container"))
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                *i += 1;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_string_scanner_preserves_utf8_escapes_and_eof() {
        let prefix = "é".repeat(2048);
        let input = format!("\"{prefix}\\\"tail\",");
        let mut i = 0;
        assert_eq!(
            parse_json_str(input.as_bytes(), &mut i).unwrap(),
            format!("{prefix}\"tail")
        );
        assert_eq!(input.as_bytes()[i], b',');
        assert_eq!(
            parse_json_str(&input.as_bytes()[..i - 1], &mut 0)
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        let mut bad = [b'"'; 66];
        bad[1..65].fill(0xff);
        assert_eq!(
            parse_json_str(&bad, &mut 0).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut payload = Vec::new();
        let mut hdr = String::from("{");
        for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if idx > 0 {
                hdr.push(',');
            }
            let off0 = payload.len();
            payload.extend_from_slice(bytes);
            let off1 = payload.len();
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{off0},{off1}]}}"
            ));
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn tensor_digest_stream_matches_read_vec_across_arbitrary_chunks() {
        let path = std::env::temp_dir().join(format!(
            "m3tis_st_digest_test_{}.safetensors",
            std::process::id()
        ));
        let data_a: Vec<u8> = (0..137u32).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let data_b: Vec<u8> = (0..10_003u32).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        write_test_safetensors(
            &path,
            &[
                ("t.a", "U8", &[data_a.len()], &data_a),
                ("t.b", "U8", &[data_b.len()], &data_b),
            ],
        );

        let mut st_ref = SafetensorsIndex::open_file(&path).unwrap();
        st_ref.enable_content_digest();
        assert_eq!(st_ref.read_vec("t.a").unwrap(), data_a);
        let mid_raw = st_ref.raw_read_digest();
        assert_eq!(st_ref.read_vec("t.b").unwrap(), data_b);
        let ref_digest = st_ref.content_digest();

        // Stream t.a in odd unaligned chunks and t.b in 4096-byte aligned + tail chunks.
        let mut st_stream = SafetensorsIndex::open_file(&path).unwrap();
        st_stream.enable_content_digest();
        let mut ds_a = st_stream.begin_tensor_digest("t.a", data_a.len());
        let mut stage = AlignedBuf::new(16384).unwrap();
        let mut off = 0usize;
        for &step in &[1usize, 3, 5, 7, 13, 29, 79] {
            let chunk = step.min(data_a.len() - off);
            let (h, e) = st_stream
                .read_tensor_direct_raw("t.a", off, chunk, stage.as_mut_slice())
                .unwrap();
            ds_a.update(&stage.as_mut_slice()[h..e]);
            off += chunk;
        }
        assert_eq!(off, data_a.len());
        st_stream.finish_tensor_digest(ds_a);
        assert_eq!(st_stream.raw_read_digest(), mid_raw);

        let mut ds_b = st_stream.begin_tensor_digest("t.b", data_b.len());
        let mut off_b = 0usize;
        while off_b < data_b.len() {
            let chunk = (data_b.len() - off_b).min(4096);
            let (h, e) = st_stream
                .read_tensor_direct_raw("t.b", off_b, chunk, stage.as_mut_slice())
                .unwrap();
            ds_b.update(&stage.as_mut_slice()[h..e]);
            off_b += chunk;
        }
        st_stream.finish_tensor_digest(ds_b);
        assert_eq!(st_stream.content_digest(), ref_digest);

        // Verify short destination buffer fails cleanly with InvalidInput instead of panicking.
        let mut tiny = [0u8; 4];
        let err = st_stream
            .read_tensor_direct("t.a", 0, 16, &mut tiny)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        // Verify intermediate raw digest restore matches full read_vec sequence.
        let mut st_restore = SafetensorsIndex::open_file(&path).unwrap();
        st_restore.enable_content_digest();
        st_restore.set_raw_read_digest(mid_raw);
        let _ = st_restore.read_vec("t.b").unwrap();
        assert_eq!(st_restore.content_digest(), ref_digest);

        // Verify out-of-order phase capture + replay reproduces interleaved base digest bit-for-bit.
        let mut st_phase = SafetensorsIndex::open_file(&path).unwrap();
        st_phase.enable_content_digest();
        let start_raw = st_phase.raw_read_digest();
        st_phase.begin_read_hash_log();
        let _ = st_phase.read_vec("t.a").unwrap();
        let log_a = st_phase.take_read_hash_log();
        assert_eq!(log_a.len(), 1);
        st_phase.set_raw_read_digest(start_raw);
        st_phase.replay_read_hashes(&log_a);
        let _ = st_phase.read_vec("t.b").unwrap();
        assert_eq!(st_phase.content_digest(), ref_digest);

        let _ = fs::remove_file(&path);
    }
}
