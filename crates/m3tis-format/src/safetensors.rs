//! Minimal zero-dependency Safetensors multi-shard index + reader.
//! Parses every `*.safetensors` header in a checkpoint directory in milliseconds without touching
//! payload pages, enabling direct pread of scales (`suh`/`svh`), routers, and dense tensors.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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
    pub tensors: HashMap<String, TensorLoc>,
    header_digest: u64,
    track_digest: bool,
    read_digest: AtomicU64,
}

impl SafetensorsIndex {
    /// Open a single explicit `.safetensors` file (e.g., `adapter_model.safetensors` or `mtp.safetensors`).
    pub fn open_file(path: &Path) -> io::Result<Self> {
        Self::open_files(vec![path.to_path_buf()])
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
        Self::open_files(shards)
    }

    fn open_files(shards: Vec<PathBuf>) -> io::Result<Self> {
        let mut files = Vec::with_capacity(shards.len());
        let mut tensors = HashMap::new();
        let mut header_digest = 0xcbf29ce484222325u64;
        for (shard_idx, path) in shards.iter().enumerate() {
            let mut f = File::open(path)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            if hdr_len > 256 * 1024 * 1024 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "safetensors header too large"));
            }
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes)?;
            header_digest = fast_digest_bytes(header_digest, &hdr_bytes);
            let hdr_str = std::str::from_utf8(&hdr_bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let data_base = 8u64 + hdr_len as u64;
            parse_safetensors_header(hdr_str, shard_idx, data_base, &mut tensors)?;
            files.push(f);
        }
        Ok(Self {
            shards,
            files,
            tensors,
            header_digest,
            track_digest: false,
            read_digest: AtomicU64::new(header_digest),
        })
    }

    pub fn enable_content_digest(&mut self) {
        self.track_digest = true;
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
    fn record_read(&self, name: &str, byte_offset: usize, data: &[u8]) {
        if self.track_digest {
            let mut h = fast_digest_bytes(0x517cc1b727220a95 ^ (byte_offset as u64), name.as_bytes());
            h = fast_digest_bytes(h, data);
            let prev = self.read_digest.load(Ordering::Relaxed);
            self.read_digest
                .store(fast_mix_u64(prev.rotate_left(7) ^ h), Ordering::Relaxed);
        }
    }

    pub fn get(&self, name: &str) -> io::Result<&TensorLoc> {
        self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor: {name}"))
        })
    }

    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let loc = self.get(name)?;
        if dst.len() != loc.nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("size mismatch for {name}: dst={} tensor={}", dst.len(), loc.nbytes),
            ));
        }
        self.files[loc.shard_idx].read_exact_at(dst, loc.file_offset)?;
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
        self.files[loc.shard_idx].read_exact_at(dst, loc.file_offset + byte_offset as u64)?;
        self.record_read(name, byte_offset, dst);
        Ok(())
    }

    pub fn read_vec(&self, name: &str) -> io::Result<Vec<u8>> {
        let loc = self.get(name)?;
        let mut out = vec![0u8; loc.nbytes];
        self.files[loc.shard_idx].read_exact_at(&mut out, loc.file_offset)?;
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
                    file_offset: data_base + off_start,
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
            n = n * 10 + (b[*i] - b'0') as u64;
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
