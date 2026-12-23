//! Sequential Safetensors and Hugging Face index output. Only metadata is held in memory.
use crate::json::json_quote;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub nbytes: u64,
}

pub fn dtype_nbytes(dtype: &str, shape: &[usize]) -> Option<u64> {
    let size: u64 = match dtype {
        "BOOL" | "I8" | "U8" | "F8_E4M3" | "F8_E4M3FN" | "F8_E5M2" | "F8_E8M0" => 1,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        _ => return None,
    };
    shape.iter().try_fold(size, |n, &d| n.checked_mul(d as u64))
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason.into())
}

impl TensorMeta {
    fn entry(&self, offset: u64) -> io::Result<String> {
        if self.name == "__metadata__"
            || dtype_nbytes(&self.dtype, &self.shape) != Some(self.nbytes)
        {
            return Err(invalid(format!(
                "invalid tensor {}: {} {:?}, {} bytes",
                self.name, self.dtype, self.shape, self.nbytes
            )));
        }
        let end = offset
            .checked_add(self.nbytes)
            .ok_or_else(|| invalid("tensor offset overflow"))?;
        Ok(format!(
            r#"{}:{{"dtype":"{}","shape":{:?},"data_offsets":[{},{}]}}"#,
            json_quote(&self.name),
            self.dtype,
            self.shape,
            offset,
            end
        ))
    }
}

fn append_pairs(json: &mut String, pairs: &BTreeMap<String, String>, mut comma: bool) {
    for (key, value) in pairs {
        if comma {
            json.push(',');
        }
        write!(json, "{}:{}", json_quote(key), json_quote(value)).unwrap();
        comma = true;
    }
}

fn header_start(metadata: Option<&BTreeMap<String, String>>) -> String {
    let mut header = String::from("{");
    if let Some(meta) = metadata {
        header.push_str(r#""__metadata__":{"#);
        append_pairs(&mut header, meta, false);
        header.push('}');
    }
    header
}

/// Incremental exact on-disk size, including header, padding and length prefix.
#[derive(Clone, Copy)]
pub struct ShardSize {
    header: u64,
    payload: u64,
}

impl ShardSize {
    pub fn new(metadata: Option<&BTreeMap<String, String>>) -> Self {
        Self {
            header: header_start(metadata).len() as u64,
            payload: 0,
        }
    }

    pub fn with_tensor(self, tensor: &TensorMeta) -> io::Result<Self> {
        let entry = tensor.entry(self.payload)?;
        let header = self.header + u64::from(self.header > 1) + entry.len() as u64;
        let payload = self.payload + tensor.nbytes;
        payload
            .checked_add(8 + (header + 1).next_multiple_of(8))
            .ok_or_else(|| invalid("shard size overflow"))?;
        Ok(Self { header, payload })
    }

    pub fn bytes(self) -> u64 {
        8 + (self.header + 1).next_multiple_of(8) + self.payload
    }
}

struct PendingFile {
    temp: PathBuf,
    path: PathBuf,
    file: File,
}

impl PendingFile {
    fn create(path: &Path) -> io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let temp = path.with_file_name(format!(
            ".safetensors.{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let file = File::create_new(&temp)?;
        Ok(Self {
            temp,
            path: path.to_owned(),
            file,
        })
    }

    fn publish(mut self) -> io::Result<()> {
        self.file.sync_all()?;
        fs::rename(&self.temp, &self.path)?;
        self.temp.clear();
        Ok(())
    }
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        if !self.temp.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.temp);
        }
    }
}

pub struct SafetensorsShardWriter<'a> {
    pending: Option<PendingFile>,
    remaining: &'a [TensorMeta],
    expected_len: u64,
    buffer: Vec<u8>,
}

impl<'a> SafetensorsShardWriter<'a> {
    pub fn create(
        path: &Path,
        tensors: &'a [TensorMeta],
        metadata: Option<&BTreeMap<String, String>>,
    ) -> io::Result<Self> {
        let mut header = header_start(metadata);
        let mut offset = 0;
        let mut names = HashSet::new();
        for t in tensors {
            if !names.insert(&t.name) {
                return Err(invalid(format!("duplicate tensor {}", t.name)));
            }
            if header.len() > 1 {
                header.push(',');
            }
            header.push_str(&t.entry(offset)?);
            offset += t.nbytes;
        }
        header.push('}');
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let len = header.len() as u64;
        let expected_len = offset
            .checked_add(8 + len)
            .ok_or_else(|| invalid("shard size overflow"))?;
        let mut pending = PendingFile::create(path)?;
        pending.file.write_all(&len.to_le_bytes())?;
        pending.file.write_all(header.as_bytes())?;
        Ok(Self {
            pending: Some(pending),
            remaining: tensors,
            expected_len,
            buffer: Vec::new(),
        })
    }

    /// Supply exactly one tensor in plan order. For a file slice, use `Read::take`.
    pub fn copy_from_reader(&mut self, mut reader: impl Read) -> io::Result<()> {
        self.write_next(|file, buf, size| {
            if buf.is_empty() {
                buf.resize(8 << 20, 0);
            }
            let mut left = size;
            while left > 0 {
                let len = left.min(buf.len() as u64) as usize;
                reader.read_exact(&mut buf[..len])?;
                file.write_all(&buf[..len])?;
                left -= len as u64;
            }
            if reader.read(&mut [0])? != 0 {
                return Err(invalid("excess tensor bytes"));
            }
            Ok(())
        })
    }

    /// Stream a transformed tensor through the shard's scratch buffer. A short
    /// or oversized write invalidates the entire pending shard.
    pub fn write_tensor_with(
        &mut self,
        emit: impl FnOnce(&mut dyn Write, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        self.write_next(|file, buf, size| {
            buf.resize(8 << 20, 0);
            let start = file.stream_position()?;
            emit(file, buf)?;
            if file.stream_position()? - start != size {
                return Err(invalid("wrong tensor byte count"));
            }
            Ok(())
        })
    }

    pub fn write_tensor_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.write_next(|file, _, size| {
            if size != bytes.len() as u64 {
                return Err(invalid("wrong tensor byte count"));
            }
            file.write_all(bytes)
        })
    }

    fn write_next(
        &mut self,
        write: impl FnOnce(&mut File, &mut Vec<u8>, u64) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut pending = self
            .pending
            .take()
            .ok_or_else(|| invalid("writer failed"))?;
        let (tensor, rest) = self
            .remaining
            .split_first()
            .ok_or_else(|| invalid("unexpected tensor"))?;
        write(&mut pending.file, &mut self.buffer, tensor.nbytes)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", tensor.name)))?;
        self.remaining = rest;
        self.pending = Some(pending);
        Ok(())
    }

    pub fn finish(self) -> io::Result<()> {
        let pending = self.pending.ok_or_else(|| invalid("writer failed"))?;
        if !self.remaining.is_empty() || pending.file.metadata()?.len() != self.expected_len {
            return Err(invalid("incomplete safetensors shard"));
        }
        pending.publish()
    }
}

/// Serialize separately so a dry run can account for the exact index size.
pub fn safetensors_index_json(
    total_size: u64,
    weight_map: &BTreeMap<String, String>,
    extra_metadata: &BTreeMap<String, String>,
) -> io::Result<String> {
    if extra_metadata.contains_key("total_size") {
        return Err(invalid("total_size is reserved"));
    }
    let mut json = format!(r#"{{"metadata":{{"total_size":{total_size}"#);
    append_pairs(&mut json, extra_metadata, true);
    json.push_str(r#"},"weight_map":{"#);
    append_pairs(&mut json, weight_map, false);
    json.push_str("}}\n");
    Ok(json)
}

pub fn write_safetensors_index(
    path: &Path,
    total_size: u64,
    weight_map: &BTreeMap<String, String>,
    extra_metadata: &BTreeMap<String, String>,
) -> io::Result<()> {
    let json = safetensors_index_json(total_size, weight_map, extra_metadata)?;
    let mut pending = PendingFile::create(path)?;
    pending.file.write_all(json.as_bytes())?;
    pending.publish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{json::parse_json, safetensors::SafetensorsIndex};

    fn temp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("m3tis-write-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn multiple_shards_alignment_escaping_and_index() -> io::Result<()> {
        let dir = temp("shards");
        let mut map = BTreeMap::new();
        let meta = BTreeMap::from([("test\n".into(), "a\t\\\"☀".into())]);
        let mut total = 0;
        for (i, types) in [["F8_E4M3", "F8_E8M0", "U8"], ["I8", "BF16", "F32"]]
            .iter()
            .enumerate()
        {
            let name = format!("model-{i}.safetensors");
            let tensors: Vec<_> = types
                .iter()
                .map(|&dtype| TensorMeta {
                    name: format!("x\\\"{dtype}"),
                    dtype: dtype.to_string(),
                    shape: vec![3],
                    nbytes: dtype_nbytes(dtype, &[3]).unwrap(),
                })
                .collect();
            let path = dir.join(&name);
            let mut w = SafetensorsShardWriter::create(&path, &tensors, Some(&meta))?;
            let mut size = ShardSize::new(Some(&meta));
            for (j, t) in tensors.iter().enumerate() {
                let bytes = vec![j as u8; t.nbytes as usize];
                if j == 0 {
                    w.write_tensor_bytes(&bytes)?;
                } else {
                    w.copy_from_reader(&bytes[..])?;
                }
                size = size.with_tensor(t)?;
                map.insert(t.name.clone(), name.clone());
                total += t.nbytes;
            }
            assert!(!path.exists());
            w.finish()?;
            let raw = fs::read(path)?;
            assert_eq!(raw.len() as u64, size.bytes());
            let len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            assert_eq!(len % 8, 0);
            let header = parse_json(&raw[8..8 + len]).unwrap();
            assert_eq!(
                header.get("__metadata__").unwrap().get_str("test\n"),
                Some("a\t\\\"☀")
            );
        }
        let path = dir.join("model.safetensors.index.json");
        write_safetensors_index(&path, total, &map, &meta)?;
        let index = parse_json(&fs::read(path)?).unwrap();
        assert_eq!(
            index.get("metadata").unwrap().get_i64("total_size"),
            Some(total as i64)
        );
        let shards = SafetensorsIndex::open_dir(&dir)?;
        assert_eq!(shards.shards.len(), 2);
        for (name, shard) in map {
            assert_eq!(
                index.get("weight_map").unwrap().get_str(&name),
                Some(shard.as_str())
            );
            let loc = shards.get(&name)?;
            assert_eq!(loc.shape, [3]);
            let j = match loc.dtype.as_str() {
                "F8_E4M3" | "I8" => 0,
                "F8_E8M0" | "BF16" => 1,
                _ => 2,
            };
            assert_eq!(shards.read_vec(&name)?, vec![j; loc.nbytes]);
        }
        fs::remove_dir_all(dir)
    }

    #[test]
    fn multi_buffer_stream_and_malformed_transform() -> io::Result<()> {
        let dir = temp("stream");
        let path = dir.join("model.safetensors");
        let len = (8 << 20) + 3;
        let plan = [TensorMeta {
            name: "bytes".into(),
            dtype: "U8".into(),
            shape: vec![len],
            nbytes: len as u64,
        }];
        let mut w = SafetensorsShardWriter::create(&path, &plan, None)?;
        w.copy_from_reader(io::repeat(42).take(len as u64))?;
        w.finish()?;
        let mut buf = [0; 7];
        SafetensorsIndex::open_dir(&dir)?.read_range("bytes", len - buf.len(), &mut buf)?;
        assert_eq!(buf, [42; 7]);
        let mut w = SafetensorsShardWriter::create(&path, &plan, None)?;
        assert!(w.write_tensor_with(|out, _| out.write_all(&[0])).is_err());
        assert_eq!(fs::read_dir(&dir)?.count(), 1);
        assert_eq!(dtype_nbytes("F32", &[usize::MAX, 2]), None);
        assert_eq!(dtype_nbytes("unknown", &[]), None);
        fs::remove_dir_all(dir)
    }

    #[test]
    fn rejects_invalid_sizes_and_never_publishes_partial_output() -> io::Result<()> {
        let dir = temp("bad");
        let path = dir.join("existing");
        fs::write(&path, b"kept")?;
        let t = TensorMeta {
            name: "x".into(),
            dtype: "BF16".into(),
            shape: vec![1],
            nbytes: 2,
        };
        let plan = [t.clone()];
        for len in [1, 3] {
            let mut w = SafetensorsShardWriter::create(&path, &plan, None)?;
            assert!(w.copy_from_reader(&vec![1; len][..]).is_err());
            assert!(w.finish().is_err());
        }
        let mut w = SafetensorsShardWriter::create(&path, &plan, None)?;
        assert!(w.write_tensor_bytes(&[]).is_err());
        assert!(
            SafetensorsShardWriter::create(&path, &plan, None)?
                .finish()
                .is_err()
        );
        assert!(SafetensorsShardWriter::create(&path, &[t.clone(), t.clone()], None).is_err());
        assert!(
            SafetensorsShardWriter::create(&path, &[TensorMeta { nbytes: 1, ..t }], None).is_err()
        );
        assert_eq!(fs::read(&path)?, b"kept");
        assert_eq!(fs::read_dir(&dir)?.count(), 1);
        fs::remove_dir_all(dir)
    }
}
