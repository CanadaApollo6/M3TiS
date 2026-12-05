//! Builds an EXL3 checkpoint's routed-expert pack (`experts.m3tis`) from its safetensors shards
//! (`m3tis pack`, and automatically for EXL3 MoE checkpoints that ship without one, such as
//! Flash-Next and the Ornith-1.5-397B mirror).
//!
//! The output matches `tools/m3tis_pack.py` byte for byte: `M3TISPK1` for uniform 3-bit experts,
//! `M3TISPK2` for mixed whole-bit widths and `M3TISPK3` for half-bit widths. The pack is written
//! to `<pack>.partial` and renamed into place only once it is complete and synced. The loader
//! accepts only `*.m3tis` files, so an interrupted build never leaves a pack it would read.

use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_models::engine::{ModelArch, detect_model_arch};
use rustix::fs::{FlockOperation, flock, statvfs};
use std::collections::BTreeSet;
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub const PACK_NAME: &str = "experts.m3tis";
const PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
/// Free space kept beyond the pack itself.
const DISK_MARGIN: u64 = 1 << 30;
const TOC_RECORD: usize = 64;

fn align4k(n: u64) -> u64 {
    (n + 4095) & !4095
}

/// One expert projection's trellis inside a shard.
struct Trellis {
    shard: usize,
    offset: u64,
    bytes: u64,
    k2: u32,
}

/// Where every routed expert's trellises are, and the pack layout they get.
struct Plan {
    shards: Vec<PathBuf>,
    layers: usize,
    experts: usize,
    /// One entry per expert, layer-major: gate, up and down.
    tensors: Vec<[Trellis; 3]>,
    max_lens: [u64; 3],
    uniform: bool,
    half_bit: bool,
}

impl Plan {
    fn open(dir: &Path, force_indexed: bool) -> Result<Self> {
        let cfg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("config.json"))?)?;
        let text = cfg.get("text_config").unwrap_or(&cfg);
        let n_layers = text["num_hidden_layers"]
            .as_u64()
            .ok_or("config.json has no num_hidden_layers")? as usize;
        let experts = text
            .get("n_routed_experts")
            .or_else(|| text.get("num_experts"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(256) as usize;
        let index = SafetensorsIndex::open_dir(dir)?;
        let routed = |name: &str, prefix: &str| {
            name.starts_with(&format!("{prefix}layers."))
                && name.contains(".mlp.experts.")
                && name.ends_with(".trellis")
        };
        let prefix = ["model.language_model.", "model."]
            .into_iter()
            .find(|p| index.tensors.keys().any(|n| routed(n, p)))
            .ok_or_else(|| {
                format!(
                    "no routed-expert .trellis tensors in {}; is this an EXL3 MoE checkpoint?",
                    dir.display()
                )
            })?;
        let name = |layer: usize, expert: usize, proj: &str| {
            format!("{prefix}layers.{layer}.mlp.experts.{expert}.{proj}.trellis")
        };
        let moe: Vec<usize> = (0..n_layers)
            .filter(|&l| index.tensors.contains_key(&name(l, 0, PROJS[0])))
            .collect();
        if moe.is_empty() {
            return Err(format!("no MoE layers detected in {}", dir.display()).into());
        }
        let mut tensors = Vec::with_capacity(moe.len() * experts);
        let (mut max_lens, mut min_lens) = ([0u64; 3], [u64::MAX; 3]);
        let mut widths = BTreeSet::new();
        for &layer in &moe {
            for expert in 0..experts {
                let mut trellis = |p: usize| -> Result<Trellis> {
                    let n = name(layer, expert, PROJS[p]);
                    let loc = index
                        .tensors
                        .get(&n)
                        .ok_or_else(|| format!("missing tensor {n}"))?;
                    let s = &loc.shape;
                    if s.len() != 3 || s[2] % 8 != 0 || !(16..=128).contains(&s[2]) {
                        return Err(format!("invalid EXL3 trellis shape for {n}: {s:?}").into());
                    }
                    let (bytes, k2) = (loc.nbytes as u64, (s[2] / 8) as u32);
                    max_lens[p] = max_lens[p].max(bytes);
                    min_lens[p] = min_lens[p].min(bytes);
                    widths.insert(k2);
                    Ok(Trellis {
                        shard: loc.shard_idx,
                        offset: loc.file_offset,
                        bytes,
                        k2,
                    })
                };
                tensors.push([trellis(0)?, trellis(1)?, trellis(2)?]);
            }
        }
        Ok(Self {
            shards: index.shards.clone(),
            layers: moe.len(),
            experts,
            tensors,
            max_lens,
            uniform: max_lens == min_lens && widths == BTreeSet::from([6]) && !force_indexed,
            half_bit: widths.iter().any(|k2| k2 % 2 == 1),
        })
    }

    fn format(&self) -> &'static str {
        match (self.uniform, self.half_bit) {
            (true, _) => "M3TISPK1",
            (false, true) => "M3TISPK3",
            (false, false) => "M3TISPK2",
        }
    }

    fn total_bytes(&self) -> u64 {
        if self.uniform {
            4096 + self.tensors.len() as u64 * self.max_lens.map(align4k).iter().sum::<u64>()
        } else {
            let slabs: u64 = self
                .tensors
                .iter()
                .flatten()
                .map(|t| align4k(t.bytes))
                .sum();
            4096 + slabs + (self.tensors.len() * TOC_RECORD) as u64
        }
    }

    /// Write the pack to `out` from offset 0 and return its length.
    fn write(&self, out: &File, started: Instant) -> Result<u64> {
        let shards = self
            .shards
            .iter()
            .map(File::open)
            .collect::<std::io::Result<Vec<_>>>()?;
        let mut w = BufWriter::with_capacity(16 << 20, out);
        let strides = self.max_lens.map(align4k);
        let zeros = [0u8; 4096];
        let mut header = [0u8; 4096];
        header[..8].copy_from_slice(self.format().as_bytes());
        header[8..12].copy_from_slice(&(self.layers as u32).to_le_bytes());
        header[12..16].copy_from_slice(&(self.experts as u32).to_le_bytes());
        if self.uniform {
            for (i, v) in strides.iter().chain(&self.max_lens).enumerate() {
                header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
            }
            w.write_all(&header)?;
        } else {
            // The indexed header needs the TOC offset: it goes in after the slabs.
            w.write_all(&zeros)?;
        }
        let mut written = 4096u64;
        let mut toc = Vec::with_capacity(if self.uniform {
            0
        } else {
            self.tensors.len() * TOC_RECORD
        });
        let mut buf = Vec::new();
        for (key, expert) in self.tensors.iter().enumerate() {
            let mut record = [0u8; TOC_RECORD];
            for (p, t) in expert.iter().enumerate() {
                buf.resize(t.bytes as usize, 0);
                shards[t.shard].read_exact_at(&mut buf, t.offset)?;
                w.write_all(&buf)?;
                let stride = if self.uniform {
                    strides[p]
                } else {
                    align4k(t.bytes)
                };
                w.write_all(&zeros[..(stride - t.bytes) as usize])?;
                // "<QQQIIIIIIIBBB9x": offsets, lengths, aligned lengths, Zipf rank (the key), widths.
                record[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
                record[24 + 4 * p..28 + 4 * p].copy_from_slice(&(t.bytes as u32).to_le_bytes());
                record[36 + 4 * p..40 + 4 * p].copy_from_slice(&(stride as u32).to_le_bytes());
                record[52 + p] = if self.half_bit { t.k2 } else { t.k2 / 2 } as u8;
                written += stride;
            }
            record[48..52].copy_from_slice(&(key as u32).to_le_bytes());
            if !self.uniform {
                toc.extend_from_slice(&record);
            }
            let layer = (key + 1) / self.experts;
            if (key + 1) % self.experts == 0 && (layer % 6 == 0 || layer == self.layers) {
                let (gb, secs) = (written as f64 / 1e9, started.elapsed().as_secs_f64());
                println!(
                    "[m3tis pack]   layer {layer}/{} | {gb:.1} of {:.1} GB written in {secs:.1}s ({:.2} GB/s)",
                    self.layers,
                    self.total_bytes() as f64 / 1e9,
                    gb / secs.max(1e-6)
                );
            }
        }
        if !self.uniform {
            let toc_offset = written;
            w.write_all(&toc)?;
            written += toc.len() as u64;
            for (i, v) in [toc_offset, toc.len() as u64]
                .iter()
                .chain(&strides)
                .enumerate()
            {
                header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
            }
            w.seek(SeekFrom::Start(0))?;
            w.write_all(&header[..56])?;
        }
        w.flush()?;
        Ok(written)
    }
}

fn partial_path(pack: &Path) -> PathBuf {
    let mut name = pack.as_os_str().to_owned();
    name.push(".partial");
    PathBuf::from(name)
}

/// Build the routed-expert pack of the EXL3 checkpoint in `dir` at `pack`, replacing any file
/// there only once the new one is complete. `force_indexed` writes `M3TISPK2` even for uniform
/// 3-bit experts (`m3tis_pack.py --v2`).
pub fn build(dir: &Path, pack: &Path, force_indexed: bool) -> Result<PathBuf> {
    let started = Instant::now();
    let plan = Plan::open(dir, force_indexed)?;
    let need = plan.total_bytes();
    let partial = partial_path(pack);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&partial)
        .map_err(|e| format!("cannot write {}: {e}", partial.display()))?;
    flock(&file, FlockOperation::NonBlockingLockExclusive).map_err(|_| {
        format!(
            "another m3tis process is already building {}",
            pack.display()
        )
    })?;
    // A stale partial from an interrupted build is dead space: drop it before measuring.
    file.set_len(0)?;
    let parent = pack
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stat = statvfs(parent)?;
    let free = stat.f_bavail * stat.f_frsize;
    if free < need + DISK_MARGIN {
        drop(file);
        let _ = fs::remove_file(&partial);
        return Err(format!(
            "building {} needs {:.1} GB of free disk ({:.1} GB pack + 1 GiB headroom), but {} has {:.1} GB free. \
             Free some space and rerun, or build elsewhere with 'm3tis pack {} <dir>/{PACK_NAME}' and pass that path after the model.",
            pack.display(),
            (need + DISK_MARGIN) as f64 / 1e9,
            need as f64 / 1e9,
            parent.display(),
            free as f64 / 1e9,
            dir.display(),
        )
        .into());
    }
    // Packs are read with O_DIRECT: keep btrfs copy-on-write off, as m3tis_pack.py does.
    let _ = std::process::Command::new("chattr")
        .arg("+C")
        .arg(&partial)
        .stderr(std::process::Stdio::null())
        .status();
    println!(
        "[m3tis pack] building {} from the EXL3 shards: {} MoE layers x {} experts, {}, {:.1} GB",
        pack.display(),
        plan.layers,
        plan.experts,
        plan.format(),
        need as f64 / 1e9
    );
    let result = plan.write(&file, started).and_then(|written| {
        if written != need {
            return Err(format!("wrote {written} bytes, planned {need}").into());
        }
        file.sync_all()?;
        fs::rename(&partial, pack)?;
        if let Ok(d) = File::open(parent) {
            let _ = d.sync_all();
        }
        Ok(written)
    });
    match result {
        Ok(written) => {
            let secs = started.elapsed().as_secs_f64();
            println!(
                "[m3tis pack] done: {} ({:.1} GB in {secs:.1}s, {:.2} GB/s)",
                pack.display(),
                written as f64 / 1e9,
                written as f64 / 1e9 / secs.max(1e-6)
            );
            Ok(pack.to_path_buf())
        }
        Err(e) => {
            let _ = fs::remove_file(&partial);
            Err(format!("building {} failed: {e}", pack.display()).into())
        }
    }
}

fn has_pack(dir: &Path) -> Result<bool> {
    Ok(fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("m3tis")))
}

/// True when `dir` is an EXL3 MoE checkpoint whose loader reads routed experts from a `.m3tis`
/// pack: Flash-Next (`qwen4_exp`), Qwen3.5-MoE (Ornith-1.5) or GLM-5.3, with expert trellises in
/// its shards. Other checkpoints keep the loader's missing-pack error.
fn builds_pack(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && matches!(
            detect_model_arch(dir),
            Ok(ModelArch::Qwen4Exp | ModelArch::Qwen35Moe | ModelArch::Glm5Next)
        )
        && SafetensorsIndex::open_dir(dir).is_ok_and(|index| {
            index
                .tensors
                .keys()
                .any(|n| n.ends_with(".mlp.experts.0.gate_proj.trellis"))
        })
}

/// Some checkpoints ship without a pack (Flash-Next, the Ornith-1.5-397B mirror): build
/// `experts.m3tis` next to the shards when the directory has no `*.m3tis` file. Returns the new
/// pack's path.
pub fn ensure_pack(dir: &Path) -> Result<Option<PathBuf>> {
    if has_pack(dir)? || !builds_pack(dir) {
        return Ok(None);
    }
    println!(
        "[m3tis pack] {} has no expert pack; building {PACK_NAME} once from its EXL3 shards",
        dir.display()
    );
    build(dir, &dir.join(PACK_NAME), false).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(path: &Path, tensors: &[(&str, [usize; 3], u8)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, fill) in tensors {
            let bytes = shape.iter().product::<usize>() * 2;
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "I16", "shape": shape, "data_offsets": [data.len(), data.len() + bytes]}),
            );
            data.extend(std::iter::repeat_n(*fill, bytes));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(data);
        fs::write(path, out).unwrap();
    }

    /// Only pack-loading MoE architectures with expert trellises get a pack built, and only once.
    #[test]
    fn auto_build_needs_a_pack_loader_and_trellises() {
        for (model_type, suffix, builds) in [
            ("qwen3_5_moe", "trellis", true),
            ("qwen4_exp", "trellis", true),
            ("qwen3_5", "trellis", false),
            ("qwen3_5_moe", "weight", false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            fs::write(
                dir.path().join("config.json"),
                format!(r#"{{"text_config": {{"model_type": "{model_type}", "num_hidden_layers": 2, "num_experts": 1}}}}"#),
            )
            .unwrap();
            let names = PROJS.map(|p| format!("model.layers.1.mlp.experts.0.{p}.{suffix}"));
            let tensors: Vec<_> = names.iter().map(|n| (n.as_str(), [2, 4, 48], 7)).collect();
            shard(&dir.path().join("model.safetensors"), &tensors);
            let built = ensure_pack(dir.path()).unwrap();
            assert_eq!(built.is_some(), builds, "{model_type} {suffix}");
            assert!(ensure_pack(dir.path()).unwrap().is_none());
        }
    }

    /// Two MoE layers (1 and 2) of two experts, 3- and 4-bit widths: an `M3TISPK2` pack with
    /// each trellis 4K-aligned, the TOC after the slabs, and no partial file left behind.
    #[test]
    fn indexed_pack_layout() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 3, "num_experts": 2}}"#,
        )
        .unwrap();
        let mut tensors = Vec::new();
        let names: Vec<String> = (1..3)
            .flat_map(|l| {
                (0..2).flat_map(move |e| {
                    PROJS.map(|p| format!("model.layers.{l}.mlp.experts.{e}.{p}.trellis"))
                })
            })
            .collect();
        for (i, n) in names.iter().enumerate() {
            tensors.push((
                n.as_str(),
                [2, 4, if i % 2 == 0 { 48 } else { 64 }],
                i as u8 + 1,
            ));
        }
        shard(&dir.path().join("model.safetensors"), &tensors);
        let pack = build(dir.path(), &dir.path().join(PACK_NAME), false).unwrap();
        assert!(!partial_path(&pack).exists());
        let bytes = fs::read(&pack).unwrap();
        assert_eq!(&bytes[..8], b"M3TISPK2");
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 2);
        let toc_offset = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        assert_eq!(toc_offset, 4096 + 12 * 4096);
        assert_eq!(bytes.len(), toc_offset + 4 * TOC_RECORD);
        for key in 0..4 {
            let r = &bytes[toc_offset + key * TOC_RECORD..][..TOC_RECORD];
            for p in 0..3 {
                let i = key * 3 + p;
                let offset = u64::from_le_bytes(r[8 * p..8 * p + 8].try_into().unwrap()) as usize;
                let len =
                    u32::from_le_bytes(r[24 + 4 * p..28 + 4 * p].try_into().unwrap()) as usize;
                assert_eq!(offset, 4096 * (1 + i));
                assert_eq!(
                    len,
                    if i % 2 == 0 {
                        2 * 4 * 48 * 2
                    } else {
                        2 * 4 * 64 * 2
                    }
                );
                assert!(
                    bytes[offset..offset + len]
                        .iter()
                        .all(|&b| b == i as u8 + 1)
                );
                assert!(bytes[offset + len..offset + 4096].iter().all(|&b| b == 0));
                assert_eq!(r[52 + p], if i % 2 == 0 { 3 } else { 4 });
            }
            assert_eq!(
                u32::from_le_bytes(r[48..52].try_into().unwrap()),
                key as u32
            );
        }
    }
}
