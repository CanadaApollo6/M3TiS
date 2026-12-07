//! Shared identity checks for expert packs referenced by slim safetensors bundles.

use m3tis_format::PackCatalog;
use m3tis_format::image::Sha256;
use m3tis_format::json::JsonVal;
use std::collections::HashSet;
use std::error::Error;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub(crate) const INDEX: &str = "model.safetensors.index.json";
const UNLOADED_FILES: [&str; 2] = ["mtp.safetensors", "adapter_model.safetensors"];

/// `SafetensorsIndex::open_dir` loads every shard in the directory, not just the ones the index
/// names, so a stale full shard beside a slim index would mix its tensors into the load.
pub(crate) fn check_shards(dir: &Path, index: &JsonVal, auxiliary: &[&str]) -> Result<(), Box<dyn Error>> {
    let listed: HashSet<&str> = index
        .get("weight_map")
        .and_then(JsonVal::as_obj)
        .ok_or_else(|| format!("{} has no weight_map", dir.join(INDEX).display()))?
        .iter()
        .filter_map(|(_, file)| file.as_str())
        .collect();
    let mut stray = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors")
            && !listed.contains(name.as_str())
            && !auxiliary.contains(&name.as_str())
            && !UNLOADED_FILES.contains(&name.as_str())
        {
            stray.push(name);
        }
    }
    if stray.is_empty() {
        return Ok(());
    }
    stray.sort();
    Err(format!(
        "{} holds safetensors files its {INDEX} does not list: {}. The loader reads every shard, so \
         move them out of the directory",
        dir.display(),
        stray.join(", ")
    )
    .into())
}

fn field<'a>(meta: &'a JsonVal, key: &str) -> std::result::Result<&'a JsonVal, String> {
    meta.get(key)
        .ok_or_else(|| format!("slim bundle metadata lacks {key}; rebuild it with tools/m3tis_bundle.py"))
}

fn uint(meta: &JsonVal, key: &str) -> std::result::Result<u64, String> {
    field(meta, key)?
        .as_f64()
        .filter(|v| *v >= 0. && v.fract() == 0.)
        .map(|v| v as u64)
        .ok_or_else(|| format!("slim bundle metadata has the wrong type for {key}: expected a non-negative integer"))
}

pub(crate) fn check_meta(meta: &JsonVal, catalog: &PackCatalog) -> std::result::Result<(), String> {
    let (bytes, layers, experts) =
        (uint(meta, "m3tis_pack_bytes")?, uint(meta, "m3tis_pack_layers")?, uint(meta, "m3tis_pack_experts")?);
    let k2 = field(meta, "m3tis_pack_k2")?
        .as_arr()
        .ok_or("slim bundle metadata has the wrong type for m3tis_pack_k2: expected an array")?;
    if (layers as usize, experts as usize) != (catalog.layers, catalog.experts_per_layer) {
        return Err(format!(
            "bundle expects a {layers} x {experts} pack, found {} x {}",
            catalog.layers, catalog.experts_per_layer
        ));
    }
    if bytes != catalog.file_bytes {
        return Err(format!("bundle expects a {bytes}-byte pack, found {} bytes", catalog.file_bytes));
    }
    if k2.len() != catalog.entries.len() * 3 {
        return Err(format!(
            "m3tis_pack_k2 has {} widths for {} pack components",
            k2.len(),
            catalog.entries.len() * 3
        ));
    }
    for (e, want) in catalog.entries.iter().zip(k2.chunks_exact(3)) {
        for (j, (c, w)) in e.components.iter().zip(want).enumerate() {
            if w.as_f64() != Some(c.k2 as f64) {
                return Err(format!(
                    "layer {} expert {} projection {j}: bundle scales are for k2={}, pack has k2={}",
                    e.layer,
                    e.expert,
                    w.as_f64().map_or("?".into(), |v| v.to_string()),
                    c.k2
                ));
            }
        }
    }
    Ok(())
}

/// Recompute the sampled content digest; it catches a pack with the right widths but other bytes.
pub(crate) fn check_sample(meta: &JsonVal, catalog: &PackCatalog, pack: &Path) -> std::result::Result<(), String> {
    let stride = uint(meta, "m3tis_pack_sample_stride")? as usize;
    let bytes = uint(meta, "m3tis_pack_sample_bytes")? as usize;
    let want = field(meta, "m3tis_pack_sample_sha256")?
        .as_str()
        .ok_or("slim bundle metadata has the wrong type for m3tis_pack_sample_sha256: expected a string")?;
    if stride == 0 || bytes == 0 || bytes > 1 << 20 {
        return Err(format!("m3tis_pack_sample_stride {stride} / m3tis_pack_sample_bytes {bytes} out of range"));
    }
    let f = File::open(pack).map_err(|e| format!("cannot open {}: {e}", pack.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; bytes];
    let components = catalog.entries.iter().flat_map(|e| e.components.iter());
    for c in components.step_by(stride) {
        let n = c.len.min(bytes);
        f.read_exact_at(&mut buf[..n], c.offset).map_err(|e| format!("cannot read {}: {e}", pack.display()))?;
        h.update(&buf[..n]);
    }
    let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        return Err(format!(
            "{} content differs from the pack this bundle was built with (sampled SHA-256 {got}, expected {want})",
            pack.display()
        ));
    }
    Ok(())
}
