//! Ties the expert pack to the checkpoint's routed expert scales before anything is uploaded.
//!
//! A full checkpoint keeps the routed trellises, so each pack component is compared with its
//! tensor's shape. A slim bundle drops them, so `tools/m3tis_bundle.py` records the pack it was
//! built against in the `metadata` of `model.safetensors.index.json` instead:
//! `m3tis_pack_bytes`, `m3tis_pack_layers`, `m3tis_pack_experts`, `m3tis_pack_k2` (one EXL3
//! half-bit width per component, gate/up/down for each expert in pack order), and a SHA-256 of
//! the first `m3tis_pack_sample_bytes` of every `m3tis_pack_sample_stride`-th component.
use super::{PREFIX, Qwen4Dims, Result};
use m3tis_format::PackCatalog;
use m3tis_format::image::Sha256;
use m3tis_format::json::{JsonVal, parse_json};
use m3tis_format::safetensors::SafetensorsIndex;
use std::collections::HashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const INDEX: &str = "model.safetensors.index.json";
/// Read by `NgramStore` by name; the EXL3 index does not list it.
const NGRAM_FILE: &str = "ngram_embedding.safetensors";
/// Skipped by `SafetensorsIndex::open_dir` when model shards are present.
const UNLOADED_FILES: [&str; 2] = ["mtp.safetensors", "adapter_model.safetensors"];

/// Check `pack` against the checkpoint in `dir`: geometry per component, and for a slim bundle
/// the identity its index records.
#[cfg(test)]
pub(super) fn check(
    dir: &Path,
    st: &SafetensorsIndex,
    catalog: &PackCatalog,
    pack: &Path,
    dims: Qwen4Dims,
) -> Result<()> {
    let raw = read_index_bytes(dir)?;
    check_with_index_bytes(dir, st, catalog, pack, raw.as_deref(), dims)
}

/// Same as [`check`], but parses caller-supplied `model.safetensors.index.json` bytes so the
/// loader can hash and validate the exact same buffer without reopening the pathname.
pub(super) fn check_with_index_bytes(
    dir: &Path,
    st: &SafetensorsIndex,
    catalog: &PackCatalog,
    pack: &Path,
    index_raw: Option<&[u8]>,
    dims: Qwen4Dims,
) -> Result<()> {
    let path = dir.join(INDEX);
    let index = match index_raw {
        Some(raw) => Some(
            parse_json(raw).map_err(|e| format!("cannot parse {}: {e}", path.display()))?,
        ),
        None => None,
    };
    if let Some(index) = &index {
        check_shards(dir, index)?;
    }
    if catalog.layers != dims.num_layers || catalog.experts_per_layer != dims.num_experts {
        return Err(format!(
            "expected a {} x {} Qwen4 pack, found {} x {}",
            dims.num_layers, dims.num_experts, catalog.layers, catalog.experts_per_layer
        )
        .into());
    }
    let (mut present, mut first_missing) = (0usize, None);
    for e in &catalog.entries {
        for (j, projection) in ["gate", "up", "down"].iter().enumerate() {
            let c = e.components[j];
            // Grouped expert kernels are compiled for whole-bit widths plus 2.5 bpw (k2=5) and 3.5 bpw (k2=7).
            if c.k2 % 2 == 1 && !matches!(c.k2, 5 | 7) {
                return Err(format!(
                    "{} layer {} expert {} {projection}: no grouped EXL3 kernel for k2={}",
                    dims.arch.as_str(), e.layer, e.expert, c.k2
                )
                .into());
            }
            let key = format!("{PREFIX}layers.{}.mlp.experts.{}.{projection}_proj", e.layer, e.expert);
            let (k, n) = if j == 2 { (dims.moe_inter, dims.d) } else { (dims.d, dims.moe_inter) };
            let shape = [k / 16, n / 16, c.k2 as usize * 8];
            // Slim bundles drop the routed trellises that the pack holds; full checkpoints keep them.
            let trellis_ok = match st.tensors.get(&format!("{key}.trellis")) {
                Some(t) => {
                    present += 1;
                    t.shape == shape && t.dtype == "I16" && t.nbytes == c.len
                }
                None => {
                    first_missing.get_or_insert_with(|| format!("{key}.trellis"));
                    true
                }
            };
            if !trellis_ok
                || c.len != shape.iter().product::<usize>() * 2
                || !st.tensors.contains_key(&format!("{key}.mul1"))
            {
                return Err(format!("expert pack geometry disagrees with {key}").into());
            }
        }
    }
    let Some(missing) = first_missing else { return Ok(()) };
    if present > 0 {
        return Err(format!(
            "missing tensor: {missing}. {} holds {present} other routed trellises, so it is neither a \
             full checkpoint nor a slim bundle",
            dir.display()
        )
        .into());
    }
    // Without the trellises, only the bundle's recorded identity ties the pack to the shards' scales.
    let path = dir.join(INDEX);
    let index = index.ok_or_else(|| format!("slim bundle without routed trellises needs {}", path.display()))?;
    let meta = index.get("metadata").unwrap_or(&JsonVal::Null);
    let at = |e: String| format!("{}: {e}", path.display());
    check_meta(meta, catalog).map_err(at)?;
    check_sample(meta, catalog, pack).map_err(at)?;
    Ok(())
}

pub(super) fn read_index_bytes(dir: &Path) -> Result<Option<Vec<u8>>> {
    let path = dir.join(INDEX);
    match std::fs::read(&path) {
        Ok(raw) => Ok(Some(raw)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {}: {e}", path.display()).into()),
    }
}

/// `SafetensorsIndex::open_dir` loads every shard in the directory, not just the ones the index
/// names, so a stale full shard beside a slim index would mix its tensors into the load.
fn check_shards(dir: &Path, index: &JsonVal) -> Result<()> {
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
            && name != NGRAM_FILE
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

pub(super) fn check_meta(meta: &JsonVal, catalog: &PackCatalog) -> std::result::Result<(), String> {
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
pub(super) fn check_sample(meta: &JsonVal, catalog: &PackCatalog, pack: &Path) -> std::result::Result<(), String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::{ComponentSpan, ExpertEntry, PackVersion};

    fn catalog(k2: &[u8]) -> PackCatalog {
        let span = |k2| ComponentSpan { offset: 4096, len: 4096, aligned_len: 4096, k2 };
        PackCatalog {
            version: PackVersion::V3HalfBit,
            layers: 1,
            experts_per_layer: k2.len() / 3,
            max_strides: [4096; 3],
            file_bytes: 12_288,
            entries: k2
                .chunks_exact(3)
                .enumerate()
                .map(|(i, w)| ExpertEntry {
                    key: i,
                    layer: 0,
                    expert: i as u16,
                    zipf_rank: i as u32,
                    components: [span(w[0]), span(w[1]), span(w[2])],
                })
                .collect(),
        }
    }

    fn meta(json: &str) -> JsonVal {
        parse_json(json.as_bytes()).unwrap()
    }

    const GOOD: &str = r#"{"m3tis_pack_bytes":12288,"m3tis_pack_layers":1,"m3tis_pack_experts":2,"m3tis_pack_k2":[5,5,5,6,6,6]}"#;

    #[test]
    fn matching_pack_passes() {
        check_meta(&meta(GOOD), &catalog(&[5, 5, 5, 6, 6, 6])).unwrap();
    }

    #[test]
    fn wrong_width_pack_with_same_geometry_fails() {
        let err = check_meta(&meta(GOOD), &catalog(&[5, 5, 5, 6, 5, 6])).unwrap_err();
        assert!(err.contains("expert 1 projection 1"), "{err}");
    }

    #[test]
    fn size_and_shape_mismatches_fail() {
        let mut other = catalog(&[5, 5, 5, 6, 6, 6]);
        other.file_bytes += 4096;
        assert!(check_meta(&meta(GOOD), &other).unwrap_err().contains("12288-byte"));
        let mut other = catalog(&[5, 5, 5, 6, 6, 6]);
        other.layers = 2;
        assert!(check_meta(&meta(GOOD), &other).unwrap_err().contains("1 x 2 pack"));
        let short = GOOD.replace("[5,5,5,6,6,6]", "[5,5,5]");
        assert!(check_meta(&meta(&short), &catalog(&[5, 5, 5, 6, 6, 6])).unwrap_err().contains("3 widths"));
    }

    #[test]
    fn missing_and_mistyped_metadata_fail_with_distinct_messages() {
        let pack = catalog(&[5, 5, 5, 6, 6, 6]);
        for key in ["m3tis_pack_bytes", "m3tis_pack_layers", "m3tis_pack_experts", "m3tis_pack_k2"] {
            let JsonVal::Obj(fields) = meta(GOOD) else { unreachable!() };
            let without = JsonVal::Obj(fields.iter().filter(|(k, _)| k != key).cloned().collect());
            let err = check_meta(&without, &pack).unwrap_err();
            assert!(err.contains("lacks") && err.contains(key), "{err}");
            let mistyped = JsonVal::Obj(
                fields.into_iter().map(|(k, v)| if k == key { (k, JsonVal::Str("5".into())) } else { (k, v) }).collect(),
            );
            let err = check_meta(&mistyped, &pack).unwrap_err();
            assert!(err.contains("wrong type") && err.contains(key), "{err}");
        }
        assert!(check_meta(&JsonVal::Null, &pack).is_err());
    }

    #[test]
    fn sample_digest_catches_same_width_wrong_bytes() {
        let path = std::env::temp_dir().join(format!("m3tis_pack_identity_{}.bin", std::process::id()));
        let mut data = vec![0u8; 4096 + 3 * 4096];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i * 31 % 251) as u8;
        }
        std::fs::write(&path, &data).unwrap();
        let mut cat = catalog(&[6, 6, 6]);
        for (j, c) in cat.entries[0].components.iter_mut().enumerate() {
            c.offset = 4096 + 4096 * j as u64;
        }
        // Stride 2 samples components 0 and 2, 1 KiB each.
        let mut h = Sha256::new();
        h.update(&data[4096..5120]);
        h.update(&data[12288..13312]);
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        let good = meta(&format!(
            r#"{{"m3tis_pack_sample_stride":2,"m3tis_pack_sample_bytes":1024,"m3tis_pack_sample_sha256":"{hex}"}}"#
        ));
        check_sample(&good, &cat, &path).unwrap();
        data[12288 + 7] ^= 1;
        std::fs::write(&path, &data).unwrap();
        let err = check_sample(&good, &cat, &path).unwrap_err();
        assert!(err.contains("content differs"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// `M3TIS_QWEN4_CHECK_DIR=<checkpoint or slim bundle> cargo test --release -p m3tis-models
    /// --lib real_dir_check -- --ignored --nocapture` times the whole pre-upload check.
    #[test]
    #[ignore = "needs a Flash-Next checkpoint on disk"]
    fn real_dir_check() {
        let dir = std::path::PathBuf::from(std::env::var("M3TIS_QWEN4_CHECK_DIR").unwrap());
        let pack = dir.join("experts.m3tis");
        let t = std::time::Instant::now();
        let st = SafetensorsIndex::open_dir(&dir).unwrap();
        let opened = t.elapsed().as_secs_f64();
        let cfg = crate::qwen4_exp::Qwen4ExpConfig::load(&dir).unwrap();
        let catalog = PackCatalog::open(&pack).unwrap();
        check(&dir, &st, &catalog, &pack, cfg.dims).unwrap();
        let total = t.elapsed().as_secs_f64();
        println!("{}: shard headers {opened:.3} s, catalog + check {:.3} s", dir.display(), total - opened);
    }

    #[test]
    fn stray_shards_beside_the_index_fail() {
        let dir = std::env::temp_dir().join(format!("m3tis_stray_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let index = meta(r#"{"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#);
        for name in ["model-00001-of-00001.safetensors", NGRAM_FILE, "mtp.safetensors"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        check_shards(&dir, &index).unwrap();
        std::fs::write(dir.join("model-00003-of-00006.safetensors"), b"").unwrap();
        let err = check_shards(&dir, &index).unwrap_err().to_string();
        assert!(err.contains("model-00003-of-00006.safetensors"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
