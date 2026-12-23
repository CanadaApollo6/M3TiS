//! Ties the expert pack to the checkpoint's routed expert scales before anything is uploaded.
//!
//! A full checkpoint keeps the routed trellises, so each pack component is compared with its
//! tensor's shape. A slim bundle drops them, so `tools/m3tis_bundle.py` records the pack it was
//! built against in the `metadata` of `model.safetensors.index.json` instead:
//! `m3tis_pack_bytes`, `m3tis_pack_layers`, `m3tis_pack_experts`, `m3tis_pack_k2` (one EXL3
//! half-bit width per component, gate/up/down for each expert in pack order), and a SHA-256 of
//! the first `m3tis_pack_sample_bytes` of every `m3tis_pack_sample_stride`-th component.
use super::{PREFIX, Qwen4Dims, Result};
use crate::pack_identity::{INDEX, check_meta, check_sample, check_shards};
use m3tis_format::PackCatalog;
use m3tis_format::json::{JsonVal, parse_json};
use m3tis_format::safetensors::SafetensorsIndex;
use std::path::Path;

/// Read by `NgramStore` by name; the EXL3 index does not list it.
const NGRAM_FILE: &str = "ngram_embedding.safetensors";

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
    check_with_index_bytes(dir, st, catalog, pack, raw.as_deref(), dims).map(|_| ())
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
) -> Result<Option<m3tis_format::Exl3BlockMap>> {
    let blocks = m3tis_format::Exl3BlockMap::for_pack(pack, catalog, dims.d, dims.moe_inter)?;
    let path = dir.join(INDEX);
    let index = match index_raw {
        Some(raw) => Some(
            parse_json(raw).map_err(|e| format!("cannot parse {}: {e}", path.display()))?,
        ),
        None => None,
    };
    if let Some(index) = &index {
        check_shards(dir, index, &[NGRAM_FILE])?;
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
        if e.is_pruned() {
            continue;
        }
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
                    t.shape == shape && t.dtype == "I16" && t.nbytes == shape.iter().product::<usize>() * 2
                }
                None => {
                    first_missing.get_or_insert_with(|| format!("{key}.trellis"));
                    true
                }
            };
            if !trellis_ok
                || (blocks.is_none() && c.len != shape.iter().product::<usize>() * 2)
                || !st.tensors.contains_key(&format!("{key}.mul1"))
            {
                return Err(format!("expert pack geometry disagrees with {key}").into());
            }
        }
    }
    crate::engine::validate_pack_live_experts(catalog, dims.top_k, dims.arch.as_str())?;
    let Some(missing) = first_missing else { return Ok(blocks) };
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
    if blocks.as_ref().is_some_and(|m| m.kept_inter < m.orig_inter) {
        // Original sample hashes and byte offsets no longer describe a sliced pack.
        crate::pack_identity::check_meta_for_layout(meta, catalog, true).map_err(at)?;
        return Ok(blocks);
    }
    check_meta(meta, catalog).map_err(at)?;
    check_sample(meta, catalog, pack).map_err(at)?;
    Ok(blocks)
}

pub(super) fn read_index_bytes(dir: &Path) -> Result<Option<Vec<u8>>> {
    let path = dir.join(INDEX);
    match std::fs::read(&path) {
        Ok(raw) => Ok(Some(raw)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {}: {e}", path.display()).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::image::Sha256;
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
            pruned_provenance: None,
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
        check_shards(&dir, &index, &[NGRAM_FILE]).unwrap();
        std::fs::write(dir.join("model-00003-of-00006.safetensors"), b"").unwrap();
        let err = check_shards(&dir, &index, &[NGRAM_FILE]).unwrap_err().to_string();
        assert!(err.contains("model-00003-of-00006.safetensors"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exl3_blocks_pruned_pack_identity() -> Result<()> {
        use m3tis_format::Exl3BlockMap;
        use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta};
        let dir = std::env::temp_dir().join(format!("q4_blocks_id_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let pack = dir.join("test.m3tis");
        let cat = PackCatalog::write_v2(&pack, 1, 1, &[(7, [(&[0; 6144], 3); 3])])?;
        let meta = ["gate", "up", "down"].map(|p| TensorMeta {
            name: format!("{PREFIX}layers.0.mlp.experts.0.{p}_proj.mul1"),
            dtype: "F16".into(), shape: vec![1], nbytes: 2,
        });
        let mut w = SafetensorsShardWriter::create(&dir.join("model.safetensors"), &meta, None)?;
        for _ in &meta { w.write_tensor_bytes(&[0; 2])?; }
        w.finish()?;
        let st = SafetensorsIndex::open_dir(&dir)?;
        let index = br#"{"weight_map":{"x":"model.safetensors"},"metadata":{"m3tis_pack_bytes":65536,"m3tis_pack_layers":1,"m3tis_pack_experts":1,"m3tis_pack_k2":[6,6,6]}}"#;
        let mut dims = Qwen4Dims::EXP_125B;
        dims.num_layers = 1;
        dims.num_experts = 1;
        dims.d = 128;
        dims.top_k = 1;
        let check = || check_with_index_bytes(&dir, &st, &cat, &pack, Some(index), dims);
        assert!(check().is_err());
        let mut map = Exl3BlockMap { layers: 1, experts_per_layer: 1, orig_inter: 640,
            kept_inter: 128, masks: vec![4] };
        map.write(&Exl3BlockMap::path(&pack))?;
        assert_eq!(check()?.as_ref(), Some(&map));
        map.orig_inter = 512;
        map.write(&Exl3BlockMap::path(&pack))?;
        assert!(check().is_err());
        map.orig_inter = 640;
        map.kept_inter = 256;
        map.masks[0] = 5;
        map.write(&Exl3BlockMap::path(&pack))?;
        assert!(check().is_err());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn pruned_pack_checks_enforced_for_qwen4_top_k() {
        let dir = std::env::temp_dir().join(format!("m3tis_q4_pruned_id_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Write a tiny valid safetensors shard containing only live expert 0 (d=16, moe_inter=16, k2=6 -> 96 B trellis).
        let mut header_entries = Vec::new();
        let mut data = Vec::new();
        for proj in ["gate", "up", "down"] {
            let key = format!("{PREFIX}layers.0.mlp.experts.0.{proj}_proj");
            let off = data.len();
            data.extend_from_slice(&[0u8; 96]);
            header_entries.push(format!(
                r#""{key}.trellis":{{"dtype":"I16","shape":[1,1,48],"data_offsets":[{off},{}]}}"#,
                data.len()
            ));
            let off = data.len();
            data.extend_from_slice(&[0u8; 2]);
            header_entries.push(format!(
                r#""{key}.mul1":{{"dtype":"F16","shape":[1],"data_offsets":[{off},{}]}}"#,
                data.len()
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut shard = Vec::with_capacity(8 + header.len() + data.len());
        shard.extend_from_slice(&(header.len() as u64).to_le_bytes());
        shard.extend_from_slice(header.as_bytes());
        shard.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), &shard).unwrap();

        let st = SafetensorsIndex::open_dir(&dir).unwrap();
        let pack_path = dir.join("experts.m3tis");
        let mut cat = catalog(&[6, 6, 6, 6, 6, 6]);
        for c in &mut cat.entries[0].components {
            c.len = 96;
        }
        // Tombstone expert 1 -> only 1 live expert left in layer 0.
        for c in &mut cat.entries[1].components {
            c.offset = 0;
            c.len = 0;
            c.aligned_len = 0;
            c.k2 = 0;
        }

        let mut dims = Qwen4Dims::MOE_35B;
        dims.num_layers = 1;
        dims.num_experts = 2;
        dims.d = 16;
        dims.moe_inter = 16;
        dims.top_k = 1;
        check_with_index_bytes(&dir, &st, &cat, &pack_path, None, dims).unwrap();

        dims.top_k = 2;
        let err = check_with_index_bytes(&dir, &st, &cat, &pack_path, None, dims)
            .unwrap_err()
            .to_string();
        assert!(err.contains("layer 0") && err.contains("top_k=2"), "{err}");

        // Live expert geometry mismatch must still be caught when another expert is pruned.
        dims.top_k = 1;
        cat.entries[0].components[2].len = 64;
        assert!(check_with_index_bytes(&dir, &st, &cat, &pack_path, None, dims).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
