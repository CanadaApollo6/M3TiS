//! Pack identity for slim bundles. A slim bundle drops the routed trellises from its shards, so
//! the loader cannot compare the pack with them. `tools/m3tis_bundle.py` records the pack it was
//! built against in the `metadata` of `model.safetensors.index.json` instead:
//! `m3tis_pack_bytes`, `m3tis_pack_layers`, `m3tis_pack_experts` and `m3tis_pack_k2` (one EXL3
//! half-bit width per component, gate/up/down for each expert in pack order). The shards' expert
//! scales only fit a pack with exactly these widths.
use super::Result;
use m3tis_format::PackCatalog;
use m3tis_format::json::{JsonVal, parse_json};
use std::path::Path;

pub(super) const INDEX: &str = "model.safetensors.index.json";

/// Check the pack against the identity recorded in `dir`'s index metadata.
pub(super) fn check_dir(dir: &Path, catalog: &PackCatalog) -> Result<()> {
    let path = dir.join(INDEX);
    let raw = std::fs::read(&path).map_err(|e| {
        format!("slim bundle without routed trellises needs {}: {e}", path.display())
    })?;
    let root = parse_json(&raw).map_err(|e| format!("cannot parse {}: {e}", path.display()))?;
    check(root.get("metadata").unwrap_or(&JsonVal::Null), catalog)
        .map_err(|e| format!("{}: {e}", path.display()).into())
}

pub(super) fn check(meta: &JsonVal, catalog: &PackCatalog) -> std::result::Result<(), String> {
    let int = |key: &str| {
        meta.get(key)
            .and_then(JsonVal::as_f64)
            .filter(|v| *v >= 0. && v.fract() == 0.)
            .map(|v| v as u64)
            .ok_or_else(|| format!("slim bundle metadata lacks {key}; rebuild it with tools/m3tis_bundle.py"))
    };
    let (bytes, layers, experts) = (int("m3tis_pack_bytes")?, int("m3tis_pack_layers")?, int("m3tis_pack_experts")?);
    let k2 = meta
        .get("m3tis_pack_k2")
        .and_then(JsonVal::as_arr)
        .ok_or("slim bundle metadata lacks m3tis_pack_k2; rebuild it with tools/m3tis_bundle.py")?;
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
        check(&meta(GOOD), &catalog(&[5, 5, 5, 6, 6, 6])).unwrap();
    }

    #[test]
    fn wrong_width_pack_with_same_geometry_fails() {
        let err = check(&meta(GOOD), &catalog(&[5, 5, 5, 6, 5, 6])).unwrap_err();
        assert!(err.contains("expert 1 projection 1"), "{err}");
    }

    #[test]
    fn size_and_shape_mismatches_fail() {
        let mut other = catalog(&[5, 5, 5, 6, 6, 6]);
        other.file_bytes += 4096;
        assert!(check(&meta(GOOD), &other).unwrap_err().contains("12288-byte"));
        let mut other = catalog(&[5, 5, 5, 6, 6, 6]);
        other.layers = 2;
        assert!(check(&meta(GOOD), &other).unwrap_err().contains("1 x 2 pack"));
        let short = GOOD.replace("[5,5,5,6,6,6]", "[5,5,5]");
        assert!(check(&meta(&short), &catalog(&[5, 5, 5, 6, 6, 6])).unwrap_err().contains("3 widths"));
    }

    #[test]
    fn missing_metadata_fails() {
        let pack = catalog(&[5, 5, 5, 6, 6, 6]);
        for key in ["m3tis_pack_bytes", "m3tis_pack_layers", "m3tis_pack_experts", "m3tis_pack_k2"] {
            let json = meta(GOOD);
            let JsonVal::Obj(fields) = json else { unreachable!() };
            let without = JsonVal::Obj(fields.into_iter().filter(|(k, _)| k != key).collect());
            assert!(check(&without, &pack).unwrap_err().contains(key), "{key}");
        }
        assert!(check(&JsonVal::Null, &pack).is_err());
    }
}
