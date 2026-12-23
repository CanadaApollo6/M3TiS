//! Uniform 128-neuron masks in pack key order. A zero entry denotes a tombstone.
use crate::{PackCatalog, PackVersion};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3BlockMap {
    pub layers: usize,
    pub experts_per_layer: usize,
    pub orig_inter: usize,
    pub kept_inter: usize,
    pub masks: Vec<u32>,
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid M3TISBLK1 geometry, length or mask",
    )
}

impl Exl3BlockMap {
    pub fn path(pack: &Path) -> PathBuf {
        let mut path = pack.as_os_str().to_owned();
        path.push(".blocks");
        path.into()
    }

    pub fn mask(&self, global_key: usize) -> u32 {
        self.masks[global_key]
    }

    fn validate(&self) -> io::Result<()> {
        if self.layers == 0
            || self.experts_per_layer == 0
            || self.layers > u32::MAX as usize
            || self.experts_per_layer > u32::MAX as usize
            || self.layers.checked_mul(self.experts_per_layer) != Some(self.masks.len())
            || self.orig_inter > 4096
            || self.orig_inter % 128 != 0
            || self.kept_inter == 0
            || self.kept_inter > self.orig_inter
            || self.kept_inter % 128 != 0
            || self.masks.iter().any(|&m| {
                u64::from(m) >> (self.orig_inter / 128) != 0
                    || (m != 0 && m.count_ones() as usize * 128 != self.kept_inter)
            })
            || self
                .masks
                .chunks_exact(self.experts_per_layer)
                .any(|layer| layer.iter().all(|&m| m == 0))
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// Bind the sidecar to the live entries and actual byte counts before sizing any buffers.
    pub fn validate_pack(
        &self,
        cat: &PackCatalog,
        dims: usize,
        orig_inter: usize,
    ) -> io::Result<()> {
        self.validate()?;
        if !matches!(
            cat.version,
            PackVersion::V2MixedZipf | PackVersion::V3HalfBit
        ) || (self.layers, self.experts_per_layer, self.orig_inter)
            != (cat.layers, cat.experts_per_layer, orig_inter)
            || dims == 0
            || dims % 128 != 0
            || cat.entries.len() != self.masks.len()
        {
            return Err(invalid());
        }
        for (e, &mask) in cat.entries.iter().zip(&self.masks) {
            if e.is_pruned() != (mask == 0)
                || e.components.iter().any(|c| {
                    (dims / 16)
                        .checked_mul(self.kept_inter)
                        .and_then(|n| n.checked_mul(c.k2 as usize))
                        != Some(c.len)
                })
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("M3TISBLK1 disagrees with expert {}", e.key),
                ));
            }
        }
        Ok(())
    }

    pub fn for_pack(
        pack: &Path,
        cat: &PackCatalog,
        dims: usize,
        orig_inter: usize,
    ) -> io::Result<Option<Self>> {
        let path = Self::path(pack);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            other => other?,
        };
        let map = Self::read(&path)?;
        map.validate_pack(cat, dims, orig_inter)?;
        Ok(Some(map))
    }

    pub fn read(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut header = [0; 28];
        f.read_exact(&mut header)?;
        let field = |i: usize| crate::read_u32_le(&header, i) as usize;
        let (layers, experts_per_layer) = (field(12), field(16));
        let count = layers.checked_mul(experts_per_layer).ok_or_else(invalid)?;
        let bytes = count
            .checked_mul(4)
            .and_then(|n| n.checked_add(28))
            .ok_or_else(invalid)?;
        if &header[..8] != b"M3TISBLK" || field(8) != 1 || f.metadata()?.len() != bytes as u64 {
            return Err(invalid());
        }
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)?;
        if raw.len() != bytes - 28 {
            return Err(invalid());
        }
        let map = Self {
            layers,
            experts_per_layer,
            orig_inter: field(20),
            kept_inter: field(24),
            masks: raw
                .chunks_exact(4)
                .map(|b| crate::read_u32_le(b, 0))
                .collect(),
        };
        map.validate()?;
        Ok(map)
    }

    pub fn write(&self, path: &Path) -> io::Result<()> {
        self.validate()?;
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(format!(".tmp-{}", std::process::id()));
        let tmp = PathBuf::from(tmp);
        let mut f = File::create_new(&tmp)?;
        let result = (|| {
            let mut out = io::BufWriter::new(&mut f);
            out.write_all(b"M3TISBLK")?;
            let fields = [
                1,
                self.layers,
                self.experts_per_layer,
                self.orig_inter,
                self.kept_inter,
            ];
            for v in fields
                .map(|v| v as u32)
                .into_iter()
                .chain(self.masks.iter().copied())
            {
                out.write_all(&v.to_le_bytes())?;
            }
            out.flush()?;
            drop(out);
            f.sync_all()?;
            fs::rename(&tmp, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exl3_block_map_roundtrip_and_validation() -> io::Result<()> {
        let p = std::env::temp_dir().join(format!("m3tis-test-{}.blocks", std::process::id()));
        let mut map = Exl3BlockMap {
            layers: 1,
            experts_per_layer: 2,
            orig_inter: 4096,
            kept_inter: 256,
            masks: vec![0x80000001, 0],
        };
        map.write(&p)?;
        assert_eq!(Exl3BlockMap::read(&p)?, map);
        let raw = fs::read(&p)?;
        assert_eq!(raw.len(), 36);
        for (offset, v) in [
            (0, 0u32),
            (8, 2),
            (12, 2),
            (16, 0),
            (20, 4097),
            (20, 4224),
            (20, 384),
            (24, 0),
            (24, 127),
            (24, 4224),
            (28, 1),
            (28, 0),
        ] {
            let mut bad = raw.clone();
            bad[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
            fs::write(&p, bad)?;
            assert!(Exl3BlockMap::read(&p).is_err());
        }
        for bad in [&raw[..35], &[&raw[..], &[0]].concat()] {
            fs::write(&p, bad)?;
            assert!(Exl3BlockMap::read(&p).is_err());
        }
        map.orig_inter = 512;
        assert!(map.write(&p).is_err());
        map.masks = vec![3, 7];
        assert!(map.write(&p).is_err());
        fs::remove_file(p)
    }
}
