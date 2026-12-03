use m3tis_format::exl3_ref::f16_to_f32;
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Array {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

// NumPy v1, little-endian C-order numeric arrays emitted by qwen4_exp_reference.py.
fn read(path: &Path, dtype: &str, width: usize) -> Result<Array, String> {
    let err = || format!("invalid {dtype} NumPy array: {}", path.display());
    let file = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.get(..8) != Some(b"\x93NUMPY\x01\x00") {
        return Err(err());
    }
    let n = file.get(8..10).ok_or_else(err)?;
    let start = 10 + u16::from_le_bytes([n[0], n[1]]) as usize;
    let header = std::str::from_utf8(file.get(10..start).ok_or_else(err)?).map_err(|_| err())?;
    if !header.contains(&format!("'descr': '{dtype}'"))
        || !header.contains("'fortran_order': False")
    {
        return Err(err());
    }
    let dims = header
        .split_once("'shape': (")
        .and_then(|(_, s)| s.split_once(')'))
        .ok_or_else(err)?
        .0;
    let shape: Vec<usize> = dims
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| err())?;
    if shape.iter().try_fold(width, |a, &b| a.checked_mul(b)) != Some(file.len() - start) {
        return Err(err());
    }
    Ok(Array {
        shape,
        bytes: file[start..].to_vec(),
    })
}

pub(super) struct Prompt(pub PathBuf);
impl Prompt {
    pub fn smoke(idx: usize) -> Self {
        Self(
            PathBuf::from(std::env::var_os("HOME").unwrap())
                .join(format!(".cache/m3tis/reference/qwen4_exp/smoke2/p{idx}")),
        )
    }
    pub fn tokens(&self) -> Vec<i32> {
        let a = read(&self.0.join("tokens.npy"), "<i4", 4).unwrap();
        assert_eq!(a.shape.len(), 1);
        a.bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    pub fn module(&self, idx: usize, rows: usize) -> Vec<f32> {
        let a = read(&self.0.join(format!("m{idx:03}.npy")), "<f2", 2).unwrap();
        if idx == 0 || idx == 51 {
            assert_eq!(a.shape, [1, rows, 2560]);
        } else {
            assert_eq!(a.shape, [1, rows, 4, 2560]);
        }
        a.bytes
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }
    pub fn routes(&self, rows: usize) -> Vec<i16> {
        let a = read(&self.0.join("experts.npy"), "<i2", 2).unwrap();
        assert_eq!(a.shape, [48, rows, 10]);
        a.bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    }
}

pub(super) fn metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let (mut peak, mut diff, mut norm, mut norm_ref, mut dot) = (0f64, 0., 0., 0., 0.);
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (a as f64, b as f64);
        assert!(a.is_finite() && b.is_finite());
        peak = peak.max((a - b).abs());
        diff += (a - b).powi(2);
        norm += a * a;
        norm_ref += b * b;
        dot += a * b;
    }
    (
        peak,
        (diff / norm_ref).sqrt(),
        dot / (norm * norm_ref).sqrt(),
    )
}

#[test]
#[ignore = "requires local smoke2 activation dumps"]
fn smoke2_reference_layout() {
    for i in 0..3 {
        let p = Prompt::smoke(i);
        let rows = p.tokens().len();
        let emb = p.module(0, rows);
        let expanded: Vec<_> = emb
            .chunks_exact(2560)
            .flat_map(|row| row.iter().copied().cycle().take(4 * 2560))
            .collect();
        let (peak, rel, cos) = metrics(&expanded, &p.module(1, rows));
        assert!(peak == 0. && rel == 0. && (cos - 1.).abs() < 1e-12);
        for m in 2..=6 {
            assert!(p.module(m, rows).iter().all(|v| v.is_finite()));
        }
        assert!(p.routes(rows).iter().all(|v| (0..512).contains(v)));
    }
}
