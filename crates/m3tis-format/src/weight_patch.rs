//! M3TISPAT-v1. Payloads may be shared by several operations in a single safetensors file.
use crate::image::sha256_bytes;
use crate::json::{JsonVal, json_quote, parse_json};
use crate::safetensors::SafetensorsIndex;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

pub const FORMAT: &str = "M3TISPAT-v1";
const LIMIT: u64 = 512 << 20;
type Floats = Arc<[f32]>;
type Indices = Arc<[usize]>;

#[derive(Debug)]
pub struct WeightPatch {
    pub sha256: [u8; 32],
    pub target_arch: Option<String>,
    pub description: Option<String>,
    pub ops: Vec<PatchOp>,
}

#[derive(Debug)]
pub struct PatchOp {
    pub tensor: String,
    pub keep_bf16: bool,
    pub alpha: f64,
    kind: Kind,
}

#[derive(Debug)]
enum Kind {
    AddDense { shape: Vec<usize>, delta: Floats },
    Scale { per_row: Option<Floats> },
    AddRows { rows: Indices, values: Floats },
    AddCols { cols: Indices, values: Floats },
    AddLowRank { u: Floats, v: Floats, rank: usize },
    AblateOutDir { unit: Floats, cols: Option<Indices> },
    AddIndices { indices: Indices, values: Floats },
}

enum Payload {
    Float(Vec<usize>, Floats),
    Index(Indices),
}

fn elements(shape: &[usize]) -> Result<usize, String> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(format!("invalid shape {shape:?}"));
    }
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| "shape overflow".into())
}

fn width(dtype: &str) -> Result<usize, String> {
    match dtype {
        "F32" | "U32" => Ok(4),
        "BF16" => Ok(2),
        "I64" => Ok(8),
        _ => Err(format!("unsupported patch dtype {dtype}")),
    }
}

fn string<'a>(obj: &'a JsonVal, key: &str) -> Result<&'a str, String> {
    obj.get_str(key)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("expected nonempty string {key}"))
}

pub fn sha256_hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

impl WeightPatch {
    pub fn load(path: &Path) -> Result<Self, String> {
        let io_err = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(io_err)?;
        let len = file.metadata().map_err(io_err)?.len();
        if !(8..=LIMIT).contains(&len) {
            return Err("patch empty, truncated or exceeds 512 MiB".into());
        }
        let mut raw = Vec::with_capacity(len as usize);
        file.take(LIMIT + 1).read_to_end(&mut raw).map_err(io_err)?;
        if raw.len() as u64 != len {
            return Err("patch length changed".into());
        }
        let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header = raw[8..].get(..hlen).ok_or("truncated patch header")?;
        let index = SafetensorsIndex::open_file(path).map_err(io_err)?;
        // Hash and decode the same snapshot, even if the path changes mid-load.
        if !index.matches_single_header(header) {
            return Err("patch header changed".into());
        }
        let root = parse_json(header)?;
        let meta = root.get("__metadata__").ok_or("missing patch metadata")?;
        if string(meta, "m3tis_patch_format")? != FORMAT {
            return Err(format!("expected {FORMAT}"));
        }
        for (key, value) in meta.as_obj().unwrap() {
            if value.as_str().is_none() {
                return Err(format!("metadata {key} must be a string"));
            }
        }
        if meta.get_str("target_arch").is_some_and(str::is_empty) {
            return Err("target_arch must be a nonempty string".into());
        }
        let ops = parse_json(string(meta, "ops")?.as_bytes())?;
        let mut payloads = HashMap::new();
        let mut sorted: Vec<_> = index.tensors.iter().collect();
        sorted.sort_unstable_by_key(|(_, t)| t.file_offset);
        let mut pos = 8 + hlen;
        for (name, loc) in sorted {
            let size = elements(&loc.shape)?
                .checked_mul(width(&loc.dtype)?)
                .ok_or("tensor size overflow")?;
            if name.is_empty()
                || loc.file_offset != pos as u64
                || size != loc.nbytes
                || size > raw.len() - pos
            {
                return Err(format!("invalid patch payload extent {name}"));
            }
            let bytes = &raw[pos..pos + size];
            pos += size;
            let payload = match loc.dtype.as_str() {
                "I64" | "U32" => {
                    if loc.shape.len() != 1 {
                        return Err(format!("expected 1D indices {name}"));
                    }
                    let ids: Vec<usize> = if loc.dtype == "I64" {
                        bytes
                            .chunks_exact(8)
                            .map(|b| {
                                usize::try_from(i64::from_le_bytes(b.try_into().unwrap()))
                                    .map_err(|_| format!("negative or oversized index in {name}"))
                            })
                            .collect::<Result<_, _>>()?
                    } else {
                        bytes
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
                            .collect()
                    };
                    Payload::Index(ids.into())
                }
                _ => {
                    let floats: Vec<f32> = if loc.dtype == "F32" {
                        bytes
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                            .collect()
                    } else {
                        bytes
                            .chunks_exact(2)
                            .map(|b| {
                                f32::from_bits(
                                    (u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16,
                                )
                            })
                            .collect()
                    };
                    if !floats.iter().all(|x| x.is_finite()) {
                        return Err(format!("non-finite float in {name}"));
                    }
                    Payload::Float(loc.shape.clone(), floats.into())
                }
            };
            payloads.insert(name.as_str(), payload);
        }
        if pos != raw.len() {
            return Err("unindexed patch payload".into());
        }
        let ops = ops
            .as_arr()
            .ok_or("ops must encode an array")?
            .iter()
            .enumerate()
            .map(|(i, op)| PatchOp::parse(op, &payloads).map_err(|e| format!("op {i}: {e}")))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            sha256: sha256_bytes(&raw),
            target_arch: meta.get_str("target_arch").map(str::to_owned),
            description: meta.get_str("description").map(str::to_owned),
            ops,
        })
    }

    pub fn validate_arch(&self, arch: &str) -> Result<(), String> {
        if let Some(expected) = &self.target_arch
            && expected != arch
        {
            return Err(format!("patch targets {expected}, engine is {arch}"));
        }
        Ok(())
    }

    pub fn write_safetensors(
        path: &Path,
        ops: &str,
        arch: Option<&str>,
        description: Option<&str>,
        tensors: &[RawTensor<'_>],
    ) -> Result<(), String> {
        let mut meta = vec![("m3tis_patch_format", FORMAT), ("ops", ops)];
        if let Some(a) = arch {
            meta.push(("target_arch", a));
        }
        if let Some(d) = description {
            meta.push(("description", d));
        }
        write_safetensors(path, &meta, tensors)
    }
}

impl PatchOp {
    fn parse(obj: &JsonVal, payloads: &HashMap<&str, Payload>) -> Result<Self, String> {
        let tensor = string(obj, "tensor")?.to_owned();
        let op = string(obj, "op")?;
        let scalar = if op == "scale" { "factor" } else { "alpha" };
        if obj
            .get(if op == "scale" { "alpha" } else { "factor" })
            .is_some()
        {
            return Err(format!("{op} expects {scalar}"));
        }
        let alpha = match obj.get(scalar) {
            None => 1.0,
            Some(x) => x
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("invalid {scalar}"))?,
        };
        let keep_bf16 = match obj.get("keep_bf16") {
            None => false,
            Some(x) => x.as_bool().ok_or("expected boolean keep_bf16")?,
        };
        let indices = |key: &str| match payloads.get(string(obj, key)?) {
            Some(Payload::Index(v)) => Ok(v.clone()),
            _ => Err(format!("missing or invalid index tensor {key}")),
        };
        let floats = |key: &str, rank: usize| match payloads.get(string(obj, key)?) {
            Some(Payload::Float(s, v)) if rank == 0 || s.len() == rank => {
                Ok((s.as_slice(), v.clone()))
            }
            _ => Err(format!(
                "missing or invalid float tensor {key} (rank {rank})"
            )),
        };
        let kind = match op {
            "add_dense" => {
                let (shape, delta) = floats("delta", 0)?;
                Kind::AddDense {
                    shape: shape.to_vec(),
                    delta,
                }
            }
            "scale" => Kind::Scale {
                per_row: obj
                    .get("per_row")
                    .map(|_| floats("per_row", 1).map(|(_, v)| v))
                    .transpose()?,
            },
            "add_rows" => {
                let rows = indices("rows")?;
                let (s, values) = floats("values", 2)?;
                if s[0] != rows.len() {
                    return Err("add_rows values row mismatch".into());
                }
                Kind::AddRows { rows, values }
            }
            "add_cols" => {
                let cols = indices("cols")?;
                let (s, values) = floats("values", 2)?;
                if s[1] != cols.len() {
                    return Err("add_cols values column mismatch".into());
                }
                Kind::AddCols { cols, values }
            }
            "add_low_rank" => {
                let (su, u) = floats("u", 2)?;
                let (sv, v) = floats("v", 2)?;
                if su[1] != sv[1] {
                    return Err("low rank mismatch".into());
                }
                Kind::AddLowRank { u, v, rank: su[1] }
            }
            "ablate_out_dir" => {
                let (_, u) = floats("u", 1)?;
                let norm = u.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
                if norm == 0.0 || !norm.is_finite() {
                    return Err("invalid direction norm".into());
                }
                let unit = u.iter().map(|&x| (f64::from(x) / norm) as f32).collect();
                let cols = obj.get("cols").map(|_| indices("cols")).transpose()?;
                Kind::AblateOutDir { unit, cols }
            }
            "add_indices" => {
                let indices = indices("indices")?;
                let (_, values) = floats("values", 1)?;
                if indices.len() != values.len() {
                    return Err("index length mismatch".into());
                }
                Kind::AddIndices { indices, values }
            }
            _ => return Err(format!("unknown patch op {op}")),
        };
        Ok(Self {
            tensor,
            alpha,
            keep_bf16,
            kind,
        })
    }

    pub fn name(&self) -> &'static str {
        match self.kind {
            Kind::AddDense { .. } => "add_dense",
            Kind::Scale { .. } => "scale",
            Kind::AddRows { .. } => "add_rows",
            Kind::AddCols { .. } => "add_cols",
            Kind::AddLowRank { .. } => "add_low_rank",
            Kind::AblateOutDir { .. } => "ablate_out_dir",
            Kind::AddIndices { .. } => "add_indices",
        }
    }

    pub fn details(&self) -> String {
        match &self.kind {
            Kind::AddDense { shape, .. } => format!("shape={shape:?}"),
            Kind::Scale { per_row } => per_row
                .as_ref()
                .map_or_else(|| "scalar".into(), |v| format!("per_row={}", v.len())),
            Kind::AddRows { rows, .. } => format!("rows={}", rows.len()),
            Kind::AddCols { cols, .. } => format!("cols={}", cols.len()),
            Kind::AddLowRank { u, v, rank } => {
                format!("shape=[{}, {}] rank={rank}", u.len() / rank, v.len() / rank)
            }
            Kind::AblateOutDir { unit, cols } => format!(
                "rows={} cols={}",
                unit.len(),
                cols.as_ref()
                    .map_or_else(|| "all".into(), |v| v.len().to_string())
            ),
            Kind::AddIndices { indices, .. } => format!("indices={}", indices.len()),
        }
    }

    fn validate(&self, shape: &[usize]) -> Result<(), String> {
        let len = elements(shape)?;
        let rows = shape[0];
        let cols = len / rows;
        let valid = match &self.kind {
            Kind::AddDense { shape: s, .. } => s == shape,
            Kind::Scale { per_row } => per_row.as_ref().is_none_or(|v| v.len() == rows),
            Kind::AddRows { rows: ids, values } => {
                values.len() / ids.len() == cols && ids.iter().all(|&i| i < rows)
            }
            Kind::AddCols { cols: ids, values } => {
                values.len() / ids.len() == rows && ids.iter().all(|&i| i < cols)
            }
            Kind::AddLowRank { u, v, rank } => u.len() / rank == rows && v.len() / rank == cols,
            Kind::AblateOutDir { unit, cols: ids } => {
                unit.len() == rows && ids.as_ref().is_none_or(|v| v.iter().all(|&i| i < cols))
            }
            Kind::AddIndices { indices, .. } => indices.iter().all(|&i| i < len),
        };
        if !valid {
            return Err(format!(
                "{}: {} incompatible with {shape:?}",
                self.tensor,
                self.name()
            ));
        }
        Ok(())
    }

    pub fn apply_f32(&self, data: &mut [f32], shape: &[usize]) -> Result<(), String> {
        self.apply_f32_row_band(data, shape, 0, *shape.first().ok_or("empty shape")?)
            .map(|_| ())
    }

    pub fn apply_f32_row_band(
        &self,
        data: &mut [f32],
        total_shape: &[usize],
        row_start: usize,
        band_rows: usize,
    ) -> Result<bool, String> {
        self.validate(total_shape)?;
        let rows = total_shape[0];
        let cols = elements(total_shape)? / rows;
        if band_rows == 0
            || row_start > rows
            || band_rows > rows - row_start
            || data.len() != band_rows * cols
        {
            return Err("invalid row band".into());
        }
        let mut projection = Vec::new();
        if let Kind::AblateOutDir { unit, .. } = &self.kind {
            if band_rows != rows {
                return Err("partial ablation requires a RowBandPlan".into());
            }
            projection.resize(cols, 0.0);
            project(data, unit, &mut projection);
        }
        let changed = self.apply(data, row_start, cols, &projection);
        if changed && !data.iter().all(|x| x.is_finite()) {
            return Err("patch produced non-finite weights".into());
        }
        Ok(changed)
    }

    fn apply(&self, data: &mut [f32], start: usize, k: usize, projection: &[f32]) -> bool {
        let a = self.alpha as f32;
        if a == 0.0 && !matches!(self.kind, Kind::Scale { .. }) {
            return false;
        }
        let mut changed = false;
        let mut set = |x: &mut f32, y: f32| {
            changed |= x.to_bits() != y.to_bits();
            *x = y;
        };
        match &self.kind {
            Kind::AddDense { delta, .. } => {
                for (x, &d) in data.iter_mut().zip(&delta[start * k..]) {
                    set(x, *x + a * d);
                }
            }
            Kind::Scale { per_row } => {
                for (r, row) in data.chunks_exact_mut(k).enumerate() {
                    let factor = a * per_row.as_ref().map_or(1., |v| v[start + r]);
                    for x in row {
                        set(x, *x * factor);
                    }
                }
            }
            Kind::AddRows { rows, values } => {
                for (&id, src) in rows.iter().zip(values.chunks_exact(k)) {
                    if id >= start && id - start < data.len() / k {
                        for (x, &d) in data[(id - start) * k..].iter_mut().zip(src) {
                            set(x, *x + a * d);
                        }
                    }
                }
            }
            Kind::AddCols { cols, values } => {
                for (r, row) in data.chunks_exact_mut(k).enumerate() {
                    for (&c, &d) in cols.iter().zip(&values[(r + start) * cols.len()..]) {
                        let x = &mut row[c];
                        set(x, *x + a * d);
                    }
                }
            }
            Kind::AddLowRank { u, v, rank } => {
                for (r, row) in data.chunks_exact_mut(k).enumerate() {
                    let ur = &u[(start + r) * rank..][..*rank];
                    for (x, vc) in row.iter_mut().zip(v.chunks_exact(*rank)) {
                        let dot = ur.iter().zip(vc).map(|(x, y)| x * y).sum::<f32>();
                        set(x, *x + a * dot);
                    }
                }
            }
            Kind::AblateOutDir { unit, cols } => {
                for (r, row) in data.chunks_exact_mut(k).enumerate() {
                    let scale = a * unit[start + r];
                    if let Some(ids) = cols {
                        for &c in ids.iter() {
                            let x = &mut row[c];
                            set(x, *x - scale * projection[c]);
                        }
                    } else {
                        for (x, &p) in row.iter_mut().zip(projection) {
                            set(x, *x - scale * p);
                        }
                    }
                }
            }
            Kind::AddIndices { indices, values } => {
                for (&i, &d) in indices.iter().zip(values.iter()) {
                    if let Some(x) = data.get_mut(i.wrapping_sub(start * k)) {
                        set(x, *x + a * d);
                    }
                }
            }
        }
        changed
    }
}

fn project(data: &[f32], unit: &[f32], p: &mut [f32]) {
    for (row, &u) in data.chunks_exact(p.len()).zip(unit) {
        for (sum, &x) in p.iter_mut().zip(row) {
            *sum += u * x;
        }
    }
}

/// Each projection sees all earlier edits in F32. Only the final pass writes the weights.
pub struct RowBandPlan<'a> {
    rows: usize,
    cols: usize,
    steps: Vec<(&'a PatchOp, Vec<f32>)>,
}

impl<'a> RowBandPlan<'a> {
    pub fn new<E: From<String>>(
        ops: &[&'a PatchOp],
        shape: &[usize],
        chunk: usize,
        mut read: impl FnMut(usize, usize) -> Result<Vec<f32>, E>,
    ) -> Result<Self, E> {
        let len = elements(shape)?;
        let rows = shape[0];
        let cols = len / rows;
        if chunk == 0 {
            return Err(String::from("empty chunk").into());
        }
        for op in ops {
            op.validate(shape)?;
        }
        let mut plan = Self {
            rows,
            cols,
            steps: vec![],
        };
        for &op in ops {
            let mut p = vec![];
            if let Kind::AblateOutDir { unit, .. } = &op.kind {
                p.resize(cols, 0.);
                for start in (0..rows).step_by(chunk) {
                    let count = (rows - start).min(chunk);
                    let mut band = read(start, count)?;
                    if band.len() != count * cols {
                        return Err(String::from("invalid projection band").into());
                    }
                    plan.apply(&mut band, start)?;
                    project(&band, &unit[start..], &mut p);
                }
            }
            plan.steps.push((op, p));
        }
        Ok(plan)
    }

    pub fn touches(&self, start: usize, count: usize) -> bool {
        let range = start..start + count;
        self.steps.iter().any(|(op, _)| match &op.kind {
            Kind::AddRows { rows, .. } => rows.iter().any(|r| range.contains(r)),
            Kind::AddIndices { indices, .. } => {
                indices.iter().any(|i| range.contains(&(i / self.cols)))
            }
            _ => true,
        })
    }

    pub fn apply(&self, data: &mut [f32], start: usize) -> Result<bool, String> {
        if data.is_empty()
            || !data.len().is_multiple_of(self.cols)
            || start >= self.rows
            || data.len() / self.cols > self.rows - start
        {
            return Err("invalid patch band".into());
        }
        let mut changed = false;
        for (op, p) in &self.steps {
            changed |= op.apply(data, start, self.cols, p);
        }
        if changed && !data.iter().all(|x| x.is_finite()) {
            return Err("patch produced non-finite weights".into());
        }
        Ok(changed)
    }
}

pub struct PatchTracker<'a> {
    pending: Vec<Option<&'a PatchOp>>,
}
impl<'a> PatchTracker<'a> {
    pub fn new(patch: &'a WeightPatch) -> Self {
        Self {
            pending: patch.ops.iter().map(Some).collect(),
        }
    }
    pub fn take(&mut self, key: &str) -> Vec<&'a PatchOp> {
        self.pending
            .iter_mut()
            .filter_map(|v| {
                if v.is_some_and(|op| op.tensor == key) {
                    v.take()
                } else {
                    None
                }
            })
            .collect()
    }
    pub fn finish(self) -> Result<(), String> {
        let keys: Vec<_> = self
            .pending
            .into_iter()
            .flatten()
            .map(|op| op.tensor.as_str())
            .collect();
        if keys.is_empty() {
            Ok(())
        } else {
            Err(format!("unmatched patch tensors: {}", keys.join(", ")))
        }
    }
}

/// Name, dtype, logical shape and little-endian payload.
pub type RawTensor<'a> = (&'a str, &'a str, &'a [usize], &'a [u8]);

pub fn write_safetensors(
    path: &Path,
    metadata: &[(&str, &str)],
    tensors: &[RawTensor<'_>],
) -> Result<(), String> {
    let mut names = HashSet::new();
    let mut fields = vec![];
    for &(k, v) in metadata {
        if !names.insert(k) {
            return Err(format!("duplicate metadata {k}"));
        }
        fields.push(format!("{}:{}", json_quote(k), json_quote(v)));
    }
    names.clear();
    let mut header = format!("{{\"__metadata__\":{{{}}}", fields.join(","));
    let mut offset = 0usize;
    for &(name, dtype, shape, bytes) in tensors {
        if name.is_empty()
            || name == "__metadata__"
            || !names.insert(name)
            || elements(shape)?.checked_mul(width(dtype)?) != Some(bytes.len())
        {
            return Err(format!("invalid tensor {name}"));
        }
        let end = offset.checked_add(bytes.len()).ok_or("payload overflow")?;
        header.push_str(&format!(
            ",{}:{{\"dtype\":{},\"shape\":{shape:?},\"data_offsets\":[{offset},{end}]}}",
            json_quote(name),
            json_quote(dtype)
        ));
        offset = end;
    }
    header.push('}');
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let write = || -> std::io::Result<()> {
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(header.as_bytes())?;
        for (_, _, _, bytes) in tensors {
            out.write_all(bytes)?;
        }
        out.flush()
    };
    write().map_err(|e| format!("{}: {e}", path.display()))
}

pub fn write_f32_safetensors(
    path: &Path,
    metadata: &[(&str, &str)],
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), String> {
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let raw: Vec<_> = tensors
        .iter()
        .zip(&bytes)
        .map(|(&(name, shape, _), b)| (name, "F32", shape, b.as_slice()))
        .collect();
    write_safetensors(path, metadata, &raw)
}

pub fn write_bf16_safetensors(
    path: &Path,
    meta: &[(&str, &str)],
    tensors: &[(&str, &[usize], &[u16])],
) -> Result<(), Box<dyn std::error::Error>> {
    use std::borrow::Cow;
    let bytes: Vec<Cow<'_, [u8]>> = tensors.iter().map(|&(_, _, data)| {
        if cfg!(target_endian = "little") {
            // u16 has no padding. This byte view borrows the initialized slice for the write.
            Cow::Borrowed(unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
            })
        } else {
            Cow::Owned(data.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
    }).collect();
    let raw: Vec<_> = tensors.iter().zip(&bytes)
        .map(|(&(name, shape, _), b)| (name, "BF16", shape, b.as_ref())).collect();
    Ok(write_safetensors(path, meta, &raw)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    struct Temp(PathBuf);
    impl Temp {
        fn new(tag: &str) -> Self {
            Self(std::env::temp_dir().join(format!(
                "m3tis_patch_{}_{tag}.safetensors",
                std::process::id()
            )))
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn f32s(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn bf16_probe_preserves_bits_and_checks_shape() {
        let file = Temp::new("bf16");
        write_bf16_safetensors(&file.0, &[], &[("x", &[1, 2], &[0x3f80, 0xbf01])]).unwrap();
        let idx = SafetensorsIndex::open_file(&file.0).unwrap();
        assert_eq!(idx.get("x").unwrap().dtype, "BF16");
        assert_eq!(idx.read_vec("x").unwrap(), [0x80, 0x3f, 0x01, 0xbf]);
        assert!(write_bf16_safetensors(&file.0, &[], &[("x", &[2], &[0])]).is_err());
    }

    #[test]
    fn round_trip_all_ops_and_ordered_bands() {
        let file = Temp::new("ops");
        let ops = r#"[
            {"tensor":"w","op":"add_dense","delta":"matrix","alpha":0.5},
            {"tensor":"w","op":"scale","factor":2,"per_row":"vec"},
            {"tensor":"w","op":"add_rows","rows":"id","values":"row"},
            {"tensor":"w","op":"add_cols","cols":"id","values":"col"},
            {"tensor":"w","op":"add_low_rank","u":"col","v":"col","alpha":2,"keep_bf16":true},
            {"tensor":"w","op":"ablate_out_dir","u":"vec","cols":"id"},
            {"tensor":"w","op":"add_indices","indices":"flat","values":"one"},
            {"tensor":"w","op":"ablate_out_dir","u":"vec"},
            {"tensor":"w","op":"scale","factor":0.25}
        ]"#;
        WeightPatch::write_safetensors(
            &file.0,
            ops,
            Some("qwen3"),
            Some("Δ test"),
            &[
                ("matrix", "F32", &[2, 2], &f32s(&[2., 4., 6., 8.])),
                ("vec", "BF16", &[2], &[0x40, 0x40, 0x80, 0x40]),
                ("id", "I64", &[1], &1i64.to_le_bytes()),
                ("flat", "U32", &[1], &2u32.to_le_bytes()),
                ("row", "F32", &[1, 2], &f32s(&[1., 2.])),
                ("col", "F32", &[2, 1], &f32s(&[1., 2.])),
                ("one", "F32", &[1], &f32s(&[5.])),
            ],
        )
        .unwrap();
        let patch = WeightPatch::load(&file.0).unwrap();
        assert_eq!(patch.sha256, sha256_bytes(&fs::read(&file.0).unwrap()));
        assert_eq!(patch.description.as_deref(), Some("Δ test"));
        patch.validate_arch("qwen3").unwrap();
        assert!(patch.validate_arch("glm5_next").is_err());
        let mut tracker = PatchTracker::new(&patch);
        assert!(tracker.take("missing").is_empty());
        let ops = tracker.take("w");
        tracker.finish().unwrap();
        assert!(
            PatchTracker::new(&patch)
                .finish()
                .unwrap_err()
                .contains("w")
        );
        assert!(ops[4].keep_bf16);
        let mut w = [0.; 4];
        for (op, expected) in ops.iter().zip([
            [1., 2., 3., 4.],
            [6., 12., 24., 32.],
            [6., 12., 25., 34.],
            [6., 13., 25., 36.],
            [8., 17., 29., 44.],
            [8., -10.24, 29., 7.68],
            [8., -10.24, 34., 7.68],
            [-11.2, -10.24, 8.4, 7.68],
            [-2.8, -2.56, 2.1, 1.92],
        ]) {
            op.apply_f32(&mut w, &[2, 2]).unwrap();
            for (x, y) in w.iter().zip(expected) {
                assert!((x - y).abs() < 1e-5, "{}: {w:?}", op.name());
            }
        }
        let plan = RowBandPlan::new(&ops, &[2, 2], 1, |_, _| Ok::<_, String>(vec![0.; 2])).unwrap();
        let mut banded = [0.; 4];
        for (r, row) in banded.chunks_mut(2).enumerate() {
            assert!(plan.apply(row, r).unwrap());
        }
        assert_eq!(banded, w);
        for op in [ops[2], ops[6]] {
            assert!(!op.apply_f32_row_band(&mut [0.; 2], &[2, 2], 0, 1).unwrap());
            assert!(op.apply_f32_row_band(&mut [0.; 2], &[2, 2], 1, 1).unwrap());
        }
        assert!(
            ops[5]
                .apply_f32_row_band(&mut [0.; 2], &[2, 2], 0, 1)
                .is_err()
        );
        for op in &ops[..8] {
            assert!(op.apply_f32(&mut [0.], &[1, 1]).is_err());
        }
        assert!(ops[8].apply_f32(&mut [0.], &[usize::MAX, 2]).is_err());
        assert!(
            ops[8]
                .apply_f32_row_band(&mut [0.; 2], &[2, 2], 2, 1)
                .is_err()
        );
    }

    #[test]
    fn rejects_malformed_ops_and_tensors() {
        let file = Temp::new("bad");
        WeightPatch::write_safetensors(&file.0, "[]", Some(""), None, &[]).unwrap();
        assert!(WeightPatch::load(&file.0).is_err());
        let bad = |ops: &str, tensors: &[RawTensor<'_>]| {
            WeightPatch::write_safetensors(&file.0, ops, None, None, tensors).unwrap();
            assert!(WeightPatch::load(&file.0).is_err(), "{ops}");
        };
        for op in [
            r#""op":"unknown""#,
            r#""op":"scale","alpha":2"#,
            r#""op":"add_dense","delta":"v","factor":2"#,
            r#""op":"scale","factor":1e999"#,
            r#""op":"scale","factor":false"#,
            r#""op":"add_dense","delta":"v","alpha":1e999"#,
            r#""op":"scale","keep_bf16":1"#,
            r#""op":"scale","per_row":"m""#,
            r#""op":"add_dense","delta":"id""#,
            r#""op":"add_dense""#,
            r#""op":"add_rows","rows":"id","values":"m""#,
            r#""op":"add_cols","cols":"id","values":"m""#,
            r#""op":"add_low_rank","u":"m","v":"n""#,
            r#""op":"ablate_out_dir","u":"v""#,
            r#""op":"add_indices","indices":"id","values":"v""#,
            r#""op":"add_indices","indices":"v","values":"v""#,
        ] {
            bad(
                &format!(r#"[{{"tensor":"w",{op}}}]"#),
                &[
                    ("v", "F32", &[2], &[0; 8]),
                    ("m", "F32", &[2, 2], &[0; 16]),
                    ("n", "F32", &[2, 1], &[0; 8]),
                    ("id", "U32", &[1], &[0; 4]),
                ],
            );
        }
        for ops in ["", "[", "{}", r#"[{"op":"scale"}]"#] {
            bad(ops, &[]);
        }
        bad("[]", &[("x", "I64", &[1], &(-1i64).to_le_bytes())]);
        bad("[]", &[("x", "U32", &[1, 1], &[0; 4])]);
        bad("[]", &[("x", "F32", &[1], &f32::NAN.to_le_bytes())]);
        bad("[]", &[("x", "BF16", &[1], &[0x80, 0x7f])]);
        for meta in [
            vec![],
            vec![("ops", "[]")],
            vec![("m3tis_patch_format", FORMAT)],
            vec![("m3tis_patch_format", "v2"), ("ops", "[]")],
        ] {
            write_safetensors(&file.0, &meta, &[]).unwrap();
            assert!(WeightPatch::load(&file.0).is_err());
        }
        assert!(write_f32_safetensors(&file.0, &[], &[("w", &[2], &[1.])]).is_err());
    }

    #[test]
    fn rejects_bad_container_bounds() {
        let file = Temp::new("bounds");
        File::create(&file.0).unwrap();
        assert!(WeightPatch::load(&file.0).is_err());
        File::create(&file.0).unwrap().set_len(LIMIT + 1).unwrap();
        assert!(WeightPatch::load(&file.0).is_err());
        for (dtype, shape, range) in [
            ("F32", "[]", "[0,4]"),
            ("F32", "[0]", "[0,0]"),
            ("F16", "[2]", "[0,4]"),
            ("F32", "[1]", "[0,8]"),
            ("F32", "[1]", "[1,5]"),
            ("F32", "[1]", "[0,2]"),
            ("F32", "[18446744073709551616]", "[0,4]"),
            ("F32", "[1]", "[18446744073709551615,18446744073709551615]"),
        ] {
            let hdr = format!(
                r#"{{"__metadata__":{{"m3tis_patch_format":"{FORMAT}","ops":"[]"}},"w":{{"dtype":"{dtype}","shape":{shape},"data_offsets":{range}}}}}"#
            );
            fs::write(
                &file.0,
                [
                    &(hdr.len() as u64).to_le_bytes()[..],
                    hdr.as_bytes(),
                    &[0; 4],
                ]
                .concat(),
            )
            .unwrap();
            assert!(WeightPatch::load(&file.0).is_err(), "{hdr}");
        }
    }
}
