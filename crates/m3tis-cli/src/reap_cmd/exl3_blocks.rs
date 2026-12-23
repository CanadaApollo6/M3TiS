//! Prune a uniform number of whole Hadamard blocks, streaming one expert at a time.
use super::{TRACE_TOKENS, neurons, next_val, paths_refer_to_same_file};
use crate::exl3_pack::publish;
use m3tis_cuda::{CudaContext, Stream, exl3::Codebook, exl3_requant::Exl3RequantKernels};
use m3tis_format::{
    Exl3BlockMap, ExpertEntry, PackCatalog, PackVersion, SECTOR_BYTES, align_4k,
    exl3_ref::{
        Exl3Codebook, bf16_round, decode_exl3_tile_16x16, f16_to_f32, fwht128_scaled,
        slice_exl3_trellis_blocks,
    },
    reap::ReapTrace,
    safetensors::SafetensorsIndex,
};
use m3tis_models::engine::{ModelArch, detect_model_arch};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) const USAGE: &str =
    "usage: m3tis reap prune-exl3 <in.m3tis> --out <out.m3tis> --keep-inter <K>
       [--ckpt <src_dir>] [--traces-dir <dir>] [--score weight-norm|trace-energy]
       [--control-weight <f>] [--control-ids <csv>] [--tokens-file <path>]
       [--no-refit] [--alpha 0.5] [--min-cal-toks 16] [--force] [--dry-run]
       Control weights above 1 require traces. IDs default to tokenizer.json added tokens
       and token rows default to <traces_dir>/tokens.u32.
       --dry-run validates inputs and prints projected sizes without writing or using CUDA.
       Scales default to the input directory. Only refitting with traces requires CUDA.";

struct Args {
    src: PathBuf,
    dst: PathBuf,
    ckpt: PathBuf,
    traces: Option<PathBuf>,
    control_weight: f64,
    control_ids: Option<BTreeSet<u32>>,
    tokens_file: Option<PathBuf>,
    dry_run: bool,
    trace_energy: bool,
    refit: bool,
    keep: usize,
    alpha: f32,
    min_tokens: usize,
    force: bool,
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

impl Args {
    fn parse(args: &[String]) -> Result<Self> {
        let src = PathBuf::from(args.first().ok_or(USAGE)?);
        let mut a = Self {
            ckpt: parent(&src).to_owned(),
            src,
            dst: PathBuf::new(),
            traces: None,
            control_weight: 1.0,
            control_ids: None,
            tokens_file: None,
            dry_run: false,
            trace_energy: false,
            refit: true,
            keep: 0,
            alpha: 0.5,
            min_tokens: 16,
            force: false,
        };
        let mut score = None;
        let mut i = 1;
        while i < args.len() {
            let flag = args[i].as_str();
            let mut val = || -> Result<&str> {
                let value = next_val(args, &mut i, flag, USAGE)?;
                if value.starts_with("--") {
                    return Err(format!("missing value for {flag}\n{USAGE}").into());
                }
                Ok(value)
            };
            match flag {
                "--out" => a.dst = val()?.into(),
                "--ckpt" => a.ckpt = val()?.into(),
                "--keep-inter" => a.keep = val()?.parse()?,
                "--traces-dir" => a.traces = Some(val()?.into()),
                "--control-weight" => a.control_weight = neurons::parse_control_weight(val()?)?,
                "--control-ids" => a.control_ids = Some(neurons::parse_control_ids(val()?)?),
                "--tokens-file" => a.tokens_file = Some(neurons::parse_tokens_file(val()?)?),
                "--dry-run" => a.dry_run = true,
                "--score" => score = Some(val()?),
                "--no-refit" => a.refit = false,
                "--alpha" => a.alpha = val()?.parse()?,
                "--min-cal-toks" => a.min_tokens = val()?.parse()?,
                "--force" => a.force = true,
                _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
            }
            i += 1;
        }
        a.trace_energy = match score {
            Some("weight-norm") => false,
            Some("trace-energy") if a.traces.is_some() => true,
            None => a.traces.is_some(),
            _ => return Err("expected weight-norm or trace-energy (requires --traces-dir)".into()),
        };
        a.refit &= a.traces.is_some();
        if a.control_weight > 1.0 {
            let dir = a
                .traces
                .as_ref()
                .ok_or("--control-weight > 1.0 requires --traces-dir")?;
            a.tokens_file.get_or_insert_with(|| dir.join(TRACE_TOKENS));
        } else if a.control_ids.is_some() || a.tokens_file.is_some() {
            return Err("--control-ids and --tokens-file require --control-weight > 1.0".into());
        }
        if a.keep == 0
            || a.keep % 128 != 0
            || a.dst.file_name().is_none()
            || !a.alpha.is_finite()
            || a.alpha < 0.0
        {
            return Err(USAGE.into());
        }
        Ok(a)
    }

    fn can_refit(&self, rows: usize) -> bool {
        self.refit && rows > 0 && rows >= self.min_tokens
    }
}

struct Source {
    st: SafetensorsIndex,
    prefix: String,
    first: usize,
    d: usize,
    inter: usize,
}

impl Source {
    fn open(dir: &Path, cat: &PackCatalog) -> Result<Self> {
        if dir.join("config.json").is_file() {
            match detect_model_arch(dir)? {
                ModelArch::Qwen4Exp | ModelArch::Glm5Next => {}
                other => {
                    return Err(format!(
                        "prune-exl3 currently supports only qwen4_exp and glm53 checkpoints (got {other:?})"
                    )
                    .into());
                }
            }
        }
        let st = SafetensorsIndex::open_dir(dir)?;
        // GLM has a dense prefix. Infer the model-layer offset from routed tensors,
        // including slim bundles where the original trellises have been removed.
        let (first, prefix) = st
            .tensors
            .keys()
            .filter_map(|key| {
                let (layer, expert) = key
                    .strip_suffix(".gate_proj.suh")?
                    .split_once(".mlp.experts.")?;
                expert.parse::<usize>().ok()?;
                let (prefix, layer) = layer.rsplit_once("layers.")?;
                if prefix.starts_with("mtp.") {
                    return None;
                }
                Some((layer.parse::<usize>().ok()?, prefix.to_owned()))
            })
            .min()
            .ok_or("no EXL3 routed scales found, specify --ckpt")?;
        let e = cat
            .entries
            .iter()
            .find(|e| !e.is_pruned())
            .ok_or("empty pack")?;
        let base = format!("{prefix}layers.{first}.mlp.experts.{}.gate_proj", e.expert);
        let d = st.get(&format!("{base}.suh"))?.nbytes / 2;
        let inter = st.get(&format!("{base}.svh"))?.nbytes / 2;
        if d == 0 || d % 128 != 0 || inter == 0 || inter > 4096 || inter % 128 != 0 {
            return Err(format!("unsupported EXL3 dimensions {d} x {inter}").into());
        }
        Ok(Self {
            st,
            prefix,
            first,
            d,
            inter,
        })
    }

    fn scales(&self, e: &ExpertEntry) -> Result<([Vec<f64>; 6], Exl3Codebook)> {
        let base = format!(
            "{}layers.{}.mlp.experts.{}",
            self.prefix,
            self.first + e.layer as usize,
            e.expert
        );
        let mut scales: [Vec<f64>; 6] = Default::default();
        let mut cb = Exl3Codebook::Mcg;
        for (j, name) in ["gate", "up", "down"].iter().enumerate() {
            let c = e.components[j];
            let key = format!("{base}.{name}_proj");
            let mul1 = self.st.tensors.contains_key(&format!("{key}.mul1"));
            if j == 0 && mul1 {
                cb = Exl3Codebook::Mul1;
            }
            if mul1 != (cb == Exl3Codebook::Mul1) {
                return Err(format!("mixed codebooks at {base}").into());
            }
            let (k, n) = if j == 2 {
                (self.inter, self.d)
            } else {
                (self.d, self.inter)
            };
            if (k / 16)
                .checked_mul(n)
                .and_then(|x| x.checked_mul(c.k2 as usize))
                != Some(c.len)
            {
                return Err(format!("wrong trellis geometry at {key}").into());
            }
            for (s, (suffix, len)) in [("suh", k), ("svh", n)].into_iter().enumerate() {
                let tensor = format!("{key}.{suffix}");
                let meta = self.st.get(&tensor)?;
                if meta.dtype != "F16" || meta.nbytes != len * 2 {
                    return Err(format!("wrong scale format at {tensor}").into());
                }
                let v = &mut scales[2 * j + s];
                for bytes in self.st.read_vec(&tensor)?.chunks_exact(2) {
                    let value = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                    if !value.is_finite() {
                        return Err(format!("nonfinite scale at {tensor}").into());
                    }
                    v.push(f64::from(value));
                }
            }
        }
        Ok((scales, cb))
    }

    fn expert(&self, file: &File, e: &ExpertEntry) -> Result<Expert> {
        let (scales, cb) = self.scales(e)?;
        let mut raw = [vec![], vec![], vec![]];
        for (blob, c) in raw.iter_mut().zip(e.components) {
            blob.resize(c.len, 0);
            file.read_exact_at(blob, c.offset)?;
        }
        Ok(Expert {
            raw,
            scales,
            cb,
            k2: e.components.map(|c| c.k2 as usize),
        })
    }
}

// Both Hadamards are orthonormal and self-inverse. Work on 128 x 128 submatrices
// so the same transform serves dequantization and the inverse for refitted weights.
fn rotate(block: &mut [f64]) {
    fwht128_scaled(block);
    for step in [1, 2, 4, 8, 16, 32, 64] {
        for group in block.chunks_exact_mut(256 * step) {
            let (a, b) = group.split_at_mut(128 * step);
            for (x, y) in a.iter_mut().zip(b) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
    }
    for x in block {
        *x *= m3tis_format::exl3_ref::HAD_SCALE;
    }
}

struct Expert {
    raw: [Vec<u8>; 3],
    scales: [Vec<f64>; 6], // consecutive (suh, svh) for gate, up, down
    k2: [usize; 3],
    cb: Exl3Codebook,
}

fn decode_trellis_matrix(
    raw: &[u8],
    su: &[f64],
    sv: &[f64],
    k2: usize,
    cb: Exl3Codebook,
    mut scores: Option<(&mut [f64], bool)>,
    materialize: bool,
) -> Vec<f32> {
    let (k, n) = (su.len(), sv.len());
    let mut matrix = if materialize { vec![0.; k * n] } else { vec![] };
    let mut block = vec![0.; 128 * 128];
    let mut words = vec![0; 4 * k2];
    for r in (0..k).step_by(128) {
        for c in (0..n).step_by(128) {
            for a in (0..128).step_by(16) {
                for b in (0..128).step_by(16) {
                    let offset = ((r + a) / 16 * (n / 16) + (c + b) / 16) * k2 * 16;
                    for (w, bytes) in words.iter_mut().zip(raw[offset..].chunks_exact(4)) {
                        *w = u32::from_le_bytes(bytes.try_into().unwrap());
                    }
                    let tile = decode_exl3_tile_16x16(&words, k2, cb);
                    for (i, row) in tile.chunks_exact(16).enumerate() {
                        let off = (a + i) * 128 + b;
                        for l in 0..16 {
                            block[off + l] = f64::from(row[l]);
                        }
                    }
                }
            }
            rotate(&mut block);
            let mut norm = 0.;
            for (i, row) in block.chunks_exact(128).enumerate() {
                for l in 0..128 {
                    let w = row[l] * su[r + i] * sv[c + l];
                    norm += w * w;
                    if materialize {
                        matrix[(r + i) * n + c + l] = w as f32;
                    }
                }
            }
            if let Some((ref mut sc, row_blocks)) = scores {
                sc[if row_blocks { r / 128 } else { c / 128 }] += norm;
            }
        }
    }
    matrix
}

/// Compare a continuous or re-encoded refit with the lossless slice on the supplied rows.
/// Returns `true` only when `down_cand` strictly lowers output MSE vs the lossless slice.
fn refit_beats_slice(
    z: &[f32],
    down_full: &[f32],
    down_cand: &[f32],
    h: usize,
    d: usize,
    mask: u32,
) -> bool {
    let k = mask.count_ones() as usize * 128;
    let mut delta = Vec::with_capacity(k * d);
    let mut kept_idx = 0usize;
    for (b, block) in down_full.chunks_exact(128 * d).enumerate() {
        if mask & (1 << b) != 0 {
            let cand_block = &down_cand[kept_idx * 128 * d..(kept_idx + 1) * 128 * d];
            delta.extend(cand_block.iter().zip(block).map(|(&c, &w)| c - w));
            kept_idx += 1;
        }
    }
    let mut z_kept = Vec::with_capacity(k);
    let mut r_slice = vec![0f32; d];
    let mut corr = vec![0f32; d];
    let mut err_slice = 0f64;
    let mut err_cand = 0f64;
    for row in z.chunks_exact(h) {
        z_kept.clear();
        r_slice.fill(0.);
        for (b, block) in row.chunks_exact(128).enumerate() {
            if mask & (1 << b) != 0 {
                z_kept.extend_from_slice(block);
            } else {
                project(
                    block,
                    &down_full[b * 128 * d..(b + 1) * 128 * d],
                    &mut r_slice,
                );
            }
        }
        corr.fill(0.);
        project(&z_kept, &delta, &mut corr);
        for (&rs, &dc) in r_slice.iter().zip(&corr) {
            let s = f64::from(rs);
            let e = s - f64::from(dc);
            err_slice += s * s;
            err_cand += e * e;
        }
    }
    err_cand.is_finite() && err_cand < err_slice
}

fn gate_weight(trace: &ReapTrace, pos: usize, scales: Option<&[f32]>) -> f32 {
    trace.weights[pos] * scales.map_or(1., |s| s[pos / trace.topk])
}

impl Expert {
    /// Accumulate ||W_eff||_F^2 per block, materializing FP32 weights only for traces.
    fn decode(&self, j: usize, scores: &mut [f64], materialize: bool) -> Vec<f32> {
        decode_trellis_matrix(
            &self.raw[j],
            &self.scales[2 * j],
            &self.scales[2 * j + 1],
            self.k2[j],
            self.cb,
            Some((scores, j == 2)),
            materialize,
        )
    }

    fn prune(
        &self,
        args: &Args,
        trace: Option<&ReapTrace>,
        routes: &[usize],
        gate_scales: Option<&[f32]>,
        encoder: &mut Option<Encoder>,
    ) -> Result<(u32, [Vec<u8>; 3], bool)> {
        let (d, h) = (self.scales[0].len(), self.scales[1].len());
        let refit = args.can_refit(routes.len());
        // An unvisited expert has no empirical ranking, so retain its highest-energy weights.
        let samples = !routes.is_empty() && (args.trace_energy || refit);
        let mut scores = vec![0.; h / 128];
        let [gate, up, down] = std::array::from_fn(|j| self.decode(j, &mut scores, samples));
        let mut z = Vec::new();
        if samples {
            let t = trace.unwrap();
            if args.trace_energy {
                scores.fill(0.);
            }
            let mut g = vec![0.; h];
            let mut u = vec![0.; h];
            let mut out = vec![0.; d];
            for &pos in routes {
                let weight = gate_weight(t, pos, gate_scales);
                let start = pos / t.topk * d;
                let x: Vec<_> = t.latent_in[start..start + d]
                    .iter()
                    .map(|&b| f32::from_bits((b as u32) << 16))
                    .collect();
                g.fill(0.);
                u.fill(0.);
                project(&x, &gate, &mut g);
                project(&x, &up, &mut u);
                for (a, b) in g.iter_mut().zip(&u) {
                    // GLM uses clipped BF16 SwiGLU, Qwen uses FP32 SwiGLU.
                    let act = if self.cb == Exl3Codebook::Mcg {
                        let gate = bf16_round(*a).min(10.);
                        let up = bf16_round(*b).clamp(-10., 10.);
                        bf16_round(bf16_round(gate / (1. + (-gate).exp())) * up)
                    } else {
                        *a / (1. + (-*a).exp()) * *b
                    };
                    *a = act * weight;
                }
                if args.trace_energy {
                    for (b, act) in g.chunks_exact(128).enumerate() {
                        out.fill(0.);
                        project(act, &down[b * 128 * d..(b + 1) * 128 * d], &mut out);
                        scores[b] += out.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                    }
                }
                if refit {
                    z.extend_from_slice(&g);
                }
            }
        }
        if scores.iter().any(|s| !s.is_finite()) {
            return Err("nonfinite EXL3 block score".into());
        }
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mask = order[..args.keep / 128]
            .iter()
            .fold(0u32, |m, &b| m | (1 << b));
        let mut sliced = std::array::from_fn(|j| {
            slice_exl3_trellis_blocks(&self.raw[j], d, h, self.k2[j], mask, j == 2)
        });
        let mut accepted = false;
        if refit && let Some(w) = validated_refit(&z, &down, h, d, mask, args.alpha)? {
            let su: Vec<_> = self.scales[4]
                .chunks_exact(128)
                .enumerate()
                .filter(|(b, _)| mask & (1 << b) != 0)
                .flat_map(|(_, s)| s.iter().copied())
                .collect();
            let tiles = rotate_down(&w, &su, &self.scales[5])?;
            if encoder.is_none() {
                *encoder = Some(Encoder::new()?);
            }
            let encoded = encoder
                .as_ref()
                .unwrap()
                .encode(&tiles, self.k2[2], self.cb)?;
            let decoded = decode_trellis_matrix(
                &encoded,
                &su,
                &self.scales[5],
                self.k2[2],
                self.cb,
                None,
                true,
            );
            if refit_beats_slice(&z, &down, &decoded, h, d, mask) {
                sliced[2] = encoded;
                accepted = true;
            }
        }
        Ok((mask, sliced, accepted))
    }
}

fn validated_refit(
    z: &[f32],
    down: &[f32],
    h: usize,
    d: usize,
    mask: u32,
    alpha: f32,
) -> Result<Option<Vec<f32>>> {
    // Screen the continuous correction before paying for the single full-data encode.
    let m = z.len() / h;
    if m >= 5 {
        let last_four = (16..20).contains(&m);
        let n_val = if last_four { 4 } else { m / 5 };
        let mut fit = Vec::with_capacity((m - n_val) * h);
        let mut val = Vec::with_capacity(n_val * h);
        for (i, row) in z.chunks_exact(h).enumerate() {
            let held_out = if last_four { i >= m - 4 } else { i % 5 == 4 };
            let subset = if held_out { &mut val } else { &mut fit };
            subset.extend_from_slice(row);
        }
        let candidate = refit_down(&fit, down, h, d, mask, alpha)?;
        if !refit_beats_slice(&val, down, &candidate, h, d, mask) {
            return Ok(None);
        }
    }
    refit_down(z, down, h, d, mask, alpha).map(Some)
}

fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    for (v, &w) in y.iter_mut().zip(x) {
        *v += a * w;
    }
}

fn project(x: &[f32], matrix: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len() * out.len(), matrix.len());
    for (&a, row) in x.iter().zip(matrix.chunks_exact(out.len())) {
        axpy(out, row, a);
    }
}

// Fit the dropped output as a correction to the original surviving down rows.
// Z already includes the router weights. Use the smaller of ZZ' and Z'Z.
fn refit_down(
    z: &[f32],
    down: &[f32],
    h: usize,
    d: usize,
    mask: u32,
    alpha: f32,
) -> Result<Vec<f32>> {
    let k = mask.count_ones() as usize * 128;
    let m = z.len() / h;
    let mut w = Vec::with_capacity(k * d);
    let mut kept = Vec::with_capacity(m * k);
    let mut residual = vec![0.; m * d];
    for (b, block) in down.chunks_exact(128 * d).enumerate() {
        if mask & (1 << b) != 0 {
            w.extend_from_slice(block);
        }
    }
    for (x, r) in z.chunks_exact(h).zip(residual.chunks_exact_mut(d)) {
        for (b, block) in x.chunks_exact(128).enumerate() {
            if mask & (1 << b) != 0 {
                kept.extend_from_slice(block);
            } else {
                project(block, &down[b * 128 * d..(b + 1) * 128 * d], r);
            }
        }
    }
    let ridge = (alpha * kept.iter().map(|x| x * x).sum::<f32>() / k as f32).max(1e-8);
    let n = k.min(m);
    let mut gram = vec![0.; n * n];
    let mut rhs;
    if m <= k {
        for (i, x) in kept.chunks_exact(k).enumerate() {
            for (j, y) in kept.chunks_exact(k).take(i + 1).enumerate() {
                gram[i * n + j] = x.iter().zip(y).map(|(a, b)| a * b).sum();
            }
        }
        rhs = residual;
    } else {
        rhs = vec![0.; k * d];
        for (x, r) in kept.chunks_exact(k).zip(residual.chunks_exact(d)) {
            for (i, &a) in x.iter().enumerate() {
                axpy(&mut gram[i * k..i * k + i + 1], &x[..=i], a);
                axpy(&mut rhs[i * d..(i + 1) * d], r, a);
            }
        }
    }
    for i in 0..n {
        gram[i * n + i] += ridge;
    }
    // Cholesky in the lower triangle and forward substitution on all d columns.
    for i in 0..n {
        let (prev, row) = rhs.split_at_mut(i * d);
        for j in 0..=i {
            let mut v = gram[i * n + j];
            for l in 0..j {
                v -= gram[i * n + l] * gram[j * n + l];
            }
            if i == j {
                if !v.is_finite() || v <= 0. {
                    return Err("EXL3 Cholesky failed, increase --alpha".into());
                }
                gram[i * n + j] = v.sqrt();
                for a in &mut row[..d] {
                    *a /= gram[i * n + j];
                }
            } else {
                gram[i * n + j] = v / gram[j * n + j];
                axpy(&mut row[..d], &prev[j * d..(j + 1) * d], -gram[i * n + j]);
            }
        }
    }
    for i in (0..n).rev() {
        let (prev, row) = rhs.split_at_mut(i * d);
        for a in &mut row[..d] {
            *a /= gram[i * n + i];
        }
        for j in 0..i {
            axpy(&mut prev[j * d..(j + 1) * d], &row[..d], -gram[i * n + j]);
        }
    }
    if m <= k {
        for (x, r) in kept.chunks_exact(k).zip(rhs.chunks_exact(d)) {
            for (&a, row) in x.iter().zip(w.chunks_exact_mut(d)) {
                axpy(row, r, a);
            }
        }
    } else {
        axpy(&mut w, &rhs, 1.);
    }
    Ok(w)
}

fn rotate_down(w: &[f32], su: &[f64], sv: &[f64]) -> Result<Vec<f32>> {
    let d = sv.len();
    let mut tiles = vec![0.; w.len()];
    let mut block = vec![0.; 128 * 128];
    for r in (0..su.len()).step_by(128) {
        for c in (0..d).step_by(128) {
            for i in 0..128 {
                for j in 0..128 {
                    block[i * 128 + j] =
                        f64::from(w[(r + i) * d + c + j]) / (su[r + i] * sv[c + j]);
                }
            }
            rotate(&mut block);
            for i in 0..128 {
                for j in 0..128 {
                    let tile = ((r + i) / 16) * (d / 16) + (c + j) / 16;
                    tiles[tile * 256 + (i % 16) * 16 + j % 16] = block[i * 128 + j] as f32;
                }
            }
        }
    }
    if tiles.iter().any(|x| !x.is_finite()) {
        return Err("zero scale or nonfinite EXL3 refit".into());
    }
    Ok(tiles)
}

struct Encoder {
    ctx: Arc<CudaContext>,
    stream: Stream,
    kernels: Exl3RequantKernels,
}

impl Encoder {
    fn new() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        Ok(Self {
            stream: ctx.stream()?,
            kernels: Exl3RequantKernels::load(&ctx)?,
            ctx,
        })
    }

    fn encode(&self, tiles: &[f32], k2: usize, cb: Exl3Codebook) -> Result<Vec<u8>> {
        let count = tiles.len() / 256;
        let cb = match cb {
            Exl3Codebook::Mcg => Codebook::Mcg,
            Exl3Codebook::Mul1 => Codebook::Mul1,
        };
        let src = self.ctx.alloc_device(size_of_val(tiles))?;
        let dst = self.ctx.alloc_device(count * k2 * 16)?;
        let mut out = vec![0; dst.len()];
        unsafe {
            self.stream
                .htod_async(src.ptr(), tiles.as_ptr().cast(), src.len())?;
        }
        self.kernels
            .encode_fp32_cb(&self.stream, src.ptr(), dst.ptr(), count, k2, cb)?;
        unsafe {
            self.stream
                .dtoh_async(out.as_mut_ptr(), dst.ptr(), out.len())?;
        }
        self.stream.synchronize()?;
        Ok(out)
    }
}

struct Traces {
    data: ReapTrace,
    routes: Vec<Vec<usize>>,
}

struct TraceReader<'a> {
    dir: Option<&'a Path>,
    gate_scales: Option<Vec<f32>>,
    shape: Option<(usize, usize)>,
}

impl<'a> TraceReader<'a> {
    fn new(a: &'a Args) -> Result<Self> {
        let gate_scales = a
            .tokens_file
            .as_ref()
            .map(|path| {
                neurons::load_gate_scales(path, a.control_weight, a.control_ids.as_ref(), || {
                    neurons::tokenizer_control_ids(&a.ckpt)
                })
            })
            .transpose()?;
        Ok(Self {
            dir: a.traces.as_deref(),
            gate_scales,
            shape: None,
        })
    }

    fn read(&mut self, l: usize, d: usize, entries: &[ExpertEntry]) -> Result<Option<Traces>> {
        let Some(dir) = self.dir else { return Ok(None) };
        let data = neurons::read_trace(dir, l, self.gate_scales.as_deref())?;
        if data.lat != d
            || data.topk > entries.len()
            || data.latent_in.iter().any(|v| v & 0x7f80 == 0x7f80)
        {
            return Err(format!("incompatible trace at layer {l}").into());
        }
        let shape = (data.topk, data.latent_in.len());
        if self.shape.replace(shape).is_some_and(|prev| prev != shape) {
            return Err(format!("inconsistent trace lengths or top-k at layer {l}").into());
        }
        let mut routes = vec![vec![]; entries.len()];
        for (i, &tag) in data.tags.iter().enumerate() {
            let e = tag as usize;
            if e >= entries.len() || entries[e].is_pruned() {
                return Err(format!("invalid trace expert {tag} at layer {l}").into());
            }
            if !gate_weight(&data, i, self.gate_scales.as_deref()).is_finite() {
                return Err(format!("nonfinite gate weight at layer {l}").into());
            }
            if data.weights[i] != 0. {
                routes[e].push(i);
            }
        }
        Ok(Some(Traces { data, routes }))
    }
}

struct Projection {
    pack: u64,
    sidecar: u64,
    widths: BTreeMap<u8, usize>,
    eligible: usize,
}

fn project_pack(a: &Args, cat: &PackCatalog, source: &Source) -> Result<Projection> {
    let mut reader = TraceReader::new(a)?;
    let mut projection = Projection {
        pack: align_4k(SECTOR_BYTES + 64 * cat.entries.len()) as u64,
        // M3TISBLK1 header and one u32 mask per slot, including tombstones.
        sidecar: 28 + 4 * cat.entries.len() as u64,
        widths: BTreeMap::new(),
        eligible: 0,
    };
    for (l, entries) in cat.entries.chunks_exact(cat.experts_per_layer).enumerate() {
        let traces = reader.read(l, source.d, entries)?;
        for entry in entries.iter().filter(|e| !e.is_pruned()) {
            // Validate scales, codebook and component geometry without reading trellises.
            source.scales(entry)?;
            if let Some(t) = &traces
                && a.can_refit(t.routes[entry.expert as usize].len())
            {
                let k2 = entry.components[2].k2;
                if !matches!(k2, 4 | 5 | 6 | 8) {
                    return Err(
                        format!("unsupported refit k2={k2} for expert {}", entry.key).into(),
                    );
                }
                projection.eligible += 1;
            }
            for c in entry.components {
                *projection.widths.entry(c.k2).or_default() += 1;
                projection.pack += align_4k(c.len / source.inter * a.keep) as u64;
            }
        }
    }
    Ok(projection)
}

fn write_pack(a: &Args, cat: &PackCatalog, source: &Source, path: &Path) -> Result<Exl3BlockMap> {
    let input = File::open(&a.src)?;
    let mut out = BufWriter::with_capacity(4 << 20, File::create_new(path)?);
    let mut toc = vec![0u8; 64 * cat.entries.len()];
    let mut max = [0; 3];
    let mut map = Exl3BlockMap {
        layers: cat.layers,
        experts_per_layer: cat.experts_per_layer,
        orig_inter: source.inter,
        kept_inter: a.keep,
        masks: vec![0; cat.entries.len()],
    };
    let mut encoder = None;
    let mut reader = TraceReader::new(a)?;
    let mut refits = 0;
    let mut cursor = align_4k(SECTOR_BYTES + toc.len()) as u64;
    out.write_all(&vec![0; cursor as usize])?;
    for (l, entries) in cat.entries.chunks_exact(cat.experts_per_layer).enumerate() {
        let traces = reader.read(l, source.d, entries)?;
        for entry in entries {
            let key = entry.key;
            let record = &mut toc[64 * key..64 * (key + 1)];
            record[48..52].copy_from_slice(&entry.zipf_rank.to_le_bytes());
            if entry.is_pruned() {
                continue;
            }
            let expert = source.expert(&input, entry)?;
            let routes = traces
                .as_ref()
                .map_or(&[][..], |t| t.routes[entry.expert as usize].as_slice());
            let (mask, blobs, refit) = expert.prune(
                a,
                traces.as_ref().map(|t| &t.data),
                routes,
                reader.gate_scales.as_deref(),
                &mut encoder,
            )?;
            refits += usize::from(refit);
            map.masks[key] = mask;
            for (p, blob) in blobs.iter().enumerate() {
                let stride = align_4k(blob.len());
                max[p] = max[p].max(stride);
                record[8 * p..8 * p + 8].copy_from_slice(&cursor.to_le_bytes());
                record[24 + 4 * p..28 + 4 * p]
                    .copy_from_slice(&u32::try_from(blob.len())?.to_le_bytes());
                record[36 + 4 * p..40 + 4 * p]
                    .copy_from_slice(&u32::try_from(stride)?.to_le_bytes());
                let k2 = entry.components[p].k2;
                record[52 + p] = if cat.version == PackVersion::V2MixedZipf {
                    k2 / 2
                } else {
                    k2
                };
                out.write_all(blob)?;
                out.write_all(&[0; SECTOR_BYTES][..stride - blob.len()])?;
                cursor += stride as u64;
            }
        }
        println!(
            "layer {l}: {} experts, {refits} total refits",
            entries.len()
        );
    }
    out.flush()?;
    let mut header = [0u8; SECTOR_BYTES];
    header[..8].copy_from_slice(if cat.version == PackVersion::V2MixedZipf {
        m3tis_format::MAGIC_V2
    } else {
        m3tis_format::MAGIC_V3
    });
    header[8..12].copy_from_slice(&(cat.layers as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(cat.experts_per_layer as u32).to_le_bytes());
    header[16..24].copy_from_slice(&(SECTOR_BYTES as u64).to_le_bytes());
    header[24..32].copy_from_slice(&(toc.len() as u64).to_le_bytes());
    for (p, stride) in max.iter().enumerate() {
        header[32 + 8 * p..40 + 8 * p].copy_from_slice(&(*stride as u64).to_le_bytes());
    }
    if cat.has_pruned() {
        header[56..60].copy_from_slice(&m3tis_format::PACK_FLAG_HAS_PRUNED.to_le_bytes());
    }
    out.get_ref().write_all_at(&header, 0)?;
    out.get_ref().write_all_at(&toc, SECTOR_BYTES as u64)?;
    out.get_ref().sync_all()?;
    Ok(map)
}

fn check_outputs(a: &Args, source: &Source, cat: &PackCatalog) -> Result<()> {
    for dst in [&a.dst, &Exl3BlockMap::path(&a.dst)] {
        match fs::symlink_metadata(dst) {
            Ok(m) if !a.force || !m.is_file() => {
                return Err(format!(
                    "{} already exists (use --force for regular files)",
                    dst.display()
                )
                .into());
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
        if paths_refer_to_same_file(dst, &a.src)
            || a.tokens_file
                .as_ref()
                .is_some_and(|path| paths_refer_to_same_file(dst, path))
            || source
                .st
                .shards
                .iter()
                .any(|s| paths_refer_to_same_file(dst, s))
            || a.traces.as_ref().is_some_and(|dir| {
                paths_refer_to_same_file(dst, &dir.join(TRACE_TOKENS))
                    || (0..cat.layers).any(|l| {
                        paths_refer_to_same_file(dst, &dir.join(format!("layer_{l:02}.bin")))
                    })
            })
        {
            return Err(format!("output aliases a source file: {}", dst.display()).into());
        }
    }
    Ok(())
}

// Two names cannot be renamed in one syscall. Withdraw the old pack first,
// install the map, then make the new pack visible last. Retain backups on
// rollback failure. The directory lock serializes competing publishers.
fn publish_pair(a: &Args, source: &Source, cat: &PackCatalog, stage: &Path) -> Result<()> {
    let dir = File::open(parent(&a.dst))?;
    dir.lock()?;
    check_outputs(a, source, cat)?;
    let pack = stage.join("pack");
    let sidecar = Exl3BlockMap::path(&a.dst);
    let old = stage.join("old");
    let old_map = stage.join("old.blocks");
    let mut moved_pack = false;
    let mut moved_map = false;
    let mut installed_map = false;
    let result = (|| -> Result<()> {
        if a.force && a.dst.try_exists()? {
            publish(&a.dst, &old, false)?;
            moved_pack = true;
        }
        if a.force && sidecar.try_exists()? {
            publish(&sidecar, &old_map, false)?;
            moved_map = true;
        }
        publish(&Exl3BlockMap::path(&pack), &sidecar, false)?;
        installed_map = true;
        dir.sync_all()?;
        publish(&pack, &a.dst, false)?;
        Ok(())
    })();
    if let Err(err) = result {
        let restore = (|| -> Result<()> {
            if installed_map {
                fs::remove_file(&sidecar)?;
            }
            if moved_map {
                publish(&old_map, &sidecar, false)?;
            }
            if moved_pack {
                publish(&old, &a.dst, false)?;
            }
            Ok(())
        })();
        if let Err(e) = restore {
            return Err(
                format!("{err}, rollback failed ({e}), inspect {}", stage.display()).into(),
            );
        }
        return Err(err);
    }
    dir.sync_all()?;
    if moved_pack {
        fs::remove_file(old)?;
    }
    if moved_map {
        fs::remove_file(old_map)?;
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!("{USAGE}");
        return Ok(());
    }
    let a = Args::parse(args)?;
    let cat = PackCatalog::open_exl3(&a.src)?;
    if !matches!(
        cat.version,
        PackVersion::V2MixedZipf | PackVersion::V3HalfBit
    ) || cat.layers > 65536
        || cat.experts_per_layer > 65536
    {
        return Err(
            "expected an indexed M3TISPK2/3 EXL3 pack (rebuild M3TISPK1 packs with `m3tis pack --v2`)"
                .into(),
        );
    }
    if !a.dry_run {
        fs::create_dir_all(parent(&a.dst))?;
    }
    if paths_refer_to_same_file(&a.dst, &Exl3BlockMap::path(&a.src))
        || (parent(&a.dst).try_exists()?
            && parent(&a.dst).canonicalize()? == parent(&a.src).canonicalize()?
            && a.dst.file_name() == Exl3BlockMap::path(&a.src).file_name())
    {
        return Err("output would become the source pack's sidecar".into());
    }
    if Exl3BlockMap::path(&a.src).try_exists()? {
        return Err("prune from the original pack, not an existing block slice".into());
    }
    let source = Source::open(&a.ckpt, &cat)?;
    if a.keep >= source.inter {
        return Err(format!("--keep-inter must be smaller than {}", source.inter).into());
    }
    check_outputs(&a, &source, &cat)?;
    if a.dry_run {
        let p = project_pack(&a, &cat, &source)?;
        let saved = i128::from(cat.file_bytes) - i128::from(p.pack) - i128::from(p.sidecar);
        let percent = 100. * saved as f64 / cat.file_bytes as f64;
        println!(
            "dry run: {} (keep {} of {})",
            a.src.display(),
            a.keep,
            source.inter
        );
        println!(
            "{} layers x {} experts, {} live of {} slots",
            cat.layers,
            cat.experts_per_layer,
            cat.live_experts(),
            cat.entries.len()
        );
        println!("k2 distribution (live components): {:?}", p.widths);
        println!("input pack: {} bytes", cat.file_bytes);
        println!("projected pack: {} bytes", p.pack);
        println!("projected .blocks: {} bytes", p.sidecar);
        println!("net saved: {saved} bytes ({percent:.4}%)");
        if p.eligible == 0 {
            println!("CUDA refit: no (0 eligible experts)");
        } else {
            println!(
                "CUDA refit: {} eligible experts, subject to CPU holdout for 5+ routes",
                p.eligible
            );
        }
        return Ok(());
    }
    let stage = parent(&a.dst).join(format!(".prune-exl3-{}", std::process::id()));
    fs::create_dir(&stage)?;
    let pack = stage.join("pack");
    let sidecar = Exl3BlockMap::path(&pack);
    let result = (|| -> Result<()> {
        let map = write_pack(&a, &cat, &source, &pack)?;
        map.write(&sidecar)?;
        let out = PackCatalog::open_exl3(&pack)?;
        let verified = Exl3BlockMap::read(&sidecar)?;
        verified.validate_pack(&out, source.d, source.inter)?;
        if map != verified
            || out.version != cat.version
            || cat.entries.iter().zip(&out.entries).any(|(x, y)| {
                x.zipf_rank != y.zipf_rank
                    || x.components.map(|c| c.k2) != y.components.map(|c| c.k2)
            })
        {
            return Err("staged EXL3 catalog or block map changed".into());
        }
        publish_pair(&a, &source, &cat, &stage)
    })();
    let _ = fs::remove_file(&pack);
    let _ = fs::remove_file(&sidecar);
    let _ = fs::remove_dir(&stage);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::{reference_exl3_expert_mlp_cb, reference_exl3_matvec_cb};
    use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta};

    fn synthetic(dir: &Path, half: bool) -> Result<([Vec<u8>; 3], [Vec<u16>; 6])> {
        let mut seed = 783u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        let widths = [4, if half { 5 } else { 6 }, 8];
        let raw = widths.map(|k2| {
            (0..128 * 512 / 16 * k2)
                .map(|_| random())
                .collect::<Vec<_>>()
        });
        let path = dir.join("input.m3tis");
        let mut payload = std::array::from_fn(|j| (raw[j].as_slice(), (widths[j] / 2) as u8));
        if half {
            payload[1].1 = 3;
        }
        PackCatalog::write_v2(&path, 1, 1, &[(317, payload)])?;
        if half {
            let file = File::options().write(true).open(path)?;
            file.write_all_at(m3tis_format::MAGIC_V3, 0)?;
            file.write_all_at(&[4, 5, 8], SECTOR_BYTES as u64 + 52)?;
        }
        let scales = [128, 128, 512, 512, 512, 128].map(|n| {
            (0..n)
                .map(|i| {
                    if n == 128 || i / 128 % 2 == 0 {
                        0x3400u16
                    } else {
                        0x1800
                    }
                })
                .collect::<Vec<_>>()
        });
        let names = [
            "gate_proj.suh",
            "up_proj.suh",
            "gate_proj.svh",
            "up_proj.svh",
            "down_proj.suh",
            "down_proj.svh",
        ];
        let meta: Vec<_> = names
            .iter()
            .zip(&scales)
            .map(|(name, v)| TensorMeta {
                name: format!("model.language_model.layers.3.mlp.experts.0.{name}"),
                dtype: "F16".into(),
                shape: vec![v.len()],
                nbytes: (2 * v.len()) as u64,
            })
            .collect();
        let mut writer =
            SafetensorsShardWriter::create(&dir.join("scale.safetensors"), &meta, None)?;
        for v in &scales {
            writer
                .write_tensor_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
        }
        writer.finish()?;
        Ok((raw, scales))
    }

    fn cli(dir: &Path, opts: &[&str]) -> Result<()> {
        let mut args = vec![
            "prune-exl3".into(),
            dir.join("input.m3tis").display().to_string(),
            "--out".into(),
            dir.join("out.m3tis").display().to_string(),
            "--keep-inter".into(),
            "256".into(),
        ];
        args.extend(opts.iter().map(|s| s.to_string()));
        super::super::run(&args)
    }

    #[test]
    fn cpu_prune_exl3_pack_and_mlp() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let (raw, scales) = synthetic(dir, false)?;
        cli(dir, &["--score", "weight-norm", "--no-refit"])?;
        let out = dir.join("out.m3tis");
        let cat = PackCatalog::open_exl3(&out)?;
        let map = Exl3BlockMap::for_pack(&out, &cat, 128, 512)?.unwrap();
        assert_eq!((map.kept_inter, map.mask(0)), (256, 5));
        assert_eq!(cat.entries[0].zipf_rank, 317);
        assert_eq!(cat.entries[0].components.map(|c| c.k2), [4, 6, 8]);
        let file = File::open(&out)?;
        let compact = cat.entries[0].components.map(|c| {
            let mut bytes = vec![0; c.len];
            file.read_exact_at(&mut bytes, c.offset).unwrap();
            bytes
        });
        let mut full = scales.clone();
        let mut slim = scales.clone();
        for j in 2..=4 {
            full[j][128..256].fill(0);
            full[j][384..].fill(0);
            slim[j] = [&scales[j][..128], &scales[j][256..384]].concat();
        }
        let x: Vec<_> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let mlp = |t: &[Vec<u8>; 3], s: &[Vec<u16>; 6], n| {
            reference_exl3_expert_mlp_cb(
                &x,
                &t[0],
                &t[1],
                &t[2],
                4,
                6,
                8,
                &s[0],
                &s[1],
                &s[2],
                &s[3],
                &s[4],
                &s[5],
                128,
                n,
                10.,
                Exl3Codebook::Mcg,
            )
        };
        assert_eq!(mlp(&raw, &full, 512), mlp(&compact, &slim, 256));
        assert!(cli(dir, &[]).is_err());
        cli(dir, &["--force"])?;
        let prev = fs::read(&out)?;
        let blocks = fs::read(Exl3BlockMap::path(&out))?;
        assert!(
            cli(
                dir,
                &[
                    "--force",
                    "--traces-dir",
                    dir.to_str().unwrap(),
                    "--no-refit"
                ]
            )
            .is_err()
        );
        assert_eq!(prev, fs::read(&out)?);
        assert_eq!(blocks, fs::read(Exl3BlockMap::path(&out))?);
        for width in ["0", "129", "512", "640"] {
            assert!(cli(dir, &["--force", "--keep-inter", width]).is_err());
        }
        Ok(())
    }

    #[test]
    fn cpu_trace_energy_half_bits_and_inverse_rotation() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let (raw, scales) = synthetic(dir, true)?;
        let mut trace = File::create(dir.join("layer_00.bin"))?;
        m3tis_format::reap::write_trace_frame(
            &mut trace,
            0,
            128,
            1,
            &[0x3f00; 128],
            &[0],
            &[0.71],
        )?;
        cli(dir, &["--traces-dir", dir.to_str().unwrap(), "--no-refit"])?;
        let out = dir.join("out.m3tis");
        let cat = PackCatalog::open_exl3(&out)?;
        assert_eq!(cat.version, PackVersion::V3HalfBit);
        assert_eq!(cat.entries[0].components.map(|c| c.k2), [4, 5, 8]);
        assert_eq!(
            Exl3BlockMap::for_pack(&out, &cat, 128, 512)?
                .unwrap()
                .mask(0),
            5
        );
        let src = dir.join("input.m3tis");
        let cat = PackCatalog::open_exl3(&src)?;
        let source = Source::open(dir, &cat)?;
        let expert = source.expert(&File::open(src)?, &cat.entries[0])?;
        let down = expert.decode(2, &mut [0.; 4], true);
        let mut got = vec![0.; 128];
        project(&[0.5; 512], &down, &mut got);
        let expected = reference_exl3_matvec_cb(
            &[0.5; 512],
            &raw[2],
            8,
            &scales[4],
            &scales[5],
            512,
            128,
            Exl3Codebook::Mcg,
        );
        assert!(got.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5));
        let tiles = rotate_down(&down, &expert.scales[4], &expert.scales[5])?;
        for (tile, bytes) in tiles.chunks_exact(256).zip(raw[2].chunks_exact(128)) {
            let words: Vec<_> = bytes
                .chunks_exact(4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let reference = decode_exl3_tile_16x16(&words, 8, Exl3Codebook::Mcg);
            assert!(
                tile.iter()
                    .zip(reference)
                    .all(|(a, b)| (a - b).abs() < 1e-5)
            );
        }
        Ok(())
    }

    #[test]
    fn cpu_publish_rollback_restores_both_files() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic(dir, false)?;
        let src = dir.join("input.m3tis");
        let dst = dir.join("out.m3tis");
        let cat = PackCatalog::open_exl3(&src)?;
        let source = Source::open(dir, &cat)?;
        let args = Args::parse(&[
            src.display().to_string(),
            "--out".into(),
            dst.display().to_string(),
            "--keep-inter".into(),
            "256".into(),
            "--force".into(),
        ])?;
        fs::write(&dst, b"original pack")?;
        fs::write(Exl3BlockMap::path(&dst), b"original map")?;
        let stage = dir.join("stage");
        fs::create_dir(&stage)?;
        fs::write(stage.join("pack.blocks"), b"new map")?;
        // Omit the staged pack so publication fails after installing the map.
        assert!(publish_pair(&args, &source, &cat, &stage).is_err());
        assert!(!stage.join("pack.blocks").exists());
        assert_eq!(fs::read(&dst)?, b"original pack");
        assert_eq!(fs::read(Exl3BlockMap::path(&dst))?, b"original map");
        Ok(())
    }

    #[test]
    fn cpu_trace_energy_distinguishes_inactive_blocks() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic(dir, true)?;
        let src = dir.join("input.m3tis");
        let cat = PackCatalog::open_exl3(&src)?;
        let source = Source::open(dir, &cat)?;
        let mut expert = source.expert(&File::open(&src)?, &cat.entries[0])?;
        // Blocks 0 and 2 have large gates and down rows, but zero up projection.
        for b in [0, 2] {
            expert.scales[3][b * 128..(b + 1) * 128].fill(0.);
        }
        let args = Args::parse(&[
            "in".into(),
            "--out".into(),
            "out".into(),
            "--keep-inter".into(),
            "256".into(),
            "--traces-dir".into(),
            "traces".into(),
            "--no-refit".into(),
        ])?;
        let trace = ReapTrace {
            lat: 128,
            topk: 1,
            latent_in: vec![0x3f00; 128],
            tags: vec![0],
            weights: vec![0.75],
        };
        for cb in [Exl3Codebook::Mcg, Exl3Codebook::Mul1] {
            expert.cb = cb;
            assert_eq!(
                expert.prune(&args, Some(&trace), &[], None, &mut None)?.0,
                0b0101
            );
            assert_eq!(
                expert.prune(&args, Some(&trace), &[0], None, &mut None)?.0,
                0b1010
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_prune_exl3_refit() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let (raw, mut scales) = synthetic(dir, true)?;
        let mut trace = File::create(dir.join("layer_00.bin"))?;
        m3tis_format::reap::write_trace_frame(
            &mut trace,
            0,
            128,
            1,
            &[0x3f00; 128 * 16],
            &[0; 16],
            &[0.71; 16],
        )?;
        // Case 1: tiny dropped blocks (0x1800 vs 0x3400) -> Viterbi noise exceeds dropped energy,
        // so the monotonic S1 acceptance gate must keep the exact lossless slice.
        cli(dir, &["--traces-dir", dir.to_str().unwrap()])?;
        let out = dir.join("out.m3tis");
        let cat = PackCatalog::open_exl3(&out)?;
        let map = Exl3BlockMap::for_pack(&out, &cat, 128, 512)?.unwrap();
        let file = File::open(&out)?;
        for (j, c) in cat.entries[0].components.iter().enumerate() {
            let mut bytes = vec![0; c.len];
            file.read_exact_at(&mut bytes, c.offset)?;
            let sliced =
                slice_exl3_trellis_blocks(&raw[j], 128, 512, c.k2 as usize, map.mask(0), j == 2);
            assert_eq!(bytes, sliced);
        }
        // Case 2: substantial dropped blocks (0x3200 vs 0x3400) -> 4-bit Viterbi refit beats
        // the lossless slice on the trace samples, so down is replaced while gate/up stay lossless.
        for s in &mut scales[2..=4] {
            for (i, v) in s.iter_mut().enumerate() {
                if i / 128 % 2 != 0 {
                    *v = 0x3200;
                }
            }
        }
        let names = [
            "gate_proj.suh",
            "up_proj.suh",
            "gate_proj.svh",
            "up_proj.svh",
            "down_proj.suh",
            "down_proj.svh",
        ];
        let meta: Vec<_> = names
            .iter()
            .zip(&scales)
            .map(|(name, v)| TensorMeta {
                name: format!("model.language_model.layers.3.mlp.experts.0.{name}"),
                dtype: "F16".into(),
                shape: vec![v.len()],
                nbytes: (2 * v.len()) as u64,
            })
            .collect();
        let mut writer =
            SafetensorsShardWriter::create(&dir.join("scale.safetensors"), &meta, None)?;
        for v in &scales {
            writer
                .write_tensor_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
        }
        writer.finish()?;
        cli(dir, &["--traces-dir", dir.to_str().unwrap(), "--force"])?;
        let cat = PackCatalog::open_exl3(&out)?;
        let map = Exl3BlockMap::for_pack(&out, &cat, 128, 512)?.unwrap();
        let file = File::open(&out)?;
        for (j, c) in cat.entries[0].components.iter().enumerate() {
            let mut bytes = vec![0; c.len];
            file.read_exact_at(&mut bytes, c.offset)?;
            let sliced =
                slice_exl3_trellis_blocks(&raw[j], 128, 512, c.k2 as usize, map.mask(0), j == 2);
            if j == 2 {
                assert_ne!(bytes, sliced);
            } else {
                assert_eq!(bytes, sliced);
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_holdout_rejects_spurious_ridge_fit() -> Result<()> {
        let mut down = vec![0.; 256];
        down[128] = 1.;
        for m in [5, 15, 16, 19, 20, 40] {
            let mut z = vec![0.; m * 256];
            for (i, row) in z.chunks_exact_mut(256).enumerate() {
                row[0] = 1.;
                let held_out = match m {
                    16 | 19 => i >= m - 4,
                    _ => i % 5 == 4,
                };
                // The dropped contribution alternates on unseen rows only.
                row[128] = if held_out && i % 2 == 0 { -1. } else { 1. };
            }
            let all = refit_down(&z, &down, 256, 1, 1, 0.5)?;
            assert!(refit_beats_slice(&z, &down, &all, 256, 1, 1));
            assert!(
                validated_refit(&z, &down, 256, 1, 1, 0.5)?.is_none(),
                "m={m}"
            );
            for row in z.chunks_exact_mut(256) {
                row[128] = 1.;
            }
            let all = refit_down(&z, &down, 256, 1, 1, 0.5)?;
            assert_eq!(validated_refit(&z, &down, 256, 1, 1, 0.5)?, Some(all));
        }
        Ok(())
    }

    #[test]
    fn cpu_dry_run_leaves_missing_output_directory_absent() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic(dir, true)?;
        let dst = dir.join("new/out.m3tis");
        cli(dir, &["--out", dst.to_str().unwrap(), "--dry-run"])?;
        assert!(!dir.join("new").exists());
        let a = Args::parse(&[
            dir.join("input.m3tis").display().to_string(),
            "--out".into(),
            dst.display().to_string(),
            "--keep-inter".into(),
            "256".into(),
        ])?;
        let cat = PackCatalog::open_exl3(&a.src)?;
        let p = project_pack(&a, &cat, &Source::open(dir, &cat)?)?;
        assert_eq!(p.widths, BTreeMap::from([(4, 1), (5, 1), (8, 1)]));
        assert_eq!(p.eligible, 0);
        cli(dir, &["--out", dst.to_str().unwrap()])?;
        assert_eq!(p.pack, fs::metadata(&dst)?.len());
        assert_eq!(p.sidecar, fs::metadata(Exl3BlockMap::path(&dst))?.len());
        assert!(cli(dir, &["--out", dst.to_str().unwrap(), "--dry-run"]).is_err());
        Ok(())
    }

    #[test]
    fn cpu_control_tokens_and_dry_run_validation() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic(dir, true)?;
        for flags in [
            "--out --dry-run",
            "--control-weight 2",
            "--control-weight NaN --traces-dir .",
            "--control-weight inf --traces-dir .",
            "--control-weight 0.5 --traces-dir .",
            "--control-weight 2 --traces-dir . --control-ids 1,,2",
            "--control-ids 123 --traces-dir .",
            "--tokens-file custom.u32 --traces-dir .",
        ] {
            let args = format!("in --out out --keep-inter 256 {flags}");
            assert!(
                Args::parse(
                    &args
                        .split_whitespace()
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                )
                .is_err(),
                "{flags}"
            );
        }
        let opts = [
            "--dry-run",
            "--traces-dir",
            dir.to_str().unwrap(),
            "--control-weight",
            "4",
        ];
        let tokens = dir.join(TRACE_TOKENS);
        fs::write(dir.join("tokenizer.json"), r#"{"added_tokens":[{"id":7}]}"#)?;
        fs::write(&tokens, 7u32.to_le_bytes())?;
        assert!(cli(dir, &opts).is_err());
        m3tis_format::reap::write_trace_frame(
            &mut File::create(dir.join("layer_00.bin"))?,
            0,
            128,
            1,
            &[0x3f00; 128 * 20],
            &[0; 20],
            &[0.5; 20],
        )?;
        assert!(
            cli(dir, &opts)
                .unwrap_err()
                .to_string()
                .contains("20 trace rows")
        );
        fs::write(
            &tokens,
            [7u32.to_le_bytes(), 1u32.to_le_bytes()].concat().repeat(10),
        )?;
        cli(dir, &opts)?;
        let out = dir.join("out.m3tis");
        assert!(!out.exists() && !Exl3BlockMap::path(&out).exists());
        let custom = dir.join("custom.u32");
        fs::rename(&tokens, &custom)?;
        let mut flags = opts.to_vec();
        flags.extend([
            "--tokens-file",
            custom.to_str().unwrap(),
            "--control-ids",
            "1",
            "--force",
        ]);
        cli(dir, &flags)?;
        for dst in [&out, &Exl3BlockMap::path(&out)] {
            fs::hard_link(&custom, dst)?;
            assert!(
                cli(dir, &flags)
                    .unwrap_err()
                    .to_string()
                    .contains("aliases")
            );
            fs::remove_file(dst)?;
        }
        fs::hard_link(&custom, &tokens)?;
        fs::hard_link(&tokens, &out)?;
        assert!(
            cli(
                dir,
                &[
                    "--dry-run",
                    "--traces-dir",
                    dir.to_str().unwrap(),
                    "--force"
                ]
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn cpu_control_weight_changes_trace_energy_selection() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic(dir, true)?;
        // The first row favors block 2, the second more strongly favors block 0.
        let mut x = [0u16; 256];
        x[0] = 0x3f80;
        x[129] = 0x3f80;
        m3tis_format::reap::write_trace_frame(
            &mut File::create(dir.join("layer_00.bin"))?,
            0,
            128,
            1,
            &x,
            &[0, 0],
            &[0.5, 0.5],
        )?;
        super::super::write_trace_tokens(dir, &[7, 1])?;
        let out = Exl3BlockMap::path(&dir.join("out.m3tis"));
        for (weight, mask) in [("4", 1), ("9", 4)] {
            cli(
                dir,
                &[
                    "--traces-dir",
                    dir.to_str().unwrap(),
                    "--no-refit",
                    "--keep-inter",
                    "128",
                    "--control-weight",
                    weight,
                    "--control-ids",
                    "7",
                    "--force",
                ],
            )?;
            assert_eq!(Exl3BlockMap::read(&out)?.mask(0), mask);
        }
        Ok(())
    }

    #[test]
    fn cpu_control_scale_follows_token_across_topk_slots() {
        let trace = ReapTrace {
            topk: 2,
            weights: vec![0.25, 0.75, 0.5, 0.5],
            ..Default::default()
        };
        let scaled = [0, 1, 2, 3].map(|i| gate_weight(&trace, i, Some(&[1., 2.])));
        assert_eq!(scaled, [0.25, 0.75, 1., 1.]);
    }

    #[test]
    fn cpu_refit_recovers_dropped_contribution() -> Result<()> {
        let mut down = vec![0.; 256 * 2];
        down[..2].copy_from_slice(&[1., 2.]);
        down[256..258].copy_from_slice(&[2., -1.]);
        for rows in [16, 160] {
            let mut z = vec![0.; rows * 256];
            for (i, row) in z.chunks_exact_mut(256).enumerate() {
                row[0] = if i % 2 == 0 { 1. } else { -1. };
                row[128] = 2. * row[0];
            }
            let fit = refit_down(&z, &down, 256, 2, 1, 0.5)?;
            let expected = 2. / (1. + 0.5 / 128.);
            assert!((fit[0] - (1. + expected * 2.)).abs() < 1e-4);
            assert!((fit[1] - (2. - expected)).abs() < 1e-4);
            assert!(refit_beats_slice(&z, &down, &fit, 256, 2, 1));
            // Identical or noisy re-encoding that worsens output error must be rejected.
            assert!(!refit_beats_slice(&z, &down, &down[..256], 256, 2, 1));
            let mut noisy = down[..256].to_vec();
            noisy[0] -= 1.0;
            assert!(!refit_beats_slice(&z, &down, &noisy, 256, 2, 1));
        }
        let tmp = tempfile::tempdir()?;
        synthetic(tmp.path(), false)?;
        let cat = PackCatalog::open_exl3(&tmp.path().join("input.m3tis"))?;
        for bad in ["qwen3_5_moe", "inkling2", "nemotron_h"] {
            fs::write(
                tmp.path().join("config.json"),
                format!(r#"{{"model_type":"{bad}"}}"#),
            )?;
            assert!(Source::open(tmp.path(), &cat).is_err(), "{bad}");
        }
        for good in ["glm5_next", "qwen4_exp"] {
            fs::write(
                tmp.path().join("config.json"),
                format!(r#"{{"model_type":"{good}"}}"#),
            )?;
            assert!(Source::open(tmp.path(), &cat).is_ok(), "{good}");
        }
        Ok(())
    }
}
