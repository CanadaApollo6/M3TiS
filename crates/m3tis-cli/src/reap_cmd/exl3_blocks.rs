//! Prune a uniform number of whole Hadamard blocks, streaming one expert at a time.
use super::{TRACE_TOKENS, neurons, next_val, paths_refer_to_same_file};
use crate::exl3_pack::publish;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream, exl3::Codebook, exl3_requant::Exl3RequantKernels};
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
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) const USAGE: &str =
    "usage: m3tis reap prune-exl3 <in.m3tis|nemotron_dir> --out <out.m3tis|out_dir> --keep-inter <K>
       [--ckpt <src_dir>] [--traces-dir <dir>] [--score weight-norm|trace-energy]
       [--control-weight <f>] [--control-window <N>] [--control-ids <csv>] [--tokens-file <path>]
       [--no-refit] [--alpha 0.5] [--min-cal-toks 16] [--force] [--dry-run]
       Control weights above 1 require traces. IDs default to tokenizer.json added tokens
       and token rows default to <traces_dir>/tokens.u32.
       --control-window ramps the weight up over the N tokens before each control token.
       It defaults to 0 and requires --control-weight above 1 when enabled.
       --dry-run validates inputs and prints projected sizes without writing or using CUDA.
       With traces, every fifth route per expert is reserved for refit validation and
       reported as holdout 20% (slice and final relative errors).
       Only refitting with traces requires CUDA. --ckpt and --force apply to packs.
       Nemotron-H checkpoints require a new or empty output directory.";

struct Args {
    src: PathBuf,
    dst: PathBuf,
    ckpt: PathBuf,
    traces: Option<PathBuf>,
    control_weight: f64,
    control_window: usize,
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
            ckpt: if src.is_dir() {
                src.clone()
            } else {
                parent(&src).to_owned()
            },
            src,
            dst: PathBuf::new(),
            traces: None,
            control_weight: 1.0,
            control_window: 0,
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
                "--control-window" => a.control_window = val()?.parse()?,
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
            if !a.trace_energy && !a.refit {
                return Err(
                    "--control-weight > 1.0 requires trace-energy scoring or refitting".into(),
                );
            }
            a.tokens_file.get_or_insert_with(|| dir.join(TRACE_TOKENS));
        } else if a.control_window > 0 {
            return Err("--control-window > 0 requires --control-weight > 1.0".into());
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

    fn can_refit(&self, rows: usize, down_k2: usize) -> bool {
        self.refit && rows >= self.min_tokens.max(5) && matches!(down_k2, 4 | 5 | 6 | 7 | 8 | 10)
    }
}

fn decode_scale(bytes: &[u8], tensor: &str) -> Result<Vec<f64>> {
    let values: Vec<_> = bytes
        .chunks_exact(2)
        .map(|b| f64::from(f16_to_f32(u16::from_le_bytes([b[0], b[1]]))))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("nonfinite scale at {tensor}").into());
    }
    Ok(values)
}

// A structural prune cannot remap the block masks. Normalize out the per-projection
// bit rate so a mixed-bit pack with uniform geometry is still accepted.
pub(super) fn reject_carved_source(path: &Path, cat: &PackCatalog) -> Result<()> {
    if cat.require_exl3().is_err() {
        return Ok(());
    }
    let sidecar = Exl3BlockMap::path(path);
    let mut components = cat
        .entries
        .iter()
        .filter(|e| !e.is_pruned())
        .flat_map(|e| e.components);
    let first = components.next().ok_or("empty EXL3 pack")?;
    let mixed =
        components.any(|c| c.len as u128 * first.k2 as u128 != first.len as u128 * c.k2 as u128);
    let config = path.with_file_name("config.json");
    let mut reduced = false;
    if config.try_exists()? {
        let root: serde_json::Value = serde_json::from_slice(&fs::read(config)?)?;
        let cfg = root.get("text_config").unwrap_or(&root);
        if let (Some(d), Some(h)) = (
            cfg["hidden_size"].as_u64(),
            cfg["moe_intermediate_size"].as_u64(),
        ) {
            reduced = (first.len as u128) * 16 < d as u128 * h as u128 * first.k2 as u128;
        }
    }
    if mixed || reduced || sidecar.try_exists()? {
        return Err("cannot structurally prune a block-carved EXL3 pack (reduced widths or .blocks sidecar). Use the original full-width pack".into());
    }
    Ok(())
}

struct Source {
    activation: Activation,
    st: SafetensorsIndex,
    prefix: String,
    first: usize,
    d: usize,
    inter: usize,
}

impl Source {
    fn open(dir: &Path, cat: &PackCatalog) -> Result<Self> {
        let activation = match detect_model_arch(dir)? {
            ModelArch::Qwen4Exp => Activation::SwiGlu,
            ModelArch::Glm5Next => Activation::Glm,
            ModelArch::Inkling2 => {
                let config: serde_json::Value =
                    serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
                let cap = |key: &str, default: f64| -> Result<f32> {
                    let v = config["text_config"][key]
                        .as_f64()
                        .or_else(|| config[key].as_f64())
                        .unwrap_or(default) as f32;
                    if !v.is_finite() || v <= 0. {
                        return Err(format!("invalid Inkling-2 {key}").into());
                    }
                    Ok(v)
                };
                Activation::Situ {
                    gate: cap("mlp_gate_softcap", 4.)?,
                    up: cap("mlp_up_softcap", 25.)?,
                }
            }
            arch => {
                return Err(format!(
                    "expected a Qwen4Exp, GLM-5.3 or Inkling-2 pack, got {arch:?}"
                )
                .into());
            }
        };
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
            activation,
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
                scales[2 * j + s] = decode_scale(&self.st.read_vec(&tensor)?, &tensor)?;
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
            activation: self.activation,
            logical: self.inter,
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
    activation: Activation,
    logical: usize,
    // Nemotron-H has no gate. Its gate slots stay empty.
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
    mut scores: Option<(&mut [f64], bool, usize)>,
    materialize: bool,
) -> Vec<f32> {
    let (k, n) = (su.len(), sv.len());
    let scored_rows = match &scores {
        Some((_, true, logical)) => *logical,
        _ => k,
    };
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
                    if r + i < scored_rows {
                        norm += w * w;
                    }
                    if materialize {
                        matrix[(r + i) * n + c + l] = w as f32;
                    }
                }
            }
            if let Some((ref mut sc, row_blocks, _)) = scores {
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
    const CHUNK_M: usize = 128;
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
    let blocks = h / 128;
    let mut z_block = Vec::with_capacity(CHUNK_M * 128);
    let mut z_kept = Vec::with_capacity(CHUNK_M * k);
    let mut r_slice = Vec::with_capacity(CHUNK_M * d);
    let mut corr = Vec::with_capacity(CHUNK_M * d);
    let mut err_slice = 0f64;
    let mut err_cand = 0f64;
    for chunk in z.chunks(CHUNK_M * h) {
        let rows = chunk.len() / h;
        r_slice.clear();
        r_slice.resize(rows * d, 0.0);
        for b in 0..blocks {
            if mask & (1 << b) == 0 {
                z_block.clear();
                for row in chunk.chunks_exact(h) {
                    z_block.extend_from_slice(&row[b * 128..(b + 1) * 128]);
                }
                matmul_add(
                    &z_block,
                    &down_full[b * 128 * d..(b + 1) * 128 * d],
                    &mut r_slice,
                    rows,
                    128,
                    d,
                );
            }
        }
        z_kept.clear();
        for row in chunk.chunks_exact(h) {
            for b in 0..blocks {
                if mask & (1 << b) != 0 {
                    z_kept.extend_from_slice(&row[b * 128..(b + 1) * 128]);
                }
            }
        }
        corr.clear();
        corr.resize(rows * d, 0.0);
        matmul_add(&z_kept, &delta, &mut corr, rows, k, d);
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

#[derive(Clone, Copy)]
enum Activation {
    SwiGlu,
    Glm,
    Situ { gate: f32, up: f32 },
    Relu2,
}

fn activation(kind: Activation, g: f32, u: f32) -> f32 {
    match kind {
        Activation::SwiGlu => g / (1. + (-g).exp()) * u,
        Activation::Glm => {
            let gate = bf16_round(g).min(10.);
            let up = bf16_round(u).clamp(-10., 10.);
            bf16_round(bf16_round(gate / (1. + (-gate).exp())) * up)
        }
        Activation::Situ { gate, up } => {
            let gc = gate * (g / gate).tanh();
            let uc = up * (u / up).tanh();
            gc * (1. / (1. + (-g).exp())) * uc
        }
        Activation::Relu2 => {
            let u = u.max(0.);
            u * u
        }
    }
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
            Some((scores, j == 2, self.logical)),
            materialize,
        )
    }

    fn prepare_prune(
        &self,
        args: &Args,
        trace: Option<&ReapTrace>,
        routes: &[usize],
        gate_scales: Option<&[f32]>,
    ) -> std::result::Result<PreparedPrune, String> {
        let (d, h) = (self.scales[2].len(), self.scales[3].len());
        let gated = !matches!(self.activation, Activation::Relu2);
        let refit = args.can_refit(routes.len(), self.k2[2]);
        // An unvisited expert has no empirical ranking, so retain its highest-energy weights.
        let n_val = routes.len() / 5;
        let samples = !routes.is_empty() && (args.trace_energy || n_val > 0);
        let mut scores = vec![0.; h / 128];
        let gate = gated.then(|| self.decode(0, &mut scores, samples));
        let up = self.decode(1, &mut scores, samples);
        let down = self.decode(2, &mut scores, samples);
        // Keep the validation rows contiguous. A slice-only run needs no training buffer.
        let fit_len = if refit { (routes.len() - n_val) * h } else { 0 };
        let mut z = vec![0.; fit_len + n_val * h];
        if samples {
            const CHUNK_M: usize = 128;
            let t = trace.unwrap();
            if args.trace_energy {
                scores.fill(0.);
            }
            let mut route_iter = routes.iter().enumerate().filter_map(|(i, &pos)| {
                let held_out = i % 5 == 4;
                (held_out || args.trace_energy || refit).then_some((pos, held_out))
            });
            let (fit, val) = z.split_at_mut(fit_len);
            let mut training = fit.chunks_exact_mut(h);
            let mut validation = val.chunks_exact_mut(h);
            let mut chunk = Vec::with_capacity(CHUNK_M);
            let mut x_buf = Vec::with_capacity(CHUNK_M * d);
            let mut u_buf = Vec::with_capacity(CHUNK_M * h);
            let mut g_buf = Vec::with_capacity(if gate.is_some() { CHUNK_M * h } else { 0 });
            let mut act_block = Vec::with_capacity(if args.trace_energy { CHUNK_M * 128 } else { 0 });
            let mut out_buf = Vec::with_capacity(if args.trace_energy { CHUNK_M * d } else { 0 });
            let blocks = h / 128;
            loop {
                chunk.clear();
                chunk.extend(route_iter.by_ref().take(CHUNK_M));
                if chunk.is_empty() {
                    break;
                }
                let m = chunk.len();
                x_buf.clear();
                for &(pos, _) in &chunk {
                    let start = pos / t.topk * d;
                    x_buf.extend(
                        t.latent_in[start..start + d]
                            .iter()
                            .map(|&b| f32::from_bits((b as u32) << 16)),
                    );
                }
                u_buf.clear();
                u_buf.resize(m * h, 0.0);
                matmul_add(&x_buf, &up, &mut u_buf, m, d, h);
                if let Some(gate) = &gate {
                    g_buf.clear();
                    g_buf.resize(m * h, 0.0);
                    matmul_add(&x_buf, gate, &mut g_buf, m, d, h);
                    for (r, &(pos, _)) in chunk.iter().enumerate() {
                        let weight = gate_weight(t, pos, gate_scales);
                        let ur = &mut u_buf[r * h..(r + 1) * h];
                        let gr = &g_buf[r * h..(r + 1) * h];
                        for (u, &g) in ur.iter_mut().zip(gr) {
                            *u = activation(self.activation, g, *u) * weight;
                        }
                    }
                } else {
                    for (r, &(pos, _)) in chunk.iter().enumerate() {
                        let weight = gate_weight(t, pos, gate_scales);
                        for u in &mut u_buf[r * h..(r + 1) * h] {
                            *u = activation(self.activation, 0.0, *u) * weight;
                        }
                    }
                }
                let mut m_train = 0usize;
                for (r, &(_, held_out)) in chunk.iter().enumerate() {
                    let row = &u_buf[r * h..(r + 1) * h];
                    if held_out {
                        validation.next().unwrap().copy_from_slice(row);
                    } else {
                        m_train += 1;
                        if refit {
                            training.next().unwrap().copy_from_slice(row);
                        }
                    }
                }
                if args.trace_energy && m_train > 0 {
                    for b in 0..blocks {
                        act_block.clear();
                        for (r, &(_, held_out)) in chunk.iter().enumerate() {
                            if !held_out {
                                act_block.extend_from_slice(
                                    &u_buf[r * h + b * 128..r * h + (b + 1) * 128],
                                );
                            }
                        }
                        out_buf.clear();
                        out_buf.resize(m_train * d, 0.0);
                        matmul_add(
                            &act_block,
                            &down[b * 128 * d..(b + 1) * 128 * d],
                            &mut out_buf,
                            m_train,
                            128,
                            d,
                        );
                        scores[b] += out_buf.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                    }
                }
            }
        }
        drop((gate, up));
        if scores.iter().any(|s| !s.is_finite()) {
            return Err("nonfinite EXL3 block score".into());
        }
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mask = order[..args.keep / 128]
            .iter()
            .fold(0u32, |m, &b| m | (1 << b));
        let sliced = std::array::from_fn(|j| {
            if j == 0 && !gated {
                return Vec::new();
            }
            slice_exl3_trellis_blocks(&self.raw[j], d, h, self.k2[j], mask, j == 2)
        });
        let (fit, val_slice) = z.split_at(fit_len);
        let mut su = Vec::new();
        let mut sv = Vec::new();
        let tiles = if refit
            && let Some(w) = validated_refit(fit, val_slice, &down, h, d, mask, args.alpha)
                .map_err(|e| e.to_string())?
        {
            su = self.scales[4]
                .chunks_exact(128)
                .enumerate()
                .filter(|(b, _)| mask & (1 << b) != 0)
                .flat_map(|(_, s)| s.iter().copied())
                .collect();
            sv = self.scales[5].clone();
            Some(rotate_down(&w, &su, &sv).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let val = z.split_off(fit_len);
        let keep_down = !val.is_empty() || tiles.is_some();
        Ok(PreparedPrune {
            d,
            h,
            k2_down: self.k2[2],
            cb: self.cb,
            mask,
            sliced,
            down: if keep_down { down } else { Vec::new() },
            val,
            n_val,
            su,
            sv,
            tiles,
        })
    }

    #[cfg(test)]
    fn prune(
        &self,
        args: &Args,
        trace: Option<&ReapTrace>,
        routes: &[usize],
        gate_scales: Option<&[f32]>,
        stats: &mut neurons::LayerHoldout,
    ) -> Result<(u32, [Vec<u8>; 3], bool)> {
        let prep = self.prepare_prune(args, trace, routes, gate_scales)?;
        debug_assert!(prep.tiles.is_none());
        let out = prep.finish_prune(None)?;
        if let Some((err, y_sq, slice_err, tokens)) = out.holdout {
            stats.add(err, y_sq, Some(slice_err), tokens);
        }
        Ok((out.mask, out.blobs, out.accepted))
    }
}

struct PreparedPrune {
    d: usize,
    h: usize,
    k2_down: usize,
    cb: Exl3Codebook,
    mask: u32,
    sliced: [Vec<u8>; 3],
    down: Vec<f32>,
    val: Vec<f32>,
    n_val: usize,
    su: Vec<f64>,
    sv: Vec<f64>,
    tiles: Option<Vec<f32>>,
}

struct PrunedExpert {
    mask: u32,
    blobs: [Vec<u8>; 3],
    accepted: bool,
    holdout: Option<(f64, f64, f64, usize)>,
}

impl PreparedPrune {
    fn finish_prune(mut self, encoded: Option<Vec<u8>>) -> std::result::Result<PrunedExpert, String> {
        let mut accepted = None;
        if let Some(encoded) = encoded {
            let decoded = decode_trellis_matrix(
                &encoded,
                &self.su,
                &self.sv,
                self.k2_down,
                self.cb,
                None,
                true,
            );
            if refit_beats_slice(&self.val, &self.down, &decoded, self.h, self.d, self.mask) {
                self.sliced[2] = encoded;
                accepted = Some(decoded);
            }
        }
        let holdout = if !self.val.is_empty() {
            let (slice_err, err, y_sq) = holdout_errors(
                &self.val,
                &self.down,
                accepted.as_deref(),
                self.h,
                self.d,
                self.mask,
            )
            .map_err(|e| e.to_string())?;
            Some((err, y_sq, slice_err, self.n_val))
        } else {
            None
        };
        Ok(PrunedExpert {
            mask: self.mask,
            blobs: self.sliced,
            accepted: accepted.is_some(),
            holdout,
        })
    }
}

fn prune_workers() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16)
}

fn run_parallel<T: Send>(
    count: usize,
    workers: usize,
    work: impl Fn(usize) -> std::result::Result<T, String> + Sync,
) -> Result<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let threads = workers.min(count).max(1);
    if threads == 1 {
        return (0..count)
            .map(work)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into);
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<std::result::Result<T, String>>>> =
        (0..count).map(|_| Mutex::new(None)).collect();
    let spawn_err = std::thread::scope(|scope| -> std::io::Result<()> {
        for _ in 0..threads {
            if let Err(err) = std::thread::Builder::new().spawn_scoped(scope, || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    *slots[i].lock().unwrap() = Some(work(i));
                }
            }) {
                next.fetch_max(count, Ordering::Relaxed);
                return Err(err);
            }
        }
        Ok(())
    });
    if let Err(err) = spawn_err {
        return Err(format!("failed to spawn prune worker: {err}").into());
    }
    slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap().unwrap())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(Into::into)
}

fn prune_batch(
    batch: &[(Expert, &[usize])],
    args: &Args,
    trace: Option<&ReapTrace>,
    gate_scales: Option<&[f32]>,
    encoder: &mut Option<Encoder>,
    workers: usize,
) -> Result<Vec<PrunedExpert>> {
    let mut prepared = run_parallel(batch.len(), workers, |i| {
        batch[i]
            .0
            .prepare_prune(args, trace, batch[i].1, gate_scales)
    })?;
    let mut encoded = Vec::with_capacity(prepared.len());
    let mut any_finish_work = false;
    for prep in &mut prepared {
        let enc = if let Some(tiles) = prep.tiles.take() {
            if encoder.is_none() {
                *encoder = Some(Encoder::new()?);
            }
            Some(
                encoder
                    .as_mut()
                    .unwrap()
                    .encode(&tiles, prep.k2_down, prep.cb)?,
            )
        } else {
            None
        };
        any_finish_work |= enc.is_some() || !prep.val.is_empty();
        encoded.push(enc);
    }
    if !any_finish_work {
        return Ok(prepared
            .into_iter()
            .map(|p| PrunedExpert {
                mask: p.mask,
                blobs: p.sliced,
                accepted: false,
                holdout: None,
            })
            .collect());
    }
    let items: Vec<Mutex<Option<(PreparedPrune, Option<Vec<u8>>)>>> = prepared
        .into_iter()
        .zip(encoded)
        .map(|pair| Mutex::new(Some(pair)))
        .collect();
    run_parallel(items.len(), workers, |i| {
        let (prep, enc) = items[i].lock().unwrap().take().unwrap();
        prep.finish_prune(enc)
    })
}

fn validated_refit(
    fit: &[f32],
    val: &[f32],
    down: &[f32],
    h: usize,
    d: usize,
    mask: u32,
    alpha: f32,
) -> Result<Option<Vec<f32>>> {
    if val.is_empty() {
        return Ok(None);
    }
    // Encode this same candidate. A second fit on all rows would train on the meter.
    let candidate = refit_down(fit, down, h, d, mask, alpha)?;
    Ok(refit_beats_slice(val, down, &candidate, h, d, mask).then_some(candidate))
}

fn holdout_errors(
    val: &[f32],
    down: &[f32],
    decoded: Option<&[f32]>,
    h: usize,
    d: usize,
    mask: u32,
) -> Result<(f64, f64, f64)> {
    const CHUNK_M: usize = 128;
    let blocks = h / 128;
    let mut z_block = Vec::with_capacity(CHUNK_M * 128);
    let mut dropped = Vec::with_capacity(CHUNK_M * d);
    let mut slice = Vec::with_capacity(CHUNK_M * d);
    let mut pred = Vec::with_capacity(if decoded.is_some() { CHUNK_M * d } else { 0 });
    let (mut slice_err, mut err, mut y_sq) = (0., 0., 0.);
    for chunk in val.chunks(CHUNK_M * h) {
        let rows = chunk.len() / h;
        dropped.clear();
        dropped.resize(rows * d, 0.0);
        slice.clear();
        slice.resize(rows * d, 0.0);
        if decoded.is_some() {
            pred.clear();
            pred.resize(rows * d, 0.0);
        }
        let mut kept = 0;
        for b in 0..blocks {
            z_block.clear();
            for row in chunk.chunks_exact(h) {
                z_block.extend_from_slice(&row[b * 128..(b + 1) * 128]);
            }
            let weights = &down[b * 128 * d..(b + 1) * 128 * d];
            if mask & (1 << b) != 0 {
                matmul_add(&z_block, weights, &mut slice, rows, 128, d);
                if let Some(w) = decoded {
                    matmul_add(&z_block, &w[kept..kept + 128 * d], &mut pred, rows, 128, d);
                    kept += 128 * d;
                }
            } else {
                matmul_add(&z_block, weights, &mut dropped, rows, 128, d);
            }
        }
        for j in 0..rows * d {
            let s = f64::from(slice[j]);
            let dr = f64::from(dropped[j]);
            let y = s + dr;
            y_sq += y * y;
            slice_err += dr * dr;
            if decoded.is_some() {
                err += (f64::from(pred[j]) - y).powi(2);
            }
        }
    }
    if !slice_err.is_finite() || !err.is_finite() || !y_sq.is_finite() {
        return Err("nonfinite EXL3 holdout error".into());
    }
    Ok((
        slice_err,
        if decoded.is_some() { err } else { slice_err },
        y_sq,
    ))
}

#[inline(always)]
fn axpy_inner(y: &mut [f32], x: &[f32], a: f32) {
    for (v, &w) in y.iter_mut().zip(x) {
        *v += a * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: &mut [f32], x: &[f32], a: f32) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let n = y.len().min(x.len());
    let va = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= y.len()` and `<= x.len()`.
        unsafe {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i));
            let vy = _mm256_loadu_ps(y.as_ptr().add(i));
            _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_fmadd_ps(va, vx, vy));
        }
        i += 8;
    }
    for j in i..n {
        y[j] = a.mul_add(x[j], y[j]);
    }
}

fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime AVX2+FMA feature detection.
        unsafe { axpy_avx2(y, x, a) };
        return;
    }
    axpy_inner(y, x, a);
}

#[inline(always)]
fn matmul_add_inner(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const MR: usize = 6;
    const NR: usize = 16;
    const KC: usize = 128;
    for kb in (0..k).step_by(KC) {
        let k_end = (kb + KC).min(k);
        let mut cb = 0;
        while cb + NR <= n {
            let mut rb = 0;
            while rb + MR <= m {
                let mut acc = [[0.0f32; NR]; MR];
                for p in kb..k_end {
                    let brow = &b[p * n + cb..p * n + cb + NR];
                    let a0 = a[rb * k + p];
                    let a1 = a[(rb + 1) * k + p];
                    let a2 = a[(rb + 2) * k + p];
                    let a3 = a[(rb + 3) * k + p];
                    let a4 = a[(rb + 4) * k + p];
                    let a5 = a[(rb + 5) * k + p];
                    for j in 0..NR {
                        let bv = brow[j];
                        acc[0][j] += a0 * bv;
                        acc[1][j] += a1 * bv;
                        acc[2][j] += a2 * bv;
                        acc[3][j] += a3 * bv;
                        acc[4][j] += a4 * bv;
                        acc[5][j] += a5 * bv;
                    }
                }
                for r in 0..MR {
                    let crow = &mut c[(rb + r) * n + cb..(rb + r) * n + cb + NR];
                    for j in 0..NR {
                        crow[j] += acc[r][j];
                    }
                }
                rb += MR;
            }
            for r in rb..m {
                let mut acc = [0.0f32; NR];
                for p in kb..k_end {
                    let av = a[r * k + p];
                    let brow = &b[p * n + cb..p * n + cb + NR];
                    for j in 0..NR {
                        acc[j] += av * brow[j];
                    }
                }
                let crow = &mut c[r * n + cb..r * n + cb + NR];
                for j in 0..NR {
                    crow[j] += acc[j];
                }
            }
            cb += NR;
        }
        if cb < n {
            let cn = n - cb;
            for r in 0..m {
                let crow = &mut c[r * n + cb..r * n + n];
                for p in kb..k_end {
                    let av = a[r * k + p];
                    let brow = &b[p * n + cb..p * n + n];
                    for j in 0..cn {
                        crow[j] += av * brow[j];
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_add_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    const MR: usize = 6;
    const NR: usize = 16;
    const KC: usize = 128;
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    for kb in (0..k).step_by(KC) {
        let k_end = (kb + KC).min(k);
        let mut cb = 0;
        while cb + NR <= n {
            let mut rb = 0;
            while rb + MR <= m {
                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c30 = _mm256_setzero_ps();
                let mut c31 = _mm256_setzero_ps();
                let mut c40 = _mm256_setzero_ps();
                let mut c41 = _mm256_setzero_ps();
                let mut c50 = _mm256_setzero_ps();
                let mut c51 = _mm256_setzero_ps();
                for p in kb..k_end {
                    // SAFETY: `p < k`, `cb + 16 <= n`, `rb + 6 <= m`, and lengths checked above.
                    unsafe {
                        let b0 = _mm256_loadu_ps(bp.add(p * n + cb));
                        let b1 = _mm256_loadu_ps(bp.add(p * n + cb + 8));
                        let a0 = _mm256_set1_ps(*ap.add(rb * k + p));
                        c00 = _mm256_fmadd_ps(a0, b0, c00);
                        c01 = _mm256_fmadd_ps(a0, b1, c01);
                        let a1 = _mm256_set1_ps(*ap.add((rb + 1) * k + p));
                        c10 = _mm256_fmadd_ps(a1, b0, c10);
                        c11 = _mm256_fmadd_ps(a1, b1, c11);
                        let a2 = _mm256_set1_ps(*ap.add((rb + 2) * k + p));
                        c20 = _mm256_fmadd_ps(a2, b0, c20);
                        c21 = _mm256_fmadd_ps(a2, b1, c21);
                        let a3 = _mm256_set1_ps(*ap.add((rb + 3) * k + p));
                        c30 = _mm256_fmadd_ps(a3, b0, c30);
                        c31 = _mm256_fmadd_ps(a3, b1, c31);
                        let a4 = _mm256_set1_ps(*ap.add((rb + 4) * k + p));
                        c40 = _mm256_fmadd_ps(a4, b0, c40);
                        c41 = _mm256_fmadd_ps(a4, b1, c41);
                        let a5 = _mm256_set1_ps(*ap.add((rb + 5) * k + p));
                        c50 = _mm256_fmadd_ps(a5, b0, c50);
                        c51 = _mm256_fmadd_ps(a5, b1, c51);
                    }
                }
                let accs = [
                    (c00, c01),
                    (c10, c11),
                    (c20, c21),
                    (c30, c31),
                    (c40, c41),
                    (c50, c51),
                ];
                for (r, (v0, v1)) in accs.into_iter().enumerate() {
                    // SAFETY: `rb + r < m` and `cb + 16 <= n`.
                    unsafe {
                        let dst0 = cp.add((rb + r) * n + cb);
                        let dst1 = dst0.add(8);
                        _mm256_storeu_ps(dst0, _mm256_add_ps(_mm256_loadu_ps(dst0), v0));
                        _mm256_storeu_ps(dst1, _mm256_add_ps(_mm256_loadu_ps(dst1), v1));
                    }
                }
                rb += MR;
            }
            for r in rb..m {
                let mut v0 = _mm256_setzero_ps();
                let mut v1 = _mm256_setzero_ps();
                for p in kb..k_end {
                    // SAFETY: `r < m`, `p < k`, `cb + 16 <= n`.
                    unsafe {
                        let av = _mm256_set1_ps(*ap.add(r * k + p));
                        let b0 = _mm256_loadu_ps(bp.add(p * n + cb));
                        let b1 = _mm256_loadu_ps(bp.add(p * n + cb + 8));
                        v0 = _mm256_fmadd_ps(av, b0, v0);
                        v1 = _mm256_fmadd_ps(av, b1, v1);
                    }
                }
                // SAFETY: `r < m` and `cb + 16 <= n`.
                unsafe {
                    let dst0 = cp.add(r * n + cb);
                    let dst1 = dst0.add(8);
                    _mm256_storeu_ps(dst0, _mm256_add_ps(_mm256_loadu_ps(dst0), v0));
                    _mm256_storeu_ps(dst1, _mm256_add_ps(_mm256_loadu_ps(dst1), v1));
                }
            }
            cb += NR;
        }
        if cb < n {
            let cn = n - cb;
            for r in 0..m {
                let crow = &mut c[r * n + cb..r * n + n];
                for p in kb..k_end {
                    let av = a[r * k + p];
                    let brow = &b[p * n + cb..p * n + n];
                    for j in 0..cn {
                        crow[j] = av.mul_add(brow[j], crow[j]);
                    }
                }
            }
        }
    }
}

/// C[m, n] += A[m, k] @ B[k, n], all row-major.
fn matmul_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime AVX2+FMA feature detection.
        unsafe { matmul_add_avx2(a, b, c, m, k, n) };
        return;
    }
    matmul_add_inner(a, b, c, m, k, n);
}

#[inline(always)]
fn matmul_tn_add_inner(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const MR: usize = 6;
    const NR: usize = 16;
    const KC: usize = 128;
    for pb in (0..m).step_by(KC) {
        let p_end = (pb + KC).min(m);
        let mut cb = 0;
        while cb + NR <= n {
            let mut rb = 0;
            while rb + MR <= k {
                let mut acc = [[0.0f32; NR]; MR];
                for p in pb..p_end {
                    let arow = &a[p * k + rb..p * k + rb + MR];
                    let brow = &b[p * n + cb..p * n + cb + NR];
                    let a0 = arow[0];
                    let a1 = arow[1];
                    let a2 = arow[2];
                    let a3 = arow[3];
                    let a4 = arow[4];
                    let a5 = arow[5];
                    for j in 0..NR {
                        let bv = brow[j];
                        acc[0][j] += a0 * bv;
                        acc[1][j] += a1 * bv;
                        acc[2][j] += a2 * bv;
                        acc[3][j] += a3 * bv;
                        acc[4][j] += a4 * bv;
                        acc[5][j] += a5 * bv;
                    }
                }
                for r in 0..MR {
                    let crow = &mut c[(rb + r) * n + cb..(rb + r) * n + cb + NR];
                    for j in 0..NR {
                        crow[j] += acc[r][j];
                    }
                }
                rb += MR;
            }
            for r in rb..k {
                let mut acc = [0.0f32; NR];
                for p in pb..p_end {
                    let av = a[p * k + r];
                    let brow = &b[p * n + cb..p * n + cb + NR];
                    for j in 0..NR {
                        acc[j] += av * brow[j];
                    }
                }
                let crow = &mut c[r * n + cb..r * n + cb + NR];
                for j in 0..NR {
                    crow[j] += acc[j];
                }
            }
            cb += NR;
        }
        if cb < n {
            let cn = n - cb;
            for r in 0..k {
                let crow = &mut c[r * n + cb..r * n + n];
                for p in pb..p_end {
                    let av = a[p * k + r];
                    let brow = &b[p * n + cb..p * n + n];
                    for j in 0..cn {
                        crow[j] += av * brow[j];
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_tn_add_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    const MR: usize = 6;
    const NR: usize = 16;
    const KC: usize = 128;
    assert!(a.len() == m * k && b.len() == m * n && c.len() == k * n);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    for pb in (0..m).step_by(KC) {
        let p_end = (pb + KC).min(m);
        let mut cb = 0;
        while cb + NR <= n {
            let mut rb = 0;
            while rb + MR <= k {
                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c30 = _mm256_setzero_ps();
                let mut c31 = _mm256_setzero_ps();
                let mut c40 = _mm256_setzero_ps();
                let mut c41 = _mm256_setzero_ps();
                let mut c50 = _mm256_setzero_ps();
                let mut c51 = _mm256_setzero_ps();
                for p in pb..p_end {
                    // SAFETY: `p < m`, `cb + 16 <= n`, `rb + 6 <= k`, and lengths checked above.
                    unsafe {
                        let arow = ap.add(p * k + rb);
                        let b0 = _mm256_loadu_ps(bp.add(p * n + cb));
                        let b1 = _mm256_loadu_ps(bp.add(p * n + cb + 8));
                        let a0 = _mm256_set1_ps(*arow);
                        c00 = _mm256_fmadd_ps(a0, b0, c00);
                        c01 = _mm256_fmadd_ps(a0, b1, c01);
                        let a1 = _mm256_set1_ps(*arow.add(1));
                        c10 = _mm256_fmadd_ps(a1, b0, c10);
                        c11 = _mm256_fmadd_ps(a1, b1, c11);
                        let a2 = _mm256_set1_ps(*arow.add(2));
                        c20 = _mm256_fmadd_ps(a2, b0, c20);
                        c21 = _mm256_fmadd_ps(a2, b1, c21);
                        let a3 = _mm256_set1_ps(*arow.add(3));
                        c30 = _mm256_fmadd_ps(a3, b0, c30);
                        c31 = _mm256_fmadd_ps(a3, b1, c31);
                        let a4 = _mm256_set1_ps(*arow.add(4));
                        c40 = _mm256_fmadd_ps(a4, b0, c40);
                        c41 = _mm256_fmadd_ps(a4, b1, c41);
                        let a5 = _mm256_set1_ps(*arow.add(5));
                        c50 = _mm256_fmadd_ps(a5, b0, c50);
                        c51 = _mm256_fmadd_ps(a5, b1, c51);
                    }
                }
                let accs = [
                    (c00, c01),
                    (c10, c11),
                    (c20, c21),
                    (c30, c31),
                    (c40, c41),
                    (c50, c51),
                ];
                for (r, (v0, v1)) in accs.into_iter().enumerate() {
                    // SAFETY: `rb + r < k` and `cb + 16 <= n`.
                    unsafe {
                        let dst0 = cp.add((rb + r) * n + cb);
                        let dst1 = dst0.add(8);
                        _mm256_storeu_ps(dst0, _mm256_add_ps(_mm256_loadu_ps(dst0), v0));
                        _mm256_storeu_ps(dst1, _mm256_add_ps(_mm256_loadu_ps(dst1), v1));
                    }
                }
                rb += MR;
            }
            for r in rb..k {
                let mut v0 = _mm256_setzero_ps();
                let mut v1 = _mm256_setzero_ps();
                for p in pb..p_end {
                    // SAFETY: `p < m`, `r < k`, `cb + 16 <= n`.
                    unsafe {
                        let av = _mm256_set1_ps(*ap.add(p * k + r));
                        let b0 = _mm256_loadu_ps(bp.add(p * n + cb));
                        let b1 = _mm256_loadu_ps(bp.add(p * n + cb + 8));
                        v0 = _mm256_fmadd_ps(av, b0, v0);
                        v1 = _mm256_fmadd_ps(av, b1, v1);
                    }
                }
                // SAFETY: `r < k` and `cb + 16 <= n`.
                unsafe {
                    let dst0 = cp.add(r * n + cb);
                    let dst1 = dst0.add(8);
                    _mm256_storeu_ps(dst0, _mm256_add_ps(_mm256_loadu_ps(dst0), v0));
                    _mm256_storeu_ps(dst1, _mm256_add_ps(_mm256_loadu_ps(dst1), v1));
                }
            }
            cb += NR;
        }
        if cb < n {
            let cn = n - cb;
            for r in 0..k {
                let crow = &mut c[r * n + cb..r * n + n];
                for p in pb..p_end {
                    let av = a[p * k + r];
                    let brow = &b[p * n + cb..p * n + n];
                    for j in 0..cn {
                        crow[j] = av.mul_add(brow[j], crow[j]);
                    }
                }
            }
        }
    }
}

/// C[k, n] += A^T[k, m] @ B[m, n], with A[m, k], B[m, n], C[k, n] all row-major.
fn matmul_tn_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), m * n);
    debug_assert_eq!(c.len(), k * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime AVX2+FMA feature detection.
        unsafe { matmul_tn_add_avx2(a, b, c, m, k, n) };
        return;
    }
    matmul_tn_add_inner(a, b, c, m, k, n);
}

#[cfg(test)]
fn project(x: &[f32], matrix: &[f32], out: &mut [f32]) {
    matmul_add(x, matrix, out, 1, x.len(), out.len());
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
    const CHUNK_M: usize = 128;
    let k = mask.count_ones() as usize * 128;
    let m = z.len() / h;
    let blocks = h / 128;
    let mut w = Vec::with_capacity(k * d);
    for (b, block) in down.chunks_exact(128 * d).enumerate() {
        if mask & (1 << b) != 0 {
            w.extend_from_slice(block);
        }
    }
    let n = k.min(m);
    let mut gram = vec![0.; n * n];
    let mut z_block = Vec::with_capacity(CHUNK_M * 128);
    let mut kept_all = Vec::new();
    let mut kept_sq = 0.0f64;
    let mut rhs;
    if m <= k {
        kept_all.reserve(m * k);
        for row in z.chunks_exact(h) {
            for b in 0..blocks {
                if mask & (1 << b) != 0 {
                    let slice = &row[b * 128..(b + 1) * 128];
                    kept_sq += slice.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>();
                    kept_all.extend_from_slice(slice);
                }
            }
        }
        rhs = vec![0.; m * d];
        for (chunk_idx, z_chunk) in z.chunks(CHUNK_M * h).enumerate() {
            let rows = z_chunk.len() / h;
            let row_off = chunk_idx * CHUNK_M;
            let res_slice = &mut rhs[row_off * d..(row_off + rows) * d];
            for b in 0..blocks {
                if mask & (1 << b) == 0 {
                    z_block.clear();
                    for row in z_chunk.chunks_exact(h) {
                        z_block.extend_from_slice(&row[b * 128..(b + 1) * 128]);
                    }
                    matmul_add(
                        &z_block,
                        &down[b * 128 * d..(b + 1) * 128 * d],
                        res_slice,
                        rows,
                        128,
                        d,
                    );
                }
            }
        }
        for (i, x) in kept_all.chunks_exact(k).enumerate() {
            for (j, y) in kept_all.chunks_exact(k).take(i + 1).enumerate() {
                gram[i * n + j] = x.iter().zip(y).map(|(a, b)| a * b).sum();
            }
        }
    } else {
        rhs = vec![0.; k * d];
        let mut kept_chunk = Vec::with_capacity(CHUNK_M * k);
        let mut res_chunk = Vec::with_capacity(CHUNK_M * d);
        for z_chunk in z.chunks(CHUNK_M * h) {
            let rows = z_chunk.len() / h;
            kept_chunk.clear();
            for row in z_chunk.chunks_exact(h) {
                for b in 0..blocks {
                    if mask & (1 << b) != 0 {
                        let slice = &row[b * 128..(b + 1) * 128];
                        kept_sq += slice.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>();
                        kept_chunk.extend_from_slice(slice);
                    }
                }
            }
            res_chunk.clear();
            res_chunk.resize(rows * d, 0.0);
            for b in 0..blocks {
                if mask & (1 << b) == 0 {
                    z_block.clear();
                    for row in z_chunk.chunks_exact(h) {
                        z_block.extend_from_slice(&row[b * 128..(b + 1) * 128]);
                    }
                    matmul_add(
                        &z_block,
                        &down[b * 128 * d..(b + 1) * 128 * d],
                        &mut res_chunk,
                        rows,
                        128,
                        d,
                    );
                }
            }
            matmul_tn_add(&kept_chunk, &kept_chunk, &mut gram, rows, k, k);
            matmul_tn_add(&kept_chunk, &res_chunk, &mut rhs, rows, k, d);
        }
    }
    let ridge = ((f64::from(alpha) * kept_sq / k as f64) as f32).max(1e-8);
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
        matmul_tn_add(&kept_all, &rhs, &mut w, m, k, d);
    } else {
        axpy(&mut w, &rhs, 1.);
    }
    Ok(w)
}

fn rotate_down(w: &[f32], su: &[f64], sv: &[f64]) -> Result<Vec<f32>> {
    if w.iter().any(|v| !v.is_finite()) || su.iter().chain(sv).any(|v| !v.is_finite()) {
        return Err("nonfinite EXL3 refit weight or scale".into());
    }
    let d = sv.len();
    let mut tiles = vec![0.; w.len()];
    let mut block = vec![0.; 128 * 128];
    for r in (0..su.len()).step_by(128) {
        for c in (0..d).step_by(128) {
            for i in 0..128 {
                for j in 0..128 {
                    // Decoding always zeros these channels, so there is no inverse to fit.
                    block[i * 128 + j] = if su[r + i] == 0. || sv[c + j] == 0. {
                        0.
                    } else {
                        f64::from(w[(r + i) * d + c + j]) / (su[r + i] * sv[c + j])
                    };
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
        return Err("nonfinite EXL3 refit tile".into());
    }
    Ok(tiles)
}

struct Encoder {
    ctx: Arc<CudaContext>,
    stream: Stream,
    kernels: Exl3RequantKernels,
    src: Option<DeviceBuf>,
    dst: Option<DeviceBuf>,
}

impl Encoder {
    fn new() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        Ok(Self {
            stream: ctx.stream()?,
            kernels: Exl3RequantKernels::load(&ctx)?,
            ctx,
            src: None,
            dst: None,
        })
    }

    fn encode(&mut self, tiles: &[f32], k2: usize, cb: Exl3Codebook) -> Result<Vec<u8>> {
        let count = tiles.len() / 256;
        let cb = match cb {
            Exl3Codebook::Mcg => Codebook::Mcg,
            Exl3Codebook::Mul1 => Codebook::Mul1,
        };
        let src_bytes = size_of_val(tiles);
        let dst_bytes = count * k2 * 16;
        if self.src.as_ref().is_none_or(|b| b.len() < src_bytes) {
            self.src = Some(self.ctx.alloc_device(src_bytes)?);
        }
        if self.dst.as_ref().is_none_or(|b| b.len() < dst_bytes) {
            self.dst = Some(self.ctx.alloc_device(dst_bytes)?);
        }
        let src_ptr = self.src.as_ref().unwrap().ptr();
        let dst_ptr = self.dst.as_ref().unwrap().ptr();
        let mut out = vec![0; dst_bytes];
        unsafe {
            self.stream
                .htod_async(src_ptr, tiles.as_ptr().cast(), src_bytes)?;
        }
        let run = self
            .kernels
            .encode_fp32_cb(&self.stream, src_ptr, dst_ptr, count, k2, cb)
            .and_then(|()| unsafe {
                self.stream
                    .dtoh_async(out.as_mut_ptr(), dst_ptr, dst_bytes)
            });
        let sync = self.stream.synchronize();
        run?;
        sync?;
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
                neurons::load_gate_scales(
                    path,
                    a.traces.as_deref().ok_or("control tokens require traces")?,
                    a.control_weight,
                    a.control_window,
                    a.control_ids.as_ref(),
                    || neurons::tokenizer_control_ids(&a.ckpt),
                )
            })
            .transpose()?;
        Ok(Self {
            dir: a.traces.as_deref(),
            gate_scales,
            shape: None,
        })
    }

    fn read(
        &mut self,
        l: usize,
        d: usize,
        count: usize,
        pruned: impl Fn(usize) -> bool,
    ) -> Result<Option<Traces>> {
        let Some(dir) = self.dir else { return Ok(None) };
        let data = neurons::read_trace(dir, l, self.gate_scales.as_deref())?;
        if data.lat != d || data.topk > count || data.latent_in.iter().any(|v| v & 0x7f80 == 0x7f80)
        {
            return Err(format!("incompatible trace at layer {l}").into());
        }
        let shape = (data.topk, data.latent_in.len());
        if self.shape.replace(shape).is_some_and(|prev| prev != shape) {
            return Err(format!("inconsistent trace lengths or top-k at layer {l}").into());
        }
        let mut routes = vec![vec![]; count];
        for (i, &tag) in data.tags.iter().enumerate() {
            if tag < 0 {
                continue;
            }
            let e = tag as usize;
            if e >= count || pruned(e) {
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
        let traces = reader.read(l, source.d, entries.len(), |e| entries[e].is_pruned())?;
        for entry in entries.iter().filter(|e| !e.is_pruned()) {
            // Validate scales, codebook and component geometry without reading trellises.
            source.scales(entry)?;
            if let Some(t) = &traces
                && a.can_refit(
                    t.routes[entry.expert as usize].len(),
                    entry.components[2].k2 as usize,
                )
            {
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
    let mut summary = neurons::HoldoutSummary::default();
    let mut cursor = align_4k(SECTOR_BYTES + toc.len()) as u64;
    out.write_all(&vec![0; cursor as usize])?;
    let workers = prune_workers();
    let batch_cap = (workers * 2).clamp(1, 32);
    for (l, entries) in cat.entries.chunks_exact(cat.experts_per_layer).enumerate() {
        let traces = reader.read(l, source.d, entries.len(), |e| entries[e].is_pruned())?;
        let stats = summary.slice_layer(l);
        for chunk in entries.chunks(batch_cap) {
            let mut live_entries = Vec::with_capacity(chunk.len());
            let mut batch = Vec::with_capacity(chunk.len());
            for entry in chunk {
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
                live_entries.push(entry);
                batch.push((expert, routes));
            }
            let results = prune_batch(
                &batch,
                a,
                traces.as_ref().map(|t| &t.data),
                reader.gate_scales.as_deref(),
                &mut encoder,
                workers,
            )?;
            for (entry, pruned) in live_entries.into_iter().zip(results) {
                let key = entry.key;
                let record = &mut toc[64 * key..64 * (key + 1)];
                if let Some((err, y_sq, slice_err, tokens)) = pruned.holdout {
                    stats.add(err, y_sq, Some(slice_err), tokens);
                }
                refits += usize::from(pruned.accepted);
                map.masks[key] = pruned.mask;
                for (p, blob) in pruned.blobs.iter().enumerate() {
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
    if a.traces.is_some() {
        println!("{}", summary.report("EXL3 refit holdout 20%"));
    }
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
    if a.src.is_dir() {
        return nemotron::run(&a);
    }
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

// Standalone checkpoints have no pack or sidecar. Keep each expert's four
// resized tensors together so one mask and one pair of trellises suffice.
mod nemotron {
    use super::*;
    use m3tis_format::{
        exl3_ref::copy_exl3_scale_blocks,
        safetensors_write::{
            SafetensorsShardWriter, ShardSize, TensorMeta, dtype_nbytes, write_safetensors_index,
        },
    };
    use m3tis_models::nemotron_h::{BlockKind, NemotronHConfig};

    const LIMIT: u64 = 5 << 30;

    struct Routed {
        base: String,
        moe: usize,
        id: usize,
        up: usize,
        down: usize,
    }

    struct Shard {
        size: ShardSize,
        tensors: Vec<TensorMeta>,
        experts: Vec<Routed>,
    }

    impl Shard {
        fn empty() -> Self {
            Self {
                size: ShardSize::new(None),
                tensors: vec![],
                experts: vec![],
            }
        }

        fn add(shards: &mut Vec<Self>, group: Vec<TensorMeta>) -> Result<&mut Self> {
            let measure = |size: ShardSize| group.iter().try_fold(size, ShardSize::with_tensor);
            let mut size = measure(shards.last().unwrap().size)?;
            if size.bytes() > LIMIT {
                size = measure(ShardSize::new(None))?;
                if size.bytes() > LIMIT {
                    return Err(format!("{} exceeds the 5 GiB shard limit", group[0].name).into());
                }
                shards.push(Self::empty());
            }
            let shard = shards.last_mut().unwrap();
            shard.size = size;
            shard.tensors.extend(group);
            Ok(shard)
        }
    }

    fn validate_projection(st: &SafetensorsIndex, base: &str, k: usize, n: usize) -> Result<usize> {
        let tr = st.get(&format!("{base}.trellis"))?;
        let k2 = tr.shape.get(2).copied().unwrap_or(0) / 8;
        if !matches!(k2, 2 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16) {
            return Err(format!("unsupported Nemotron-H expert k2={k2} at {base}").into());
        }
        for (suffix, dtype, shape) in [
            ("trellis", "I16", vec![k / 16, n / 16, 8 * k2]),
            ("suh", "F16", vec![k]),
            ("svh", "F16", vec![n]),
            ("mul1", "I32", vec![]),
        ] {
            let name = format!("{base}.{suffix}");
            let loc = st.get(&name)?;
            if loc.dtype != dtype || loc.shape != shape {
                return Err(format!("expected {dtype} {shape:?} at {name}").into());
            }
        }
        Ok(k2)
    }

    struct Plan {
        cfg: NemotronHConfig,
        st: SafetensorsIndex,
        padded: usize,
        input_bytes: u64,
        shards: Vec<Shard>,
    }

    impl Plan {
        fn open(a: &Args) -> Result<Self> {
            let cfg = NemotronHConfig::from_ckpt_dir(&a.src)?;
            let (d, logical) = (cfg.hidden_size, cfg.moe_intermediate_size);
            if cfg.num_moe_layers == 0 || d % 128 != 0 || logical > 4096 {
                return Err(format!(
                    "unsupported Nemotron-H MoE geometry {} layers, {d} x {logical}",
                    cfg.num_moe_layers
                )
                .into());
            }
            let padded = logical.next_multiple_of(128);
            if a.keep >= padded {
                return Err(format!("--keep-inter must be smaller than {padded}").into());
            }
            let st = SafetensorsIndex::open_dir(&a.src)?;
            let lengths = st
                .shards
                .iter()
                .map(|path| fs::metadata(path).map(|m| m.len()))
                .collect::<std::io::Result<Vec<_>>>()?;
            let mut remaining = BTreeMap::new();
            for (name, loc) in &st.tensors {
                if dtype_nbytes(&loc.dtype, &loc.shape) != Some(loc.nbytes as u64)
                    || loc
                        .file_offset
                        .checked_add(loc.nbytes as u64)
                        .is_none_or(|end| end > lengths[loc.shard_idx])
                {
                    return Err(format!("invalid tensor byte range or shape at {name}").into());
                }
                remaining.insert(name.as_str(), loc);
            }
            let mut shards = vec![Shard::empty()];
            let layers = cfg
                .layers
                .iter()
                .enumerate()
                .filter(|(_, kind)| **kind == BlockKind::Moe);
            for (moe, (layer, _)) in layers.enumerate() {
                for id in 0..cfg.n_routed_experts {
                    let base = format!("backbone.layers.{layer}.mixer.experts.{id}");
                    let up = validate_projection(&st, &format!("{base}.up_proj"), d, padded)?;
                    let down = validate_projection(&st, &format!("{base}.down_proj"), padded, d)?;
                    let mut group = Vec::new();
                    for (part, shape) in [
                        ("up_proj.trellis", vec![d / 16, a.keep / 16, up * 8]),
                        ("up_proj.svh", vec![a.keep]),
                        ("down_proj.trellis", vec![a.keep / 16, d / 16, down * 8]),
                        ("down_proj.suh", vec![a.keep]),
                    ] {
                        let name = format!("{base}.{part}");
                        let dtype = remaining.remove(name.as_str()).unwrap().dtype.clone();
                        let nbytes =
                            dtype_nbytes(&dtype, &shape).ok_or("EXL3 output shape overflow")?;
                        group.push(TensorMeta {
                            name,
                            dtype,
                            shape,
                            nbytes,
                        });
                    }
                    Shard::add(&mut shards, group)?.experts.push(Routed {
                        base,
                        moe,
                        id,
                        up,
                        down,
                    });
                }
            }
            if st
                .tensors
                .keys()
                .filter(|k| k.contains(".mixer.experts."))
                .count()
                != cfg.num_moe_layers * cfg.n_routed_experts * 8
            {
                return Err(
                    "unexpected routed tensors: expected only two MUL1 projections per expert"
                        .into(),
                );
            }
            for (name, loc) in remaining {
                Shard::add(
                    &mut shards,
                    vec![TensorMeta {
                        name: name.into(),
                        dtype: loc.dtype.clone(),
                        shape: loc.shape.clone(),
                        nbytes: loc.nbytes as u64,
                    }],
                )?;
            }
            Ok(Self {
                cfg,
                st,
                padded,
                input_bytes: lengths.iter().sum(),
                shards,
            })
        }

        fn next_expert(
            &self,
            job: &Routed,
            reader: &mut TraceReader<'_>,
            traces: &mut Option<Traces>,
        ) -> Result<()> {
            if job.id == 0 {
                // Release the previous layer before loading the next trace file.
                *traces = None;
                *traces = reader.read(
                    job.moe,
                    self.cfg.hidden_size,
                    self.cfg.n_routed_experts,
                    |_| false,
                )?;
            }
            Ok(())
        }

        fn dry_run(&self, a: &Args) -> Result<()> {
            let mut reader = TraceReader::new(a)?;
            let mut eligible = 0;
            let mut traces = None;
            let mut widths = BTreeMap::new();
            for job in self.shards.iter().flat_map(|s| &s.experts) {
                self.next_expert(job, &mut reader, &mut traces)?;
                for k2 in [job.up, job.down] {
                    *widths.entry(k2).or_insert(0usize) += 1;
                }
                if let Some(t) = &traces
                    && a.can_refit(t.routes[job.id].len(), job.down)
                {
                    eligible += 1;
                }
            }
            let input = self.input_bytes;
            let output = self.shards.iter().map(|s| s.size.bytes()).sum::<u64>();
            let saved = i128::from(input) - i128::from(output);
            println!("dry run: {}", a.src.display());
            println!(
                "{} MoE layers x {} experts, {} logical / {} padded -> {} kept ({} blocks)",
                self.cfg.num_moe_layers,
                self.cfg.n_routed_experts,
                self.cfg.moe_intermediate_size,
                self.padded,
                a.keep,
                a.keep / 128
            );
            println!("k2 distribution (routed components): {widths:?}");
            println!("input safetensors: {input} bytes");
            println!(
                "projected safetensors: {output} bytes ({} shards)",
                self.shards.len()
            );
            println!(
                "net saved: {saved} bytes ({:.4}%)",
                100. * saved as f64 / input as f64
            );
            println!("CUDA refit: {eligible} eligible experts");
            Ok(())
        }

        fn load_expert(&self, job: &Routed) -> Result<(Expert, Vec<u8>, Vec<u8>)> {
            let read = |part: &str| self.st.read_vec(&format!("{}.{part}", job.base));
            let logical = self.cfg.moe_intermediate_size;
            let mut up_svh = read("up_proj.svh")?;
            let down_suh = read("down_proj.suh")?;
            // After compaction the loader treats every kept channel as logical.
            // Mask the original padding in both the scoring input and stored bytes.
            up_svh[2 * logical..].fill(0);
            let expert = Expert {
                activation: Activation::Relu2,
                logical,
                raw: [vec![], read("up_proj.trellis")?, read("down_proj.trellis")?],
                scales: [
                    vec![],
                    vec![],
                    decode_scale(&read("up_proj.suh")?, &job.base)?,
                    decode_scale(&up_svh, &job.base)?,
                    decode_scale(&down_suh, &job.base)?,
                    decode_scale(&read("down_proj.svh")?, &job.base)?,
                ],
                k2: [0, job.up, job.down],
                cb: Exl3Codebook::Mul1,
            };
            Ok((expert, up_svh, down_suh))
        }

        fn write_quantization(
            &self,
            src: &Path,
            stage: &Path,
            output: &SafetensorsIndex,
        ) -> Result<()> {
            let name = "quantization_config.json";
            if !src.join(name).is_file() {
                return Ok(());
            }
            let raw = fs::read(src.join(name))?;
            let mut config: serde_json::Value = serde_json::from_slice(&raw)?;
            let Some(storage) = config.get_mut("tensor_storage") else {
                fs::write(stage.join(name), raw)?;
                return Ok(());
            };
            let storage = storage.as_object_mut().ok_or("invalid tensor_storage")?;
            for job in self.shards.iter().flat_map(|s| &s.experts) {
                for proj in ["up_proj", "down_proj"] {
                    let base = format!("{}.{proj}", job.base);
                    let Some(entry) = storage.get_mut(&base) else {
                        continue;
                    };
                    let Some(stored) = entry.get_mut("stored_tensors") else {
                        continue;
                    };
                    let stored = stored
                        .as_object_mut()
                        .ok_or_else(|| format!("invalid stored_tensors at {base}"))?;
                    for suffix in ["trellis", "suh", "svh", "mul1"] {
                        let name = format!("{base}.{suffix}");
                        if let Some(meta) = stored.get_mut(&name) {
                            let loc = output.get(&name)?;
                            let meta = meta
                                .as_object_mut()
                                .ok_or_else(|| format!("invalid tensor metadata at {name}"))?;
                            meta.insert("shape".into(), serde_json::to_value(&loc.shape)?);
                            meta.insert("n_bytes".into(), loc.nbytes.into());
                        }
                    }
                }
            }
            fs::write(stage.join(name), serde_json::to_vec_pretty(&config)?)?;
            Ok(())
        }

        fn write(&self, a: &Args, stage: &Path) -> Result<()> {
            let mut reader = TraceReader::new(a)?;
            let mut traces = None;
            let mut encoder = None;
            let mut map = BTreeMap::new();
            let mut total = 0;
            let mut summary = neurons::HoldoutSummary::default();
            let mut refits = 0;
            let workers = prune_workers();
            let batch_cap = workers.clamp(1, 16);
            let mut scale = vec![0; a.keep * 2];
            for (i, shard) in self.shards.iter().enumerate() {
                let name = format!("model-{:05}-of-{:05}.safetensors", i + 1, self.shards.len());
                let path = stage.join(&name);
                let mut writer = SafetensorsShardWriter::create(&path, &shard.tensors, None)?;
                let mut pos = 0;
                while pos < shard.experts.len() {
                    let first = &shard.experts[pos];
                    self.next_expert(first, &mut reader, &mut traces)?;
                    let moe = first.moe;
                    let mut end = pos + 1;
                    while end < shard.experts.len()
                        && end - pos < batch_cap
                        && shard.experts[end].moe == moe
                        && shard.experts[end].id != 0
                    {
                        end += 1;
                    }
                    let jobs = &shard.experts[pos..end];
                    let mut scales = Vec::with_capacity(jobs.len());
                    let mut batch = Vec::with_capacity(jobs.len());
                    for job in jobs {
                        let (expert, up_svh, down_suh) = self.load_expert(job)?;
                        let routes = traces
                            .as_ref()
                            .map_or(&[][..], |t| t.routes[job.id].as_slice());
                        scales.push((up_svh, down_suh));
                        batch.push((expert, routes));
                    }
                    let results = prune_batch(
                        &batch,
                        a,
                        traces.as_ref().map(|t| &t.data),
                        reader.gate_scales.as_deref(),
                        &mut encoder,
                        workers,
                    )?;
                    let stats = summary.slice_layer(moe);
                    for ((job, (up_svh, down_suh)), pruned) in
                        jobs.iter().zip(scales).zip(results)
                    {
                        if let Some((err, y_sq, slice_err, tokens)) = pruned.holdout {
                            stats.add(err, y_sq, Some(slice_err), tokens);
                        }
                        refits += usize::from(pruned.accepted);
                        let [_, up, down] = pruned.blobs;
                        for (trellis, src) in [(up, up_svh), (down, down_suh)] {
                            copy_exl3_scale_blocks(&src, self.padded, pruned.mask, &mut scale);
                            writer.write_tensor_bytes(&trellis)?;
                            writer.write_tensor_bytes(&scale)?;
                        }
                        if job.id + 1 == self.cfg.n_routed_experts {
                            println!(
                                "MoE layer {}: {} experts, {refits} total refits",
                                job.moe, self.cfg.n_routed_experts
                            );
                        }
                    }
                    pos = end;
                }
                for t in &shard.tensors[4 * shard.experts.len()..] {
                    writer.write_tensor_with(|out, buf| {
                        let mut offset = 0;
                        while offset < t.nbytes as usize {
                            let len = buf.len().min(t.nbytes as usize - offset);
                            self.st.read_range(&t.name, offset, &mut buf[..len])?;
                            out.write_all(&buf[..len])?;
                            offset += len;
                        }
                        Ok(())
                    })?;
                }
                writer.finish()?;
                for t in &shard.tensors {
                    total += t.nbytes;
                    map.insert(t.name.clone(), name.clone());
                }
            }
            write_safetensors_index(
                &stage.join("model.safetensors.index.json"),
                total,
                &map,
                &BTreeMap::new(),
            )?;
            let mut config: serde_json::Value = serde_json::from_slice(&self.cfg.config_raw)?;
            config["moe_intermediate_size"] = a.keep.into();
            fs::write(
                stage.join("config.json"),
                serde_json::to_vec_pretty(&config)?,
            )?;
            for entry in fs::read_dir(&a.src)? {
                let entry = entry?;
                let name = entry.file_name();
                let Some(s) = name.to_str() else { continue };
                if (matches!(
                    s,
                    "generation_config.json"
                        | "chat_template.jinja"
                        | "special_tokens_map.json"
                        | "configuration_nemotron_h.py"
                        | "modeling_nemotron_h.py"
                        | "vocab.json"
                        | "merges.txt"
                        | "added_tokens.json"
                        | "tokenizer.model"
                        | "NOTICE"
                ) || s.starts_with("tokenizer") && s.ends_with(".json")
                    || s.starts_with("LICENSE") && !s.ends_with(".partial"))
                    && entry.path().is_file()
                {
                    fs::copy(entry.path(), stage.join(&name))?;
                }
            }
            let score = if a.trace_energy {
                "trace-energy"
            } else {
                "weight-norm"
            };
            let mut header = String::new();
            let mut notice = "";
            let readme = a.src.join("README.md");
            if readme.is_file() {
                let text = fs::read_to_string(readme)?;
                fs::write(stage.join("SOURCE_README.md"), &text)?;
                notice = "\nSee [SOURCE_README.md](SOURCE_README.md) for the original model card and license notice.\n";
                let mut lines = text.split_inclusive('\n');
                if let Some(first) = lines.next().filter(|line| line.trim_end() == "---") {
                    let mut end = first.len();
                    for line in lines {
                        end += line.len();
                        if line.trim_end() == "---" {
                            header.push_str(&text[..end]);
                            header.push('\n');
                            break;
                        }
                    }
                }
            }
            fs::write(
                stage.join("README.md"),
                format!(
                    "{header}# Nemotron-H EXL3 REAP++\n\nRouted experts retain {} of {} padded channels ({} originally active) in 128-channel blocks. Ranking used {score}. Shared experts are unchanged. {refits} down projections passed refit validation.\n{notice}",
                    a.keep, self.padded, self.cfg.moe_intermediate_size
                ),
            )?;
            let output = SafetensorsIndex::open_dir(stage)?;
            self.write_quantization(&a.src, stage, &output)?;
            if output.tensors.len() != self.st.tensors.len()
                || NemotronHConfig::from_ckpt_dir(stage)?.moe_intermediate_size != a.keep
            {
                return Err("staged Nemotron-H checkpoint failed validation".into());
            }
            if a.traces.is_some() {
                println!("{}", summary.report("EXL3 refit holdout 20%"));
            }
            Ok(())
        }
    }

    fn destination(a: &Args) -> Result<PathBuf> {
        let src = a.src.canonicalize()?;
        let mut dst = std::path::absolute(&a.dst)?;
        let mut tail = Vec::new();
        while !dst.try_exists()? {
            if dst.is_symlink() {
                return Err("dangling --out symlink".into());
            }
            tail.push(
                dst.file_name()
                    .ok_or("unresolved parent in --out")?
                    .to_owned(),
            );
            dst.pop();
        }
        if !dst.is_dir() {
            return Err("--out must be a checkpoint directory".into());
        }
        dst = dst.canonicalize()?;
        dst.extend(tail.into_iter().rev());
        if dst.starts_with(&src) || src.starts_with(&dst) {
            return Err("--out must be separate from the source checkpoint".into());
        }
        if dst.try_exists()? && fs::read_dir(&dst)?.next().is_some() {
            return Err("standalone --out must be a new or empty directory".into());
        }
        Ok(dst)
    }

    pub(super) fn run(a: &Args) -> Result<()> {
        if detect_model_arch(&a.src)? != ModelArch::NemotronH {
            return Err("directory input requires a Nemotron-H EXL3 checkpoint".into());
        }
        let dst = destination(a)?;
        let plan = Plan::open(a)?;
        if a.dry_run {
            return plan.dry_run(a);
        }
        let dir = parent(&dst);
        fs::create_dir_all(dir)?;
        let stage = dir.join(format!(
            ".prune-exl3-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&stage)?;
        let result = plan.write(a, &stage).and_then(|_| {
            File::open(&stage)?.sync_all()?;
            fs::rename(&stage, &dst)?;
            Ok(())
        });
        if result.is_err() {
            let _ = fs::remove_dir_all(stage);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::{reference_exl3_expert_mlp_cb, reference_exl3_matvec_cb};
    use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta};

    #[test]
    fn negative_trace_tags_and_carved_sources_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let mut frame = Vec::new();
        m3tis_format::reap::write_trace_frame(&mut frame, 0, 1, 2, &[0], &[-1, 1], &[0., 1.])?;
        fs::write(dir.join("layer_00.bin"), frame)?;
        let mut reader = TraceReader { dir: Some(dir), gate_scales: None, shape: None };
        let trace = reader.read(0, 1, 2, |_| false)?.unwrap();
        assert_eq!(trace.routes, [vec![], vec![1]]);
        let path = dir.join("pack.m3tis");
        PackCatalog::write_v2(&path, 1, 2, &[(0, [(&[0; 4096], 2); 3]), (1, [(&[0; 4096], 2); 3])])?;
        let mut cat = PackCatalog::open(&path)?;
        reject_carved_source(&path, &cat)?;
        cat.entries[1].components[0].len /= 2;
        assert!(reject_carved_source(&path, &cat).is_err());
        fs::write(Exl3BlockMap::path(&path), b"map")?;
        let err = super::super::cmd_prune(&[
            path.display().to_string(), "unused.reap".into(), dir.join("out").display().to_string(),
            "--ratio".into(), "0.25".into(),
        ]).unwrap_err();
        assert!(err.to_string().contains("block-carved"));
        Ok(())
    }

    fn synthetic(dir: &Path, half: bool) -> Result<([Vec<u8>; 3], [Vec<u16>; 6])> {
        synthetic_pack(
            dir,
            [4, if half { 5 } else { 6 }, 8],
            "model.language_model.layers.3",
        )
    }

    fn synthetic_pack(
        dir: &Path,
        widths: [usize; 3],
        prefix: &str,
    ) -> Result<([Vec<u8>; 3], [Vec<u16>; 6])> {
        let half = widths[1] == 5;
        let mut seed = 783u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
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
                name: format!("{prefix}.mlp.experts.0.{name}"),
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
    fn cpu_calibrate_accepts_traces_for_inkling_and_cascade() -> Result<()> {
        // A stale trace stops calibration before loading the tokenizer or engine.
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let trace = dir.join("layer_00.bin");
        fs::write(&trace, b"existing trace")?;
        for model in ["inkling2", "nemotron_h"] {
            let src = dir.join(model);
            let mut args = vec!["calibrate".into(), src.display().to_string()];
            if model == "inkling2" {
                fs::create_dir(&src)?;
                fs::write(src.join("config.json"), r#"{"model_type":"inkling2"}"#)?;
                synthetic_pack(&src, [4, 6, 4], "model.llm.layers.0")?;
                args.push(src.join("input.m3tis").display().to_string());
            } else {
                cascade(&src)?;
            }
            args.extend([
                "--corpus".into(),
                dir.join("corpus").display().to_string(),
                "--out".into(),
                dir.join("profile").display().to_string(),
                "--traces-dir".into(),
                dir.display().to_string(),
            ]);
            let err = super::super::run(&args).unwrap_err();
            assert!(
                err.to_string().contains("layer_00.bin already exists"),
                "{err}"
            );
            assert_eq!(fs::read(&trace)?, b"existing trace");
        }
        Ok(())
    }

    #[test]
    fn cpu_architecture_activations() {
        let (g, u) = (14.125_f32, -23.75_f32);
        assert_eq!(
            activation(Activation::SwiGlu, g, u),
            g / (1. + (-g).exp()) * u
        );
        assert_eq!(activation(Activation::Glm, g, u), -100.);
        assert_eq!(activation(Activation::Relu2, g, u), 0.);
        assert_eq!(activation(Activation::Relu2, -g, -u), u * u);
    }

    #[test]
    fn cpu_inkling_softcaps_use_text_config_then_top_level() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic_pack(dir, [4, 6, 4], "model.llm.layers.0")?;
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"inkling2","mlp_gate_softcap":6,"mlp_up_softcap":8,"text_config":{"model_type":"inkling2","mlp_gate_softcap":2}}"#,
        )?;
        let cat = PackCatalog::open_exl3(&dir.join("input.m3tis"))?;
        let source = Source::open(dir, &cat)?;
        let expert = source.expert(&File::open(dir.join("input.m3tis"))?, &cat.entries[0])?;
        let (g, u) = (3f32, -12f32);
        let expected = 2. * (g / 2.).tanh() * (1. / (1. + (-g).exp())) * (8. * (u / 8.).tanh());
        assert_eq!(activation(expert.activation, g, u), expected);
        Ok(())
    }

    #[test]
    fn cpu_inkling_situ_mixed_pack_matches_masked_expert() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let (raw, scales) = synthetic_pack(dir, [4, 6, 4], "model.llm.layers.0")?;
        fs::write(dir.join("config.json"), r#"{"model_type":"inkling2"}"#)?;
        let cb = Exl3Codebook::Mcg;
        let situ = |g: f32, u: f32| {
            (4. * (g / 4.).tanh()) * (1. / (1. + (-g).exp())) * (25. * (u / 25.).tanh())
        };
        assert_eq!(
            activation(
                Source::open(dir, &PackCatalog::open_exl3(&dir.join("input.m3tis"))?)?.activation,
                -12.,
                50.
            ),
            situ(-12., 50.)
        );
        assert_ne!(activation(Activation::Glm, -12., 50.), situ(-12., 50.));
        let mut x = [0f32; 128];
        x[1] = 256.;
        let mlp = |t: &[Vec<u8>; 3], s: &[Vec<u16>; 6], inkling: bool| {
            let n = s[2].len();
            if !inkling {
                return reference_exl3_expert_mlp_cb(
                    &x, &t[0], &t[1], &t[2], 4, 6, 4, &s[0], &s[1], &s[2], &s[3], &s[4], &s[5],
                    128, n, 10., cb,
                );
            }
            let g = reference_exl3_matvec_cb(&x, &t[0], 4, &s[0], &s[2], 128, n, cb);
            let u = reference_exl3_matvec_cb(&x, &t[1], 6, &s[1], &s[3], 128, n, cb);
            let z: Vec<_> = g.into_iter().zip(u).map(|(g, u)| situ(g, u)).collect();
            reference_exl3_matvec_cb(&z, &t[2], 4, &s[4], &s[5], n, 128, cb)
        };
        let masked = |b: usize| {
            let mut s = scales.clone();
            for v in &mut s[2..=4] {
                v[..b * 128].fill(0);
                v[(b + 1) * 128..].fill(0);
            }
            s
        };
        let best = |inkling| {
            let energies = [0, 1, 2, 3].map(|b| {
                mlp(&raw, &masked(b), inkling)
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
            });
            (0..4)
                .max_by(|&a, &b| energies[a].total_cmp(&energies[b]))
                .unwrap()
        };
        let b = best(true);
        assert_ne!(b, best(false), "fixture must distinguish GLM scoring");
        m3tis_format::reap::write_trace_frame(
            &mut File::create(dir.join("layer_00.bin"))?,
            0,
            128,
            1,
            &x.map(m3tis_format::exl3_ref::f32_to_bf16),
            &[0],
            &[0.71],
        )?;
        cli(
            dir,
            &[
                "--keep-inter",
                "128",
                "--traces-dir",
                dir.to_str().unwrap(),
                "--no-refit",
            ],
        )?;
        let out = dir.join("out.m3tis");
        let cat = PackCatalog::open_exl3(&out)?;
        assert_eq!(cat.version, PackVersion::V2MixedZipf);
        assert_eq!(cat.entries[0].components.map(|c| c.k2), [4, 6, 4]);
        let map = Exl3BlockMap::for_pack(&out, &cat, 128, 512)?.unwrap();
        assert_eq!(
            map,
            Exl3BlockMap {
                layers: 1,
                experts_per_layer: 1,
                orig_inter: 512,
                kept_inter: 128,
                masks: vec![1 << b]
            }
        );
        let file = File::open(&out)?;
        let compact = cat.entries[0].components.map(|c| {
            let mut bytes = vec![0; c.len];
            file.read_exact_at(&mut bytes, c.offset).unwrap();
            bytes
        });
        let mut slim = scales.clone();
        for v in &mut slim[2..=4] {
            *v = v[b * 128..(b + 1) * 128].to_vec();
        }
        for inkling in [true, false] {
            let expected = mlp(&raw, &masked(b), inkling);
            assert!(expected.iter().any(|&v| v != 0.));
            assert_eq!(mlp(&compact, &slim, inkling), expected);
        }
        Ok(())
    }

    const MIXER: &str = "backbone.layers.1.mixer";
    const WIDTHS: [(usize, usize); 3] = [(7, 10), (10, 7), (8, 8)];

    fn cascade(dir: &Path) -> Result<()> {
        fs::create_dir(dir)?;
        fs::write(
            dir.join("config.json"),
            r#"{
            "model_type":"nemotron_h","hybrid_override_pattern":"ME","num_hidden_layers":2,
            "vocab_size":128,"hidden_size":128,"n_routed_experts":3,"num_experts_per_tok":1,
            "moe_intermediate_size":192,"moe_shared_expert_intermediate_size":512,
            "quantization_config":{"codebook":"mul1"},"intermediate_size":192
        }"#,
        )?;
        fs::write(dir.join("tokenizer.json"), r#"{"added_tokens":[{"id":7}]}"#)?;
        fs::write(dir.join("LICENSE.txt"), "test license")?;
        let mut meta = vec![];
        let mut payload = vec![];
        let mut add = |name: String, dtype: &str, shape: Vec<usize>, data: Vec<u8>| {
            meta.push(TensorMeta {
                name,
                dtype: dtype.into(),
                shape,
                nbytes: data.len() as u64,
            });
            payload.push(data);
        };
        add(
            "backbone.embeddings.weight".into(),
            "BF16",
            vec![128, 128],
            vec![31; 32768],
        );
        add(
            format!("{MIXER}.shared_experts.up_proj.svh"),
            "F16",
            vec![512],
            vec![85; 1024],
        );
        add(
            format!("{MIXER}.gate.weight"),
            "BF16",
            vec![3, 128],
            vec![42; 768],
        );
        for (id, (up, down)) in WIDTHS.into_iter().enumerate() {
            for (name, k, n, k2) in [("up_proj", 128, 256, up), ("down_proj", 256, 128, down)] {
                let base = format!("{MIXER}.experts.{id}.{name}");
                let mut seed = (7 + k2) as u32;
                let raw = (0..k * n * k2 / 16)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed as u8
                    })
                    .collect();
                add(
                    format!("{base}.trellis"),
                    "I16",
                    vec![k / 16, n / 16, k2 * 8],
                    raw,
                );
                add(
                    format!("{base}.mul1"),
                    "I32",
                    vec![],
                    0x83dcd12du32.to_le_bytes().to_vec(),
                );
                for (part, len) in [("suh", k), ("svh", n)] {
                    let mut scale = vec![0x3400u16; len];
                    if name == "up_proj" && part == "svh" {
                        // Expert 1 favors the head. The others favor the tail.
                        if id == 1 {
                            scale[128..192].fill(0x2800);
                        } else {
                            scale[..128].fill(0x2800);
                        }
                        scale[192..].fill(0x7bff);
                    }
                    if name == "down_proj" && part == "suh" && id == 2 {
                        scale[..128].fill(0x2800);
                    }
                    if name == "down_proj" && part == "suh" && id == 0 {
                        // Large rows make weight-norm prefer the head even with a weak up projection.
                        scale[..128].fill(0x3800);
                    }
                    add(
                        format!("{base}.{part}"),
                        "F16",
                        vec![len],
                        scale.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    );
                }
            }
        }
        let mut writer =
            SafetensorsShardWriter::create(&dir.join("model.safetensors"), &meta, None)?;
        for bytes in payload {
            writer.write_tensor_bytes(&bytes)?;
        }
        writer.finish()?;
        Ok(())
    }

    fn standalone(src: &Path, dst: &Path, opts: &[&str]) -> Result<()> {
        let mut args = vec![
            "prune-exl3".to_owned(),
            src.display().to_string(),
            "--out".into(),
            dst.display().to_string(),
            "--keep-inter".into(),
            "128".into(),
        ];
        args.extend(opts.iter().map(|s| s.to_string()));
        super::super::run(&args)
    }

    #[test]
    fn cpu_cascade_export_updates_only_routed_metadata_and_keeps_license() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let src = tmp.path().join("src");
        let dst = tmp.path().join("dst");
        cascade(&src)?;
        let header = "---\nlicense: openmdw-1.1\nbase_model: test/cascade\n---\n";
        let original = format!("{header}Original license notice\n---\n");
        fs::write(src.join("README.md"), &original)?;
        let name = "quantization_config.json";
        let input = SafetensorsIndex::open_dir(&src)?;
        let mut config = serde_json::json!({"bits":4.5, "tensor_storage":{"untouched":{"stored_tensors":{"other":{"shape":[91],"n_bytes":91}}}}});
        for (key, loc) in &input.tensors {
            if !key.contains(".mixer.experts.") {
                continue;
            }
            let (proj, _) = key.rsplit_once('.').unwrap();
            config["tensor_storage"][proj]["stored_tensors"][key] =
                serde_json::json!({"dtype":loc.dtype,"shape":loc.shape,"n_bytes":loc.nbytes});
        }
        fs::write(src.join(name), serde_json::to_vec(&config)?)?;
        standalone(&src, &dst, &[])?;
        let card = fs::read_to_string(dst.join("README.md"))?;
        assert!(card.starts_with(header) && card.contains("SOURCE_README.md"));
        assert_eq!(fs::read_to_string(dst.join("SOURCE_README.md"))?, original);
        let output = SafetensorsIndex::open_dir(&dst)?;
        for (key, loc) in &output.tensors {
            if !key.contains(".mixer.experts.") {
                continue;
            }
            let (proj, _) = key.rsplit_once('.').unwrap();
            let t = &mut config["tensor_storage"][proj]["stored_tensors"][key];
            t["shape"] = serde_json::to_value(&loc.shape)?;
            t["n_bytes"] = loc.nbytes.into();
        }
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&fs::read(dst.join(name))?)?,
            config
        );
        let raw = "{  \"bits\" : 4.5 }\n";
        fs::write(src.join(name), raw)?;
        let dst = tmp.path().join("legacy");
        standalone(&src, &dst, &[])?;
        assert_eq!(fs::read_to_string(dst.join(name))?, raw);
        Ok(())
    }

    #[test]
    fn cpu_cascade_standalone_exact_relu2_and_padding() -> Result<()> {
        use m3tis_format::exl3_ref::reference_exl3_relu2_expert_cb;
        use m3tis_models::nemotron_h::NemotronHConfig;

        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let src = dir.join("model");
        cascade(&src)?;
        let input = SafetensorsIndex::open_dir(&src)?;
        let x: Vec<_> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let row: Vec<_> = x
            .iter()
            .copied()
            .map(m3tis_format::exl3_ref::f32_to_bf16)
            .collect();
        m3tis_format::reap::write_trace_frame(
            &mut File::create(dir.join("layer_00.bin"))?,
            0,
            128,
            1,
            &row.repeat(10),
            &[0, 1].repeat(5),
            &[0.75; 10],
        )?;
        super::super::write_trace_tokens(dir, &[7, 1].repeat(5))?;
        let mut expected: serde_json::Value =
            serde_json::from_slice(&fs::read(src.join("config.json"))?)?;
        expected["moe_intermediate_size"] = 128.into();
        for (score, blocks) in [("weight-norm", [0, 0, 1]), ("trace-energy", [1, 0, 1])] {
            let dst = dir.join(score);
            let mut flags = vec!["--score", score];
            if score == "trace-energy" {
                flags.extend([
                    "--traces-dir",
                    dir.to_str().unwrap(),
                    "--no-refit",
                    "--min-cal-toks",
                    "5",
                    "--control-weight",
                    "4",
                ]);
            }
            standalone(&src, &dst, &flags)?;
            let cfg = NemotronHConfig::from_ckpt_dir(&dst)?;
            assert_eq!(
                (
                    cfg.moe_intermediate_size,
                    cfg.moe_shared_expert_intermediate_size
                ),
                (128, 512)
            );
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&cfg.config_raw)?,
                expected
            );
            let output = SafetensorsIndex::open_dir(&dst)?;
            let index: serde_json::Value =
                serde_json::from_slice(&fs::read(dst.join("model.safetensors.index.json"))?)?;
            assert_eq!(
                index["weight_map"].as_object().unwrap().len(),
                input.tensors.len()
            );
            assert_eq!(
                index["metadata"]["total_size"],
                output.tensors.values().map(|t| t.nbytes).sum::<usize>()
            );
            for (name, loc) in &input.tensors {
                let got = output.get(name)?;
                assert_eq!(
                    index["weight_map"][name],
                    output.shards[got.shard_idx]
                        .file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                );
                assert_eq!(got.dtype, loc.dtype);
                if got.shape == loc.shape {
                    assert_eq!(input.read_vec(name)?, output.read_vec(name)?, "{name}");
                }
            }
            for name in ["tokenizer.json", "LICENSE.txt"] {
                assert_eq!(fs::read(src.join(name))?, fs::read(dst.join(name))?);
            }
            assert!(fs::read_to_string(dst.join("README.md"))?.contains("REAP++"));
            for (id, (up, down)) in WIDTHS.into_iter().enumerate() {
                let base = format!("{MIXER}.experts.{id}");
                let b = blocks[id];
                let scale = |st: &SafetensorsIndex, part: &str| -> Result<Vec<u16>> {
                    Ok(st
                        .read_vec(&format!("{base}.{part}"))?
                        .chunks_exact(2)
                        .map(|v| u16::from_le_bytes([v[0], v[1]]))
                        .collect())
                };
                let full_svh = scale(&input, "up_proj.svh")?;
                assert!(full_svh[192..].iter().all(|&v| v != 0));
                let mut kept = full_svh[b * 128..(b + 1) * 128].to_vec();
                if b == 1 {
                    kept[64..].fill(0);
                }
                assert_eq!(scale(&output, "up_proj.svh")?, kept, "{score} expert {id}");
                assert_eq!(
                    scale(&output, "down_proj.suh")?,
                    scale(&input, "down_proj.suh")?[b * 128..(b + 1) * 128]
                );
                for (part, k2, is_down) in [("up_proj", up, false), ("down_proj", down, true)] {
                    let name = format!("{base}.{part}.trellis");
                    assert_eq!(output.get(&name)?.shape, [8, 8, 8 * k2]);
                    assert_eq!(
                        output.read_vec(&name)?,
                        slice_exl3_trellis_blocks(
                            &input.read_vec(&name)?,
                            128,
                            256,
                            k2,
                            1 << b,
                            is_down
                        )
                    );
                }
                let run = |st: &SafetensorsIndex, h| -> Result<Vec<f32>> {
                    let mut svh = scale(st, "up_proj.svh")?;
                    if h == 256 {
                        svh[(1 - b) * 128..(2 - b) * 128].fill(0);
                    }
                    Ok(reference_exl3_relu2_expert_cb(
                        &x,
                        &st.read_vec(&format!("{base}.up_proj.trellis"))?,
                        &st.read_vec(&format!("{base}.down_proj.trellis"))?,
                        up,
                        down,
                        &scale(st, "up_proj.suh")?,
                        &svh,
                        &scale(st, "down_proj.suh")?,
                        &scale(st, "down_proj.svh")?,
                        128,
                        h,
                        (h == 256).then_some(192),
                        Exl3Codebook::Mul1,
                    ))
                };
                let full = run(&input, 256)?;
                assert!(full.iter().any(|&v| v != 0.));
                assert_eq!(run(&output, 128)?, full);
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_cascade_rejects_overlap_and_aborts_partial_output() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let src = dir.join("model");
        cascade(&src)?;
        std::os::unix::fs::symlink(&src, dir.join("alias"))?;
        for dst in [
            src.clone(),
            src.join("nested/out"),
            dir.to_owned(),
            dir.join("alias/out"),
        ] {
            let err = standalone(&src, &dst, &["--force", "--dry-run"]).unwrap_err();
            assert!(err.to_string().contains("separate"), "{err}");
        }
        let dst = dir.join("new/out");
        standalone(&src, &dst, &["--dry-run"])?;
        assert!(!dir.join("new").exists());
        assert!(standalone(&src, &dst, &["--keep-inter", "256"]).is_err());
        let st = SafetensorsIndex::open_dir(&src)?;
        let loc = st.get(&format!("{MIXER}.experts.2.down_proj.svh"))?;
        let file = File::options()
            .write(true)
            .open(&st.shards[loc.shard_idx])?;
        file.write_all_at(&0x7e00u16.to_le_bytes(), loc.file_offset)?;
        assert!(
            standalone(&src, &dst, &[])
                .unwrap_err()
                .to_string()
                .contains("nonfinite")
        );
        assert_eq!(fs::read_dir(dir.join("new"))?.count(), 0);
        file.set_len(loc.file_offset)?;
        assert!(standalone(&src, &dst, &["--dry-run"]).is_err());
        Ok(())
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
    fn cpu_rotate_down_zero_scales_preserve_other_channels() -> Result<()> {
        let mut su = [2.; 128];
        let mut sv = [0.5; 128];
        su[17] = 0.;
        sv[9] = 0.;
        let mut w = vec![1.; 128 * 128];
        let tiles = rotate_down(&w, &su, &sv)?;
        for (i, row) in w.chunks_exact_mut(128).enumerate() {
            if i == 17 {
                row.fill(0.);
            }
            row[9] = 0.;
        }
        assert_eq!(tiles, rotate_down(&w, &[1.; 128], &[1.; 128])?);
        w[9] = f32::NAN;
        assert!(rotate_down(&w, &su, &sv).is_err());
        w[9] = 0.;
        su[17] = f64::INFINITY;
        assert!(rotate_down(&w, &su, &sv).is_err());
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
                expert
                    .prune(&args, Some(&trace), &[], None, &mut Default::default())?
                    .0,
                0b0101
            );
            assert_eq!(
                expert
                    .prune(&args, Some(&trace), &[0], None, &mut Default::default())?
                    .0,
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
    fn cpu_missing_trace_reports_path() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let err = neurons::read_trace(tmp.path(), 3, None).err().unwrap();
        assert!(
            err.to_string()
                .contains(tmp.path().join("layer_03.bin").to_str().unwrap()),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn cpu_holdout_measures_decoded_rows_in_mask_order() -> Result<()> {
        let mut z = vec![0.; 2 * 384];
        let mut down = vec![0.; 384];
        let mut decoded = vec![0.; 256];
        for (i, factor) in [1., -2.].into_iter().enumerate() {
            for b in 0..3 {
                z[384 * i + b * 128] = factor * (b + 1) as f32;
            }
        }
        down[0] = 1.;
        down[128] = 3.;
        down[256] = 2.;
        decoded[0] = 2.;
        decoded[128] = 3.;
        // First row gives 13 full, 7 sliced, 11 decoded. The second contributes 4x.
        assert_eq!(
            holdout_errors(&z, &down, None, 384, 1, 5)?,
            (180., 180., 845.)
        );
        assert_eq!(
            holdout_errors(&z, &down, Some(&decoded), 384, 1, 5)?,
            (180., 20., 845.)
        );
        Ok(())
    }

    #[test]
    fn cpu_holdout_routes_never_rank_blocks_and_score_without_refit() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        synthetic(dir, true)?;
        let path = dir.join("input.m3tis");
        let cat = PackCatalog::open_exl3(&path)?;
        let expert = Source::open(dir, &cat)?.expert(&File::open(&path)?, &cat.entries[0])?;
        let mut args = Args::parse(&[
            "in".into(),
            "--out".into(),
            "out".into(),
            "--keep-inter".into(),
            "128".into(),
            "--traces-dir".into(),
            "traces".into(),
            "--no-refit".into(),
        ])?;
        let mut trace = ReapTrace {
            lat: 128,
            topk: 1,
            latent_in: vec![0; 128 * 11],
            tags: vec![0; 11],
            weights: vec![1.; 11],
        };
        // Training rows favor block 2. Only the fifth and tenth routes favor block 0.
        for i in 0..11 {
            let held = i % 5 == 4;
            trace.latent_in[i * 128 + usize::from(held)] = 0x3f80;
            trace.weights[i] = if held { 100. } else { 1. };
        }
        let routes: Vec<_> = (0..11).collect();
        for trace_energy in [true, false] {
            args.trace_energy = trace_energy;
            let mut summary = neurons::HoldoutSummary::default();
            let (mask, _, accepted) = expert.prune(
                &args,
                Some(&trace),
                &routes,
                None,
                summary.slice_layer(0),
            )?;
            if trace_energy {
                assert_eq!(mask, 4);
            }
            assert!(!accepted);
            let report = summary.report("holdout 20%");
            assert!(report.contains("experts_eval=1 tokens_eval=2"), "{report}");
            assert!(!report.contains("n/a"), "{report}");
            let mut single = neurons::HoldoutSummary::default();
            expert.prune(
                &args,
                Some(&trace),
                &routes[..5],
                None,
                single.slice_layer(0),
            )?;
            assert_eq!(
                single
                    .report("holdout 20%")
                    .replace("tokens_eval=1", "tokens_eval=2"),
                report
            );
        }
        Ok(())
    }

    #[test]
    fn cpu_short_trace_never_refits() -> Result<()> {
        for m in 1..5 {
            assert!(
                validated_refit(&vec![1.; 256 * m], &[], &[1.; 256], 256, 1, 1, 0.5)?.is_none()
            );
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
                let held_out = i % 5 == 4;
                // The dropped contribution alternates on unseen rows only.
                row[128] = if held_out && i % 2 == 0 { -1. } else { 1. };
            }
            let all = refit_down(&z, &down, 256, 1, 1, 0.5)?;
            assert!(refit_beats_slice(&z, &down, &all, 256, 1, 1));
            let (mut fit, mut val) = (vec![], vec![]);
            for (i, row) in z.chunks_exact(256).enumerate() {
                let subset = if i % 5 == 4 { &mut val } else { &mut fit };
                subset.extend_from_slice(row);
            }
            assert!(
                validated_refit(&fit, &val, &down, 256, 1, 1, 0.5)?.is_none(),
                "m={m}"
            );
            for row in val.chunks_exact_mut(256) {
                row[128] = 2.;
            }
            let train_only = refit_down(&fit, &down, 256, 1, 1, 0.5)?;
            assert_eq!(
                validated_refit(&fit, &val, &down, 256, 1, 1, 0.5)?,
                Some(train_only)
            );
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
            "--control-weight 2 --traces-dir . --score weight-norm --no-refit",
            "--control-weight NaN --traces-dir .",
            "--control-weight inf --traces-dir .",
            "--control-weight 0.5 --traces-dir .",
            "--control-weight 2 --traces-dir . --control-ids 1,,2",
            "--control-ids 123 --traces-dir .",
            "--control-window 2 --traces-dir .",
            "--control-weight 1 --control-window 2 --traces-dir .",
            "--control-weight 4 --control-window -1 --traces-dir .",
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
    fn cpu_control_window_scales_trace_rows() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        fs::write(
            tmp.path().join(TRACE_TOKENS),
            [1u32, 2, 7, 3].map(u32::to_le_bytes).concat(),
        )?;
        let args = format!(
            "in --out out --keep-inter 256 --traces-dir {} --control-weight 7 --control-ids 7 --control-window 2",
            tmp.path().display()
        );
        let a = Args::parse(&args.split_whitespace().map(str::to_owned).collect::<Vec<_>>())?;
        assert_eq!(
            TraceReader::new(&a)?.gate_scales.unwrap(),
            [3., 5., 7., 1.].map(|w: f64| w.sqrt() as f32)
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
        for bad in ["qwen3_5_moe", "nemotron_h"] {
            fs::write(
                tmp.path().join("config.json"),
                format!(r#"{{"model_type":"{bad}"}}"#),
            )?;
            assert!(Source::open(tmp.path(), &cat).is_err(), "{bad}");
        }
        for good in ["glm5_next", "qwen4_exp", "inkling2"] {
            fs::write(
                tmp.path().join("config.json"),
                format!(r#"{{"model_type":"{good}"}}"#),
            )?;
            assert!(Source::open(tmp.path(), &cat).is_ok(), "{good}");
        }
        Ok(())
    }

    #[test]
    fn cpu_prune_batch_parallel_matches_serial_bit_exact() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        synthetic(tmp.path(), false)?;
        let src = tmp.path().join("input.m3tis");
        let cat = PackCatalog::open_exl3(&src)?;
        let source = Source::open(tmp.path(), &cat)?;
        let input = File::open(&src)?;
        let base = source.expert(&input, &cat.entries[0])?;
        let n_rows = 48usize;
        let mut latent_in = vec![0u16; n_rows * 128];
        for (r, row) in latent_in.chunks_exact_mut(128).enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                let v = (((r * 19 + c * 7) % 23) as f32 - 11.0) * 0.08;
                *cell = m3tis_format::exl3_ref::f32_to_bf16(v);
            }
        }
        let trace = ReapTrace {
            lat: 128,
            topk: 1,
            latent_in,
            tags: vec![0; n_rows],
            weights: (0..n_rows).map(|r| 0.5 + (r % 5) as f32 * 0.1).collect(),
        };
        let route_sets: Vec<Vec<usize>> = (0..6)
            .map(|idx| (0..6 + idx).map(|j| (idx * 7 + j) % n_rows).collect())
            .collect();
        let mk_batch = || -> Vec<(Expert, &[usize])> {
            (0..6)
                .map(|idx| {
                    let mut scales = base.scales.clone();
                    let keep_a = idx % 4;
                    let keep_b = (idx + 1) % 4;
                    for s in &mut scales[2..=4] {
                        for (j, v) in s.iter_mut().enumerate() {
                            let blk = j / 128;
                            *v = if blk == keep_a || blk == keep_b {
                                1.0
                            } else {
                                0.0625
                            };
                        }
                    }
                    scales[5].fill(0.5 + idx as f64 * 0.1);
                    (
                        Expert {
                            activation: base.activation,
                            logical: base.logical,
                            raw: base.raw.clone(),
                            scales,
                            k2: base.k2,
                            cb: base.cb,
                        },
                        route_sets[idx].as_slice(),
                    )
                })
                .collect()
        };
        let args = Args::parse(&[
            src.to_string_lossy().into_owned(),
            "--out".into(),
            tmp.path().join("out.m3tis").to_string_lossy().into_owned(),
            "--keep-inter".into(),
            "256".into(),
            "--traces-dir".into(),
            tmp.path().to_string_lossy().into_owned(),
            "--score".into(),
            "trace-energy".into(),
            "--no-refit".into(),
        ])?;
        let mut enc1 = None;
        let mut enc4 = None;
        let serial = prune_batch(&mk_batch(), &args, Some(&trace), None, &mut enc1, 1)?;
        let parallel = prune_batch(&mk_batch(), &args, Some(&trace), None, &mut enc4, 4)?;
        assert_eq!(serial.len(), parallel.len());
        assert!(serial.iter().all(|r| r.holdout.is_some()));
        let masks: BTreeSet<_> = serial.iter().map(|r| r.mask).collect();
        let errs: BTreeSet<_> = serial
            .iter()
            .map(|r| r.holdout.unwrap().0.to_bits())
            .collect();
        assert!(masks.len() >= 3, "expected distinct masks, got {masks:?}");
        assert_eq!(errs.len(), 6, "expected distinct holdout errors");
        for (a, b) in serial.iter().zip(&parallel) {
            assert_eq!(a.mask, b.mask);
            assert_eq!(a.blobs, b.blobs);
            assert_eq!(a.accepted, b.accepted);
            let ha = a.holdout.unwrap();
            let hb = b.holdout.unwrap();
            assert_eq!(
                (ha.0.to_bits(), ha.1.to_bits(), ha.2.to_bits(), ha.3),
                (hb.0.to_bits(), hb.1.to_bits(), hb.2.to_bits(), hb.3)
            );
        }
        Ok(())
    }

    #[test]
    fn cpu_matmul_tiled_matches_naive_across_edge_shapes() {
        for (m, k, n) in [
            (0, 5, 16),
            (1, 1, 1),
            (5, 7, 15),
            (6, 128, 16),
            (7, 129, 17),
            (13, 259, 37),
            (19, 130, 48),
        ] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.1)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.1)
                .collect();
            let init: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32 * 0.25).collect();
            let mut got = init.clone();
            matmul_add(&a, &b, &mut got, m, k, n);
            let mut want = init;
            for r in 0..m {
                for p in 0..k {
                    for c in 0..n {
                        want[r * n + c] += a[r * k + p] * b[p * n + c];
                    }
                }
            }
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < 1e-4,
                    "matmul_add ({m},{k},{n}) got={g} want={w}"
                );
            }

            let bt: Vec<f32> = (0..m * n)
                .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.1)
                .collect();
            let init_tn: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.2).collect();
            let mut got_tn = init_tn.clone();
            matmul_tn_add(&a, &bt, &mut got_tn, m, k, n);
            let mut want_tn = init_tn;
            for p in 0..m {
                for r in 0..k {
                    for c in 0..n {
                        want_tn[r * n + c] += a[p * k + r] * bt[p * n + c];
                    }
                }
            }
            for (g, w) in got_tn.iter().zip(&want_tn) {
                assert!(
                    (g - w).abs() < 1e-4,
                    "matmul_tn_add ({m},{k},{n}) got={g} want={w}"
                );
            }
        }
    }
}
