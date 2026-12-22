//! Two passes, one layer of traces and one expert of weights in memory at a time.
use super::{OwnedTempPath, next_val, parse_layer_spec, paths_refer_to_same_file};
use m3tis_cuda::{
    CudaContext,
    reap_pp::{ExpertInput, ReapPpSolver, RefitOptions},
};
use m3tis_format::{
    ExpertEntry, MAGIC_V4, PackCatalog, PackVersion, SECTOR_BYTES, align_4k,
    reap::{ReapTrace, allocate_ragged_widths_per_expert},
};
use m3tis_models::mistral5::{config::Mistral5Config, validate_mxfp4_geometry};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(super) const USAGE: &str = "\
usage: m3tis reap prune-neurons <in.m3tis> <traces_dir> <out.m3tis> --ratio <0.0..1.0>
       [--widths 256,512,...,<H>] [--min-width <first width>]
       [--max-refit-width 2048] [--alpha 0.5] [--gptq-damp 0.5] [--min-cal-toks 32]
       [--no-gptq] [--delete-only] [--no-rel-norm] [--skip-layers <a,b..c>] [--force]
       Target mean width across traced layers is H*(1-ratio), where H is the uncompacted
       expert width (so already-compacted neurons count toward ratio). --widths must end
       at H. Set --max-refit-width 0 to refit all reduced widths. Untraced and skipped
       layers are copied unchanged.";

#[derive(Default)]
struct Args {
    paths: Vec<PathBuf>,
    ratio: f64,
    widths: Option<Vec<usize>>,
    min: Option<usize>,
    opts: RefitOptions,
    no_rel_norm: bool,
    skip: Option<String>,
    force: bool,
}

impl Args {
    fn parse(args: &[String]) -> Result<Self> {
        let mut a = Self::default();
        let mut ratio = None;
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            let mut value = || next_val(args, &mut i, flag, USAGE);
            match flag {
                "--ratio" => ratio = Some(value()?.parse::<f64>()?),
                "--widths" => {
                    a.widths = Some(
                        value()?
                            .split(',')
                            .map(|s| s.trim().parse())
                            .collect::<std::result::Result<_, _>>()?,
                    )
                }
                "--min-width" => a.min = Some(value()?.parse()?),
                "--max-refit-width" => a.opts.max_refit_width = value()?.parse()?,
                "--min-cal-toks" => a.opts.min_cal_toks = value()?.parse()?,
                "--alpha" => a.opts.alpha = value()?.parse()?,
                "--gptq-damp" => a.opts.gptq_damp = value()?.parse()?,
                "--no-gptq" => a.opts.do_gptq = false,
                "--delete-only" => a.opts.do_chol = false,
                "--no-rel-norm" => a.no_rel_norm = true,
                "--skip-layers" => a.skip = Some(value()?.to_owned()),
                "--force" => a.force = true,
                s if s.starts_with('-') => return Err(format!("unknown flag {s}\n{USAGE}").into()),
                s => a.paths.push(s.into()),
            }
            i += 1;
        }
        if a.paths.len() != 3 || a.paths.iter().any(|p| p.as_os_str().is_empty()) {
            return Err(USAGE.into());
        }
        a.ratio = ratio.ok_or("missing --ratio")?;
        if !(0.0..1.0).contains(&a.ratio) {
            return Err("--ratio must be in [0,1)".into());
        }
        if [a.opts.alpha, a.opts.gptq_damp]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("--alpha and --gptq-damp must be finite and nonnegative".into());
        }
        Ok(a)
    }
    fn widths(&self, h: usize) -> Result<(Vec<usize>, usize)> {
        let widths = self.widths.clone().unwrap_or_else(|| {
            let mut w: Vec<_> = [256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144]
                .into_iter()
                .filter(|&v| v < h)
                .collect();
            if w.is_empty() && h >= 64 {
                w.push((h / 2) / 32 * 32);
            }
            w.push(h);
            w
        });
        if widths.last() != Some(&h)
            || widths.iter().any(|&w| w < 32 || w % 32 != 0)
            || widths.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(
                format!("--widths must be increasing multiples of 32 ending at {h}").into(),
            );
        }
        let min = self.min.unwrap_or(widths[0]);
        if !widths.contains(&min) {
            return Err("--min-width must appear in --widths".into());
        }
        Ok((widths, min))
    }
}

/// Candidate widths for a single expert whose live width is `e_h` (`<= h`, multiple of 32).
/// Starts at `min.min(e_h)` and ends at `e_h` so pre-compacted experts never grow past `e_h`.
fn expert_candidate_widths(widths: &[usize], min: usize, e_h: usize) -> Vec<usize> {
    let mut out: Vec<usize> = widths
        .iter()
        .copied()
        .filter(|&w| w >= min && w < e_h)
        .collect();
    out.push(e_h);
    out
}

struct Layer {
    trace: ReapTrace,
    routes: Vec<Vec<usize>>,
}

impl Layer {
    fn read(dir: &Path, l: usize, experts: usize, shape: (usize, usize)) -> Result<Self> {
        let path = dir.join(format!("layer_{l:02}.bin"));
        let trace = ReapTrace::read(&fs::read(&path)?, l)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if (trace.lat, trace.topk) != shape
            || trace.weights.iter().any(|w| !w.is_finite())
            || trace.latent_in.iter().any(|v| v & 0x7f80 == 0x7f80)
        {
            return Err(
                format!("layer {l} has inconsistent trace geometry or non-finite data").into(),
            );
        }
        let mut routes = vec![vec![]; experts];
        for (i, &tag) in trace.tags.iter().enumerate() {
            if tag >= 0 {
                routes
                    .get_mut(tag as usize)
                    .ok_or_else(|| format!("layer {l} invalid expert {tag}"))?
                    .push(i);
            }
        }
        Ok(Self { trace, routes })
    }

    fn samples(&self, e: usize) -> (Vec<u16>, Vec<f32>) {
        let t = &self.trace;
        let mut x = Vec::with_capacity(self.routes[e].len() * t.lat);
        let mut g = Vec::with_capacity(self.routes[e].len());
        for &i in &self.routes[e] {
            let start = i / t.topk * t.lat;
            x.extend_from_slice(&t.latent_in[start..start + t.lat]);
            g.push(t.weights[i]);
        }
        (x, g)
    }
}

fn components(file: &File, entry: &ExpertEntry) -> Result<[Vec<u8>; 3]> {
    let mut bytes = [vec![], vec![], vec![]];
    for (buf, c) in bytes.iter_mut().zip(entry.components) {
        buf.resize(c.len, 0);
        file.read_exact_at(buf, c.offset)?;
    }
    Ok(bytes)
}

struct Expert {
    n: Vec<u8>,
    s: Vec<u8>,
    w2: Vec<u8>,
    x: Vec<u16>,
    g: Vec<f32>,
}
impl Expert {
    fn new([lo, hi, w2]: [Vec<u8>; 3], samples: (Vec<u16>, Vec<f32>)) -> Self {
        let split = lo.len() / 17 * 16;
        let (ln, ls) = lo.split_at(split);
        let (hn, hs) = hi.split_at(split);
        Self {
            n: [ln, hn].concat(),
            s: [ls, hs].concat(),
            w2,
            x: samples.0,
            g: samples.1,
        }
    }
    fn input(&self, lat: usize, h: usize, clamp_scale: f32) -> ExpertInput<'_> {
        let (w2_nib, w2_sc) = self.w2.split_at(lat * h / 2);
        ExpertInput {
            lat,
            hidden: h,
            w1_nib: &self.n,
            w1_sc: &self.s,
            w2_nib,
            w2_sc,
            x_bf16: &self.x,
            g_f32: &self.g,
            clamp_scale,
        }
    }
    fn gather_w1(&self, lat: usize, rows: &[usize]) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows.len() * (lat / 2 + lat / 32));
        for (src, stride) in [(&self.n, lat / 2), (&self.s, lat / 32)] {
            for &i in rows {
                out.extend_from_slice(&src[i * stride..(i + 1) * stride]);
            }
        }
        out
    }
}

struct PackWriter {
    out: BufWriter<File>,
    offset: u64,
    toc: Vec<u8>,
    max: [usize; 3],
}
impl PackWriter {
    fn new(file: File) -> Result<Self> {
        let mut out = BufWriter::with_capacity(16 << 20, file);
        out.write_all(&[0; SECTOR_BYTES])?;
        Ok(Self {
            out,
            offset: SECTOR_BYTES as u64,
            toc: Vec::new(),
            max: [0; 3],
        })
    }
    fn push(&mut self, entry: &ExpertEntry, blobs: [Vec<u8>; 3]) -> Result<()> {
        let mut rec = [0u8; 64];
        rec[48..52].copy_from_slice(&entry.zipf_rank.to_le_bytes());
        for (p, data) in blobs.iter().enumerate() {
            let stride = align_4k(data.len());
            self.out.write_all(data)?;
            self.out
                .write_all(&[0; SECTOR_BYTES][..stride - data.len()])?;
            rec[8 * p..8 * p + 8].copy_from_slice(&self.offset.to_le_bytes());
            rec[24 + 4 * p..28 + 4 * p].copy_from_slice(&u32::try_from(data.len())?.to_le_bytes());
            rec[36 + 4 * p..40 + 4 * p].copy_from_slice(&u32::try_from(stride)?.to_le_bytes());
            rec[52 + p] = entry.components[p].k2;
            self.max[p] = self.max[p].max(stride);
            self.offset += stride as u64;
        }
        self.toc.extend(rec);
        Ok(())
    }
    fn finish(mut self, cat: &PackCatalog) -> Result<()> {
        self.out.write_all(&self.toc)?;
        self.out.flush()?;
        let mut header = [0u8; 56];
        header[..8].copy_from_slice(MAGIC_V4);
        header[8..12].copy_from_slice(&(cat.layers as u32).to_le_bytes());
        header[12..16].copy_from_slice(&(cat.experts_per_layer as u32).to_le_bytes());
        for (chunk, v) in header[16..].chunks_exact_mut(8).zip(
            [self.offset, self.toc.len() as u64]
                .into_iter()
                .chain(self.max.map(|v| v as u64)),
        ) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        self.out.get_ref().write_all_at(&header, 0)?;
        self.out.get_ref().sync_all()?;
        Ok(())
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if matches!(args.first().map(String::as_str), Some("--help" | "-h")) {
        eprintln!("{USAGE}");
        return Ok(());
    }
    let a = Args::parse(args)?;
    let (src, dir, dst) = (&a.paths[0], &a.paths[1], &a.paths[2]);
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if paths_refer_to_same_file(src, dst) || paths_refer_to_same_file(dir, dst) {
        return Err("output aliases the input pack or traces directory".into());
    }
    if dst.try_exists()? && !a.force {
        return Err("output exists (pass --force to overwrite)".into());
    }
    let cat = PackCatalog::open(src)?;
    if cat.version != PackVersion::V4Mxfp4 || cat.has_pruned() {
        return Err("prune-neurons requires an M3TISPK4 pack without expert tombstones".into());
    }
    let experts = cat.experts_per_layer;
    let skip = a
        .skip
        .as_deref()
        .map(|s| parse_layer_spec(s, cat.layers))
        .transpose()?
        .unwrap_or_default();
    let mut active = vec![];
    for l in 0..cat.layers {
        let path = dir.join(format!("layer_{l:02}.bin"));
        if paths_refer_to_same_file(&path, dst) {
            return Err("output aliases a trace".into());
        }
        if skip.contains(&l) {
            println!("layer {l}: skipped, copying verbatim");
        } else if !path.try_exists()? {
            println!("layer {l}: missing {}, copying verbatim", path.display());
        } else {
            active.push(l);
        }
    }
    let first = *active.first().ok_or("no unskipped layers with traces")?;
    let trace = ReapTrace::read(&fs::read(dir.join(format!("layer_{first:02}.bin")))?, first)?;
    let (lat, topk) = (trace.lat, trace.topk);
    drop(trace);
    if lat % 32 != 0 || topk > experts {
        return Err("invalid Mistral 5 trace dimensions".into());
    }
    let ckpt = src.parent().unwrap_or(Path::new("."));
    let row_bytes = lat / 2 + lat / 32;
    let mut clamp = 16.;
    let h = if ckpt.join("params.json").try_exists()? {
        let cfg = Mistral5Config::from_ckpt_dir(ckpt)?;
        if (
            cfg.expert_latent_dim,
            cfg.num_experts_per_tok,
            cfg.num_experts,
        ) != (lat, topk, experts)
            || cat.layers < cfg.num_moe_layers
        {
            return Err("pack and traces disagree with Mistral 5 params.json".into());
        }
        clamp = cfg.clamp_scale;
        cfg.expert_hidden_dim
    } else {
        eprintln!(
            "[m3tis reap prune-neurons] note: no params.json next to {}, using default clamp_scale={clamp}",
            src.display()
        );
        cat.entries
            .iter()
            .map(|e| 2 * (e.components[0].len / row_bytes))
            .max()
            .unwrap_or(0)
    };
    let validate = |c: &PackCatalog| -> Result<Vec<i32>> {
        if c.layers != cat.layers || c.has_pruned() {
            return Err("unexpected pack layers or tombstones".into());
        }
        validate_mxfp4_geometry(c, lat, h, cat.layers, experts, topk)
    };
    let halves = validate(&cat)?;
    let (widths, min) = a.widths(h)?;
    let active_count = (active.len() * experts) as f64;
    let input_mean: f64 = active
        .iter()
        .flat_map(|&l| &halves[l * experts..(l + 1) * experts])
        .map(|&n| 2 * n as usize)
        .sum::<usize>() as f64
        / active_count;
    let target = h as f64 * (1. - a.ratio);
    if target >= input_mean {
        eprintln!(
            "[m3tis reap prune-neurons] note: target mean {target:.2} (H={h}, ratio={:.3}) >= input pack mean {input_mean:.2}; keeping active experts at their current widths",
            a.ratio
        );
    }
    let solver = ReapPpSolver::new(&CudaContext::new(0)?)?;
    let file = File::open(src)?;
    let mut curves = Vec::new();
    let mut expert_grids = Vec::new();
    let mut scales = Vec::new();
    let mut expected_rows: Option<usize> = None;
    for &l in &active {
        let layer = Layer::read(dir, l, experts, (lat, topk))?;
        let rows = layer.trace.tags.len();
        if let Some(want) = expected_rows {
            if rows != want {
                return Err(format!(
                    "inconsistent trace token count at layer {l}: found {rows} rows, expected {want} (interrupted calibration?)"
                )
                .into());
            }
        } else {
            expected_rows = Some(rows);
        }
        let mut errors = Vec::with_capacity(experts);
        let mut grids = Vec::with_capacity(experts);
        let mut scale = 0.;
        for e in 0..experts {
            let e_h = 2 * halves[l * experts + e] as usize;
            let e_widths = expert_candidate_widths(&widths, min, e_h);
            if layer.routes[e].is_empty() {
                errors.push(vec![0.; e_widths.len()]);
                grids.push(e_widths);
                continue;
            }
            let expert = Expert::new(
                components(&file, &cat.entries[l * experts + e])?,
                layer.samples(e),
            );
            let curve = solver.score_expert_curves(expert.input(lat, e_h, clamp), &e_widths)?;
            scale += curve.y_sq;
            errors.push(curve.err_del);
            grids.push(e_widths);
        }
        println!("layer {l}: scored {experts} experts, y_sq={scale:.6e}");
        curves.push(errors);
        expert_grids.push(grids);
        scales.push(if a.no_rel_norm { 1. } else { scale });
    }
    let chosen = allocate_ragged_widths_per_expert(&curves, &scales, &expert_grids, target)?;
    let mean = chosen.iter().flatten().sum::<usize>() as f64 / active_count;
    println!(
        "REAP++: latent={lat}, H={h}, input mean={input_mean:.2}, output mean={mean:.2} (target {target:.2})"
    );
    let tmp = OwnedTempPath::create_sibling(dst)?;
    let mut out = PackWriter::new(tmp.file.try_clone()?)?;
    let mut planned = Vec::with_capacity(cat.entries.len());
    let mut refits = 0usize;
    for l in 0..cat.layers {
        let row = active.binary_search(&l).ok().map(|i| &chosen[i]);
        let layer = row
            .map(|_| Layer::read(dir, l, experts, (lat, topk)))
            .transpose()?;
        for e in 0..experts {
            let entry = &cat.entries[l * experts + e];
            let blobs = components(&file, entry)?;
            let e_h = 2 * halves[l * experts + e] as usize;
            let k = row.map_or(e_h, |w| w[e]);
            planned.push((k / 2) as i32);
            if let Some(layer) = layer.as_ref().filter(|_| k < e_h) {
                let expert = Expert::new(blobs, layer.samples(e));
                let (keep, mut n, s, refit) =
                    solver.prune_and_refit_expert(expert.input(lat, e_h, clamp), k, &a.opts)?;
                refits += usize::from(refit);
                n.extend(s);
                let (lo, hi) = keep.split_at(k / 2);
                out.push(
                    entry,
                    [expert.gather_w1(lat, lo), expert.gather_w1(lat, hi), n],
                )?;
            } else {
                out.push(entry, blobs)?;
            }
        }
        println!("layer {l}: written");
    }
    out.finish(&cat)?;
    if validate(&PackCatalog::open(tmp.path())?)? != planned {
        return Err("REAP++ output widths disagree with allocation".into());
    }
    tmp.persist(dst, a.force)?;
    println!("REAP++: saved {} ({refits} refits)", dst.display());
    Ok(())
}

#[cfg(test)]
#[path = "../../../m3tis-models/src/mistral5/test_fixture.rs"]
mod test_fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reap_cmd::{prepare_trace_dir, run as reap};
    use m3tis_models::{
        engine::{GenerateRequest, InferenceEngine, LoadOptions},
        glm53::ForwardOpts,
        mistral5::Mistral5Engine,
    };

    #[test]
    fn widths_flags_and_trace_cleanup() -> Result<()> {
        let parse = |flags: &str| {
            Args::parse(
                &format!("a b c {flags}")
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        for flag in [
            "--ratio NaN",
            "--ratio -1",
            "--ratio 1",
            "--ratio 0.5 --alpha inf",
            "--ratio 0.5 --gptq-damp -0.1",
        ] {
            assert!(parse(flag).is_err());
        }
        for widths in [
            "32,65,128",
            "64,32,128",
            "32,64",
            "0,128",
            "64,64,128",
            "32,256,128",
        ] {
            assert!(
                parse(&format!("--ratio 0.5 --widths {widths}"))?
                    .widths(128)
                    .is_err()
            );
        }
        let a = parse(
            "--ratio 0.5 --no-gptq --delete-only --no-rel-norm --max-refit-width 0 --min-cal-toks 7",
        )?;
        assert!(a.no_rel_norm && !a.opts.do_gptq && !a.opts.do_chol);
        assert_eq!((a.opts.min_cal_toks, a.opts.max_refit_width), (7, 0));
        assert_eq!(
            a.widths(4096)?,
            (vec![256, 512, 1024, 1536, 2048, 3072, 4096], 256)
        );
        assert_eq!(
            a.widths(7168)?,
            (
                vec![256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168],
                256
            )
        );
        let flash_w = a.widths(7168)?.0;
        assert_eq!(
            expert_candidate_widths(&flash_w, 256, 1632),
            vec![256, 512, 1024, 1536, 1632]
        );
        assert_eq!(
            expert_candidate_widths(&flash_w, 512, 1632),
            vec![512, 1024, 1536, 1632]
        );
        assert_eq!(
            expert_candidate_widths(&flash_w, 512, 2048),
            vec![512, 1024, 1536, 2048]
        );
        assert_eq!(expert_candidate_widths(&flash_w, 2048, 1632), vec![1632]);
        assert_eq!(expert_candidate_widths(&flash_w, 256, 7168), flash_w);
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let pack = dir.join("experts.m3tis");
        let corpus = dir.join("text");
        let profile = dir.join("out");
        let old = dir.join("layer_07.bin");
        let alias = dir.join("layer_08.bin");
        fs::write(&old, b"old")?;
        fs::write(&pack, b"pack")?;
        fs::write(&corpus, b"text")?;
        let prepare =
            |force| prepare_trace_dir(dir, &pack, std::slice::from_ref(&corpus), &profile, force);
        assert!(prepare(false).is_err());
        for src in [&pack, &corpus] {
            fs::hard_link(src, &alias)?;
            assert!(prepare(true).is_err());
            assert!(old.exists() && alias.exists());
            fs::remove_file(&alias)?;
        }
        assert!(prepare_trace_dir(dir, &pack, &[], &alias, true).is_err());
        prepare(true)?;
        assert!(!old.exists());
        assert_eq!(fs::read(pack)?, b"pack");
        assert_eq!(fs::read(corpus)?, b"text");
        Ok(())
    }

    #[test]
    fn calibrate_prune_neurons_reload_nano_flash() -> Result<()> {
        for flash in [false, true] {
            let tmp = tempfile::tempdir()?;
            let lat = if flash { 1024 } else { 768 };
            let (dir, src) = test_fixture::write_mistral5_fixture(tmp.path(), flash, 8, 2, lat);
            let dir = dir.to_str().unwrap();
            let pack = src.to_str().unwrap();
            let profile = format!("{dir}/profile.bin");
            let out = format!("{dir}/pruned.m3tis");
            let corpus = format!("{dir}/corpus");
            let traces = format!("{dir}/traces");
            fs::write(
                format!("{dir}/tokenizer.json"),
                r#"{"model":{"type":"BPE","vocab":{"a":1,"b":2,"c":3,"d":4},"merges":[]}}"#,
            )?;
            fs::write(&corpus, "abcd".repeat(64))?;
            let invoke =
                |args: &[&str]| reap(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
            invoke(&[
                "calibrate",
                dir,
                pack,
                "--corpus",
                &corpus,
                "--out",
                &profile,
                "--traces-dir",
                &traces,
                "--chunk",
                "96",
                "--ram-gib",
                "0",
                "--vram-gib",
                "0.5",
                "--no-weight-cache",
            ])?;
            let t = ReapTrace::read(&fs::read(format!("{traces}/layer_00.bin"))?, 0)?;
            assert_eq!((t.lat, t.tags.len() / t.topk), (lat, 256));
            assert!(!Path::new(&format!("{traces}/layer_01.bin")).exists());
            invoke(&[
                "prune-neurons",
                pack,
                &traces,
                &out,
                "--ratio",
                "0.50",
                "--widths",
                "64,128,192,256",
                "--min-cal-toks",
                "1",
            ])?;
            let orig = PackCatalog::open(&src)?;
            let pruned = PackCatalog::open(Path::new(&out))?;
            let e = orig.experts_per_layer;
            let widths = validate_mxfp4_geometry(&pruned, t.lat, 256, 2, e, t.topk)?;
            assert_eq!(widths[..e].iter().sum::<i32>() * 2, e as i32 * 128);
            let before = File::open(&src)?;
            let after = File::open(&out)?;
            for key in e..2 * e {
                assert_eq!(
                    components(&before, &orig.entries[key])?,
                    components(&after, &pruned.entries[key])?
                );
            }
            // Every output W1 row and its scale bytes must come from the same source row.
            for key in 0..e {
                let original =
                    Expert::new(components(&before, &orig.entries[key])?, (vec![], vec![]));
                let compact =
                    Expert::new(components(&after, &pruned.entries[key])?, (vec![], vec![]));
                let rows = |expert: &Expert| -> Vec<Vec<u8>> {
                    (0..expert.n.len() / (lat / 2))
                        .map(|i| expert.gather_w1(lat, &[i]))
                        .collect()
                };
                let mut source: std::collections::HashSet<_> =
                    rows(&original).into_iter().collect();
                for row in rows(&compact) {
                    assert!(source.remove(&row));
                }
            }
            let opts = LoadOptions {
                ram_gib: 0.,
                vram_gib: Some(0.5),
                max_ctx: 64,
                prefill_batch: 16,
                ..LoadOptions::default()
            };
            let ctx = CudaContext::new(0)?;
            let mut eng = Mistral5Engine::load(&ctx, Path::new(dir), Path::new(&out), &opts)?;
            let req = GenerateRequest {
                prompt_tokens: &[1, 7, 9, 10, 11, 3, 4, 5],
                max_tokens: 2,
                max_drafts: 0,
                conf_threshold: 0.,
                temperature: 0.,
                top_p: 1.,
                min_p: 0.,
                seed: 1,
                fwd_opts: ForwardOpts::default(),
                vision_spans: &[],
            };
            let result = eng.generate_stream(&req, &mut |_| true)?;
            assert!(!result.generated_tokens.is_empty());
            assert!(invoke(&["prune-neurons", pack, &traces, &out, "--ratio", "0.5"]).is_err());
            assert!(
                invoke(&[
                    "prune-neurons",
                    pack,
                    &traces,
                    pack,
                    "--ratio",
                    "0.5",
                    "--force"
                ])
                .is_err()
            );
            assert!(
                invoke(&[
                    "prune-neurons",
                    pack,
                    &traces,
                    &out,
                    "--ratio",
                    "0.5",
                    "--skip-layers",
                    "0",
                    "--force"
                ])
                .is_err()
            );
            assert_eq!(
                PackCatalog::open(Path::new(&out))?.file_bytes,
                pruned.file_bytes
            );
            drop(eng);
            let saved = fs::read(&out)?;
            let bad_layer = format!("{traces}/layer_01.bin");
            fs::copy(format!("{traces}/layer_00.bin"), &bad_layer)?;
            assert!(
                invoke(&[
                    "prune-neurons",
                    pack,
                    &traces,
                    &out,
                    "--ratio",
                    "0.5",
                    "--force"
                ])
                .is_err()
            );
            assert_eq!(fs::read(&out)?, saved);
            fs::remove_file(bad_layer)?;
            invoke(&[
                "prune-neurons",
                pack,
                &traces,
                &out,
                "--ratio",
                "0.5",
                "--delete-only",
                "--force",
            ])?;
            assert!(
                validate_mxfp4_geometry(
                    &PackCatalog::open(Path::new(&out))?,
                    lat,
                    256,
                    2,
                    e,
                    t.topk
                )?[..e]
                    .iter()
                    .all(|&half| half == 64)
            );
        }
        Ok(())
    }

    #[test]
    fn prune_neurons_accepts_precompacted_nonuniform_pack() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let lat = 1024;
        let (dir, src) = test_fixture::write_mistral5_fixture(tmp.path(), true, 8, 2, lat);
        let dir_s = dir.to_str().unwrap();
        let corpus = format!("{dir_s}/corpus");
        let traces = format!("{dir_s}/traces");
        let profile = format!("{dir_s}/profile.bin");
        fs::write(
            format!("{dir_s}/tokenizer.json"),
            r#"{"model":{"type":"BPE","vocab":{"a":1,"b":2,"c":3,"d":4},"merges":[]}}"#,
        )?;
        fs::write(&corpus, "abcd".repeat(64))?;

        // Build a pre-compacted non-uniform input pack mimicking Flash-422B --prune-dead:
        // mix of %64==32 widths (96, 160), narrow below min_width (64), and full (256),
        // across BOTH the traced layer (0) and the untraced MTP layer (1), with expert 0 compacted!
        let orig = PackCatalog::open(&src)?;
        let e_cnt = orig.experts_per_layer;
        let pre_widths: Vec<usize> = vec![96, 160, 64, 256, 160, 256, 96, 256];
        assert_eq!(pre_widths.len(), e_cnt);
        let pre_path = dir.join("precompacted.m3tis");
        {
            let f = File::open(&src)?;
            let mut pw = PackWriter::new(File::create(&pre_path)?)?;
            for l in 0..orig.layers {
                for (e, &w) in pre_widths.iter().enumerate() {
                    let entry = &orig.entries[l * e_cnt + e];
                    let blobs = components(&f, entry)?;
                    if w == 256 {
                        pw.push(entry, blobs)?;
                    } else {
                        let exp = Expert::new(blobs, (vec![], vec![]));
                        let keep: Vec<usize> = (0..w).collect();
                        let (lo, hi) = keep.split_at(w / 2);
                        // Truncate W2 [lat, 256] row-by-row to [lat, w].
                        let (w2_nib, w2_sc) = exp.w2.split_at(lat * 256 / 2);
                        let mut new_w2 = Vec::with_capacity(lat * w / 2 + lat * w / 32);
                        for r in 0..lat {
                            new_w2.extend_from_slice(&w2_nib[r * 128..r * 128 + w / 2]);
                        }
                        for r in 0..lat {
                            new_w2.extend_from_slice(&w2_sc[r * 8..r * 8 + w / 32]);
                        }
                        pw.push(
                            entry,
                            [exp.gather_w1(lat, lo), exp.gather_w1(lat, hi), new_w2],
                        )?;
                    }
                }
            }
            pw.finish(&orig)?;
        }

        let pre_s = pre_path.to_str().unwrap();
        let out_s = format!("{dir_s}/reap_from_precompacted.m3tis");
        let invoke = |args: &[&str]| reap(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        invoke(&[
            "calibrate",
            dir_s,
            pre_s,
            "--corpus",
            &corpus,
            "--out",
            &profile,
            "--traces-dir",
            &traces,
            "--chunk",
            "96",
            "--ram-gib",
            "0",
            "--vram-gib",
            "0.5",
            "--no-weight-cache",
        ])?;
        // Prune with min-width 96 (above expert 2's width 64!) and target ratio 0.55 (target mean 115.2).
        invoke(&[
            "prune-neurons",
            pre_s,
            &traces,
            &out_s,
            "--ratio",
            "0.55",
            "--widths",
            "96,128,192,256",
            "--min-width",
            "96",
            "--min-cal-toks",
            "1",
        ])?;
        let pruned = PackCatalog::open(Path::new(&out_s))?;
        let out_halves = validate_mxfp4_geometry(&pruned, lat, 256, 2, e_cnt, 2)?;
        // Layer 0: actually pruned down to target budget (<= 922 vs input 1344),
        // every expert width <= input width, and expert 2 (64 < min 96) stays verbatim at 64.
        let out_sum: usize = out_halves[..e_cnt].iter().map(|&h| (h * 2) as usize).sum();
        assert!(
            out_sum <= 922,
            "expected pruned layer 0 sum <= 922 (input 1344), got {out_sum}"
        );
        for (e, &in_w) in pre_widths.iter().enumerate() {
            let out_w = (out_halves[e] * 2) as usize;
            assert!(out_w <= in_w, "expert {e} grew from {in_w} to {out_w}");
            if in_w <= 96 {
                assert_eq!(
                    out_w, in_w,
                    "expert {e} at/below min_width must stay verbatim"
                );
            }
        }
        // Layer 1 (untraced): exact byte-for-byte copy of precompacted widths!
        let before = File::open(&pre_path)?;
        let after = File::open(&out_s)?;
        for (e, &in_w) in pre_widths.iter().enumerate() {
            assert_eq!((out_halves[e_cnt + e] * 2) as usize, in_w);
            assert_eq!(
                components(&before, &PackCatalog::open(&pre_path)?.entries[e_cnt + e])?,
                components(&after, &pruned.entries[e_cnt + e])?
            );
        }
        Ok(())
    }
}
