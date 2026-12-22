//! Two passes, one layer of traces and one expert of weights in memory at a time.
use super::{OwnedTempPath, next_val, parse_layer_spec, paths_refer_to_same_file};
use m3tis_cuda::{
    CudaContext,
    reap_pp::{ExpertInput, ReapPpSolver, RefitOptions},
};
use m3tis_format::{
    ExpertEntry, MAGIC_V4, PackCatalog, PackVersion, SECTOR_BYTES, align_4k,
    reap::{ReapTrace, allocate_ragged_widths},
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
       [--widths 256,512,1024,1536,2048,3072,4096] [--min-width <first width>]
       [--max-refit-width 2048] [--alpha 0.5] [--gptq-damp 0.5] [--min-cal-toks 32]
       [--no-gptq] [--delete-only] [--no-rel-norm] [--skip-layers <a,b..c>] [--force]
       Ratio removes a fraction of neurons across traced layers. Set --max-refit-width 0
       to refit all reduced widths. Untraced and skipped layers are copied unchanged.";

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
            let mut w: Vec<_> = [256, 512, 1024, 1536, 2048, 3072]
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
        return Err(
            "prune-neurons requires an original M3TISPK4 pack without expert tombstones".into(),
        );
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
    let h = 2 * (cat.entries[first * experts].components[0].len / (lat / 2 + lat / 32));
    let validate = |c: &PackCatalog| -> Result<Vec<i32>> {
        if c.layers != cat.layers || c.has_pruned() {
            return Err("unexpected pack layers or tombstones".into());
        }
        validate_mxfp4_geometry(c, lat, h, cat.layers, experts, topk)
    };
    let halves = validate(&cat)?;
    if halves.iter().any(|&n| 2 * n as usize != h) {
        return Err("expected uniform input expert widths".into());
    }
    let ckpt = src.parent().unwrap_or(Path::new("."));
    let mut clamp = 16.;
    if ckpt.join("params.json").try_exists()? {
        let cfg = Mistral5Config::from_ckpt_dir(ckpt)?;
        if (
            cfg.expert_latent_dim,
            cfg.expert_hidden_dim,
            cfg.num_experts_per_tok,
            cfg.num_experts,
        ) != (lat, h, topk, experts)
            || cat.layers < cfg.num_moe_layers
        {
            return Err("pack and traces disagree with Mistral 5 params.json".into());
        }
        clamp = cfg.clamp_scale;
    } else {
        eprintln!(
            "[m3tis reap prune-neurons] note: no params.json next to {}, using default clamp_scale={clamp}",
            src.display()
        );
    }
    let (widths, min) = a.widths(h)?;
    let solver = ReapPpSolver::new(&CudaContext::new(0)?)?;
    let file = File::open(src)?;
    let mut curves = Vec::new();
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
        let mut scale = 0.;
        for e in 0..experts {
            if layer.routes[e].is_empty() {
                errors.push(vec![0.; widths.len()]);
                continue;
            }
            let expert = Expert::new(
                components(&file, &cat.entries[l * experts + e])?,
                layer.samples(e),
            );
            let curve = solver.score_expert_curves(expert.input(lat, h, clamp), &widths)?;
            scale += curve.y_sq;
            errors.push(curve.err_del);
        }
        println!("layer {l}: scored {experts} experts, y_sq={scale:.6e}");
        curves.push(errors);
        scales.push(if a.no_rel_norm { 1. } else { scale });
    }
    let target = h as f64 * (1. - a.ratio);
    let chosen = allocate_ragged_widths(&curves, &scales, &widths, min, target)?;
    let mean = chosen.iter().flatten().sum::<usize>() as f64 / (active.len() * experts) as f64;
    println!("REAP++: latent={lat}, H={h}, mean width={mean:.2} (target {target:.2})");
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
            let k = row.map_or(h, |w| w[e]);
            planned.push((k / 2) as i32);
            if let Some(layer) = layer.as_ref().filter(|_| k < h) {
                let expert = Expert::new(blobs, layer.samples(e));
                let (keep, mut n, s, refit) =
                    solver.prune_and_refit_expert(expert.input(lat, h, clamp), k, &a.opts)?;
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
}
