//! Two passes, one layer of traces and one expert of weights in memory at a time.
mod traces;
use super::{OwnedTempPath, TRACE_TOKENS, next_val, parse_layer_spec, paths_refer_to_same_file};
use m3tis_cuda::{
    CudaContext,
    reap_pp::{
        Decision, DeepseekExpertInput, ErnieExpertInput, ExpertBatch, ExpertInput, PackedExpert,
        ReapPpSolver, RefitOptions, Rows, effective_samples,
    },
};
use m3tis_format::{
    ExpertEntry, MAGIC_V4, MAGIC_V5, PackCatalog, PackVersion, SECTOR_BYTES, align_4k,
    reap::{ReapTrace, allocate_ragged_widths_per_expert},
};
use m3tis_models::{
    deepseek_v4::{DeepseekV4Config, validate_mx_pack_geometry},
    engine::{ModelArch, detect_model_arch},
    ernie55::validate_ernie55_mxfp4_geometry,
    mistral5::{config::Mistral5Config, validate_mxfp4_geometry},
};
use std::{
    collections::BTreeSet,
    error::Error,
    fmt::Write as _,
    fs::{self, File},
    io::{BufWriter, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};
use traces::{Metadata, Sample};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Default)]
pub(super) struct LayerHoldout {
    pub(super) layer: usize,
    err_sq: f64,
    y_sq: f64,
    slice_err_sq: Option<f64>,
    experts_eval: usize,
    tokens_eval: usize,
    expert_rels: Vec<f64>,
}

impl LayerHoldout {
    pub(super) fn add(&mut self, err_sq: f64, y_sq: f64, slice_err_sq: Option<f64>, rows: usize) {
        if rows == 0 {
            return;
        }
        self.err_sq += err_sq;
        self.y_sq += y_sq;
        if let Some(err) = slice_err_sq {
            *self.slice_err_sq.get_or_insert(0.) += err;
        }
        if y_sq > 0. && y_sq.is_finite() && err_sq.is_finite() && err_sq >= 0. {
            self.expert_rels.push((err_sq / y_sq).sqrt());
        }
        self.experts_eval += 1;
        self.tokens_eval += rows;
    }

    fn relative(&self, err: f64) -> Option<f64> {
        (self.y_sq > 0. && self.y_sq.is_finite() && self.err_sq.is_finite() && err.is_finite())
            .then(|| (err / self.y_sq).sqrt())
    }

    fn median_expert_rel(&self) -> Option<f64> {
        if self.expert_rels.is_empty() {
            return None;
        }
        let mut v = self.expert_rels.clone();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        Some(if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        })
    }
}

/// Winsorize per-expert output energies (`y_sq`) before summing a layer's relative-error
/// denominator. A single super-expert spiking 10^4x above peers otherwise shrinks every
/// other expert's normalized score in that layer by 10^4x, starving the whole layer down
/// to minimum width while leaving the super-expert's own uncapped `err_del` unaffected.
fn robust_layer_y_sq(expert_ysq: &[f64]) -> (f64, usize) {
    let mut vals: Vec<f64> = expert_ysq
        .iter()
        .copied()
        .filter(|&v| v > 0. && v.is_finite())
        .collect();
    if vals.is_empty() {
        return (0., 0);
    }
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    let median = if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    };
    let cap = 10.0 * median;
    let mut capped = 0usize;
    let sum = vals
        .iter()
        .map(|&v| {
            if v > cap {
                capped += 1;
                cap
            } else {
                v
            }
        })
        .sum();
    (sum, capped)
}

#[derive(Default)]
pub(super) struct HoldoutSummary {
    layers: Vec<LayerHoldout>,
}

struct RelativeErrors {
    avg: f64,
    heart_band: f64,
    pooled: f64,
    count: usize,
}

impl HoldoutSummary {
    // Both writers stream experts in layer order, even across shard boundaries.
    pub(super) fn layer(&mut self, layer: usize) -> &mut LayerHoldout {
        if self.layers.last().is_none_or(|l| l.layer != layer) {
            self.layers.push(LayerHoldout {
                layer,
                ..Default::default()
            });
        }
        self.layers.last_mut().unwrap()
    }

    pub(super) fn slice_layer(&mut self, layer: usize) -> &mut LayerHoldout {
        let stats = self.layer(layer);
        stats.slice_err_sq.get_or_insert(0.);
        stats
    }

    fn metrics(&self, error: impl Fn(&LayerHoldout) -> Option<f64>) -> Option<RelativeErrors> {
        let mut ratios = Vec::new();
        let (mut sum_err, mut sum_y) = (0., 0.);
        for l in &self.layers {
            if let Some(err) = error(l)
                && let Some(rel) = l.relative(err)
            {
                ratios.push(rel);
                sum_err += err;
                sum_y += l.y_sq;
            }
        }
        let n = ratios.len();
        if n == 0 {
            return None;
        }
        let mean = |a: &[f64]| a.iter().sum::<f64>() / a.len() as f64;
        Some(RelativeErrors {
            avg: mean(&ratios),
            heart_band: mean(&ratios[n / 4..n - n / 4]),
            pooled: (sum_err / sum_y).sqrt(),
            count: n,
        })
    }

    pub(super) fn report(&self, label: &str) -> String {
        let mut out = String::new();
        let number = |v: Option<f64>| v.map_or_else(|| "n/a".into(), |x| format!("{x:.6}"));
        for l in &self.layers {
            write!(
                out,
                "layer {}: experts_eval={} tokens_eval={} rel_chol={}",
                l.layer,
                l.experts_eval,
                l.tokens_eval,
                number(l.relative(l.err_sq))
            )
            .unwrap();
            if let Some(err) = l.slice_err_sq {
                write!(out, " rel_slice={}", number(l.relative(err))).unwrap();
            }
            if let Some(med) = l.median_expert_rel() {
                write!(out, " med_exp_rel={med:.6}").unwrap();
            }
            out.push('\n');
        }
        let chol = self.metrics(|l| Some(l.err_sq));
        let med_rels: Vec<f64> = self
            .layers
            .iter()
            .filter_map(LayerHoldout::median_expert_rel)
            .collect();
        let avg_med =
            (!med_rels.is_empty()).then(|| med_rels.iter().sum::<f64>() / med_rels.len() as f64);
        write!(
            out,
            "{label}: layers={} avg_rel_chol={} heart_band={} pooled={}",
            chol.as_ref().map_or(0, |m| m.count),
            number(chol.as_ref().map(|m| m.avg)),
            number(chol.as_ref().map(|m| m.heart_band)),
            number(chol.map(|m| m.pooled))
        )
        .unwrap();
        if let Some(m) = avg_med {
            write!(out, " avg_med_exp_rel={m:.6}").unwrap();
        }
        if self.layers.iter().any(|l| l.slice_err_sq.is_some()) {
            let slice = self.metrics(|l| l.slice_err_sq);
            write!(
                out,
                " avg_rel_slice={} heart_band_slice={} pooled_slice={}",
                number(slice.as_ref().map(|m| m.avg)),
                number(slice.as_ref().map(|m| m.heart_band)),
                number(slice.map(|m| m.pooled))
            )
            .unwrap();
        }
        out
    }
}

pub(super) const USAGE: &str = "\
usage: m3tis reap prune-neurons <in.m3tis> <traces_dir> <out.m3tis> --ratio <0.0..1.0> [--eval-holdout]
       m3tis reap prune-neurons <in.m3tis> <traces_dir> --ratio <0.0..1.0> --eval-holdout-only
       [--arch mistral5|ernie55|deepseek_v4] [--out-format auto|mxfp4|mxfp8]
       [--widths 256,512,...,<H>] [--min-width <first width>]
       [--max-refit-width 0] [--alpha auto|<f>] [--gptq-damp 0.03] [--min-cal-toks 32]
       [--min-unobserved-width <W>] [--no-post-norm-weight] [--token-weights | --no-token-weights]
       [--control-weight <f>] [--control-window <N>] [--control-ids <csv>] [--tokens-file <path>]
       [--no-gptq] [--delete-only] [--no-rel-norm] [--skip-layers <a,b..c>] [--force]
       Holdout requires --episodes traces with val records (or legacy v1 traces without
       splits.u8, which use alternating routes). It allocates and fits on train episodes, then
       scores validation episodes without training weights. --eval-holdout-only writes no pack.
       --control-weight defaults to 1.0. Higher values give control tokens more weight in
       scoring and refitting and require <traces_dir>/tokens.u32 or --tokens-file.
       --control-window ramps the weight up over the N tokens before each control token.
       It defaults to 0 and requires --control-weight above 1 when enabled.
       --control-ids overrides the Mistral 5 Tekken defaults or the special and control
       tokens in tokenizer.json with a comma-separated list of unsigned 32-bit IDs.
       Target mean width across traced layers is H*(1-ratio), where H is the uncompacted
       expert width (so already-compacted neurons count toward ratio). --widths must end
       at H. Set --max-refit-width 0 to refit all reduced widths. Untraced auxiliary and skipped
       layers keep their widths. Auto keeps the input format. DeepSeek-V4/V4.1/INTELLECT-4
       can requantize all layers from MXFP8 to MXFP4 (lossy). DeepSeek requires a sibling
       config.json. Mistral 5 and ERNIE-5.5 use MXFP4.";

#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum Holdout {
    #[default]
    Off,
    WithPack,
    Only,
}

#[derive(Default)]
struct Args {
    paths: Vec<PathBuf>,
    arch: Option<ModelArch>,
    out_format: Option<PackVersion>,
    ratio: f64,
    widths: Option<Vec<usize>>,
    min: Option<usize>,
    opts: RefitOptions,
    control_weight: f64,
    control_window: usize,
    control_ids: Option<BTreeSet<u32>>,
    tokens_file: Option<PathBuf>,
    no_rel_norm: bool,
    no_post_norm_weight: bool,
    token_weights: Option<bool>,
    min_unobserved: Option<usize>,
    skip: Option<String>,
    force: bool,
    holdout: Holdout,
}

impl Args {
    fn parse(args: &[String]) -> Result<Self> {
        let mut a = Self {
            control_weight: 1.0,
            ..Self::default()
        };
        let mut ratio = None;
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            let mut value = || next_val(args, &mut i, flag, USAGE);
            match flag {
                "--arch" => {
                    a.arch = Some(match value()? {
                        "mistral5" => ModelArch::Mistral5,
                        "ernie55" => ModelArch::Ernie55,
                        "deepseek_v4" => ModelArch::DeepseekV4,
                        _ => return Err("--arch must be mistral5, ernie55 or deepseek_v4".into()),
                    })
                }
                "--out-format" => {
                    a.out_format = match value()? {
                        "auto" => None,
                        "mxfp4" => Some(PackVersion::V4Mxfp4),
                        "mxfp8" => Some(PackVersion::V5Mxfp8),
                        _ => return Err("--out-format must be auto, mxfp4 or mxfp8".into()),
                    }
                }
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
                "--alpha" => {
                    a.opts.alpha = match value()? {
                        "auto" => None,
                        v => Some(v.parse()?),
                    }
                }
                "--gptq-damp" => a.opts.gptq_damp = value()?.parse()?,
                "--control-weight" => a.control_weight = parse_control_weight(value()?)?,
                "--control-window" => a.control_window = value()?.parse()?,
                "--control-ids" => a.control_ids = Some(parse_control_ids(value()?)?),
                "--tokens-file" => a.tokens_file = Some(parse_tokens_file(value()?)?),
                "--no-gptq" => a.opts.do_gptq = false,
                "--delete-only" => a.opts.do_chol = false,
                "--no-rel-norm" => a.no_rel_norm = true,
                "--no-post-norm-weight" => a.no_post_norm_weight = true,
                "--min-unobserved-width" => a.min_unobserved = Some(value()?.parse()?),
                "--token-weights" | "--no-token-weights" => {
                    let enabled = flag == "--token-weights";
                    if a.token_weights
                        .replace(enabled)
                        .is_some_and(|v| v != enabled)
                    {
                        return Err("conflicting token weight flags".into());
                    }
                }
                "--skip-layers" => a.skip = Some(value()?.to_owned()),
                "--eval-holdout" | "--eval-holdout-only" => {
                    let mode = if flag == "--eval-holdout" {
                        Holdout::WithPack
                    } else {
                        Holdout::Only
                    };
                    if a.holdout != Holdout::Off && a.holdout != mode {
                        return Err("choose either --eval-holdout or --eval-holdout-only".into());
                    }
                    a.holdout = mode;
                }
                "--force" => a.force = true,
                s if s.starts_with('-') => return Err(format!("unknown flag {s}\n{USAGE}").into()),
                s => a.paths.push(s.into()),
            }
            i += 1;
        }
        if a.holdout == Holdout::Only && (a.force || a.paths.len() > 2) {
            return Err("--eval-holdout-only takes no output path or --force".into());
        }
        let required = if a.holdout == Holdout::Only { 2 } else { 3 };
        if a.paths.len() != required || a.paths.iter().any(|p| p.as_os_str().is_empty()) {
            return Err(USAGE.into());
        }
        a.ratio = ratio.ok_or("missing --ratio")?;
        if !(0.0..1.0).contains(&a.ratio) {
            return Err("--ratio must be in [0,1)".into());
        }
        if [
            a.opts.alpha.unwrap_or_default(),
            a.opts.gptq_damp,
            a.opts.min_cal_toks,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(
                "--alpha, --gptq-damp and --min-cal-toks must be finite and nonnegative".into(),
            );
        }
        if a.control_weight == 1.0 && a.control_window > 0 {
            return Err("--control-window > 0 requires --control-weight > 1.0".into());
        }
        if a.control_weight == 1.0 && (a.control_ids.is_some() || a.tokens_file.is_some()) {
            return Err("--control-ids and --tokens-file require --control-weight > 1.0".into());
        }
        Ok(a)
    }
    fn architecture(&self, ckpt: &Path) -> Result<ModelArch> {
        if let Some(arch) = self.arch {
            return Ok(arch);
        }
        if !ckpt.join("config.json").try_exists()? {
            return Ok(ModelArch::Mistral5);
        }
        match detect_model_arch(ckpt)? {
            arch @ (ModelArch::Mistral5 | ModelArch::Ernie55 | ModelArch::DeepseekV4) => Ok(arch),
            _ => Err(
                "prune-neurons supports only Mistral 5, ERNIE-5.5 and DeepSeek-V4/V4.1/INTELLECT-4"
                    .into(),
            ),
        }
    }

    fn gate_scales(&self, ckpt: &Path, arch: ModelArch) -> Result<Option<Vec<f32>>> {
        if self.control_weight == 1.0 {
            return Ok(None);
        }
        let default_path = self.paths[1].join(TRACE_TOKENS);
        let path = self.tokens_file.as_ref().unwrap_or(&default_path);
        if self
            .paths
            .get(2)
            .is_some_and(|dst| paths_refer_to_same_file(path, dst))
        {
            return Err("output aliases the control-token file".into());
        }
        load_gate_scales(
            path,
            &self.paths[1],
            self.control_weight,
            self.control_window,
            self.control_ids.as_ref(),
            || default_control_ids(ckpt, arch),
        )
        .map(Some)
    }

    fn output_version(&self, arch: ModelArch, input: PackVersion) -> Result<PackVersion> {
        match input {
            PackVersion::V4Mxfp4 => {
                if self.out_format == Some(PackVersion::V5Mxfp8) {
                    return Err("cannot upcast an M3TISPK4 MXFP4 pack to MXFP8".into());
                }
            }
            PackVersion::V5Mxfp8 if arch == ModelArch::DeepseekV4 => {}
            _ => return Err("prune-neurons requires M3TISPK4 or, for DeepSeek, M3TISPK5".into()),
        }
        Ok(self.out_format.unwrap_or(input))
    }

    fn widths(&self, h: usize, align: usize) -> Result<(Vec<usize>, usize)> {
        let widths = self.widths.clone().unwrap_or_else(|| {
            let mut w: Vec<_> = [256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144]
                .into_iter()
                .filter(|&v| v < h && v % align == 0)
                .collect();
            if w.is_empty() && h >= 2 * align {
                w.push((h / 2) / align * align);
            }
            w.push(h);
            w
        });
        if widths.last() != Some(&h)
            || widths.iter().any(|&w| w < align || w % align != 0)
            || widths.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(
                format!("--widths must be increasing multiples of {align} ending at {h}").into(),
            );
        }
        let min = self.min.unwrap_or(widths[0]);
        if !widths.contains(&min) {
            return Err("--min-width must appear in --widths".into());
        }
        Ok((widths, min))
    }
}

pub(super) fn parse_control_weight(value: &str) -> Result<f64> {
    let weight: f64 = value.parse()?;
    if !weight.is_finite() || weight < 1.0 {
        return Err("--control-weight must be finite and >= 1.0".into());
    }
    Ok(weight)
}

pub(super) fn parse_control_ids(value: &str) -> Result<BTreeSet<u32>> {
    value
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| "--control-ids requires comma-separated u32 token IDs".into())
}

pub(super) fn parse_tokens_file(path: &str) -> Result<PathBuf> {
    if path.is_empty() || path.starts_with("--") {
        return Err("--tokens-file requires a path".into());
    }
    Ok(path.into())
}

pub(super) fn load_gate_scales(
    path: &Path,
    traces: &Path,
    control_weight: f64,
    control_window: usize,
    control_ids: Option<&BTreeSet<u32>>,
    default_ids: impl FnOnce() -> Result<BTreeSet<u32>>,
) -> Result<Vec<f32>> {
    let bytes = fs::read(path).map_err(|e| {
        format!(
            "cannot read {}: {e}. Rerun reap calibrate --traces-dir or pass --tokens-file",
            path.display()
        )
    })?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: expected little-endian u32 token IDs, got {} bytes (not a multiple of 4)",
            path.display(),
            bytes.len()
        )
        .into());
    }
    let defaults;
    let ids = match control_ids {
        Some(ids) => ids,
        None => {
            defaults = default_ids()?;
            &defaults
        }
    };
    // Each gate scales both Z and Y, so sqrt(c) gives weight c in both quadratic objectives.
    let scale = control_weight.sqrt() as f32;
    if !scale.is_finite() {
        return Err("--control-weight is too large for f32 gate scaling".into());
    }
    let mut matched = 0usize;
    let mut windowed = 0usize;
    let mut scales = vec![1.0; bytes.len() / 4];
    // The nearest following control gives the maximum ramp weight, even in overlapping windows.
    let mut remaining = 0usize;
    let episodes = traces::words(&traces.join("episodes.u32"))?;
    if episodes.as_ref().is_some_and(|v| v.len() != scales.len()) {
        return Err("episode and control-token counts differ".into());
    }
    for (i, (gate, chunk)) in scales
        .iter_mut()
        .zip(bytes.chunks_exact(4))
        .enumerate()
        .rev()
    {
        if episodes
            .as_ref()
            .is_some_and(|ids| ids.get(i + 1) != Some(&ids[i]))
        {
            remaining = 0;
        }
        let token = u32::from_le_bytes(chunk.try_into().unwrap());
        if ids.contains(&token) {
            matched += 1;
            *gate = scale;
            remaining = control_window;
        } else if remaining > 0 {
            let weight =
                1.0 + (control_weight - 1.0) * remaining as f64 / (control_window as f64 + 1.0);
            *gate = weight.sqrt() as f32;
            remaining -= 1;
        } else {
            continue;
        }
        windowed += 1;
    }
    let ids = ids.iter().map(|&id| id as usize).collect::<Vec<_>>();
    println!(
        "REAP++: control-token upweighting {}x on {matched}/{} tokens (ids: {})",
        control_weight,
        scales.len(),
        super::format_layer_ranges(&ids)
    );
    if control_window > 0 {
        println!(
            "REAP++: {matched} control tokens, {windowed} total windowed tokens (window {control_window}, including controls)"
        );
    }
    if matched == 0 {
        eprintln!(
            "REAP++: warning: --control-weight {} matched 0/{} tokens (check --control-ids / --tokens-file)",
            control_weight,
            scales.len()
        );
    }
    Ok(scales)
}

fn default_control_ids(ckpt: &Path, arch: ModelArch) -> Result<BTreeSet<u32>> {
    if arch == ModelArch::Mistral5 {
        use m3tis_models::mistral5::config as tekken;
        // Tekken v15 chat, tool, prompt and reasoning control tokens (verified against tekken.json):
        // 1=<s>, 2=</s>, 3=[INST], 4=[/INST], 5=[AVAILABLE_TOOLS], 6=[/AVAILABLE_TOOLS],
        // 7=[TOOL_RESULTS], 8=[/TOOL_RESULTS], 9=[TOOL_CALLS], 17=[SYSTEM_PROMPT],
        // 18=[/SYSTEM_PROMPT], 19=[TOOL_CONTENT], 32=[ARGS], 33=[CALL_ID],
        // 34=[THINK], 35=[/THINK], 36=[MODEL_SETTINGS], 37=[/MODEL_SETTINGS].
        return Ok([
            tekken::BOS_TOKEN_ID as u32,
            tekken::EOS_TOKEN_ID as u32,
            3,
            4,
            5,
            6,
            7,
            8,
            tekken::TOOL_CALLS_ID as u32,
            17,
            18,
            19,
            tekken::ARGS_ID as u32,
            tekken::CALL_ID_TOKEN as u32,
            tekken::THINK_OPEN_ID as u32,
            tekken::THINK_CLOSE_ID as u32,
            36,
            37,
        ]
        .into());
    }

    tokenizer_control_ids(ckpt)
}

pub(super) fn tokenizer_control_ids(ckpt: &Path) -> Result<BTreeSet<u32>> {
    #[derive(serde::Deserialize)]
    struct Tokenizer {
        added_tokens: Vec<AddedToken>,
    }
    #[derive(serde::Deserialize)]
    struct AddedToken {
        id: u32,
    }
    let path = ckpt.join("tokenizer.json");
    let bytes = fs::read(&path)
        .map_err(|e| format!("cannot read {}: {e}. Pass --control-ids", path.display()))?;
    let tokenizer: Tokenizer = serde_json::from_slice(&bytes)
        .map_err(|e| format!("cannot parse {}: {e}. Pass --control-ids", path.display()))?;
    let ids: BTreeSet<u32> = tokenizer.added_tokens.into_iter().map(|t| t.id).collect();
    if ids.is_empty() {
        return Err(format!("no control IDs in {}. Pass --control-ids", path.display()).into());
    }
    Ok(ids)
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

pub(super) fn read_trace(dir: &Path, l: usize, g_scale: Option<&[f32]>) -> Result<ReapTrace> {
    let path = dir.join(format!("layer_{l:02}.bin"));
    let trace = ReapTrace::read(
        &fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?,
        l,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let rows = trace.tags.len() / trace.topk;
    if let Some(scales) = g_scale
        && scales.len() != rows
    {
        return Err(format!(
            "layer {l} has {rows} trace rows but the token file has {} IDs. Use the matching \
             --tokens-file or rerun reap calibrate --traces-dir",
            scales.len()
        )
        .into());
    }
    Ok(trace)
}

struct Layer<'a> {
    trace: ReapTrace,
    routes: Vec<Vec<usize>>,
    g_scale: Option<&'a [f32]>,
    metadata: Option<&'a Metadata>,
    inv_norm: Option<&'a [f32]>,
    train_post_norm: bool,
}

impl<'a> Layer<'a> {
    fn read(
        dir: &Path,
        l: usize,
        experts: usize,
        shape: (usize, usize),
        g_scale: Option<&'a [f32]>,
    ) -> Result<Self> {
        let trace = read_trace(dir, l, g_scale)?;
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
        Ok(Self {
            trace,
            routes,
            g_scale,
            metadata: None,
            inv_norm: None,
            train_post_norm: true,
        })
    }

    fn count_hits(&self, counts: &mut [u64]) {
        for (count, routes) in counts.iter_mut().zip(&self.routes) {
            *count = routes
                .iter()
                .enumerate()
                .filter(|&(i, &r)| {
                    !self
                        .metadata
                        .is_some_and(|m| m.validation(i, r / self.trace.topk))
                })
                .count() as u64;
        }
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
}

fn gather_rows(
    data: &[u8],
    scales: &[u8],
    code_stride: usize,
    lat: usize,
    rows: &[usize],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * (code_stride + lat / 32));
    for (src, stride) in [(data, code_stride), (scales, lat / 32)] {
        for &i in rows {
            out.extend_from_slice(&src[i * stride..(i + 1) * stride]);
        }
    }
    out
}

enum Family {
    Mistral { h: usize, clamp: f32 },
    Ernie,
    Deepseek(Box<DeepseekV4Config>),
}

impl Family {
    fn load(
        arch: ModelArch,
        ckpt: &Path,
        src: &Path,
        cat: &PackCatalog,
        lat: usize,
        topk: usize,
    ) -> Result<Self> {
        let experts = cat.experts_per_layer;
        match arch {
            ModelArch::Ernie55 => {
                if (lat, topk) != (2048, 10) {
                    return Err("ERNIE-5.5 traces require latent=2048 and top_k=10".into());
                }
                Ok(Self::Ernie)
            }
            ModelArch::DeepseekV4 => {
                let raw = fs::read(ckpt.join("config.json"))
                    .map_err(|e| format!("DeepSeek requires config.json next to the pack: {e}"))?;
                let cfg = DeepseekV4Config::parse(&raw)?;
                if (lat, topk) != (cfg.h, cfg.topk) {
                    return Err("traces disagree with DeepSeek config.json".into());
                }
                Ok(Self::Deepseek(Box::new(cfg)))
            }
            ModelArch::Mistral5 => {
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
                Ok(Self::Mistral { h, clamp })
            }
            _ => Err("unsupported REAP++ architecture".into()),
        }
    }
    fn width_and_alignment(&self) -> (usize, usize) {
        match self {
            Self::Mistral { h, .. } => (*h, 32),
            Self::Ernie => (2048, 32),
            Self::Deepseek(cfg) => (cfg.inter, cfg.block[1].max(32)),
        }
    }

    // Keep native gate/up projections in their original buffers. Only Mistral
    // needs two halves joined into a single input matrix.
    fn with_input<T>(
        &self,
        blobs: [Vec<u8>; 3],
        samples: (Vec<u16>, Vec<f32>),
        lat: usize,
        h: usize,
        mx8: bool,
        run: impl FnOnce(Input<'_>) -> Result<T>,
    ) -> Result<T> {
        if let Self::Mistral { clamp, .. } = self {
            let expert = Expert::new(blobs, samples);
            return run(Input::Mistral(expert.input(lat, h, *clamp)));
        }
        let bytes = if mx8 { lat * h } else { lat * h / 2 };
        let [(gate, gs), (up, us), (down, ds)] = blobs.each_ref().map(|b| b.split_at(bytes));
        let (x, g) = samples;
        if let Self::Deepseek(cfg) = self {
            run(Input::Deepseek(DeepseekExpertInput {
                h: lat,
                inter: h,
                in_mxfp8: mx8,
                w_gate_data: gate,
                w_gate_sc: gs,
                w_up_data: up,
                w_up_sc: us,
                w_down_data: down,
                w_down_sc: ds,
                x_bf16: &x,
                g_f32: &g,
                limit: cfg.limit,
            }))
        } else {
            run(Input::Ernie(ErnieExpertInput {
                lat,
                inter: h,
                w_gate_nib: gate,
                w_gate_sc: gs,
                w_up_nib: up,
                w_up_sc: us,
                w_down_nib: down,
                w_down_sc: ds,
                x_bf16: &x,
                g_f32: &g,
                beta: 4.,
                linear_beta: 25.,
            }))
        }
    }
}

#[derive(Clone, Copy)]
enum Input<'a> {
    Mistral(ExpertInput<'a>),
    Ernie(ErnieExpertInput<'a>),
    Deepseek(DeepseekExpertInput<'a>),
}

impl<'a> Input<'a> {
    fn batch(self) -> ExpertBatch<'a> {
        match self {
            Self::Mistral(x) => ExpertBatch::Mistral(x),
            Self::Ernie(x) => ExpertBatch::Ernie(x),
            Self::Deepseek(x) => ExpertBatch::Deepseek(x),
        }
    }

    #[cfg(test)]
    fn evaluate(
        self,
        solver: &ReapPpSolver,
        k: usize,
        out_mx8: bool,
        opts: &RefitOptions,
    ) -> Result<m3tis_cuda::reap_pp::ExpertHoldoutResult> {
        match self {
            Self::Mistral(x) => solver.eval_holdout_expert(x, k, opts),
            Self::Ernie(x) => solver.eval_holdout_ernie_expert(x, k, opts),
            Self::Deepseek(x) => solver.eval_holdout_deepseek_expert(x, k, out_mx8, opts),
        }
    }

    fn assemble(
        self,
        solver: &ReapPpSolver,
        packed: PackedExpert,
        out_mx8: bool,
    ) -> Result<[Vec<u8>; 3]> {
        let PackedExpert {
            keep,
            data: mut down,
            scales,
            ..
        } = packed;
        let k = keep.len();
        let (first, second) = match self {
            Self::Mistral(x) => {
                let (lo, hi) = keep.split_at(k / 2);
                let gather = |ids: &[usize]| gather_rows(x.w1_nib, x.w1_sc, x.lat / 2, x.lat, ids);
                (gather(lo), gather(hi))
            }
            Self::Ernie(x) => {
                let gather = |data, sc| gather_rows(data, sc, x.lat / 2, x.lat, &keep);
                (
                    gather(x.w_gate_nib, x.w_gate_sc),
                    gather(x.w_up_nib, x.w_up_sc),
                )
            }
            Self::Deepseek(x) => {
                let gather = |data, sc| -> Result<Vec<u8>> {
                    if x.in_mxfp8 && !out_mx8 {
                        solver.requant_mxfp8_rows_to_mxfp4(data, sc, &keep, x.h)
                    } else {
                        Ok(gather_rows(
                            data,
                            sc,
                            if out_mx8 { x.h } else { x.h / 2 },
                            x.h,
                            &keep,
                        ))
                    }
                };
                (
                    gather(x.w_gate_data, x.w_gate_sc)?,
                    gather(x.w_up_data, x.w_up_sc)?,
                )
            }
        };
        down.extend(scales);
        Ok([first, second, down])
    }
}

#[derive(Default)]
struct Decisions {
    accepted: usize,
    better: usize,
    norm: usize,
    low: usize,
    cap: usize,
    disabled: usize,
    retries: usize,
}

impl Decisions {
    fn add(&mut self, expert: &PackedExpert) {
        self.retries += expert.fp64_retries;
        match expert.decision {
            Decision::Accepted => self.accepted += 1,
            Decision::SliceBetter => self.better += 1,
            Decision::NormGuard => self.norm += 1,
            Decision::LowNeff => self.low += 1,
            Decision::WidthCap => self.cap += 1,
            Decision::Disabled => self.disabled += 1,
            Decision::Unchanged => (),
        }
    }

    fn report(&self, label: &str) {
        println!(
            "REAP++ {label}: accepted_refits={} fallbacks={} fallback_slice_better={} fallback_norm_guard={} fallback_low_neff={} fallback_width_cap={} disabled={} fp64_retries={}",
            self.accepted,
            self.better + self.norm + self.low + self.cap + self.disabled,
            self.better,
            self.norm,
            self.low,
            self.cap,
            self.disabled,
            self.retries
        );
    }
}

struct PackWriter {
    out: BufWriter<File>,
    offset: u64,
    toc: Vec<u8>,
    disk_bytes: Vec<usize>,
    max: [usize; 3],
    version: PackVersion,
}
impl PackWriter {
    fn new(file: File, version: PackVersion) -> Result<Self> {
        let mut out = BufWriter::with_capacity(16 << 20, file);
        out.write_all(&[0; SECTOR_BYTES])?;
        Ok(Self {
            out,
            offset: SECTOR_BYTES as u64,
            toc: Vec::new(),
            disk_bytes: Vec::new(),
            max: [0; 3],
            version,
        })
    }
    fn push(&mut self, zipf_rank: u32, blobs: [Vec<u8>; 3]) -> Result<()> {
        let start = self.offset;
        let mut rec = [0u8; 64];
        rec[48..52].copy_from_slice(&zipf_rank.to_le_bytes());
        for (p, data) in blobs.iter().enumerate() {
            let stride = align_4k(data.len());
            self.out.write_all(data)?;
            self.out
                .write_all(&[0; SECTOR_BYTES][..stride - data.len()])?;
            rec[8 * p..8 * p + 8].copy_from_slice(&self.offset.to_le_bytes());
            rec[24 + 4 * p..28 + 4 * p].copy_from_slice(&u32::try_from(data.len())?.to_le_bytes());
            rec[36 + 4 * p..40 + 4 * p].copy_from_slice(&u32::try_from(stride)?.to_le_bytes());
            rec[52 + p] = if self.version == PackVersion::V5Mxfp8 {
                16
            } else {
                8
            };
            self.max[p] = self.max[p].max(stride);
            self.offset += stride as u64;
        }
        self.disk_bytes.push((self.offset - start) as usize);
        self.toc.extend(rec);
        Ok(())
    }
    // Pass 2 determines the actual aligned output sizes, including conversions.
    fn rank_by_hits(&mut self, counts: &[u64], trunk: usize) -> Result<()> {
        if counts.len() != self.disk_bytes.len() {
            return Err("trace hit counts do not cover the output pack".into());
        }
        // Reassign only the original trunk rank slots. The auxiliary experts
        // retain their exact ranks, including any interleaved hot MTP slots.
        let counts = &counts[..trunk];
        if counts.iter().any(|&n| n > 0) {
            let mut slots: Vec<_> = self
                .toc
                .chunks_exact(64)
                .take(trunk)
                .map(|r| u32::from_le_bytes(r[48..52].try_into().unwrap()))
                .collect();
            slots.sort_unstable();
            let ranks =
                super::hit_ranks(counts.iter().copied().zip(self.disk_bytes.iter().copied()))?;
            for (rec, rank) in self.toc.chunks_exact_mut(64).zip(ranks) {
                rec[48..52].copy_from_slice(&slots[rank as usize].to_le_bytes());
            }
        }
        Ok(())
    }
    fn finish(mut self, layers: usize, experts: usize) -> Result<()> {
        self.out.write_all(&self.toc)?;
        self.out.flush()?;
        let mut header = [0u8; 56];
        header[..8].copy_from_slice(match self.version {
            PackVersion::V4Mxfp4 => MAGIC_V4,
            PackVersion::V5Mxfp8 => MAGIC_V5,
            _ => return Err("expected native MX pack version".into()),
        });
        header[8..12].copy_from_slice(&u32::try_from(layers)?.to_le_bytes());
        header[12..16].copy_from_slice(&u32::try_from(experts)?.to_le_bytes());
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

pub(super) fn trunk_layers(arch: ModelArch, ckpt: &Path, layers: usize) -> Result<usize> {
    let trunk = match arch {
        ModelArch::Mistral5 if ckpt.join("params.json").try_exists()? => {
            Mistral5Config::from_ckpt_dir(ckpt)?.num_moe_layers
        }
        ModelArch::DeepseekV4 => {
            DeepseekV4Config::parse(&fs::read(ckpt.join("config.json"))?)?.layers
        }
        // 43 transformer layers, one dense prefix, then optional DSpark layers.
        ModelArch::Ernie55 => 42,
        _ => layers,
    };
    if trunk > layers {
        return Err("pack is missing trunk layers".into());
    }
    Ok(trunk)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if matches!(args.first().map(String::as_str), Some("--help" | "-h")) {
        eprintln!("{USAGE}");
        return Ok(());
    }
    let a = Args::parse(args)?;
    let (src, dir, dst) = (&a.paths[0], &a.paths[1], a.paths.get(2));
    if let Some(dst) = dst {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if paths_refer_to_same_file(src, dst) || paths_refer_to_same_file(dir, dst) {
            return Err("output aliases the input pack or traces directory".into());
        }
        if dst.try_exists()? && !a.force {
            return Err("output exists (pass --force to overwrite)".into());
        }
    }
    let cat = PackCatalog::open(src)?;
    if cat.has_pruned() {
        return Err("prune-neurons requires a pack without expert tombstones".into());
    }
    let ckpt = src.parent().unwrap_or(Path::new("."));
    let arch = a.architecture(ckpt)?;
    let version = a.output_version(arch, cat.version)?;
    let in_mx8 = cat.version == PackVersion::V5Mxfp8;
    let out_mx8 = version == PackVersion::V5Mxfp8;
    let converting = version != cat.version;
    let experts = cat.experts_per_layer;
    let skip = a
        .skip
        .as_deref()
        .map(|s| parse_layer_spec(s, cat.layers))
        .transpose()?
        .unwrap_or_default();
    for name in super::episodes::SIDECARS.into_iter().chain([TRACE_TOKENS]) {
        if dst.is_some_and(|dst| paths_refer_to_same_file(&dir.join(name), dst)) {
            return Err("output aliases trace metadata".into());
        }
    }
    let trunk = trunk_layers(arch, ckpt, cat.layers)?;
    let active = traces::active_layers(dir, dst.map(PathBuf::as_path), cat.layers, trunk, &skip)?;
    let trace = read_trace(dir, active[0], None)?;
    let (lat, topk) = (trace.lat, trace.topk);
    let total_rows = trace.tags.len() / topk;
    drop(trace);
    let metadata = Metadata::load(&a, ckpt, arch, total_rows)?;
    let read_layer = |l| -> Result<Layer<'_>> {
        let mut layer = Layer::read(dir, l, experts, (lat, topk), metadata.scales.as_deref())?;
        if layer.trace.tags.len() / topk != total_rows {
            return Err(format!(
                "inconsistent trace token count at layer {l}, expected {total_rows}"
            )
            .into());
        }
        layer.metadata = Some(&metadata);
        layer.train_post_norm = !a.no_post_norm_weight;
        Ok(layer)
    };
    if lat % 32 != 0 || topk > experts {
        return Err("invalid REAP++ trace dimensions".into());
    }
    let family = Family::load(arch, ckpt, src, &cat, lat, topk)?;
    let (h, align) = family.width_and_alignment();
    let validate = |c: &PackCatalog| -> Result<Vec<i32>> {
        if c.layers != cat.layers || c.has_pruned() {
            return Err("unexpected pack layers or tombstones".into());
        }
        let live = match &family {
            Family::Mistral { .. } => {
                let mut halves = validate_mxfp4_geometry(c, lat, h, cat.layers, experts, topk)?;
                for w in &mut halves {
                    *w *= 2;
                }
                halves
            }
            Family::Ernie => validate_ernie55_mxfp4_geometry(c)?,
            Family::Deepseek(cfg) => validate_mx_pack_geometry(cfg, c)?,
        };
        if live.iter().any(|&w| w <= 0 || w as usize % align != 0) {
            return Err(format!("each expert width must be a positive multiple of {align}").into());
        }
        Ok(live)
    };
    let live = validate(&cat)?;
    let (widths, min) = a.widths(h, align)?;
    let protected = a.min_unobserved.unwrap_or(if h >= 4096 { 1024 } else { 0 });
    if protected > h || protected % align != 0 {
        return Err(
            format!("--min-unobserved-width must be a multiple of {align} up to {h}").into(),
        );
    }
    let active_count = (active.len() * experts) as f64;
    let input_mean: f64 = active
        .iter()
        .flat_map(|&l| &live[l * experts..(l + 1) * experts])
        .map(|&n| n as usize)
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
    let mut decisions = Decisions::default();
    let mut evaluated = Decisions::default();
    let mut curves = Vec::new();
    let mut expert_grids = Vec::new();
    let mut scales = Vec::new();
    let mut hit_counts = vec![0; cat.total_experts()];
    let mut norms = vec![None; cat.layers];
    let holdout = a.holdout != Holdout::Off;
    for &l in &active {
        let mut layer = read_layer(l)?;
        let range = l * experts..(l + 1) * experts;
        layer.count_hits(&mut hit_counts[range.clone()]);
        if let Family::Mistral { clamp, .. } = family
            && ((!a.no_post_norm_weight && target < input_mean) || holdout)
        {
            norms[l] = Some(layer.inverse_norms(
                &solver,
                &file,
                &cat.entries[range.clone()],
                &live[range],
                clamp,
                l,
            )?);
            layer.inv_norm = norms[l].as_deref();
        }
        let mut errors = Vec::with_capacity(experts);
        let mut grids = Vec::with_capacity(experts);
        let mut expert_ysq = Vec::with_capacity(experts);
        let mut raw_scale = 0.;
        for e in 0..experts {
            let e_h = live[l * experts + e] as usize;
            if target >= input_mean {
                errors.push(vec![0.]);
                grids.push(vec![e_h]);
                continue;
            }
            let train = layer.samples(e, Sample::Train);
            let neff = effective_samples(&train.1);
            let floor = if neff == 0. || neff < a.opts.min_cal_toks {
                min.max(protected)
            } else {
                min
            };
            let e_widths = expert_candidate_widths(&widths, floor, e_h);
            if train.1.is_empty() {
                errors.push(vec![0.; e_widths.len()]);
                grids.push(e_widths);
                continue;
            }
            let curve = family.with_input(
                components(&file, &cat.entries[l * experts + e])?,
                train,
                lat,
                e_h,
                in_mx8,
                |input| solver.score_curves(input.batch(), &e_widths, &a.opts),
            )?;
            decisions.retries += curve.fp64_retries;
            raw_scale += curve.y_sq;
            expert_ysq.push(curve.y_sq);
            errors.push(curve.err_del);
            grids.push(e_widths);
        }
        let (robust_scale, capped) = if layer.inv_norm.is_some() && !a.no_post_norm_weight {
            (raw_scale, 0)
        } else {
            robust_layer_y_sq(&expert_ysq)
        };
        if capped > 0 {
            println!(
                "layer {l}: scored {experts} experts, y_sq={raw_scale:.6e} (winsorized={robust_scale:.6e}, capped={capped})"
            );
        } else {
            println!("layer {l}: scored {experts} experts, y_sq={raw_scale:.6e}");
        }
        curves.push(errors);
        expert_grids.push(grids);
        scales.push(if a.no_rel_norm { 1. } else { robust_scale });
    }
    let chosen = allocate_ragged_widths_per_expert(&curves, &scales, &expert_grids, target)?;
    let mean = chosen.iter().flatten().sum::<usize>() as f64 / active_count;
    println!(
        "REAP++: latent={lat}, H={h}, input mean={input_mean:.2}, output mean={mean:.2} (target {target:.2})"
    );
    let layer_summary: Vec<String> = active
        .iter()
        .zip(&chosen)
        .map(|(&l, row)| {
            let m = row.iter().sum::<usize>() as f64 / row.len() as f64;
            format!("L{l:02}={m:.0}")
        })
        .collect();
    println!("REAP++ layer mean widths: {}", layer_summary.join(" "));
    let mut pack = dst
        .map(|dst| -> Result<_> {
            let tmp = OwnedTempPath::create_sibling(dst)?;
            let out = PackWriter::new(tmp.file.try_clone()?, version)?;
            Ok((dst, tmp, out))
        })
        .transpose()?;
    let mut summary = HoldoutSummary::default();
    let mut planned = Vec::new();
    for l in 0..cat.layers {
        let row = active.binary_search(&l).ok().map(|i| &chosen[i]);
        if row.is_none() && pack.is_none() {
            continue;
        }
        let mut layer = row.map(|_| read_layer(l)).transpose()?;
        if let Some(t) = &mut layer {
            t.inv_norm = norms[l].as_deref();
        }
        let mut stats = layer
            .as_ref()
            .filter(|_| a.holdout != Holdout::Off)
            .map(|_| summary.layer(l));
        for e in 0..experts {
            let entry = &cat.entries[l * experts + e];
            let e_h = live[l * experts + e] as usize;
            let k = row.map_or(e_h, |w| w[e]);
            if k == 0 || k > e_h || k % align != 0 {
                return Err(format!("invalid allocated width {k} for layer {l} expert {e}").into());
            }
            let other = layer
                .as_ref()
                .filter(|_| holdout || k < e_h)
                .map(|t| t.samples(e, Sample::Eval))
                .unwrap_or_default();
            if pack.is_none() && other.1.is_empty() {
                continue;
            }
            let blobs = components(&file, entry)?;
            if let Some((_, _, out)) = &mut pack {
                planned.push(k as i32);
                if other.1.is_empty() && k == e_h && !converting {
                    out.push(entry.zipf_rank, blobs)?;
                    continue;
                }
            }
            let samples = layer
                .as_ref()
                .filter(|_| k < e_h)
                .map(|t| t.samples(e, Sample::Train))
                .unwrap_or_default();
            family.with_input(blobs, samples, lat, e_h, in_mx8, |input| {
                let result = solver.pack_expert(
                    input.batch(),
                    k,
                    out_mx8,
                    &a.opts,
                    Rows {
                        x: &other.0,
                        g: &other.1,
                    },
                    holdout,
                )?;
                decisions.add(&result);
                if let Some(s) = &mut stats {
                    let v = &result.holdout;
                    if v.eval_rows != 0 {
                        evaluated.add(&result);
                    }
                    s.add(v.err_sq, v.y_sq, Some(v.slice_err_sq), v.eval_rows);
                }
                if let Some((_, _, out)) = &mut pack {
                    out.push(entry.zipf_rank, input.assemble(&solver, result, out_mx8)?)?;
                }
                Ok(())
            })?;
        }
        if pack.is_some() {
            println!("layer {l}: written");
        }
    }
    if holdout {
        if !summary.layers.iter().any(|v| v.tokens_eval > 0) {
            return Err("holdout contains no routed validation rows".into());
        }
        let label = if metadata.alternate {
            "legacy alternating routes"
        } else {
            "train -> val episodes"
        };
        println!("{}", summary.report(&format!("REAP++ holdout ({label})")));
        evaluated.report("holdout");
    }
    decisions.report("total");
    println!(
        "REAP++: peak_solver_scratch_bytes={}",
        solver.peak_scratch_bytes()
    );
    let Some((dst, tmp, mut out)) = pack else {
        return Ok(());
    };
    out.rank_by_hits(&hit_counts, trunk * experts)?;
    out.finish(cat.layers, cat.experts_per_layer)?;
    let written = PackCatalog::open(tmp.path())?;
    if written.version != version || validate(&written)? != planned {
        return Err("REAP++ output widths disagree with allocation".into());
    }
    tmp.persist(dst, a.force)?;
    println!("REAP++: saved {}", dst.display());
    Ok(())
}

#[cfg(test)]
#[path = "../../../m3tis-models/src/mistral5/test_fixture.rs"]
mod test_fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reap_cmd::{prepare_trace_dir, run as reap, write_trace_tokens};
    use m3tis_models::{
        engine::{GenerateRequest, InferenceEngine, LoadOptions},
        glm53::ForwardOpts,
        mistral5::Mistral5Engine,
    };

    fn parse_neurons(flags: &str) -> Result<Args> {
        Args::parse(
            &format!("src traces dst --ratio 0.5 {flags}")
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn holdout_modes_and_control_file_cpu() -> Result<()> {
        let parse = |flags: &str| {
            Args::parse(
                &format!("src traces --ratio 0.5 {flags}")
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        assert!(parse("--eval-holdout-only")?.holdout == Holdout::Only);
        assert!(parse("dst --force --eval-holdout")?.holdout == Holdout::WithPack);
        for bad in [
            "--eval-holdout",
            "--eval-holdout-only dst",
            "--eval-holdout-only --force",
            "--eval-holdout-only --eval-holdout",
            "--eval-holdout --eval-holdout-only",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ids");
        fs::write(&path, 42u32.to_le_bytes())?;
        let args = parse(&format!(
            "--eval-holdout-only --control-weight 4 --control-ids 42 --tokens-file {}",
            path.display()
        ))?;
        assert_eq!(
            args.gate_scales(dir.path(), ModelArch::Ernie55)?,
            Some(vec![2.])
        );
        Ok(())
    }

    #[test]
    fn holdout_means_use_evaluated_layers_and_pool_energies_cpu() {
        let mut summary = HoldoutSummary::default();
        summary.slice_layer(0).add(1., 0., Some(2.), 1);
        assert!(
            summary
                .report("holdout 20%")
                .contains("layers=0 avg_rel_chol=n/a")
        );
        summary.slice_layer(1).add(0., 3., Some(0.), 2);
        summary.slice_layer(1).add(0., 1., Some(0.), 1);
        summary.slice_layer(2).add(f64::NAN, 10., Some(0.), 1);
        summary.slice_layer(3).add(1., 1., Some(4.), 1);
        summary.slice_layer(5).add(4., 1., Some(16.), 1);
        let short = summary.metrics(|l| Some(l.err_sq)).unwrap();
        assert_eq!((short.count, short.avg, short.heart_band), (3, 1., 1.));
        summary.slice_layer(8).add(25., 1., Some(100.), 1);
        let chol = summary.metrics(|l| Some(l.err_sq)).unwrap();
        assert_eq!((chol.count, chol.avg, chol.heart_band), (4, 2., 1.5));
        assert_eq!(chol.pooled, (30f64 / 7.).sqrt());
        let slice = summary.metrics(|l| l.slice_err_sq).unwrap();
        assert_eq!(
            (slice.avg, slice.heart_band, slice.pooled),
            (4., 3., (120f64 / 7.).sqrt())
        );
        let report = summary.report("holdout 20%");
        assert!(report.contains(
            "layer 1: experts_eval=2 tokens_eval=3 rel_chol=0.000000 rel_slice=0.000000"
        ));
        assert!(report.contains("avg_rel_chol=2.000000 heart_band=1.500000 pooled="));
        assert!(report.contains("avg_rel_slice=4.000000 heart_band_slice=3.000000 pooled_slice="));
        assert!(report.contains("med_exp_rel="));
        assert!(report.contains("avg_med_exp_rel="));
    }

    #[test]
    fn robust_layer_y_sq_prevents_super_expert_layer_starvation_cpu() -> Result<()> {
        let grid = vec![128, 512, 2048];
        let grids = vec![vec![grid.clone(); 16]; 2];
        // Layer 0: 16 identical normal experts. Layer 1: 15 normal + 1 super-expert (10^6x y_sq).
        let normal_curve = vec![50., 10., 0.];
        let super_curve = vec![5e7, 1e7, 0.];
        let mut l1_curves = vec![normal_curve.clone(); 16];
        l1_curves[0] = super_curve;
        let curves = vec![vec![normal_curve; 16], l1_curves];

        let l0_ysq = vec![100.; 16];
        let mut l1_ysq = vec![100.; 16];
        l1_ysq[0] = 1e8;

        // Raw sum(y_sq) starves every normal expert in Layer 1 down to min width 128.
        let raw_scales = vec![l0_ysq.iter().sum(), l1_ysq.iter().sum()];
        let starved = allocate_ragged_widths_per_expert(&curves, &raw_scales, &grids, 576.)?;
        assert!(starved[1][1..].iter().all(|&w| w == 128));

        // Winsorized y_sq preserves full width on the super-expert and balances the other 15.
        let (s0, c0) = robust_layer_y_sq(&l0_ysq);
        let (s1, c1) = robust_layer_y_sq(&l1_ysq);
        assert_eq!((s0, c0), (1600., 0));
        assert_eq!((s1, c1), (2500., 1));
        let balanced = allocate_ragged_widths_per_expert(&curves, &[s0, s1], &grids, 576.)?;
        assert_eq!(balanced[1][0], 2048);
        assert!(balanced[1][1..].iter().all(|&w| w >= 512));
        Ok(())
    }

    #[test]
    fn control_flags_cpu() -> Result<()> {
        let a = parse_neurons("")?;
        assert_eq!(a.control_weight, 1.0);
        assert_eq!(parse_neurons("--control-window 0")?.control_window, 0);
        assert!(a.control_ids.is_none() && a.tokens_file.is_none());
        let a =
            parse_neurons("--control-weight 2.5 --control-ids 35,0,35 --tokens-file custom.u32")?;
        assert_eq!(a.control_weight, 2.5);
        assert_eq!(a.control_ids, Some(BTreeSet::from([0, 35])));
        assert_eq!(a.tokens_file.as_deref(), Some(Path::new("custom.u32")));
        let mut empty = "src traces dst --ratio 0.5 --control-ids"
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        empty.push(String::new());
        assert!(Args::parse(&empty).is_err());
        for flags in [
            "--control-weight 0.99",
            "--control-weight NaN",
            "--control-weight inf",
            "--control-ids 35",
            "--tokens-file custom.u32",
            "--control-weight 1 --control-ids 35",
            "--control-window 2",
            "--control-weight 1 --control-window 2",
            "--control-weight 4 --control-window -1",
            "--control-weight 1 --tokens-file custom.u32",
            "--control-ids",
            "--control-ids 1,,2",
            "--control-ids 1,",
            "--control-ids -1",
            "--control-ids 4294967296",
            "--control-ids 1,abc",
            "--tokens-file",
        ] {
            assert!(parse_neurons(flags).is_err(), "{flags}");
        }
        Ok(())
    }

    #[test]
    fn control_token_defaults_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        assert_eq!(
            default_control_ids(dir, ModelArch::Mistral5)?,
            BTreeSet::from([
                1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 19, 32, 33, 34, 35, 36, 37
            ])
        );
        let tokenizer = dir.join("tokenizer.json");
        for data in [None, Some("{}"), Some(r#"{"added_tokens":[]}"#)] {
            if let Some(data) = data {
                fs::write(&tokenizer, data)?;
            }
            let err = default_control_ids(dir, ModelArch::Ernie55).unwrap_err();
            assert!(err.to_string().contains("--control-ids"));
        }
        fs::write(
            tokenizer,
            r#"{"added_tokens":[
                {"id":1,"content":"other","special":true},
                {"id":19,"content":"<ernie:think>","special":false},
                {"id":17,"content":"<ernie:tool_call>","special":false},
                {"id":128825,"content":"｜DSML｜","special":false},
                {"id":128804,"content":"<｜Assistant｜>"},
                {"id":128016,"content":"<｜return｜>"},
                {"id":128830,"content":"<｜latest_reminder｜>","special":false},
                {"id":17,"content":"duplicate","special":true}
            ]}"#,
        )?;
        for arch in [ModelArch::Ernie55, ModelArch::DeepseekV4] {
            assert_eq!(
                default_control_ids(dir, arch)?,
                BTreeSet::from([1, 17, 19, 128016, 128804, 128825, 128830])
            );
        }
        Ok(())
    }

    #[test]
    fn control_sidecar_roundtrip_and_errors_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let path = dir.join(TRACE_TOKENS);
        let mut a = parse_neurons("--control-weight 4")?;
        a.paths[1] = dir.to_owned();
        let err = a
            .gate_scales(dir, ModelArch::Mistral5)
            .unwrap_err()
            .to_string();
        assert!(err.contains(TRACE_TOKENS) && err.contains("--tokens-file"));
        assert!(write_trace_tokens(dir, &[1, -1]).is_err());
        assert!(fs::read_dir(dir)?.next().is_none());
        write_trace_tokens(dir, &[0x01020304, 35, 9])?;
        assert!(write_trace_tokens(dir, &[1]).is_err());
        assert_eq!(fs::read(&path)?, [4, 3, 2, 1, 35, 0, 0, 0, 9, 0, 0, 0]);
        let scales = a.gate_scales(dir, ModelArch::Mistral5)?.unwrap();
        assert_eq!(scales, [1.0, 2.0, 2.0]);
        trace(dir, 7, 32, 2)?;
        let err = read_trace(dir, 7, Some(&scales)).unwrap_err().to_string();
        assert!(err.contains("layer 7") && err.contains("32 trace rows") && err.contains("3 IDs"));
        fs::write(&path, [0; 5])?;
        let err = a.gate_scales(dir, ModelArch::Mistral5).unwrap_err();
        assert!(err.to_string().contains("multiple of 4"));
        a.paths[2] = dir.join("alias");
        fs::hard_link(&path, &a.paths[2])?;
        let err = a.gate_scales(dir, ModelArch::Mistral5).unwrap_err();
        assert!(err.to_string().contains("aliases"));
        Ok(())
    }

    #[test]
    fn control_window_ramp_and_overlap_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        write_trace_tokens(tmp.path(), &[42, 1, 2, 3, 4, 42, 6, 42, 8])?;
        let scales = |flags: &str| -> Result<Vec<f32>> {
            let mut a = parse_neurons(&format!("--control-weight 9 --control-ids 42 {flags}"))?;
            a.paths[1] = tmp.path().to_owned();
            Ok(a.gate_scales(tmp.path(), ModelArch::Mistral5)?.unwrap())
        };
        let original = [3., 1., 1., 1., 1., 3., 1., 3., 1.];
        assert_eq!(scales("")?, original);
        assert_eq!(scales("--control-window 0")?, original);
        assert_eq!(
            scales("--control-window 3")?,
            [9., 1., 3., 5., 7., 9., 7., 9., 1.].map(|w: f64| w.sqrt() as f32)
        );
        assert_eq!(
            scales(&format!("--control-window {}", usize::MAX))?,
            [3., 3., 3., 3., 3., 3., 3., 3., 1.]
        );
        Ok(())
    }

    #[test]
    fn control_scale_by_token_across_frames_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let custom = dir.join("custom.u32");
        write_trace_tokens(dir, &[9, 11, 11])?;
        fs::rename(dir.join(TRACE_TOKENS), &custom)?;
        let mut f = File::create(dir.join("layer_04.bin"))?;
        m3tis_format::reap::write_trace_frame(
            &mut f,
            4,
            2,
            2,
            &[1, 2, 3, 4],
            &[1, 0, 0, 1],
            &[0.25, 0.375, 0.625, 0.25],
        )?;
        m3tis_format::reap::write_trace_frame(&mut f, 4, 2, 2, &[5, 6], &[-1, 0], &[0.0, 0.75])?;
        let scales = parse_neurons("")?.gate_scales(dir, ModelArch::Ernie55)?;
        assert!(scales.is_none());
        let layer = Layer::read(dir, 4, 2, (2, 2), scales.as_deref())?;
        assert_eq!(layer.samples(0, Sample::Train).1, [0.375, 0.625, 0.75]);
        let mut a = parse_neurons("--control-weight 2.5 --control-ids 11")?;
        a.tokens_file = Some(custom);
        let scales = a.gate_scales(dir, ModelArch::Ernie55)?;
        let layer = Layer::read(dir, 4, 2, (2, 2), scales.as_deref())?;
        let scale = 2.5_f64.sqrt() as f32;
        let (x, g) = layer.samples(0, Sample::Train);
        assert_eq!(x, [1, 2, 3, 4, 5, 6]);
        assert_eq!(g, [0.375, 0.625 * scale, 0.75 * scale]);
        let metadata = Metadata {
            alternate: true,
            ..Default::default()
        };
        let layer = Layer {
            metadata: Some(&metadata),
            ..layer
        };
        assert_eq!(
            layer.samples(0, Sample::Train),
            (vec![1, 2, 5, 6], vec![0.375, 0.75 * scale])
        );
        assert_eq!(layer.samples(1, Sample::Train), (vec![1, 2], vec![0.25]));
        assert_eq!(layer.samples(1, Sample::Eval).1, [0.25]);
        trace(dir, 5, 2, 2)?;
        assert!(Layer::read(dir, 5, 2, (2, 2), scales.as_deref()).is_err());
        Ok(())
    }

    #[test]
    fn control_sidecar_cleanup_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let pack = dir.join("pack");
        let corpus = dir.join("text");
        let profile = dir.join("profile");
        let layer = dir.join("layer_00.bin");
        let tokens = dir.join("tokens.u32");
        let prepare =
            |force| prepare_trace_dir(dir, &pack, std::slice::from_ref(&corpus), &profile, force);
        fs::write(&tokens, b"old")?;
        assert!(prepare(false).is_err());
        prepare(true)?;
        assert!(!tokens.exists());
        assert!(prepare_trace_dir(dir, &pack, &[], &tokens, true).is_err());
        fs::write(&layer, b"trace")?;
        for src in [&pack, &corpus, &profile] {
            fs::write(src, b"input")?;
            fs::hard_link(src, &tokens)?;
            assert!(prepare(true).is_err());
            assert_eq!(fs::read(&tokens)?, b"input");
            assert!(layer.exists());
            fs::remove_file(&tokens)?;
        }
        std::os::unix::fs::symlink(&pack, &tokens)?;
        assert!(prepare(true).is_err());
        assert!(tokens.is_symlink() && layer.exists());
        Ok(())
    }

    #[test]
    fn native_output_formats_cpu() -> Result<()> {
        use ModelArch::{DeepseekV4, Ernie55, Mistral5};
        use PackVersion::{V2MixedZipf, V4Mxfp4, V5Mxfp8};
        for flags in ["", "--out-format auto"] {
            let a = parse_neurons(flags)?;
            for v in [V4Mxfp4, V5Mxfp8] {
                assert_eq!(a.output_version(DeepseekV4, v)?, v);
            }
            for arch in [Ernie55, Mistral5] {
                assert_eq!(a.output_version(arch, V4Mxfp4)?, V4Mxfp4);
                assert!(a.output_version(arch, V5Mxfp8).is_err());
            }
            assert!(a.output_version(DeepseekV4, V2MixedZipf).is_err());
        }
        assert_eq!(
            parse_neurons("--out-format mxfp4")?.output_version(DeepseekV4, V5Mxfp8)?,
            V4Mxfp4
        );
        let a = parse_neurons("--out-format mxfp8")?;
        assert_eq!(a.output_version(DeepseekV4, V5Mxfp8)?, V5Mxfp8);
        for arch in [Mistral5, Ernie55, DeepseekV4] {
            assert!(
                a.output_version(arch, V4Mxfp4)
                    .unwrap_err()
                    .to_string()
                    .contains("upcast")
            );
        }
        assert!(parse_neurons("--out-format exl3").is_err());
        assert!(parse_neurons("--out-format").is_err());
        Ok(())
    }

    const V41: &str = include_str!("../../../m3tis-models/src/deepseek_v4/fixture.json");
    const V4: &str = include_str!("../../../m3tis-models/src/deepseek_v4/fixture_v4.json");

    #[test]
    fn native_arch_and_qat_widths_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let config = dir.join("config.json");
        let args = parse_neurons("")?;
        assert_eq!(args.architecture(dir)?, ModelArch::Mistral5);
        assert_eq!(
            parse_neurons("--arch ernie55")?.architecture(dir)?,
            ModelArch::Ernie55
        );
        assert!(parse_neurons("--arch unknown").is_err());
        fs::write(&config, r#"{"model_type":"ernie5_5_moe"}"#)?;
        assert_eq!(args.architecture(dir)?, ModelArch::Ernie55);
        assert_eq!(args.widths(2048, 32)?.0, [256, 512, 1024, 1536, 2048]);
        assert_eq!(
            parse_neurons("--arch deepseek_v4")?.architecture(dir)?,
            ModelArch::DeepseekV4
        );
        fs::write(&config, r#"{"model_type":"qwen3"}"#)?;
        assert!(args.architecture(dir).is_err());
        let flash = V4.replace("modelopt", "fp8");
        for (text, expected) in [(V41, 32), (V4, 32), (flash.as_str(), 128)] {
            fs::write(&config, text)?;
            assert_eq!(args.architecture(dir)?, ModelArch::DeepseekV4);
            let mut cfg = DeepseekV4Config::parse(text.as_bytes())?;
            cfg.inter = 256;
            let (h, align) = Family::Deepseek(Box::new(cfg)).width_and_alignment();
            assert_eq!(align, expected);
            assert_eq!(args.widths(h, align)?.0, [128, 256]);
            let widths = parse_neurons("--widths 32,96,256")?.widths(h, align);
            assert_eq!(widths.is_ok(), align == 32);
            assert!(args.widths(96, 128).is_err());
        }
        Ok(())
    }

    fn gated_blobs(lat: usize, width: usize, mx8: bool, zero_prefix: bool) -> [Vec<u8>; 3] {
        std::array::from_fn(|p| {
            let code = if mx8 {
                [0x38, 0xb8, 0x38][p]
            } else {
                [0x66, 0xee, 0x66][p]
            };
            let size = lat * width / if mx8 { 1 } else { 2 };
            let mut blob = vec![code; size];
            blob.resize(size + lat * width / 32, if mx8 { 123 } else { 121 });
            if p != 2 && zero_prefix {
                blob[..size / 2].fill(0);
                blob[size..size + lat * width / 64].fill(0);
            }
            blob
        })
    }

    fn v41_mx8_config() -> String {
        V41.replace(
            r#""quant_method": "fp8""#,
            r#""quant_method": "modelopt", "quant_algo": "MXFP8""#,
        )
    }

    #[test]
    fn prune_neurons_ranks_trace_hits_then_output_bytes_cpu() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut trace = File::create(dir.path().join("layer_00.bin"))?;
        for tags in [[1, 2, 0, -1], [1, 1, 2, 0]] {
            m3tis_format::reap::write_trace_frame(
                &mut trace, 0, 32, 1, &[0; 128], &tags, &[0.5; 4],
            )?;
        }
        let layer = Layer::read(dir.path(), 0, 3, (32, 1), None)?;
        let mut hits = [0; 6];
        layer.count_hits(&mut hits[..3]);
        assert_eq!(hits, [2, 3, 2, 0, 0, 0]);

        let path = dir.path().join("out.m3tis");
        for version in [PackVersion::V4Mxfp4, PackVersion::V5Mxfp8] {
            let mut out = PackWriter::new(File::create(&path)?, version)?;
            for (key, bytes) in [4096, 4096, 8192, 4096, 12288, 4096]
                .into_iter()
                .enumerate()
            {
                out.push(key as u32, std::array::from_fn(|_| vec![1; bytes]))?;
            }
            assert!(out.rank_by_hits(&hits[..3], 3).is_err());
            out.rank_by_hits(&hits, 6)?;
            out.rank_by_hits(&[0; 6], 6)?; // No traffic must leave existing ranks intact.
            out.finish(2, 3)?;
            let cat = PackCatalog::open(&path)?;
            assert_eq!(
                cat.entries.iter().map(|e| e.zipf_rank).collect::<Vec<_>>(),
                [2, 0, 1, 4, 3, 5]
            );

            // Native writers put the TOC after the payload. Re-rank that layout too.
            let mut profile = m3tis_format::reap::ReapProfile::new(3, 3);
            profile.stats[5].count = 1;
            profile.stats[7].count = 100;
            let profile_path = dir.path().join("long.reap");
            profile.save(&profile_path)?;
            let before = fs::read(&path)?;
            let toc = u64::from_le_bytes(before[16..24].try_into()?) as usize;
            reap(&[
                "re-rank".into(),
                path.display().to_string(),
                profile_path.display().to_string(),
            ])?;
            let cat = PackCatalog::open(&path)?;
            assert_eq!(
                cat.entries.iter().map(|e| e.zipf_rank).collect::<Vec<_>>(),
                [3, 4, 2, 5, 1, 0]
            );
            assert_eq!(fs::read(&path)?[..toc], before[..toc]);
        }
        Ok(())
    }

    #[test]
    fn native_pack_writer_and_gate_rows_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let cfg = DeepseekV4Config::parse(v41_mx8_config().as_bytes())?;
        for mx8 in [true, false] {
            let version = if mx8 {
                PackVersion::V5Mxfp8
            } else {
                PackVersion::V4Mxfp4
            };
            let path = tmp.path().join("out.m3tis");
            let mut out = PackWriter::new(File::create(&path)?, version)?;
            for key in 0..18 {
                out.push(
                    17 - key,
                    gated_blobs(128, if key == 0 { 64 } else { 128 }, mx8, true),
                )?;
            }
            out.finish(6, 3)?;
            let cat = PackCatalog::open(&path)?;
            assert_eq!(cat.version, version);
            let widths = validate_mx_pack_geometry(&cfg, &cat)?;
            assert_eq!(widths[0], 64);
            assert_eq!(widths[1..], [128; 17]);
            let file = File::open(&path)?;
            for entry in &cat.entries {
                assert_eq!(entry.zipf_rank, 17 - entry.key as u32);
                assert!(
                    entry
                        .components
                        .iter()
                        .all(|c| c.k2 == if mx8 { 16 } else { 8 })
                );
                let h = widths[entry.key] as usize;
                Family::Deepseek(Box::new(cfg.clone())).with_input(
                    components(&file, entry)?,
                    Default::default(),
                    128,
                    h,
                    mx8,
                    |input| {
                        let Input::Deepseek(x) = input else { panic!() };
                        let ids: Vec<_> = (h / 2..h).rev().collect();
                        let [gate, up, _] = gated_blobs(128, h / 2, mx8, false);
                        let stride = if mx8 { 128 } else { 64 };
                        assert_eq!(
                            gather_rows(x.w_gate_data, x.w_gate_sc, stride, 128, &ids),
                            gate
                        );
                        assert_eq!(gather_rows(x.w_up_data, x.w_up_sc, stride, 128, &ids), up);
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_situ_layout_and_row_order_cpu() -> Result<()> {
        let mut blobs = gated_blobs(2048, 64, false, false);
        for (p, blob) in blobs.iter_mut().enumerate() {
            for i in 0..64 {
                blob[i * 1024..(i + 1) * 1024].fill((i + p * 64) as u8);
                blob[64 * 1024 + i * 64..64 * 1024 + (i + 1) * 64].fill((i + 100 + p) as u8);
            }
        }
        Family::Ernie.with_input(
            blobs,
            (vec![0; 2048], vec![0.25]),
            2048,
            64,
            false,
            |view| {
                let Input::Ernie(x) = view else { panic!() };
                assert_eq!((x.lat, x.inter, x.beta, x.linear_beta), (2048, 64, 4., 25.));
                assert_eq!(x.g_f32, [0.25]);
                assert_eq!(x.w_down_nib[0], 128);
                assert_eq!(x.w_down_sc[0], 102);
                for (p, (w, sc)) in [(x.w_gate_nib, x.w_gate_sc), (x.w_up_nib, x.w_up_sc)]
                    .into_iter()
                    .enumerate()
                {
                    let kept = gather_rows(w, sc, 1024, 2048, &[63, 0, 23]);
                    for (j, i) in [63, 0, 23].into_iter().enumerate() {
                        assert_eq!(kept[j * 1024..(j + 1) * 1024], [(i + p * 64) as u8; 1024]);
                        assert_eq!(
                            kept[3072 + j * 64..3072 + (j + 1) * 64],
                            [(i + 100 + p) as u8; 64]
                        );
                    }
                }
                Ok(())
            },
        )
    }

    fn trace(dir: &Path, layer: usize, lat: usize, topk: usize) -> Result<()> {
        let mut f = File::create(dir.join(format!("layer_{layer:02}.bin")))?;
        m3tis_format::reap::write_trace_frame(
            &mut f,
            layer,
            lat,
            topk,
            &vec![0x3c80; 32 * lat],
            &(0..topk as i32).collect::<Vec<_>>().repeat(32),
            &vec![0.25; 32 * topk],
        )?;
        Ok(())
    }

    fn invoke_prune(dir: &Path, flags: &str) -> Result<()> {
        let mut args = vec![
            "prune-neurons".to_owned(),
            dir.join("in.m3tis").display().to_string(),
            dir.display().to_string(),
            dir.join("out.m3tis").display().to_string(),
        ];
        args.extend(flags.split_whitespace().map(str::to_owned));
        reap(&args)
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn holdout_selection_and_mxfp8_conversion() -> Result<()> {
        let solver = ReapPpSolver::new(&CudaContext::new(0)?)?;
        // Even routes activate the first 32 channels. The much louder odd route
        // activates only the last 32 and must lose all its energy at width 32.
        let mut w1 = [0u8; 64 * 16];
        for (i, row) in w1.chunks_exact_mut(16).enumerate() {
            row[0] = if i < 32 { 0x02 } else { 0x20 };
        }
        let mut x = [0; 3 * 32];
        for i in [0, 33, 64] {
            x[i] = 0x3f80;
        }
        let input = ExpertInput {
            lat: 32,
            hidden: 64,
            w1_nib: &w1,
            w1_sc: &[127; 64],
            w2_nib: &[0x22; 64 * 16],
            w2_sc: &[127; 64],
            x_bf16: &x,
            g_f32: &[1., 64., 1.],
            clamp_scale: 16.,
        };
        let mut opts = RefitOptions {
            min_cal_toks: 3.,
            ..Default::default()
        };
        let full = solver.eval_holdout_expert(input, 64, &opts)?;
        assert!(full.y_sq > 0. && full.err_sq == 0. && full.eval_rows == 1);
        for min in [2., 3.] {
            opts.min_cal_toks = min;
            let pruned = solver.eval_holdout_expert(input, 32, &opts)?;
            assert!(!pruned.refit, "equal packed losses must retain the slice");
            assert_eq!((pruned.err_sq, pruned.y_sq), (full.y_sq, full.y_sq));
        }
        // Make just one projection inexact in MXFP4 at a time, at unchanged width.
        let cfg = DeepseekV4Config::parse(v41_mx8_config().as_bytes())?;
        let family = Family::Deepseek(Box::new(cfg));
        for projection in 0..3 {
            let mut blobs = gated_blobs(32, 64, true, false);
            blobs[projection][..32 * 64].fill(0x39);
            family.with_input(
                blobs,
                (vec![0x3f00; 64], vec![1.; 2]),
                32,
                64,
                true,
                |input| {
                    let full = input.evaluate(&solver, 64, true, &opts)?;
                    let converted = input.evaluate(&solver, 64, false, &opts)?;
                    assert_eq!(full.err_sq, 0.);
                    assert_eq!(full.y_sq, converted.y_sq);
                    assert!(converted.err_sq > 0., "projection {projection}");
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn prune_neurons_deepseek_v41_mxfp8_to_mxfp4() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let config = v41_mx8_config();
        fs::write(dir.join("config.json"), &config)?;
        let cfg = DeepseekV4Config::parse(config.as_bytes())?;
        let mut pack = PackWriter::new(File::create(dir.join("in.m3tis"))?, PackVersion::V5Mxfp8)?;
        for key in 0..18 {
            pack.push(
                key,
                gated_blobs(128, if key == 2 { 64 } else { 128 }, true, key != 2),
            )?;
        }
        pack.finish(6, 3)?;
        trace(dir, 0, 128, 2)?;
        trace(dir, 1, 128, 2)?;
        run(&[
            dir.join("in.m3tis").display().to_string(),
            dir.display().to_string(),
            "--ratio".into(),
            "0.5".into(),
            "--eval-holdout-only".into(),
            "--skip-layers".into(),
            "2..6".into(),
            "--widths".into(),
            "64,128".into(),
            "--out-format".into(),
            "mxfp4".into(),
        ])?;
        assert_eq!(fs::read_dir(dir)?.count(), 4);
        for (format, version) in [
            ("auto", PackVersion::V5Mxfp8),
            ("mxfp4", PackVersion::V4Mxfp4),
        ] {
            invoke_prune(
                dir,
                &format!(
                    "--ratio 0.5 --widths 64,128 --skip-layers 1..6 --force --out-format {format} --eval-holdout"
                ),
            )?;
            let path = dir.join("out.m3tis");
            let cat = PackCatalog::open(&path)?;
            assert_eq!(cat.version, version);
            let widths = validate_mx_pack_geometry(&cfg, &cat)?;
            assert_eq!(&widths[..3], &[64; 3]);
            assert_eq!(&widths[3..], &[128; 15]);
            let file = File::open(path)?;
            for entry in &cat.entries {
                let h = widths[entry.key] as usize;
                let mx8 = version == PackVersion::V5Mxfp8;
                let expected = gated_blobs(128, h, mx8, entry.key >= 3);
                let actual = components(&file, entry)?;
                assert_eq!(actual[..2], expected[..2]);
                if entry.key >= 2 {
                    assert_eq!(actual[2], expected[2]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and 5 GiB of scratch space"]
    fn prune_neurons_ernie55_situ_preserves_dspark() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        fs::write(dir.join("config.json"), r#"{"model_type":"ernie5_5_moe"}"#)?;
        let mut pack = PackWriter::new(File::create(dir.join("in.m3tis"))?, PackVersion::V4Mxfp4)?;
        for key in 0..45 * 512 {
            pack.push(
                key,
                gated_blobs(2048, if key == 0 { 64 } else { 32 }, false, key == 0),
            )?;
        }
        pack.finish(45, 512)?;
        trace(dir, 0, 2048, 10)?;
        invoke_prune(dir, "--ratio 0.984375 --widths 32,2048 --skip-layers 1..42")?;
        let path = dir.join("out.m3tis");
        let cat = PackCatalog::open(&path)?;
        assert_eq!(validate_ernie55_mxfp4_geometry(&cat)?, vec![32; 45 * 512]);
        let file = File::open(&path)?;
        let want = gated_blobs(2048, 32, false, false);
        assert_eq!(components(&file, &cat.entries[0])?[..2], want[..2]);
        for entry in &cat.entries[42 * 512..] {
            assert_eq!(components(&file, entry)?, want);
        }
        Ok(())
    }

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
            "--ratio 0.5 --min-cal-toks NaN",
            "--ratio 0.5 --token-weights --no-token-weights",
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
                    .widths(128, 32)
                    .is_err()
            );
        }
        let a = parse(
            "--ratio 0.5 --no-gptq --delete-only --no-rel-norm --max-refit-width 0 --min-cal-toks 7",
        )?;
        assert!(a.no_rel_norm && !a.opts.do_gptq && !a.opts.do_chol);
        assert_eq!((a.opts.min_cal_toks, a.opts.max_refit_width), (7., 0));
        assert_eq!(
            a.widths(4096, 32)?,
            (vec![256, 512, 1024, 1536, 2048, 3072, 4096], 256)
        );
        assert_eq!(
            a.widths(7168, 32)?,
            (
                vec![256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168],
                256
            )
        );
        let flash_w = a.widths(7168, 32)?.0;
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
    #[ignore = "requires CUDA"]
    fn gpu_mistral5_reap_macro_batch_cli() -> Result<()> {
        for flash in [false, true] {
            let tmp = tempfile::tempdir()?;
            let (dir, src) = test_fixture::write_mistral5_reap_fixture(tmp.path(), flash);
            fs::write(
                dir.join("tokenizer.json"),
                r#"{"model":{"type":"BPE","vocab":{"a":1,"b":2,"c":3,"d":4},"merges":[]}}"#,
            )?;
            let mut eps = File::create(dir.join("episodes.jsonl"))?;
            for (i, n) in [19, 7, 37, 11, 29].into_iter().enumerate() {
                let ids: Vec<_> = (0..n).map(|t| (i + t) % 4 + 1).collect();
                writeln!(eps, "{}", serde_json::json!({
                    "id": i.to_string(), "token_ids": ids,
                    "split": if i == 1 { "val" } else { "train" },
                }))?;
            }
            let run = |name: &str, cap: Option<&str>| -> Result<_> {
                let traces = dir.join(name);
                let profile = dir.join(format!("{name}.bin"));
                let mut args = vec![
                    "calibrate".into(), dir.display().to_string(), src.display().to_string(),
                    "--episodes".into(), dir.join("episodes.jsonl").display().to_string(),
                    "--traces-dir".into(), traces.display().to_string(),
                    "--out".into(), profile.display().to_string(),
                    "--ram-gib".into(), "0".into(), "--vram-gib".into(), "0.5".into(),
                    "--no-weight-cache".into(),
                ];
                if let Some(n) = cap {
                    args.extend(["--macro-batch-tokens".into(), n.into()]);
                }
                reap(&args)?;
                Ok((fs::read(profile)?, traces))
            };
            let (reference, serial) = run("serial", Some("0"))?;
            let (profile, batched) = run("auto", None)?;
            assert!(profile == reference, "Flash={flash} profile bytes differ");
            for file in [TRACE_TOKENS, "layer_00.bin", "layer_01.bin", "layer_02.bin"]
                .into_iter()
                .chain(crate::reap_cmd::episodes::SIDECARS)
            {
                assert!(fs::read(serial.join(file))? == fs::read(batched.join(file))?,
                    "Flash={flash} {file} differs");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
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
            if flash {
                let mut episodes = File::create(&corpus)?;
                for (id, split, repetitions) in
                    [("a", "train", 24), ("b", "val", 24), ("c", "train", 16)]
                {
                    writeln!(
                        episodes,
                        "{}",
                        serde_json::json!({
                            "id": id, "split": split, "token_ids": ([1,2,3,4].repeat(repetitions)),
                        })
                    )?;
                }
            } else {
                fs::write(&corpus, "abcd".repeat(64))?;
            }
            let invoke =
                |args: &[&str]| reap(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
            invoke(&[
                "calibrate",
                dir,
                pack,
                if flash { "--episodes" } else { "--corpus" },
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
            let sidecar = fs::read(format!("{traces}/{TRACE_TOKENS}"))?;
            let sidecar_ids: Vec<u32> = sidecar
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(sidecar_ids, [1u32, 2, 3, 4].repeat(64));
            if flash {
                assert_eq!(
                    fs::read(format!("{traces}/splits.u8"))?,
                    [vec![0; 96], vec![1; 96], vec![0; 64]].concat()
                );
                invoke(&[
                    "prune-neurons",
                    pack,
                    &traces,
                    "--eval-holdout-only",
                    "--ratio",
                    "0.5",
                    "--widths",
                    "64,128,192,256",
                    "--min-cal-toks",
                    "1",
                ])?;
                assert!(!Path::new(&out).exists());
            }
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
            let visited: BTreeSet<usize> = t.tags.iter().map(|&id| id as usize).collect();
            let max_useful = visited.len() * 256 + (e - visited.len()) * 64;
            let expected_total = max_useful.min(e * 128) as i32;
            assert_eq!(widths[..e].iter().sum::<i32>() * 2, expected_total);
            for key in 0..e {
                if !visited.contains(&key) {
                    assert_eq!(widths[key] * 2, 64);
                }
            }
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
                        .map(|i| gather_rows(&expert.n, &expert.s, lat / 2, lat, &[i]))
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
    #[ignore = "requires CUDA"]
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
            let mut pw = PackWriter::new(File::create(&pre_path)?, orig.version)?;
            for l in 0..orig.layers {
                for (e, &w) in pre_widths.iter().enumerate() {
                    let entry = &orig.entries[l * e_cnt + e];
                    let blobs = components(&f, entry)?;
                    if w == 256 {
                        pw.push(entry.zipf_rank, blobs)?;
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
                            entry.zipf_rank,
                            [
                                gather_rows(&exp.n, &exp.s, lat / 2, lat, lo),
                                gather_rows(&exp.n, &exp.s, lat / 2, lat, hi),
                                new_w2,
                            ],
                        )?;
                    }
                }
            }
            pw.finish(orig.layers, orig.experts_per_layer)?;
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
