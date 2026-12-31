//! Dump the last-position logits of one Mistral 5 prefill, for parity checks against PyTorch.
//!
//! `TOKENS` is a list such as `1,17,42`, or `@FILE` holding one (a JSON array works too). Writes
//! `OUTPUT.bin`, the vocabulary-size f32 logits in little-endian order, and `OUTPUT.json` with the
//! token count, vocabulary size, precision, top tokens (id, logit, probability) and the FNV-1a hash
//! of the `.bin`. Refuses to overwrite either file.
//!
//! The default precision is Q4, as in `m3tis serve`. `--bf16-dense` keeps the projections and the
//! output head in BF16. `M3TIS_MISTRAL5_DENSE_MODE` still wins over both for the projections.
//!
//! `--lora` loads the full FFN matrices, but a plain load drops neurons that are close to zero. Set
//! `M3TIS_MISTRAL5_PRUNE_DENSE_EXP=0` to compare a plain run with an adapter run bit for bit.
use m3tis_cuda::CudaContext;
use m3tis_format::json::JsonVal;
use m3tis_models::engine::{InferenceEngine, LoadOptions};
use m3tis_models::mistral5::Mistral5Engine;
use std::error::Error;
use std::ffi::OsString;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

const USAGE: &str = "usage: mistral5_logits CHECKPOINT PACK TOKENS OUTPUT [--lora DIR] [--bf16-dense] \
                     [--top-k N] [--vram-gib X] [--ram-gib X]\n       \
                     mistral5_logits CHECKPOINT PACK --batch TSV_FILE [--lora DIR] [--bf16-dense] \
                     [--top-k N] [--vram-gib X] [--ram-gib X]";

fn parse<T: std::str::FromStr>(flag: &str, value: Option<OsString>) -> Result<T, Box<dyn Error>> {
    let value = value.ok_or_else(|| format!("{flag} needs a value"))?;
    let text = value.to_str().ok_or_else(|| format!("{flag} is not UTF-8"))?;
    text.parse().map_err(|_| format!("invalid {flag} value '{text}'").into())
}

fn parse_tokens(spec: &str) -> Result<Vec<i32>, Box<dyn Error>> {
    let text = match spec.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)?,
        None => spec.to_owned(),
    };
    text.split(|c: char| c.is_whitespace() || ",[]".contains(c))
        .filter(|t| !t.is_empty())
        .map(|t| t.parse().map_err(|_| format!("invalid token ID '{t}'").into()))
        .collect()
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The `k` best tokens as `(id, logit, softmax probability)`.
fn top(logits: &[f32], k: usize) -> Vec<(usize, f32, f64)> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let Some(&best) = ids.first() else { return Vec::new() };
    let weight = |i: usize| (logits[i] as f64 - logits[best] as f64).exp();
    let total: f64 = ids.iter().map(|&i| weight(i)).sum();
    ids.iter().take(k).map(|&i| (i, logits[i], weight(i) / total)).collect()
}

fn write_output(
    engine: &Mistral5Engine,
    opts: &LoadOptions,
    tokens: &[i32],
    logits: &[f32],
    bin: &PathBuf,
    json: &PathBuf,
    top_k: usize,
    verbose: bool,
) -> Result<(), Box<dyn Error>> {
    if logits.is_empty() || !logits.iter().all(|x| x.is_finite()) {
        return Err("expected a full vocabulary of finite logits".into());
    }
    let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    File::create_new(bin)?.write_all(&bytes)?;
    let hash = format!("{:016x}", fnv1a64(&bytes));
    let settings = engine.decode_settings().unwrap_or_default();
    let top = top(logits, top_k);
    let num = |n: usize| JsonVal::Num(n as f64);
    let rows = top.iter().map(|&(id, logit, p)| {
        JsonVal::Obj(vec![
            ("id".into(), num(id)),
            ("logit".into(), JsonVal::Num(logit as f64)),
            ("prob".into(), JsonVal::Num(p)),
        ])
    });
    let report = JsonVal::Obj(vec![
        ("tokens".into(), num(tokens.len())),
        ("vocab".into(), num(logits.len())),
        ("settings".into(), JsonVal::Str(settings.clone())),
        ("lora".into(), JsonVal::Bool(opts.lora_dir.is_some())),
        ("top".into(), JsonVal::Arr(rows.collect())),
        ("fnv1a64".into(), JsonVal::Str(hash.clone())),
    ]);
    File::create_new(json)?.write_all(report.to_json_pretty().as_bytes())?;
    println!("tokens={} vocab={} {settings} fnv1a64={hash}", tokens.len(), logits.len());
    if verbose {
        for (id, logit, p) in top {
            println!("{id:>8} {logit:>12.6} {p:.6}");
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut top_k = 10;
    let mut batch_file: Option<PathBuf> = None;
    let mut opts = LoadOptions { disable_drafter: true, prefix_cache_slots: 0, ..Default::default() };
    let mut paths = Vec::new();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--batch") => batch_file = Some(args.next().ok_or("--batch needs a TSV file")?.into()),
            Some("--lora") => opts.lora_dir = Some(args.next().ok_or("--lora needs a directory")?.into()),
            Some("--bf16-dense") => (opts.pack_dense_q4, opts.pack_head_q4) = (false, false),
            Some("--top-k") => top_k = parse("--top-k", args.next())?,
            Some("--vram-gib") => opts.vram_gib = Some(parse("--vram-gib", args.next())?),
            Some("--ram-gib") => opts.ram_gib = parse("--ram-gib", args.next())?,
            Some(flag) if flag.starts_with("--") => return Err(format!("unknown flag {flag}\n{USAGE}").into()),
            _ => paths.push(arg),
        }
    }
    let with_ext = |base: &OsString, ext: &str| {
        let mut path = base.clone();
        path.push(ext);
        PathBuf::from(path)
    };
    let (checkpoint, pack, jobs, verbose) = if let Some(tsv) = batch_file {
        let [checkpoint, pack] = <[OsString; 2]>::try_from(paths).map_err(|_| USAGE)?;
        let mut jobs = Vec::new();
        for (line_no, line) in std::fs::read_to_string(&tsv)?.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let (tok_spec, out_spec) = line
                .split_once('\t')
                .ok_or_else(|| format!("{}:{}: expected TOKENS\\tOUTPUT", tsv.display(), line_no + 1))?;
            let tokens = parse_tokens(tok_spec.trim())?;
            if tokens.is_empty() {
                return Err(format!("{}:{}: empty TOKENS", tsv.display(), line_no + 1).into());
            }
            let out_os = OsString::from(out_spec.trim());
            jobs.push((tokens, with_ext(&out_os, ".bin"), with_ext(&out_os, ".json")));
        }
        if jobs.is_empty() {
            return Err(format!("{} contains no batch jobs", tsv.display()).into());
        }
        (checkpoint, pack, jobs, false)
    } else {
        let [checkpoint, pack, tokens, output] = <[OsString; 4]>::try_from(paths).map_err(|_| USAGE)?;
        let tokens = parse_tokens(tokens.to_str().ok_or("TOKENS is not UTF-8")?)?;
        if tokens.is_empty() {
            return Err("TOKENS must contain at least one token ID".into());
        }
        let jobs = vec![(tokens, with_ext(&output, ".bin"), with_ext(&output, ".json"))];
        (checkpoint, pack, jobs, true)
    };
    for (tokens, bin, json) in &jobs {
        opts.max_ctx = opts.max_ctx.max(tokens.len());
        // Checked before the load, which can take minutes.
        if let Some(old) = [bin, json].into_iter().find(|p| p.exists()) {
            return Err(format!("{} already exists", old.display()).into());
        }
    }

    let ctx = CudaContext::new(0)?;
    let mut engine = Mistral5Engine::load(&ctx, checkpoint.as_ref(), pack.as_ref(), &opts)?;
    for (i, (tokens, bin, json)) in jobs.iter().enumerate() {
        let logits = engine.prefill_logits(tokens)?;
        if !verbose {
            print!("[{}/{}] ", i + 1, jobs.len());
        }
        write_output(&engine, &opts, tokens, &logits, bin, json, top_k, verbose)?;
    }
    Ok(())
}
