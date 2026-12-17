//! Teacher-forced KL check for Flash-Next kernel and precision changes.
//!
//! `qwen4_kl dump DIR [case ...]` writes the top-128 next-token log-probabilities of a
//! reference build. `qwen4_kl compare DIR [case ...]` runs the current build on the same
//! tokens and reports mean KL(reference || current) in nats per token, the p99 per-token
//! KL and top-1 agreement. Cases: `short` (the 28-token chat plus 128 reference greedy
//! tokens, all teacher forced) and `p0`..`p4` (6,144-token agent prompts: prefill rows
//! 1, 3, 5, ... below 4,096, then 2,048 decode-path positions). The tail beyond the
//! reference's top 128 counts as one lumped outcome, so the KL is a tight lower bound.
//! `nll` is the current build's mean negative log-likelihood of the actual next token,
//! a quality measure that does not depend on matching the reference position by position.
//!
//! Environment: `QWEN4_KL_VRAM_GIB` / `QWEN4_KL_RAM_GIB` (default 14.1 / 22);
//! `QWEN4_KL_MAX_CTX` (default 8192) sizes the context, which selects the captured kernels;
//! `QWEN4_KL_TRACE=DIR` writes `DIR/<case>.tsv` with one `position path kl top1` line each.
use m3tis_cuda::CudaContext;
use m3tis_models::engine::{GenerateRequest, InferenceEngine, LoadOptions};
use m3tis_models::glm53::ForwardOpts;
use m3tis_models::qwen4_exp::Qwen4ExpEngine;
use std::error::Error;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TOP: usize = 128;
const SHORT_GEN: usize = 128;
const AGENT_SPLIT: usize = 4096;

fn npy_i32(path: &Path) -> Result<Vec<i32>> {
    let bytes = std::fs::read(path)?;
    let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let text = std::str::from_utf8(&bytes[10..10 + header])?;
    if !text.contains("'<i4'") {
        return Err(format!("{} is not little-endian int32", path.display()).into());
    }
    Ok(bytes[10 + header..].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    let lse = max + sum.ln();
    logits.iter().map(|&x| x as f64 - lse).collect()
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

struct Record {
    pos: u32,
    decode: bool,
    top: Vec<(u32, f32)>,
}

fn top_k(lp: &[f64]) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..lp.len() as u32).collect();
    idx.select_nth_unstable_by(TOP, |&a, &b| lp[b as usize].total_cmp(&lp[a as usize]));
    idx.truncate(TOP);
    idx.sort_by(|&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
    idx.into_iter().map(|i| (i, lp[i as usize] as f32)).collect()
}

fn write_case(path: &Path, tokens: &[i32], records: &[Record]) -> Result<()> {
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    out.write_all(&(tokens.len() as u32).to_le_bytes())?;
    for t in tokens {
        out.write_all(&t.to_le_bytes())?;
    }
    out.write_all(&(records.len() as u32).to_le_bytes())?;
    for r in records {
        out.write_all(&r.pos.to_le_bytes())?;
        out.write_all(&(r.decode as u32).to_le_bytes())?;
        for &(i, lp) in &r.top {
            out.write_all(&i.to_le_bytes())?;
            out.write_all(&lp.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

fn read_case(path: &Path) -> Result<(Vec<i32>, Vec<Record>)> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    let mut at = 0;
    let mut word = || {
        let w = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        at += 4;
        w
    };
    let n = word() as usize;
    let tokens = (0..n).map(|_| word() as i32).collect();
    let count = word() as usize;
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let pos = word();
        let decode = word() != 0;
        let top = (0..TOP).map(|_| (word(), f32::from_bits(word()))).collect();
        records.push(Record { pos, decode, top });
    }
    Ok((tokens, records))
}

#[derive(Default)]
struct Stats {
    kl: Vec<f64>,
    agree: usize,
    nll: Vec<f64>,
}

impl Stats {
    fn add(&mut self, reference: &Record, logits: &[f32], next: Option<i32>) {
        let lq = log_softmax(logits);
        if let Some(token) = next {
            self.nll.push(-lq[token as usize]);
        }
        let (mut kl, mut mass_p, mut mass_q) = (0f64, 0f64, 0f64);
        for &(i, lp) in &reference.top {
            let p = (lp as f64).exp();
            kl += p * (lp as f64 - lq[i as usize]);
            mass_p += p;
            mass_q += lq[i as usize].exp();
        }
        let (tail_p, tail_q) = ((1. - mass_p).max(0.), (1. - mass_q).max(1e-300));
        if tail_p > 0. {
            kl += tail_p * (tail_p.ln() - tail_q.ln());
        }
        self.kl.push(kl.max(0.));
        self.agree += (argmax(logits) as u32 == reference.top[0].0) as usize;
    }
    fn line(&self, label: &str) -> String {
        if self.kl.is_empty() {
            return format!("{label:>14}: no positions");
        }
        let mut sorted = self.kl.clone();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let mean = sorted.iter().sum::<f64>() / n as f64;
        let p99 = sorted[((n as f64 * 0.99).ceil() as usize).min(n) - 1];
        let nll = self.nll.iter().sum::<f64>() / self.nll.len().max(1) as f64;
        format!(
            "{label:>14}: n={n:5} mean_kl={mean:.6} p99_kl={p99:.6} max_kl={:.4} top1={:.4} nll={nll:.5}",
            sorted[n - 1],
            self.agree as f64 / n as f64
        )
    }
}

fn case_tokens(case: &str) -> Result<Vec<i32>> {
    let root = PathBuf::from(std::env::var("HOME")?).join(".cache/m3tis/reference/qwen4_exp");
    let fixture = if case == "short" { "smoke2/p0".to_string() } else { format!("agent/{case}") };
    npy_i32(&root.join(fixture).join("tokens.npy"))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mode, dir, cases) = match args.as_slice() {
        [mode, dir, cases @ ..] if mode == "dump" || mode == "compare" => {
            let cases: Vec<String> = if cases.is_empty() {
                ["short", "p0", "p1", "p2", "p3", "p4"].map(String::from).to_vec()
            } else {
                cases.to_vec()
            };
            (mode.as_str(), PathBuf::from(dir), cases)
        }
        _ => return Err("usage: qwen4_kl dump|compare DIR [short|p0..p4 ...]".into()),
    };
    let env = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let weights = PathBuf::from(std::env::var("HOME")?).join("models/Qwen3.8-Flash-Next-exl3-2.68bpw");
    let opts = LoadOptions {
        vram_gib: Some(env("QWEN4_KL_VRAM_GIB", 14.1)),
        ram_gib: env("QWEN4_KL_RAM_GIB", 22.),
        max_ctx: env("QWEN4_KL_MAX_CTX", 8192.) as usize,
        max_chunk_rows: 256,
        prefill_batch: m3tis_models::qwen4_exp::PREFILL_BATCH,
        prewarm_vram: true,
        prewarm_ram: true,
        ..LoadOptions::default()
    };
    let ctx = CudaContext::new(0)?;
    let loaded = Instant::now();
    let mut engine = Qwen4ExpEngine::load(&ctx, &weights, &weights.join("experts.m3tis"), &opts)?;
    eprintln!("[qwen4_kl] loaded in {:.1}s", loaded.elapsed().as_secs_f64());
    std::fs::create_dir_all(&dir)?;
    let (mut all, mut all_prefill, mut all_decode) = (Stats::default(), Stats::default(), Stats::default());
    for case in &cases {
        let started = Instant::now();
        let path = dir.join(format!("{case}.bin"));
        let prompt = case_tokens(case)?;
        let short = case == "short";
        let (split, stride) = if short { (prompt.len(), 1) } else { (AGENT_SPLIT, 2) };
        if mode == "dump" {
            let mut tokens = prompt.clone();
            if short {
                let req = GenerateRequest {
                    prompt_tokens: &prompt,
                    vision_spans: &[],
                    max_tokens: SHORT_GEN,
                    max_drafts: 0,
                    conf_threshold: 0.,
                    temperature: 0.,
                    top_p: 1.,
                    min_p: 0.,
                    seed: 0,
                    fwd_opts: ForwardOpts::default(),
                };
                let generated = engine.generate_stream(&req, &mut |_| true)?.generated_tokens;
                tokens.extend(generated);
            }
            let mut records = Vec::new();
            engine.teacher_forced(&tokens, split, stride, &mut |pos, logits, decode| {
                records.push(Record { pos: pos as u32, decode, top: top_k(&log_softmax(logits)) });
                Ok(())
            })?;
            write_case(&path, &tokens, &records)?;
            eprintln!("[qwen4_kl] {case}: wrote {} positions in {:.1}s", records.len(), started.elapsed().as_secs_f64());
        } else {
            let (tokens, records) = read_case(&path)?;
            if tokens[..prompt.len()] != prompt[..] {
                return Err(format!("{case}: reference dump has different prompt tokens").into());
            }
            let (mut prefill, mut decode) = (Stats::default(), Stats::default());
            let mut trace = std::env::var_os("QWEN4_KL_TRACE")
                .map(|d| std::fs::File::create(PathBuf::from(d).join(format!("{case}.tsv"))).map(BufWriter::new))
                .transpose()?;
            let mut next = records.iter();
            engine.teacher_forced(&tokens, split, stride, &mut |pos, logits, on_decode| {
                let r = next.next().ok_or("more positions than the reference")?;
                if r.pos as usize != pos || r.decode != on_decode {
                    return Err(format!("position mismatch: reference {} current {pos}", r.pos).into());
                }
                for s in [if on_decode { &mut decode } else { &mut prefill }, &mut all, if on_decode { &mut all_decode } else { &mut all_prefill }] {
                    s.add(r, logits, tokens.get(pos + 1).copied());
                }
                if let Some(out) = trace.as_mut() {
                    let path = if on_decode { &decode } else { &prefill };
                    let top1 = argmax(logits) as u32 == r.top[0].0;
                    writeln!(out, "{pos}\t{}\t{:.6}\t{}", if on_decode { "decode" } else { "prefill" },
                             path.kl.last().unwrap(), top1 as u8)?;
                }
                Ok(())
            })?;
            if next.next().is_some() {
                return Err(format!("{case}: fewer positions than the reference").into());
            }
            println!("{case} ({:.1}s)", started.elapsed().as_secs_f64());
            println!("{}", prefill.line("prefill path"));
            println!("{}", decode.line("decode path"));
        }
    }
    if mode == "compare" {
        println!("ALL");
        println!("{}", all_prefill.line("prefill path"));
        println!("{}", all_decode.line("decode path"));
        println!("{}", all.line("all"));
    }
    Ok(())
}
