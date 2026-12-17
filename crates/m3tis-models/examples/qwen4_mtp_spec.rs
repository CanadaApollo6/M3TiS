//! Greedy parity and acceptance of MTP speculative decode (`M3TIS_QWEN4_MTP=1`).
//!
//! `qwen4_mtp_spec [case ...]` generates each case twice, with plain greedy decode and with
//! MTP drafts (k from `M3TIS_QWEN4_MTP_K`), and reports how many leading tokens agree, the
//! share of positions that agree, drafts accepted per round and tokens per verify.
//! Cases: `short` (the 28-token chat, 128 tokens) and `g0`..`g4` (agent transcripts cut at
//! 3,072, 4,096 and 5,120 tokens, QWEN4_MTP_AGENT tokens each, default 256).
//! `qwen4_mtp_spec drift CASE AT ROWS [forced]` instead compares one ROWS-row trunk forward with ROWS
//! one-row forwards from the same state after prefilling AT tokens of CASE (`short`, `p0`..),
//! and prints every layer's trace points that differ, row by row. `forced` feeds each stage the
//! one-row results of the previous one, so only stages that differ per row show up.
//! `qwen4_mtp_spec time CASE AT N WIDTH...` times N verify forwards of each width (graphs unless
//! `M3TIS_QWEN4_VERIFY_GRAPH=0`; width 1 is a decode step). CASE `long` is the five agent
//! transcripts back to back, then p0 again, for positions past 30K (set QWEN4_MTP_CTX=32768).
//! Environment: QWEN4_KL_VRAM_GIB / QWEN4_KL_RAM_GIB as for qwen4_kl, QWEN4_MTP_CTX (default 8192).
use m3tis_cuda::CudaContext;
use m3tis_models::engine::{GenerateRequest, InferenceEngine, LoadOptions};
use m3tis_models::glm53::{ForwardOpts, GenerateResult};
use m3tis_models::qwen4_exp::Qwen4ExpEngine;
use std::error::Error;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn npy_i32(path: &Path) -> Result<Vec<i32>> {
    let bytes = std::fs::read(path)?;
    let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    Ok(bytes[10 + header..].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn run(engine: &mut Qwen4ExpEngine, prompt: &[i32], max_tokens: usize, drafts: usize) -> Result<GenerateResult> {
    let req = GenerateRequest {
        prompt_tokens: prompt,
        vision_spans: &[],
        max_tokens,
        max_drafts: drafts,
        conf_threshold: 0.,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        seed: 0,
        fwd_opts: ForwardOpts::default(),
    };
    engine.generate_stream(&req, &mut |_| true)
}

fn main() -> Result<()> {
    let mut cases: Vec<String> = std::env::args().skip(1).collect();
    if cases.is_empty() {
        cases = ["short", "g0", "g1", "g2", "g3", "g4"].map(String::from).to_vec();
    }
    let env = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let agent = env("QWEN4_MTP_AGENT", 256.) as usize;
    let weights = PathBuf::from(std::env::var("HOME")?).join("models/Qwen3.8-Flash-Next-exl3-2.68bpw");
    let opts = LoadOptions {
        vram_gib: Some(env("QWEN4_KL_VRAM_GIB", 11.)),
        ram_gib: env("QWEN4_KL_RAM_GIB", 22.),
        max_ctx: env("QWEN4_MTP_CTX", 8192.) as usize,
        max_chunk_rows: 256,
        prefill_batch: m3tis_models::qwen4_exp::PREFILL_BATCH,
        prewarm_vram: true,
        prewarm_ram: true,
        ..LoadOptions::default()
    };
    let ctx = CudaContext::new(0)?;
    let mut engine = Qwen4ExpEngine::load(&ctx, &weights, &weights.join("experts.m3tis"), &opts)?;
    let root = PathBuf::from(std::env::var("HOME")?).join(".cache/m3tis/reference/qwen4_exp");
    if cases[0] == "time" {
        let tokens = if cases[1] == "long" {
            let mut tokens = Vec::new();
            for p in [0, 1, 2, 3, 4, 0] {
                tokens.extend(npy_i32(&root.join(format!("agent/p{p}")).join("tokens.npy"))?);
            }
            tokens
        } else {
            let fixture = if cases[1] == "short" { "smoke2/p0".to_string() } else { format!("agent/p{}", &cases[1][1..]) };
            npy_i32(&root.join(fixture).join("tokens.npy"))?
        };
        let (at, n): (usize, usize) = (cases[2].parse()?, cases[3].parse()?);
        let widths: Vec<usize> = cases[4..].iter().map(|w| w.parse()).collect::<std::result::Result<_, _>>()?;
        let ms = engine.verify_timing(&tokens, at, n, &widths)?;
        let one = widths.iter().zip(&ms).find(|(w, _)| **w == 1).map(|(_, ms)| *ms);
        for (rows, ms) in widths.iter().zip(ms) {
            let ratio = one.map_or(String::new(), |one| format!(" ({:.2}x one row)", ms / one));
            println!("rows {rows} at {at}: {ms:.3} ms per verify forward{ratio}");
        }
        return Ok(());
    }
    if cases[0] == "drift" {
        let fixture = if cases[1] == "short" { "smoke2/p0".to_string() } else { format!("agent/p{}", &cases[1][1..]) };
        let tokens = npy_i32(&root.join(fixture).join("tokens.npy"))?;
        let (at, rows): (usize, usize) = (cases[2].parse()?, cases[3].parse()?);
        let forced = cases.get(4).is_some_and(|f| f == "forced");
        let drift = engine.verify_layer_drift(&tokens, at, rows, forced)?;
        for row in 0..rows {
            let first = drift.iter().find(|d| d.row == row && d.differing > 0);
            println!("row {row}: first difference {:?}", first.map(|d| (d.layer, d.point, d.max_diff, d.max_abs, d.differing)));
        }
        for d in drift.iter().filter(|d| d.differing > 0) {
            println!("layer {:2} {:8} row {} differing {:6} max_diff {:.3e} max_abs {:.3e} rel {:.3e}",
                d.layer, d.point, d.row, d.differing, d.max_diff, d.max_abs, d.max_diff / d.max_abs.max(1e-30));
        }
        return Ok(());
    }
    let (mut total_len, mut total_same, mut total_prefix) = (0, 0, 0);
    let (mut rounds, mut drafted, mut accepted, mut emitted) = (0, 0, 0, 0);
    for case in &cases {
        let short = case == "short";
        let fixture = if short { "smoke2/p0".to_string() } else { format!("agent/p{}", &case[1..]) };
        let full = npy_i32(&root.join(fixture).join("tokens.npy"))?;
        let cuts: Vec<usize> = if short { vec![full.len()] } else { vec![3072, 4096, 5120] };
        for cut in cuts {
            let prompt = &full[..cut];
            let max_tokens = if short { 128 } else { agent };
            let plain = run(&mut engine, prompt, max_tokens, 0)?;
            let spec = run(&mut engine, prompt, max_tokens, 1)?;
            let (a, b) = (&plain.generated_tokens, &spec.generated_tokens);
            let prefix = a.iter().zip(b).take_while(|(x, y)| x == y).count();
            let same = a.iter().zip(b).filter(|(x, y)| x == y).count();
            let s = &spec.spec_stats;
            let name = if short { case.clone() } else { format!("{case}@{cut}") };
            println!("{name}: plain {} spec {} tokens | same prefix {prefix} | same positions {same}/{} | \
                      accepted {}/{} drafts ({:.3}) | {:.2} tokens/verify | plain {:.1} tok/s spec {:.1} tok/s \
                      (draft {:.2}s verify {:.2}s commit {:.2}s)",
                a.len(), b.len(), a.len().max(b.len()), s.total_accepted, s.total_drafted,
                s.total_accepted as f64 / s.total_drafted.max(1) as f64,
                b.len() as f64 / s.rounds.max(1) as f64,
                a.len() as f64 / plain.decode_secs.max(1e-9), b.len() as f64 / spec.decode_secs.max(1e-9),
                s.draft_secs, s.verify_secs, s.commit_secs);
            if prefix < a.len().min(b.len()) {
                println!("  first difference at {prefix}: plain {:?} spec {:?}",
                    &a[prefix..(prefix + 4).min(a.len())], &b[prefix..(prefix + 4).min(b.len())]);
            }
            total_len += a.len().max(b.len());
            total_same += same;
            total_prefix += prefix;
            rounds += s.rounds;
            drafted += s.total_drafted;
            accepted += s.total_accepted;
            emitted += b.len();
        }
    }
    println!("all: same positions {total_same}/{total_len} ({:.3}), same prefix {total_prefix}, \
              accepted {accepted}/{drafted} ({:.3}), {:.2} tokens/verify",
        total_same as f64 / total_len.max(1) as f64, accepted as f64 / drafted.max(1) as f64,
        emitted as f64 / rounds.max(1) as f64);
    Ok(())
}
