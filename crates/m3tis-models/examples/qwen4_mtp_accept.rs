//! Greedy acceptance of the Flash-Next MTP head (`M3TIS_QWEN4_MTP=1`).
//!
//! `qwen4_mtp_accept [case ...]` reports, per case, how often 1, 2 and 3 chained MTP drafts
//! all match the trunk's greedy tokens, and the expected tokens per verify for k = 1..3.
//! Cases: `short` (the 28-token chat plus 128 greedy tokens generated here) and `p0`..`p4`
//! (agent transcripts, teacher forced; drafts at positions 4096 .. 4096 + QWEN4_MTP_AGENT), and
//! `g0`..`g4` (the first 4,096 tokens of those transcripts plus QWEN4_MTP_AGENT greedy tokens
//! generated here, which is what speculative decode would draft against).
//! Environment: QWEN4_KL_VRAM_GIB / QWEN4_KL_RAM_GIB as for qwen4_kl, QWEN4_MTP_DEPTH (3),
//! QWEN4_MTP_AGENT (512), plus the head's M3TIS_QWEN4_MTP_TAP / M3TIS_QWEN4_MTP_POS variants.
use m3tis_cuda::CudaContext;
use m3tis_models::engine::{GenerateRequest, InferenceEngine, LoadOptions};
use m3tis_models::glm53::ForwardOpts;
use m3tis_models::qwen4_exp::Qwen4ExpEngine;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn npy_i32(path: &Path) -> Result<Vec<i32>> {
    let bytes = std::fs::read(path)?;
    let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    Ok(bytes[10 + header..].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn main() -> Result<()> {
    let mut cases: Vec<String> = std::env::args().skip(1).collect();
    if cases.is_empty() {
        cases = ["short", "p0", "p1", "p2", "p3", "p4"].map(String::from).to_vec();
    }
    let env = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let depth = env("QWEN4_MTP_DEPTH", 3.) as usize;
    let agent = env("QWEN4_MTP_AGENT", 512.) as usize;
    let weights = PathBuf::from(std::env::var("HOME")?).join("models/Qwen3.8-Flash-Next-exl3-2.68bpw");
    let opts = LoadOptions {
        vram_gib: Some(env("QWEN4_KL_VRAM_GIB", 11.)),
        ram_gib: env("QWEN4_KL_RAM_GIB", 22.),
        max_ctx: 8192,
        max_chunk_rows: 256,
        prefill_batch: m3tis_models::qwen4_exp::PREFILL_BATCH,
        prewarm_vram: true,
        prewarm_ram: true,
        ..LoadOptions::default()
    };
    let ctx = CudaContext::new(0)?;
    let mut engine = Qwen4ExpEngine::load(&ctx, &weights, &weights.join("experts.m3tis"), &opts)?;
    let root = PathBuf::from(std::env::var("HOME")?).join(".cache/m3tis/reference/qwen4_exp");
    let mut total = (0usize, vec![0usize; depth]);
    for case in &cases {
        let short = case == "short";
        let greedy = case.starts_with('g');
        let fixture = if short { "smoke2/p0".to_string() } else { format!("agent/p{}", &case[1..]) };
        let full = npy_i32(&root.join(fixture).join("tokens.npy"))?;
        // Greedy agent cases continue the transcript from three cut points.
        let cuts: Vec<usize> = if short { vec![full.len()] } else if greedy { vec![3072, 4096, 5120] } else { vec![0] };
        for cut in cuts {
            let started = Instant::now();
            let mut tokens = full.clone();
            let (start, end) = if short || greedy {
                tokens.truncate(cut);
                let prompt = tokens.clone();
                let req = GenerateRequest {
                    prompt_tokens: &prompt,
                    vision_spans: &[],
                    max_tokens: if short { 128 } else { agent },
                    max_drafts: 0,
                    conf_threshold: 0.,
                    temperature: 0.,
                    top_p: 1.,
                    min_p: 0.,
                    seed: 0,
                    fwd_opts: ForwardOpts::default(),
                };
                tokens.extend(engine.generate_stream(&req, &mut |_| true)?.generated_tokens);
                (prompt.len() - 1, tokens.len().saturating_sub(depth))
            } else {
                (4096, (4096 + agent).min(tokens.len() - depth))
            };
            let name = if greedy { format!("{case}@{cut}") } else { case.clone() };
            if end < start + 8 {
                println!("{name}: skipped, generation ended after {} tokens", tokens.len() - cut);
                continue;
            }
            let a = engine.mtp_acceptance(&tokens, start, end, depth)?;
            report(&name, a.positions, &a.accepted, started.elapsed().as_secs_f64());
            total.0 += a.positions;
            for (t, n) in total.1.iter_mut().zip(&a.accepted) {
                *t += n;
            }
        }
    }
    report("all", total.0, &total.1, 0.);
    Ok(())
}

fn report(case: &str, positions: usize, accepted: &[usize], secs: f64) {
    let rates: Vec<f64> = accepted.iter().map(|&n| n as f64 / positions.max(1) as f64).collect();
    let mut line = format!("{case}: {positions} positions");
    for (j, r) in rates.iter().enumerate() {
        let cond = if j == 0 { *r } else { r / rates[j - 1].max(1e-9) };
        line += &format!(" | a{}={:.3} (cond {:.3})", j + 1, r, cond);
    }
    let mut expected = 1.;
    for (k, r) in rates.iter().enumerate() {
        expected += r;
        line += &format!(" | E[k={}]={:.2}", k + 1, expected);
    }
    if secs > 0. {
        line += &format!(" | {secs:.1}s");
    }
    println!("{line}");
}
