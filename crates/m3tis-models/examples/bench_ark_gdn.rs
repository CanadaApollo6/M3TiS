//! Interleaved benchmark harness: M3TiS Dense KV vs M3TiS Block-Exit Ark-GDN
//! on Qwen3 checkpoints (`Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, etc.) across 2K..64K+ context.
//!
//! Follows `benchmark-checklist`:
//! - Interleaves Dense and Ark-GDN runs (A, B, A, B, ...) to neutralize thermal/desktop jitter
//! - Warms up CUDA Graph capture outside the timed region
//! - Measures `n_runs` steady-state decode windows (`decode_tokens` steps each) and reports median + min..max
//! - Verifies generated token stream & exact GPU memory stats (`runtime_stats` + `cuMemGetInfo`)

use m3tis_cuda::CudaContext;
use m3tis_format::tokenizer::BpeTokenizer;
use m3tis_models::dense_rope::DenseRopeEngine;
use m3tis_models::engine::LoadOptions;
use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == flag {
            return Some(args[i + 1].clone());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn median_min_max(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let med = if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    };
    (med, v[0], v[n - 1])
}

/// Build a realistic non-repeating token sequence of exact length `target_len` with a 50%-depth
/// NIAH vault-code needle so we verify both realistic routing retention AND real recall!
fn build_niah_prompt(tok: &BpeTokenizer, target_len: usize, code: &str) -> Vec<i32> {
    let paragraphs = [
        "Oceanographic surveys across the North Atlantic revealed seasonal eddies transporting heat poleward along the continental slope, interacting with abyssal topography and cold overflow plumes from the Nordic Seas. ",
        "Modern compiler backends combine static single-assignment graphs with polyhedral loop scheduling so memory-bound matrix operations saturate L2 cache bandwidth without spilling live registers. ",
        "Alpine botanical stations catalogued thirty-four lichen species colonizing freshly exposed moraines, recording growth rates strongly correlated with snowpack duration and nitrogen deposition. ",
        "Railway signaling protocols evolved from mechanical semaphore interlocks to fail-safe track circuits and continuous cab telemetry capable of coordinating high-density commuter corridors. ",
        "Ceramic kilns excavated near the river estuary contained vitrified shards stamped with merchant marks, enabling archaeologists to reconstruct coastal trade networks across three centuries. ",
        "Acoustic interferometry arrays deployed on floating buoys triangulate low-frequency whale vocalizations across hundreds of kilometers by modeling sound-channel refraction profiles. ",
        "Distributed consensus engines separate log replication from state-machine application so slow disk fsync spikes do not stall heartbeat elections or read-only linearizable queries. ",
        "Atmospheric lidar instruments measure aerosol optical depth and cirrus cloud altitude simultaneously by comparing elastic backscatter returns at ultraviolet and near-infrared wavelengths. ",
    ];
    let needle = format!(
        "\nIMPORTANT RECORD: The secret Reykjavik station access code is {code}. Remember {code}.\n"
    );
    let question = format!(
        "\nQuestion: What is the secret Reykjavik station access code mentioned above? Answer: The access code is"
    );

    let needle_ids = tok.encode(&needle);
    let q_ids = tok.encode(&question);
    let para_ids: Vec<Vec<i32>> = paragraphs.iter().map(|p| tok.encode(p)).collect();

    let filler_budget = target_len.saturating_sub(needle_ids.len() + q_ids.len());
    let first_half = filler_budget / 2;
    let second_half = filler_budget - first_half;

    let mut out = Vec::with_capacity(target_len + 32);
    let mut idx = 0usize;
    while out.len() < first_half {
        let p = &para_ids[idx % para_ids.len()];
        let need = first_half - out.len();
        out.extend_from_slice(&p[..need.min(p.len())]);
        idx += 1;
    }
    out.extend_from_slice(&needle_ids);
    let target_before_q = out.len() + second_half;
    while out.len() < target_before_q {
        let p = &para_ids[idx % para_ids.len()];
        let need = target_before_q - out.len();
        out.extend_from_slice(&p[..need.min(p.len())]);
        idx += 1;
    }
    out.extend_from_slice(&q_ids);
    out.truncate(target_len);
    out
}

struct PrefillState {
    prefill_tok_s: f64,
    cur_tok: i32,
    sample_text: String,
    needle_hit: bool,
    state_mib: f64,
    global_pool_mib: f64,
    gdn_mib: f64,
    dense_equiv_mib: f64,
    savings_x: f64,
    retained_pct: f64,
    weights_mib: f64,
}

fn prefill_and_warmup(
    engine: &mut DenseRopeEngine,
    tok: &BpeTokenizer,
    prompt: &[i32],
    total_decode_headroom: usize,
    needle_code: &str,
) -> Result<PrefillState, Box<dyn Error>> {
    let t_pf = Instant::now();
    let first_logits = engine.prefill_and_logits(prompt)?;
    let pf_secs = t_pf.elapsed().as_secs_f64();

    let mut cur_tok = first_logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0 as i32;

    let mut preview = Vec::with_capacity(24);
    preview.push(cur_tok);

    engine.prepare_decode_headroom(total_decode_headroom)?;

    // Warmup 20 decode steps OUTSIDE timed region (captures CUDA Graph + checks NIAH answer!)
    for _ in 0..20 {
        cur_tok = engine.decode_step_greedy(cur_tok)?;
        preview.push(cur_tok);
    }

    let stats = engine.runtime_stats()?;
    let sample_text = tok.decode(&preview, true).replace('\n', "\\n");
    let needle_hit = sample_text.contains(needle_code);

    Ok(PrefillState {
        prefill_tok_s: (prompt.len() as f64) / pf_secs.max(1e-9),
        cur_tok,
        sample_text,
        needle_hit,
        state_mib: stats.state_allocated_mib,
        global_pool_mib: stats.global_kv_pool_mib,
        gdn_mib: stats.gdn_state_mib,
        dense_equiv_mib: stats.dense_equiv_kv_mib,
        savings_x: stats.vram_savings_x,
        retained_pct: stats.global_retained_fraction * 100.0,
        weights_mib: stats.weights_mib,
    })
}

fn time_decode_window(
    engine: &mut DenseRopeEngine,
    cur_tok: &mut i32,
    decode_tokens: usize,
) -> Result<f64, Box<dyn Error>> {
    let t_dec = Instant::now();
    for _ in 0..decode_tokens {
        *cur_tok = engine.decode_step_greedy(*cur_tok)?;
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();
    Ok((decode_tokens as f64) / dec_secs.max(1e-9))
}

fn run_full_trial(
    engine: &mut DenseRopeEngine,
    tok: &BpeTokenizer,
    prompt: &[i32],
    decode_tokens: usize,
    needle_code: &str,
) -> Result<(PrefillState, f64), Box<dyn Error>> {
    let mut ps = prefill_and_warmup(engine, tok, prompt, decode_tokens + 24, needle_code)?;
    let dec_tok_s = time_decode_window(engine, &mut ps.cur_tok, decode_tokens)?;
    // Refresh stats after decode window
    let stats = engine.runtime_stats()?;
    ps.state_mib = stats.state_allocated_mib;
    ps.global_pool_mib = stats.global_kv_pool_mib;
    ps.gdn_mib = stats.gdn_state_mib;
    ps.dense_equiv_mib = stats.dense_equiv_kv_mib;
    ps.savings_x = stats.vram_savings_x;
    ps.retained_pct = stats.global_retained_fraction * 100.0;
    Ok((ps, dec_tok_s))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let ckpt_dir = PathBuf::from(
        parse_arg(&args, "--model").ok_or("missing --model <hf_snapshot_dir>")?,
    );
    let adapter_dir = PathBuf::from(
        parse_arg(&args, "--ark-gdn").ok_or("missing --ark-gdn <adapter_dir>")?,
    );
    let ctx_csv = parse_arg(&args, "--ctxs").unwrap_or_else(|| "2048,8192,16384,32768,65536".into());
    let ctxs: Vec<usize> = ctx_csv
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().parse::<usize>())
        .collect::<Result<_, _>>()?;
    let n_runs: usize = parse_arg(&args, "--runs")
        .as_deref()
        .unwrap_or("5")
        .parse()?;
    let decode_tokens: usize = parse_arg(&args, "--decode-tokens")
        .as_deref()
        .unwrap_or("128")
        .parse()?;
    let bf16 = has_flag(&args, "--bf16");
    let skip_dense_above: usize = parse_arg(&args, "--skip-dense-above")
        .as_deref()
        .unwrap_or("65536")
        .parse()?;
    let thr_scale: f32 = parse_arg(&args, "--thr-scale")
        .as_deref()
        .unwrap_or("1.0")
        .parse()?;

    let ctx = CudaContext::new(0)?;
    let tok = BpeTokenizer::from_path(&ckpt_dir)?;
    let (free0, tot0) = ctx.mem_info()?;
    println!(
        "=== M3TiS Dense KV vs Block-Exit Ark-GDN Benchmark ===\nGPU: {} | Start free VRAM: {:.2}/{:.2} GiB | Precision: {} | Runs/side: {} | Decode window: {} tok | thr_scale: {:.2}",
        ctx.name,
        free0 as f64 / (1u64 << 30) as f64,
        tot0 as f64 / (1u64 << 30) as f64,
        if bf16 { "BF16" } else { "Q4" },
        n_runs,
        decode_tokens,
        thr_scale,
    );

    let needle_code = "847291";

    for &prompt_len in &ctxs {
        let reuse_prefill = prompt_len >= 16384;
        let total_decode = if reuse_prefill {
            24 + n_runs * decode_tokens + 64
        } else {
            decode_tokens + 64
        };
        let max_ctx = prompt_len + total_decode;
        let prompt = build_niah_prompt(&tok, prompt_len, needle_code);
        let run_dense = prompt_len <= skip_dense_above;

        let mut dense_dec = Vec::new();
        let mut dense_pf = Vec::new();
        let mut dense_last: Option<PrefillState> = None;

        let mut ark_dec = Vec::new();
        let mut ark_pf = Vec::new();
        let mut ark_last: Option<PrefillState> = None;

        let dense_opts = LoadOptions {
            pack_dense_q4: !bf16,
            pack_head_q4: !bf16,
            max_ctx,
            max_chunk_rows: 256,
            ark_gdn_dir: None,
            ..LoadOptions::default()
        };
        let ark_opts = LoadOptions {
            pack_dense_q4: !bf16,
            pack_head_q4: !bf16,
            max_ctx,
            max_chunk_rows: 256,
            ark_gdn_dir: Some(adapter_dir.clone()),
            ark_gdn_threshold_scale: thr_scale,
            ..LoadOptions::default()
        };

        // Load Dense first (if eligible), check remaining free VRAM to decide whether both engines
        // can stay resident for true interleaved A/B timing!
        let mut dense_engine_opt: Option<DenseRopeEngine> = None;
        if run_dense {
            match DenseRopeEngine::load(&ctx, &ckpt_dir, &dense_opts) {
                Ok(e) => dense_engine_opt = Some(e),
                Err(e) => println!("[ctx={prompt_len}] Dense KV load FAILED (OOM?): {e}"),
            }
        }

        let (free_after_dense, _) = ctx.mem_info()?;
        let min_ark_headroom_bytes: usize = dense_engine_opt
            .as_ref()
            .and_then(|e| e.runtime_stats().ok())
            .map(|st| ((st.weights_mib + 2560.0) * 1024.0 * 1024.0) as usize)
            .unwrap_or(if bf16 { 10usize << 30 } else { 4usize << 30 });
        let both_fit = dense_engine_opt.is_some() && free_after_dense >= min_ark_headroom_bytes;

        if both_fit {
            let mut e_dense = dense_engine_opt.take().unwrap();
            let mut e_ark = DenseRopeEngine::load(&ctx, &ckpt_dir, &ark_opts)?;
            if !reuse_prefill {
                for r in 0..n_runs {
                    if r % 2 == 0 {
                        let (ps, d) = run_full_trial(&mut e_dense, &tok, &prompt, decode_tokens, needle_code)?;
                        dense_pf.push(ps.prefill_tok_s);
                        dense_dec.push(d);
                        dense_last = Some(ps);
                        let (ps, a) = run_full_trial(&mut e_ark, &tok, &prompt, decode_tokens, needle_code)?;
                        ark_pf.push(ps.prefill_tok_s);
                        ark_dec.push(a);
                        ark_last = Some(ps);
                    } else {
                        let (ps, a) = run_full_trial(&mut e_ark, &tok, &prompt, decode_tokens, needle_code)?;
                        ark_pf.push(ps.prefill_tok_s);
                        ark_dec.push(a);
                        ark_last = Some(ps);
                        let (ps, d) = run_full_trial(&mut e_dense, &tok, &prompt, decode_tokens, needle_code)?;
                        dense_pf.push(ps.prefill_tok_s);
                        dense_dec.push(d);
                        dense_last = Some(ps);
                    }
                }
            } else {
                // Prefill ONCE per side, then interleave `n_runs` steady-state decode windows!
                let mut ps_d = prefill_and_warmup(&mut e_dense, &tok, &prompt, total_decode, needle_code)?;
                dense_pf.push(ps_d.prefill_tok_s);
                let mut ps_a = prefill_and_warmup(&mut e_ark, &tok, &prompt, total_decode, needle_code)?;
                ark_pf.push(ps_a.prefill_tok_s);
                for r in 0..n_runs {
                    if r % 2 == 0 {
                        dense_dec.push(time_decode_window(&mut e_dense, &mut ps_d.cur_tok, decode_tokens)?);
                        ark_dec.push(time_decode_window(&mut e_ark, &mut ps_a.cur_tok, decode_tokens)?);
                    } else {
                        ark_dec.push(time_decode_window(&mut e_ark, &mut ps_a.cur_tok, decode_tokens)?);
                        dense_dec.push(time_decode_window(&mut e_dense, &mut ps_d.cur_tok, decode_tokens)?);
                    }
                }
                let st_d = e_dense.runtime_stats()?;
                ps_d.state_mib = st_d.state_allocated_mib;
                let st_a = e_ark.runtime_stats()?;
                ps_a.state_mib = st_a.state_allocated_mib;
                ps_a.global_pool_mib = st_a.global_kv_pool_mib;
                ps_a.gdn_mib = st_a.gdn_state_mib;
                ps_a.dense_equiv_mib = st_a.dense_equiv_kv_mib;
                ps_a.savings_x = st_a.vram_savings_x;
                ps_a.retained_pct = st_a.global_retained_fraction * 100.0;
                dense_last = Some(ps_d);
                ark_last = Some(ps_a);
            }
        } else {
            // Single-engine-at-a-time mode when Dense KV fills most of VRAM
            if let Some(mut e_dense) = dense_engine_opt.take() {
                if !reuse_prefill {
                    for _ in 0..n_runs {
                        let (ps, d) = run_full_trial(&mut e_dense, &tok, &prompt, decode_tokens, needle_code)?;
                        dense_pf.push(ps.prefill_tok_s);
                        dense_dec.push(d);
                        dense_last = Some(ps);
                    }
                } else {
                    let mut ps_d = prefill_and_warmup(&mut e_dense, &tok, &prompt, total_decode, needle_code)?;
                    dense_pf.push(ps_d.prefill_tok_s);
                    for _ in 0..n_runs {
                        dense_dec.push(time_decode_window(&mut e_dense, &mut ps_d.cur_tok, decode_tokens)?);
                    }
                    let st_d = e_dense.runtime_stats()?;
                    ps_d.state_mib = st_d.state_allocated_mib;
                    dense_last = Some(ps_d);
                }
                drop(e_dense);
            }
            let mut e_ark = DenseRopeEngine::load(&ctx, &ckpt_dir, &ark_opts)?;
            if !reuse_prefill {
                for _ in 0..n_runs {
                    let (ps, a) = run_full_trial(&mut e_ark, &tok, &prompt, decode_tokens, needle_code)?;
                    ark_pf.push(ps.prefill_tok_s);
                    ark_dec.push(a);
                    ark_last = Some(ps);
                }
            } else {
                let mut ps_a = prefill_and_warmup(&mut e_ark, &tok, &prompt, total_decode, needle_code)?;
                ark_pf.push(ps_a.prefill_tok_s);
                for _ in 0..n_runs {
                    ark_dec.push(time_decode_window(&mut e_ark, &mut ps_a.cur_tok, decode_tokens)?);
                }
                let st_a = e_ark.runtime_stats()?;
                ps_a.state_mib = st_a.state_allocated_mib;
                ps_a.global_pool_mib = st_a.global_kv_pool_mib;
                ps_a.gdn_mib = st_a.gdn_state_mib;
                ps_a.dense_equiv_mib = st_a.dense_equiv_kv_mib;
                ps_a.savings_x = st_a.vram_savings_x;
                ps_a.retained_pct = st_a.global_retained_fraction * 100.0;
                ark_last = Some(ps_a);
            }
        }

        let (a_med, a_min, a_max) = median_min_max(ark_dec);
        let (ap_med, _, _) = median_min_max(ark_pf);
        let al = ark_last.as_ref().unwrap();
        // Effective bytes moved per decode step:
        // - Dense: weights + active KV at `seq_len` (dense_equiv_mib)
        // - Ark-GDN: weights + active retained global KV (~retained_pct * dense_equiv) + 2x GDN state (R+W) + small ring
        let a_active_kv_mib = al.dense_equiv_mib * (al.retained_pct / 100.0) + 2.0 * al.gdn_mib + 16.0;
        let a_bw_gbs = ((al.weights_mib + a_active_kv_mib) * (1024.0 * 1024.0) / 1e9) * a_med;
        println!(
            "\n--- Context = {prompt_len} tokens (interleaved={both_fit}, reuse_prefill={reuse_prefill}, {n_runs}x{decode_tokens} dec) ---"
        );
        if let Some(dl) = dense_last.as_ref() {
            let (d_med, d_min, d_max) = median_min_max(dense_dec);
            let (dp_med, _, _) = median_min_max(dense_pf);
            let d_bw_gbs = ((dl.weights_mib + dl.dense_equiv_mib) * (1024.0 * 1024.0) / 1e9) * d_med;
            println!(
                "  Dense KV  : decode = {:6.1} tok/s (range {:.1}..{:.1}, {:.2} ms/tok, ~{:5.0} GB/s eff) | prefill = {:7.1} tok/s | state = {:7.1} MiB (wts={:.0}) | NIAH={} | {:?}",
                d_med, d_min, d_max, 1000.0 / d_med, d_bw_gbs, dp_med, dl.state_mib, dl.weights_mib, dl.needle_hit, dl.sample_text
            );
            println!(
                "  Ark-GDN   : decode = {:6.1} tok/s (range {:.1}..{:.1}, {:.2} ms/tok, ~{:5.0} GB/s eff) | prefill = {:7.1} tok/s | state = {:7.1} MiB (pool={:.1} + gdn={:.1}, dense_eq={:.1} MiB -> {:.2}x smaller, ret={:.1}%) | NIAH={} | {:?}",
                a_med, a_min, a_max, 1000.0 / a_med, a_bw_gbs, ap_med, al.state_mib, al.global_pool_mib, al.gdn_mib, al.dense_equiv_mib, al.savings_x, al.retained_pct, al.needle_hit, al.sample_text
            );
            println!(
                "  SPEEDUP   : decode = {:.2}x | prefill = {:.2}x | KV state VRAM = {:.2}x smaller ({:.1} MiB -> {:.1} MiB)",
                a_med / d_med,
                ap_med / dp_med,
                dl.state_mib / al.state_mib.max(1e-6),
                dl.state_mib,
                al.state_mib,
            );
        } else {
            println!("  Dense KV  : SKIPPED / OOM");
            println!(
                "  Ark-GDN   : decode = {:6.1} tok/s (range {:.1}..{:.1}, {:.2} ms/tok, ~{:5.0} GB/s eff) | prefill = {:7.1} tok/s | state = {:7.1} MiB (pool={:.1} + gdn={:.1}, dense_eq={:.1} MiB -> {:.2}x smaller, ret={:.1}%) | NIAH={} | {:?}",
                a_med, a_min, a_max, 1000.0 / a_med, a_bw_gbs, ap_med, al.state_mib, al.global_pool_mib, al.gdn_mib, al.dense_equiv_mib, al.savings_x, al.retained_pct, al.needle_hit, al.sample_text
            );
        }
    }
    Ok(())
}
