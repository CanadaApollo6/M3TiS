//! Dump four greedy steps for each of two prompts. Compare two dumps with `cmp`.
//! Each record contains input length and token IDs, vocabulary length, the full
//! f32 logit vector, and the chosen token ID, all little-endian 32-bit words.
use m3tis_cuda::CudaContext;
use m3tis_format::tokenizer::BpeTokenizer;
use m3tis_models::engine::{LoadOptions, ModelArch, detect_model_arch};
use m3tis_models::inkling2::Inkling2LoopEngine;
use m3tis_models::qwen35_moe::Qwen35MoeEngine;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checkpoint, dump] = args.as_slice() else {
        return Err("usage: bundle_logits CHECKPOINT OUTPUT".into());
    };
    let dir = PathBuf::from(checkpoint);
    let tokenizer = BpeTokenizer::from_path(&dir)?;
    let opts = LoadOptions {
        ram_gib: 1.0,
        vram_gib: Some(3.0),
        max_ctx: 128,
        max_chunk_rows: 16,
        prefill_batch: 0,
        prefix_cache_slots: 1,
        ..Default::default()
    };
    let ctx = CudaContext::new(0)?;
    let mut out = BufWriter::new(File::create_new(dump)?);
    let prompts = ["The capital of France is", "What is six times seven?"];
    match detect_model_arch(&dir)? {
        ModelArch::Qwen35Dense | ModelArch::Qwen35Moe => {
            let mut engine = Qwen35MoeEngine::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts)?;
            let vocab = engine.model.cfg.vocab_size;
            for prompt in prompts {
                let tokens = tokenizer.encode(prompt);
                dump_steps(&mut out, tokens, vocab, |prefix, _| {
                    Ok(engine
                        .model
                        .prefill_cached(&mut engine.state, prefix, &[])?
                        .0)
                })?;
            }
        }
        ModelArch::Inkling2Loop => {
            let mut engine = Inkling2LoopEngine::load(&ctx, &dir, &opts)?;
            let vocab = engine.cfg.unpadded_vocab_size;
            for prompt in prompts {
                engine.reset_state()?;
                let tokens = tokenizer.encode(prompt);
                dump_steps(&mut out, tokens, vocab, |_, suffix| {
                    engine
                        .forward_chunk(suffix, true)?
                        .ok_or("missing logits".into())
                })?;
            }
        }
        arch => return Err(format!("unsupported bundle architecture: {arch:?}").into()),
    }
    out.flush()?;
    Ok(())
}

fn dump_steps(
    out: &mut impl Write,
    mut tokens: Vec<i32>,
    vocab: usize,
    mut forward: impl FnMut(&[i32], &[i32]) -> Result<Vec<f32>, Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let mut offset = 0;
    let prompt_len = tokens.len();
    for _ in 0..4 {
        let logits = forward(&tokens, &tokens[offset..])?;
        if logits.len() != vocab || vocab == 0 || !logits.iter().all(|x| x.is_finite()) {
            return Err("expected a full vocabulary of finite logits".into());
        }
        let mut best = 0;
        for i in 1..vocab {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        out.write_all(&(tokens.len() as u32).to_le_bytes())?;
        for token in &tokens {
            out.write_all(&token.to_le_bytes())?;
        }
        out.write_all(&(vocab as u32).to_le_bytes())?;
        for logit in logits {
            out.write_all(&logit.to_le_bytes())?;
        }
        out.write_all(&(best as i32).to_le_bytes())?;
        offset = tokens.len();
        tokens.push(best as i32);
    }
    println!(
        "vocab={vocab} prompt={:?} greedy={:?}",
        &tokens[..prompt_len],
        &tokens[prompt_len..]
    );
    Ok(())
}
