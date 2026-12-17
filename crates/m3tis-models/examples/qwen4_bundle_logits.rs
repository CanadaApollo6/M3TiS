//! Bit-exact check for a Flash-Next checkpoint layout (for example a slim bundle against the
//! full EXL3 shards). Loads `DIR` at the serve defaults (32K context, 8,192-row prefill, decode
//! graphs), generates greedy tokens through `generate_stream`, then replays prompt + output
//! teacher forced and writes every next-token logit vector to `OUTPUT`. Compare two dumps
//! with `cmp`.
//!
//! Dump layout, little-endian 32-bit words: token count, token IDs, vocabulary size, then one
//! record per position (position, decode flag, vocabulary-size f32 logits). Prints the greedy
//! tokens and FNV-1a hashes of the first-step logits and of the whole dump.
//!
//! Environment: `QWEN4_CHECK_TOKENS` (default 64) output tokens; `QWEN4_CHECK_VRAM_GIB` /
//! `QWEN4_CHECK_RAM_GIB` (default automatic / 8) expert pools. Pool sizes change where experts
//! live, not what they compute.
use m3tis_cuda::CudaContext;
use m3tis_format::tokenizer::BpeTokenizer;
use m3tis_models::engine::{GenerateRequest, InferenceEngine, LoadOptions};
use m3tis_models::glm53::ForwardOpts;
use m3tis_models::qwen4_exp::{MAX_CONTEXT, PREFILL_BATCH, Qwen4ExpEngine};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const PROMPT: &str = "<|im_start|>user\nExplain in a short paragraph why the sky is blue, then give one everyday example.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checkpoint, dump] = args.as_slice() else {
        return Err("usage: qwen4_bundle_logits CHECKPOINT OUTPUT".into());
    };
    let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok());
    let dir = PathBuf::from(checkpoint);
    let tokenizer = BpeTokenizer::from_path(&dir)?;
    let opts = LoadOptions {
        vram_gib: env("QWEN4_CHECK_VRAM_GIB"),
        ram_gib: env("QWEN4_CHECK_RAM_GIB").unwrap_or(8.),
        max_ctx: MAX_CONTEXT,
        prefill_batch: PREFILL_BATCH,
        ..LoadOptions::default()
    };
    let ctx = CudaContext::new(0)?;
    let mut engine = Qwen4ExpEngine::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts)?;
    let prompt = tokenizer.encode(PROMPT);
    let req = GenerateRequest {
        prompt_tokens: &prompt,
        vision_spans: &[],
        max_tokens: env("QWEN4_CHECK_TOKENS").map_or(64, |n| n as usize),
        max_drafts: 0,
        conf_threshold: 0.,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        seed: 0,
        fwd_opts: ForwardOpts::default(),
    };
    let generated = engine.generate_stream(&req, &mut |_| true)?.generated_tokens;
    let mut tokens = prompt.clone();
    tokens.extend(&generated);

    let mut out = BufWriter::new(File::create_new(dump)?);
    let mut all = Fnv::new();
    let put = |out: &mut BufWriter<File>, all: &mut Fnv, bytes: &[u8]| -> std::io::Result<()> {
        all.add(bytes);
        out.write_all(bytes)
    };
    put(&mut out, &mut all, &(tokens.len() as u32).to_le_bytes())?;
    for t in &tokens {
        put(&mut out, &mut all, &t.to_le_bytes())?;
    }
    let mut first = None;
    let mut vocab = 0;
    let mut records = 0;
    engine.teacher_forced(&tokens, prompt.len(), 1, &mut |pos, logits, decode| {
        if vocab == 0 {
            vocab = logits.len();
            put(&mut out, &mut all, &(vocab as u32).to_le_bytes())?;
        }
        if logits.len() != vocab || !logits.iter().all(|x| x.is_finite()) {
            return Err("expected a full vocabulary of finite logits".into());
        }
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        if pos + 1 == prompt.len() {
            let mut h = Fnv::new();
            h.add(&bytes);
            first = Some(h.0);
        }
        put(&mut out, &mut all, &(pos as u32).to_le_bytes())?;
        put(&mut out, &mut all, &(decode as u32).to_le_bytes())?;
        put(&mut out, &mut all, &bytes)?;
        records += 1;
        Ok(())
    })?;
    out.flush()?;
    println!("decode settings: {}", engine.decode_settings().unwrap_or_default());
    println!("prompt tokens={} generated={} greedy={generated:?}", prompt.len(), generated.len());
    println!("text={:?}", tokenizer.decode(&generated, false));
    println!(
        "first-step logits fnv1a64={:016x} | {records} logit vectors x {vocab} | dump fnv1a64={:016x}",
        first.ok_or("no first-step logits")?,
        all.0
    );
    Ok(())
}
