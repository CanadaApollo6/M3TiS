//! Capture per-bucket `attention.wo` activation statistics & BF16 samples on Mistral 5
//! for $0 closed-form rank-1 Thinkingless LoRA fitting.
//!
//! Usage:
//!   mistral5_probe_wo CHECKPOINT PACK PROBES_BIN OUT_DIR
//!     [--vram-gib X] [--ram-gib X] [--max-ctx N] [--sample-all] [--keep-stride N] [--ramble-stride N]

use m3tis_cuda::CudaContext;
use m3tis_models::engine::LoadOptions;
use m3tis_models::mistral5::wo_probe::NUM_BUCKETS;
use m3tis_models::mistral5::Mistral5Engine;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const PROBE_MAGIC: &[u8; 8] = b"M5PROBE1";
const USAGE: &str = "usage: mistral5_probe_wo CHECKPOINT PACK PROBES_BIN OUT_DIR \
                     [--vram-gib X] [--ram-gib X] [--max-ctx N] [--sample-all] \
                     [--keep-stride N] [--ramble-stride N]";

fn parse<T: std::str::FromStr>(flag: &str, value: Option<OsString>) -> Result<T, Box<dyn Error>> {
    let value = value.ok_or_else(|| format!("{flag} needs a value"))?;
    let text = value.to_str().ok_or_else(|| format!("{flag} is not UTF-8"))?;
    text.parse().map_err(|_| format!("invalid {flag} value '{text}'").into())
}

fn load_probes(path: &PathBuf) -> Result<Vec<(Vec<i32>, Vec<u8>)>, Box<dyn Error>> {
    let raw = fs::read(path)?;
    if raw.len() < 16 || &raw[..8] != PROBE_MAGIC {
        return Err(format!("{}: bad M5PROBE1 header", path.display()).into());
    }
    let n_seqs = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let n_buckets = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    if n_buckets != NUM_BUCKETS {
        return Err(format!("expected {NUM_BUCKETS} buckets, got {n_buckets}").into());
    }
    let mut off = 16usize;
    let mut seqs = Vec::with_capacity(n_seqs);
    for _ in 0..n_seqs {
        let len = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let mut ids = Vec::with_capacity(len);
        for _ in 0..len {
            ids.push(i32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        let buckets = raw[off..off + len].to_vec();
        off += len;
        seqs.push((ids, buckets));
    }
    if off != raw.len() {
        return Err(format!("trailing bytes in {}: off={off} len={}", path.display(), raw.len()).into());
    }
    Ok(seqs)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut opts = LoadOptions {
        disable_drafter: true,
        prefix_cache_slots: 0,
        max_ctx: 8192,
        ..Default::default()
    };
    let mut sample_all = false;
    let mut keep_stride: u64 = 2;
    let mut ramble_stride: u64 = 16;
    let mut paths = Vec::new();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--vram-gib") => opts.vram_gib = Some(parse("--vram-gib", args.next())?),
            Some("--ram-gib") => opts.ram_gib = parse("--ram-gib", args.next())?,
            Some("--max-ctx") => opts.max_ctx = parse("--max-ctx", args.next())?,
            Some("--sample-all") => sample_all = true,
            Some("--keep-stride") => keep_stride = parse("--keep-stride", args.next())?,
            Some("--ramble-stride") => ramble_stride = parse("--ramble-stride", args.next())?,
            Some(flag) if flag.starts_with("--") => {
                return Err(format!("unknown flag {flag}\n{USAGE}").into());
            }
            _ => paths.push(arg),
        }
    }
    let [checkpoint, pack, probes_bin, out_dir] =
        <[OsString; 4]>::try_from(paths).map_err(|_| USAGE)?;
    let probes_path = PathBuf::from(probes_bin);
    let out_dir = PathBuf::from(out_dir);

    let seqs = load_probes(&probes_path)?;
    let max_len = seqs.iter().map(|(ids, _)| ids.len()).max().unwrap_or(0);
    let total_tok: usize = seqs.iter().map(|(ids, _)| ids.len()).sum();
    opts.max_ctx = opts.max_ctx.max(max_len);
    eprintln!(
        "[probe] loaded {} sequences ({} tokens, max_len={}) from {}",
        seqs.len(),
        total_tok,
        max_len,
        probes_path.display()
    );

    let ctx = CudaContext::new(0)?;
    let mut engine = Mistral5Engine::load(&ctx, checkpoint.as_ref(), pack.as_ref(), &opts)?;
    engine.begin_wo_probe(&out_dir, sample_all, keep_stride, ramble_stride)?;

    let t0 = Instant::now();
    let mut done_tok = 0usize;
    for (i, (ids, buckets)) in seqs.iter().enumerate() {
        engine.prefill_wo_probe(ids, buckets)?;
        done_tok += ids.len();
        if (i + 1) % 10 == 0 || i + 1 == seqs.len() {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[probe] seq {}/{} ({}/{} tok) in {:.1}s ({:.0} tok/s)",
                i + 1,
                seqs.len(),
                done_tok,
                total_tok,
                dt,
                done_tok as f64 / dt.max(1e-6)
            );
        }
    }
    let (means_path, sample_counts) = engine.finish_wo_probe()?;
    eprintln!(
        "[probe] DONE in {:.1}s | means={} | sample_files={:?}",
        t0.elapsed().as_secs_f64(),
        means_path.display(),
        sample_counts
    );
    Ok(())
}
