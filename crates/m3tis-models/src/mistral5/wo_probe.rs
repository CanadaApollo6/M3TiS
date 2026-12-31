//! Zero-overhead activation-statistics probe for Mistral 5 `attention.wo` projections.
//!
//! Used offline by `examples/mistral5_probe_wo.rs` to fit closed-form rank-1 Thinkingless
//! (`W + alpha * u v^T`) PEFT LoRAs locally at $0 cost on exact Q4+MXFP4 serving weights.

use super::config::{Mistral5Config, MixerKind};
use super::layers::Scratch;
use super::weights::BlockWeights;
use super::Result;
use m3tis_cuda::Stream;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const NUM_BUCKETS: usize = 6;
const MEANS_MAGIC: &[u8; 8] = b"M5WOME01";
const SAMPLES_MAGIC: &[u8; 8] = b"M5WOSA01";

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

struct SampleWriter {
    writer: BufWriter<File>,
    n_samples: u32,
    keep_seen: u64,
    ramble_seen: u64,
    keep_stride: u64,
    ramble_stride: u64,
}

impl SampleWriter {
    fn create(
        path: &Path,
        mixer_slot: u32,
        is_dsa: u32,
        dim_in: u32,
        keep_stride: u64,
        ramble_stride: u64,
    ) -> Result<Self> {
        let f = File::create(path)?;
        let mut writer = BufWriter::with_capacity(1 << 20, f);
        writer.write_all(SAMPLES_MAGIC)?;
        writer.write_all(&mixer_slot.to_le_bytes())?;
        writer.write_all(&is_dsa.to_le_bytes())?;
        writer.write_all(&dim_in.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?; // backfilled on finish
        Ok(Self {
            writer,
            n_samples: 0,
            keep_seen: 0,
            ramble_seen: 0,
            keep_stride: keep_stride.max(1),
            ramble_stride: ramble_stride.max(1),
        })
    }

    #[inline]
    fn maybe_record(&mut self, bucket: u8, row_bf16: &[u16]) -> Result<()> {
        let take = match bucket {
            1 | 4 | 5 => {
                let idx = self.keep_seen;
                self.keep_seen += 1;
                idx % self.keep_stride == 0
            }
            2 => {
                let idx = self.ramble_seen;
                self.ramble_seen += 1;
                idx % self.ramble_stride == 0
            }
            3 => true, // keep every conclude_end token (~1.9K total)
            _ => false,
        };
        if !take {
            return Ok(());
        }
        self.writer.write_all(&[bucket])?;
        let bytes = unsafe {
            std::slice::from_raw_parts(row_bf16.as_ptr() as *const u8, row_bf16.len() * 2)
        };
        self.writer.write_all(bytes)?;
        self.n_samples += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<u32> {
        self.writer.flush()?;
        let mut f = self.writer.into_inner()?;
        f.seek(SeekFrom::Start(20))?;
        f.write_all(&self.n_samples.to_le_bytes())?;
        f.flush()?;
        Ok(self.n_samples)
    }
}

struct BlockStats {
    mixer_slot: u32,
    is_dsa: bool,
    dim_in: usize,
    counts: [u64; NUM_BUCKETS],
    sum_a: Vec<f64>,     // [NUM_BUCKETS * dim_in]
    /// Unweighted mean across the `num_residuals` wide streams *after* the attention `wide_write`.
    sum_resid: Vec<f64>, // [NUM_BUCKETS * dim_out]
    sum_y: Vec<f64>,     // [NUM_BUCKETS * dim_out]
    /// Squared L2 norm of the post-`wide_write` stream-mean residual vector per bucket.
    resid_sq: [f64; NUM_BUCKETS],
    samples: Option<SampleWriter>,
}

impl BlockStats {
    fn new(
        mixer_slot: u32,
        is_dsa: bool,
        dim_in: usize,
        dim_out: usize,
        samples: Option<SampleWriter>,
    ) -> Self {
        Self {
            mixer_slot,
            is_dsa,
            dim_in,
            counts: [0; NUM_BUCKETS],
            sum_a: vec![0.0; NUM_BUCKETS * dim_in],
            sum_resid: vec![0.0; NUM_BUCKETS * dim_out],
            sum_y: vec![0.0; NUM_BUCKETS * dim_out],
            resid_sq: [0.0; NUM_BUCKETS],
            samples,
        }
    }
}

pub struct WoProbeCollector {
    out_dir: PathBuf,
    dim_out: usize,
    num_residuals: usize,
    blocks: Vec<BlockStats>,
    buckets: Vec<u8>,
    host_a: Vec<u16>,
    host_y: Vec<u16>,
    host_streams: Vec<u16>,
}

impl WoProbeCollector {
    pub fn new(
        cfg: &Mistral5Config,
        blocks: &[BlockWeights],
        out_dir: &Path,
        sample_all_mixers: bool,
        keep_stride: u64,
        ramble_stride: u64,
    ) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        let dim_out = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let gdp_dim = cfg.gdp_out_dim();
        let mut stats = Vec::with_capacity(blocks.len());
        for b in blocks {
            let is_dsa = matches!(b.spec.mixer, MixerKind::Dsa { .. });
            let dim_in = if is_dsa { q_dim } else { gdp_dim };
            let slot = b.spec.mixer_slot as u32;
            let sample_this = is_dsa || sample_all_mixers;
            let samples = if sample_this {
                let p = out_dir.join(format!("samples_L{slot}.bin"));
                Some(SampleWriter::create(
                    &p,
                    slot,
                    u32::from(is_dsa),
                    dim_in as u32,
                    keep_stride,
                    ramble_stride,
                )?)
            } else {
                None
            };
            stats.push(BlockStats::new(slot, is_dsa, dim_in, dim_out, samples));
        }
        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            dim_out,
            num_residuals: cfg.num_residuals,
            blocks: stats,
            buckets: Vec::new(),
            host_a: Vec::new(),
            host_y: Vec::new(),
            host_streams: Vec::new(),
        })
    }

    pub fn set_seq_buckets(&mut self, buckets: &[u8]) {
        self.buckets.clear();
        self.buckets.extend_from_slice(buckets);
    }

    pub(super) fn record_tile(
        &mut self,
        stream: &Stream,
        scratch: &Scratch,
        block_idx: usize,
        pos_start: usize,
        rows: usize,
    ) -> Result<()> {
        if pos_start >= self.buckets.len() {
            return Ok(());
        }
        let usable = rows.min(self.buckets.len() - pos_start);
        let tile_buckets = &self.buckets[pos_start..pos_start + usable];
        if tile_buckets.iter().all(|&b| b == 0 || (b as usize) >= NUM_BUCKETS) {
            return Ok(());
        }

        let bs = &mut self.blocks[block_idx];
        let dim_in = bs.dim_in;
        let dim_out = self.dim_out;
        let ns = self.num_residuals;
        let a_ptr = if bs.is_dsa {
            scratch.dsa_attn.ptr()
        } else {
            scratch.gdp_o.ptr()
        };

        self.host_a.resize(usable * dim_in, 0);
        self.host_y.resize(usable * dim_out, 0);
        self.host_streams.resize(usable * ns * dim_out, 0);
        unsafe {
            stream.dtoh_async(self.host_a.as_mut_ptr() as *mut u8, a_ptr, usable * dim_in * 2)?;
            stream.dtoh_async(
                self.host_y.as_mut_ptr() as *mut u8,
                scratch.y.ptr(),
                usable * dim_out * 2,
            )?;
            stream.dtoh_async(
                self.host_streams.as_mut_ptr() as *mut u8,
                scratch.streams.ptr(),
                usable * ns * dim_out * 2,
            )?;
        }
        stream.synchronize()?;

        let inv_ns = 1.0f64 / (ns as f64);
        for (r, &b_u8) in tile_buckets.iter().enumerate() {
            let b = b_u8 as usize;
            if b == 0 || b >= NUM_BUCKETS {
                continue;
            }
            bs.counts[b] += 1;

            let a_row = &self.host_a[r * dim_in..(r + 1) * dim_in];
            let sa = &mut bs.sum_a[b * dim_in..(b + 1) * dim_in];
            for (dst, &bits) in sa.iter_mut().zip(a_row.iter()) {
                *dst += f64::from(bf16_to_f32(bits));
            }
            if let Some(ref mut sw) = bs.samples {
                sw.maybe_record(b_u8, a_row)?;
            }

            let y_row = &self.host_y[r * dim_out..(r + 1) * dim_out];
            let sy = &mut bs.sum_y[b * dim_out..(b + 1) * dim_out];
            for (dst, &bits) in sy.iter_mut().zip(y_row.iter()) {
                *dst += f64::from(bf16_to_f32(bits));
            }

            let st_row = &self.host_streams[r * ns * dim_out..(r + 1) * ns * dim_out];
            let sr = &mut bs.sum_resid[b * dim_out..(b + 1) * dim_out];
            let mut sq = 0.0f64;
            for c in 0..dim_out {
                let mut acc = 0.0f64;
                for s in 0..ns {
                    acc += f64::from(bf16_to_f32(st_row[s * dim_out + c]));
                }
                let mean_c = acc * inv_ns;
                sr[c] += mean_c;
                sq += mean_c * mean_c;
            }
            bs.resid_sq[b] += sq;
        }
        Ok(())
    }

    pub fn finish_and_save(self) -> Result<(PathBuf, Vec<(u32, u32)>)> {
        let means_path = self.out_dir.join("stats_means.bin");
        let mut w = BufWriter::new(File::create(&means_path)?);
        w.write_all(MEANS_MAGIC)?;
        w.write_all(&(self.blocks.len() as u32).to_le_bytes())?;
        w.write_all(&(NUM_BUCKETS as u32).to_le_bytes())?;
        w.write_all(&(self.dim_out as u32).to_le_bytes())?;

        let mut sample_counts = Vec::new();
        for bs in self.blocks {
            w.write_all(&bs.mixer_slot.to_le_bytes())?;
            w.write_all(&u32::from(bs.is_dsa).to_le_bytes())?;
            w.write_all(&(bs.dim_in as u32).to_le_bytes())?;
            for &c in &bs.counts {
                w.write_all(&c.to_le_bytes())?;
            }
            for &x in &bs.sum_a {
                w.write_all(&x.to_le_bytes())?;
            }
            for &x in &bs.sum_resid {
                w.write_all(&x.to_le_bytes())?;
            }
            for &x in &bs.sum_y {
                w.write_all(&x.to_le_bytes())?;
            }
            for &x in &bs.resid_sq {
                w.write_all(&x.to_le_bytes())?;
            }
            if let Some(sw) = bs.samples {
                let n = sw.finish()?;
                sample_counts.push((bs.mixer_slot, n));
            }
        }
        w.flush()?;
        Ok((means_path, sample_counts))
    }
}
