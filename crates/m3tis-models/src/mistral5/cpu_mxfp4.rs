//! Hybrid decode for the fully resident VRAM + RAM tier.
use super::{MTP_MAX_VERIFY, Mistral5Config, Result};
use m3tis_cache::TieredExpertPool;
use m3tis_cache::cpu_mxfp4::{Activation, Batch, CpuMxfp4Engine, CpuMxfp4ExpertJob, MAX_ROWS};
use m3tis_cuda::{CuDevicePtr, CudaContext, PinnedHostBuf, Stream};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Budget {
    max_rows: usize,
    share: f64,
}

struct Miss {
    key: usize,
    rows: usize,
    bytes: usize,
}

impl Budget {
    // Charge each weight once, including the misses that must go to the GPU.
    // Take the widest singletons first, then fill gaps with narrower experts.
    fn select(self, misses: &mut [Miss]) -> Vec<usize> {
        let total: usize = misses.iter().map(|m| m.bytes).sum();
        let target = (total as f64 * self.share).round() as usize;
        let mut used = 0usize;
        let mut selected = Vec::new();
        misses.sort_unstable_by_key(|m| (m.rows, std::cmp::Reverse(m.bytes), m.key));
        for group in misses.chunk_by(|a, b| a.rows == b.rows) {
            if group[0].rows > self.max_rows || used >= target {
                break;
            }
            let mut oversize = None;
            for m in group {
                if used + m.bytes <= target {
                    used += m.bytes;
                    selected.push(m.key);
                } else {
                    oversize = Some(m);
                }
            }
            // Only round up after narrower experts have had a chance to fit.
            if let Some(m) = oversize
                && used + m.bytes - target < target - used
            {
                selected.push(m.key);
                break;
            }
        }
        selected
    }
}

pub(super) struct CpuRoute {
    budget: Budget,
    engine: CpuMxfp4Engine,
    input: PinnedHostBuf,
    dots: PinnedHostBuf,
}

impl CpuRoute {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        cfg: &Mistral5Config,
        resident: bool,
        setting: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>> {
        if !resident
            || !cfg.clamp_scale.is_finite()
            || cfg.clamp_scale <= 0.
            || setting("M3TIS_CPU_MXFP4").as_deref() == Some("0")
            || !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || !is_x86_feature_detected!("f16c")
        {
            return Ok(None);
        }
        let share = setting("M3TIS_CPU_MXFP4_SHARE")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.6)
            .clamp(0., 1.);
        let max_rows = setting("M3TIS_CPU_MXFP4_MAX_ROWS")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .min(MAX_ROWS);
        if share == 0. || max_rows == 0 {
            return Ok(None);
        }
        let threads = setting("M3TIS_CPU_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n <= 64)
            .unwrap_or(0);
        let elements = MTP_MAX_VERIFY * cfg.expert_latent_dim;
        Ok(Some(Self {
            budget: Budget { max_rows, share },
            engine: CpuMxfp4Engine::new(threads),
            input: ctx.alloc_pinned(elements * 2)?,
            dots: ctx.alloc_pinned(elements * cfg.num_experts_per_tok * 4)?,
        }))
    }

    pub(super) fn download(
        &mut self,
        stream: &Stream,
        src: CuDevicePtr,
        elems: usize,
    ) -> Result<()> {
        assert!(elems * 2 <= self.input.len());
        unsafe {
            stream.dtoh_async(self.input.as_mut_ptr(), src, elems * 2)?;
        }
        Ok(())
    }

    pub(super) fn partition(
        &self,
        pool: &mut TieredExpertPool,
        misses: &mut Vec<usize>,
        base: usize,
        tags: &[i32],
        half_ns: &[i32],
        topk: usize,
    ) -> Vec<CpuMxfp4ExpertJob> {
        let mut candidates: Vec<_> = misses
            .iter()
            .map(|&key| Miss {
                key,
                rows: tags.iter().filter(|&&id| base + id as usize == key).count(),
                bytes: pool.catalog.entries[key]
                    .components
                    .iter()
                    .map(|c| c.len)
                    .sum(),
            })
            .collect();
        let selected = self.budget.select(&mut candidates);
        let mut jobs = Vec::with_capacity(selected.len());
        misses.retain(|&key| {
            if !selected.contains(&key) {
                return true;
            }
            let Some(([lo, hi, down], _)) = pool.ram_expert_ptrs(key) else {
                return true;
            };
            let mut job = CpuMxfp4ExpertJob {
                first: lo.cast(),
                second: hi.cast(),
                down: down.cast(),
                inter: 2 * half_ns[key] as u32,
                ..Default::default()
            };
            for (slot, &id) in tags.iter().enumerate() {
                if base + id as usize == key {
                    let r = job.num_rows as usize;
                    job.row_idx[r] = (slot / topk) as u32;
                    job.out_slot[r] = slot as u32;
                    job.num_rows += 1;
                }
            }
            pool.ram_cache.touch_hit(key);
            jobs.push(job);
            false
        });
        jobs
    }

    /// The caller must keep the selected Tier-2 slots immutable until the guard joins.
    pub(super) unsafe fn submit<'a>(
        &'a mut self,
        jobs: &'a [CpuMxfp4ExpertJob],
        cfg: &Mistral5Config,
        rows: usize,
    ) -> Batch<'a> {
        let lat = cfg.expert_latent_dim;
        let mode = Activation::Mistral5ClampedRelu2 {
            clamp_scale: cfg.clamp_scale,
        };
        // route_io.ready has completed the BF16 download and the preceding layer's uploads.
        unsafe {
            let x = std::slice::from_raw_parts(self.input.as_ptr().cast(), rows * lat);
            self.engine
                .submit_async(x, lat, mode, jobs, self.dots.as_f32_mut())
        }
    }

    // Adjacent CPU picks share one transfer. Holes belong to GPU wave kernels.
    pub(super) fn upload(
        &self,
        stream: &Stream,
        dst: CuDevicePtr,
        lat: usize,
        jobs: &[CpuMxfp4ExpertJob],
    ) -> Result<usize> {
        let mut slots: Vec<_> = jobs
            .iter()
            .flat_map(|j| j.out_slot[..j.num_rows as usize].iter().copied())
            .collect();
        slots.sort_unstable();
        let mut start = 0;
        while start < slots.len() {
            let mut end = start + 1;
            while end < slots.len() && slots[end] == slots[end - 1] + 1 {
                end += 1;
            }
            let offset = slots[start] as usize * lat * 4;
            unsafe {
                stream.htod_async(
                    dst + offset as u64,
                    self.dots.as_ptr().add(offset),
                    (end - start) * lat * 4,
                )?;
            }
            start = end;
        }
        Ok(slots.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_partition_prefers_singletons() {
        let mut misses: Vec<_> = (0..27)
            .map(|key| Miss {
                key,
                rows: if key < 6 { 2 } else { 1 },
                bytes: 4096,
            })
            .collect();
        let pick = |ms: &mut [Miss], share, max_rows| Budget { max_rows, share }.select(ms);
        assert!(pick(&mut misses, 0., 1).is_empty());
        assert_eq!(pick(&mut misses, 0.6, 1), (6..22).collect::<Vec<_>>());
        assert_eq!(pick(&mut misses, 1., 1), (6..27).collect::<Vec<_>>());
        let high = pick(&mut misses, 0.9, 2);
        assert_eq!(high.len(), 24);
        assert_eq!(high.iter().filter(|&&key| key < 6).count(), 3);
    }

    #[test]
    fn byte_partition_counts_ragged_weights_once() {
        let mut misses = [
            Miss {
                key: 0,
                rows: 4,
                bytes: 4,
            },
            Miss {
                key: 1,
                rows: 1,
                bytes: 3,
            },
            Miss {
                key: 2,
                rows: 1,
                bytes: 8,
            },
            Miss {
                key: 3,
                rows: 1,
                bytes: 1,
            },
        ];
        let cpu = Budget {
            max_rows: 1,
            share: 9. / 16.,
        }
        .select(&mut misses);
        assert_eq!(cpu, [2, 3]);
        let exact = Budget {
            max_rows: 1,
            share: 4. / 16.,
        }
        .select(&mut misses);
        assert_eq!(exact, [1, 3]);
    }
}
