//! Hybrid decode for the fully resident VRAM + RAM tier.
use super::{MTP_MAX_VERIFY, Mistral5Config, Result};
use m3tis_cache::TieredExpertPool;
use m3tis_cache::cpu_mxfp4::{Activation, Batch, Budget, CpuMxfp4Engine, CpuMxfp4ExpertJob, Miss};
use m3tis_cuda::{CuDevicePtr, CudaContext, PinnedHostBuf, Stream};
use std::sync::Arc;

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
        if !resident || !cfg.clamp_scale.is_finite() || cfg.clamp_scale <= 0. {
            return Ok(None);
        }
        let Some((budget, engine)) = CpuMxfp4Engine::configured(setting) else {
            return Ok(None);
        };
        let elements = MTP_MAX_VERIFY * cfg.expert_latent_dim;
        Ok(Some(Self {
            budget,
            engine,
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
        promoted_bytes: usize,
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
                bytes: pool.expert_aligned_bytes(key),
            })
            .collect();
        let selected = self.budget.select(&mut candidates, promoted_bytes);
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
