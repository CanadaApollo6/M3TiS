//! CPU experts use the same BF16 input and per-route output as the MX wave kernels.
use super::{DeepseekV4Config, Result};
use m3tis_cache::cpu_mxfp4::{
    Activation, Batch, Budget, CpuMxfp4Engine, CpuMxfp4ExpertJob, MAX_ROWS,
};
use m3tis_cuda::{CuDevicePtr, CudaContext, PinnedHostBuf, Stream};
use m3tis_format::exl3_ref::f32_slice_to_bf16;
use std::sync::Arc;

pub(super) struct CpuRoute {
    pub(super) budget: Budget,
    engine: CpuMxfp4Engine,
    input: PinnedHostBuf,
    dots: PinnedHostBuf,
    output: PinnedHostBuf,
}

impl CpuRoute {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        cfg: &DeepseekV4Config,
        setting: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>> {
        let Some((budget, engine)) = CpuMxfp4Engine::configured(setting) else {
            return Ok(None);
        };
        let elems = MAX_ROWS * cfg.h;
        Ok(Some(Self {
            budget,
            engine,
            input: ctx.alloc_pinned(elems * 2)?,
            dots: ctx.alloc_pinned(elems * cfg.topk * 4)?,
            output: ctx.alloc_pinned(elems * cfg.topk * 2)?,
        }))
    }

    pub(super) fn download(&mut self, s: &Stream, src: CuDevicePtr, elems: usize) -> Result<()> {
        assert!(elems * 2 <= self.input.len());
        unsafe { s.dtoh_async(self.input.as_mut_ptr(), src, elems * 2)? };
        Ok(())
    }

    /// The router fence must have completed. Keep the RAM slabs immutable until the batch joins.
    pub(super) unsafe fn submit<'a>(
        &'a mut self,
        jobs: &'a [CpuMxfp4ExpertJob],
        cfg: &DeepseekV4Config,
        rows: usize,
        qat_fp8_block: usize,
    ) -> Batch<'a> {
        let mode = Activation::SwiGlu {
            limit: cfg.limit,
            qat_fp8_block,
        };
        unsafe {
            let x = std::slice::from_raw_parts(self.input.as_ptr().cast(), rows * cfg.h);
            self.engine
                .submit_async(x, cfg.h, mode, jobs, self.dots.as_f32_mut())
        }
    }

    pub(super) fn upload(&mut self, s: &Stream, dst: CuDevicePtr, elems: usize) -> Result<()> {
        assert!(elems * 2 <= self.output.len());
        // The next router fence on this stream precedes any reuse of the pinned output.
        unsafe {
            let bf16 = std::slice::from_raw_parts_mut(self.output.as_mut_ptr().cast(), elems);
            f32_slice_to_bf16(&self.dots.as_f32_mut()[..elems], bf16);
            s.htod_async(dst, self.output.as_ptr(), elems * 2)?;
        }
        Ok(())
    }
}
