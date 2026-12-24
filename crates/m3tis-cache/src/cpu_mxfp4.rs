//! Zero-copy M3TISPK4 expert execution on a persistent CPU pool.

use std::ffi::c_void;

pub const MAX_ROWS: usize = 8;

#[derive(Clone, Copy)]
pub struct Budget {
    pub max_rows: usize,
    pub share: f64,
}

pub struct Miss {
    pub key: usize,
    pub rows: usize,
    pub bytes: usize,
}

impl Budget {
    /// Count promoted weights in the upload budget, but only select remaining misses.
    /// Take the widest singletons first, then fill gaps with narrower experts.
    pub fn select(self, misses: &mut [Miss], promoted_bytes: usize) -> Vec<usize> {
        let total = misses.iter().map(|m| m.bytes).sum::<usize>() + promoted_bytes;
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

#[derive(Debug, Clone, Copy)]
pub enum Activation {
    Mistral5ClampedRelu2 {
        clamp_scale: f32,
    },
    /// DeepSeek weights the BF16-rounded projections before storing the BF16
    /// intermediate. Zero disables FP8 QAT, otherwise this is its block width.
    SwiGlu {
        limit: f32,
        qat_fp8_block: usize,
    },
}

/// Each component stores packed row-major data, then one UE8M0 byte per 32 columns.
/// For Mistral the first two components are independent halves of W1. For SwiGLU
/// they are full gate and up matrices. Both use a [lat, inter] final projection.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuMxfp4ExpertJob {
    pub first: *const u8,
    pub second: *const u8,
    pub down: *const u8,
    pub inter: u32,
    pub num_rows: u32,
    pub row_idx: [u32; MAX_ROWS],
    pub out_slot: [u32; MAX_ROWS],
    pub weight: [f32; MAX_ROWS],
}

impl Default for CpuMxfp4ExpertJob {
    fn default() -> Self {
        Self {
            first: std::ptr::null(),
            second: std::ptr::null(),
            down: std::ptr::null(),
            inter: 0,
            num_rows: 0,
            row_idx: [0; MAX_ROWS],
            out_slot: [0; MAX_ROWS],
            weight: [1.; MAX_ROWS],
        }
    }
}

unsafe extern "C" {
    fn m3tis_cpu_mxfp4_create(threads: usize) -> *mut c_void;
    fn m3tis_cpu_mxfp4_threads(pool: *const c_void) -> usize;
    fn m3tis_cpu_mxfp4_destroy(pool: *mut c_void);
    fn m3tis_cpu_mxfp4_submit(
        pool: *mut c_void,
        x: *const u16,
        lat: usize,
        swiglu: bool,
        clamp: f32,
        qat_fp8_block: usize,
        jobs: *const CpuMxfp4ExpertJob,
        count: usize,
        out: *mut f32,
    );
    fn m3tis_cpu_mxfp4_wait(pool: *mut c_void);
}

pub struct CpuMxfp4Engine {
    pool: *mut c_void,
}

// The pool has one submitting owner. A submission borrows it exclusively.
unsafe impl Send for CpuMxfp4Engine {}

/// Joins on early return too, before callers can reuse the pinned buffers.
#[must_use = "keep the batch alive while queuing GPU work"]
pub struct Batch<'a>(&'a mut CpuMxfp4Engine);

impl Batch<'_> {
    pub fn wait_async(self) {
        drop(self);
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        unsafe { m3tis_cpu_mxfp4_wait(self.0.pool) };
    }
}

impl CpuMxfp4Engine {
    /// Both hybrid decode paths use the same CPU capabilities and tuning knobs.
    pub fn configured(setting: impl Fn(&str) -> Option<String>) -> Option<(Budget, Self)> {
        if setting("M3TIS_CPU_MXFP4").as_deref() == Some("0")
            || !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || !is_x86_feature_detected!("f16c")
        {
            return None;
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
            return None;
        }
        let threads = setting("M3TIS_CPU_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n <= 64)
            .unwrap_or(0);
        Some((Budget { max_rows, share }, Self::new(threads)))
    }

    /// Zero chooses a physical-core count. Explicit counts are useful for tuning.
    pub fn new(threads: usize) -> Self {
        assert!(threads <= 64);
        let pool = unsafe { m3tis_cpu_mxfp4_create(threads) };
        assert!(!pool.is_null());
        Self { pool }
    }

    pub fn num_threads(&self) -> usize {
        unsafe { m3tis_cpu_mxfp4_threads(self.pool) }
    }

    /// Writes FP32 route dots (weighted only for SwiGLU) to `out[out_slot[r] * lat..][..lat]`.
    ///
    /// # Safety
    /// The three pointers of each job must address immutable, complete matrices of
    /// the indicated geometry until the batch joins. Every `out_slot` across all
    /// jobs must be unique. Do not forget the batch guard or otherwise release any
    /// input, job or output storage before completion.
    pub unsafe fn submit_async<'a>(
        &'a mut self,
        x: &'a [u16],
        lat: usize,
        activation: Activation,
        jobs: &'a [CpuMxfp4ExpertJob],
        out: &'a mut [f32],
    ) -> Batch<'a> {
        assert!(lat > 0 && lat.is_multiple_of(32));
        let (swiglu, clamp, qat_fp8_block) = match activation {
            Activation::Mistral5ClampedRelu2 { clamp_scale } => {
                assert!(clamp_scale.is_finite() && clamp_scale > 0.);
                (false, clamp_scale, 0)
            }
            Activation::SwiGlu {
                limit,
                qat_fp8_block,
            } => {
                assert!(matches!(qat_fp8_block, 0 | 32 | 64 | 128));
                (true, limit, qat_fp8_block)
            }
        };
        let slots = out.len() / lat;
        for j in jobs {
            assert!(j.inter > 0 && j.inter.is_multiple_of(32));
            assert!(qat_fp8_block == 0 || (j.inter as usize).is_multiple_of(qat_fp8_block));
            assert!((1..=MAX_ROWS).contains(&(j.num_rows as usize)));
            for r in 0..j.num_rows as usize {
                let slot = j.out_slot[r] as usize;
                assert!(slot < slots && (j.row_idx[r] as usize) < x.len() / lat);
            }
        }
        unsafe {
            m3tis_cpu_mxfp4_submit(
                self.pool,
                x.as_ptr(),
                lat,
                swiglu,
                clamp,
                qat_fp8_block,
                jobs.as_ptr(),
                jobs.len(),
                out.as_mut_ptr(),
            );
        }
        Batch(self)
    }
}

impl Drop for CpuMxfp4Engine {
    fn drop(&mut self) {
        unsafe { m3tis_cpu_mxfp4_destroy(self.pool) };
    }
}

#[cfg(test)]
mod tests;
