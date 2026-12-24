//! Zero-copy M3TISPK4 expert execution on a persistent CPU pool.

use std::ffi::c_void;

pub const MAX_ROWS: usize = 8;

#[derive(Debug, Clone, Copy)]
pub enum Activation {
    Mistral5ClampedRelu2 { clamp_scale: f32 },
    SwiGlu,
}

/// Each component stores packed row-major data, then one UE8M0 byte per 32 columns.
/// For Mistral the first two components are independent halves of W1. For SwiGLU
/// they are full gate and up matrices. Both use a [lat, inter] final projection.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuMxfp4ExpertJob {
    pub first: *const u8,
    pub second: *const u8,
    pub down: *const u8,
    pub inter: u32,
    pub num_rows: u32,
    pub row_idx: [u32; MAX_ROWS],
    pub out_slot: [u32; MAX_ROWS],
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

    /// Writes unweighted FP32 dots to `out[out_slot[r] * lat..][..lat]`.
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
        let (swiglu, clamp) = match activation {
            Activation::Mistral5ClampedRelu2 { clamp_scale } => {
                assert!(clamp_scale.is_finite() && clamp_scale > 0.);
                (false, clamp_scale)
            }
            Activation::SwiGlu => (true, 0.),
        };
        let slots = out.len() / lat;
        for j in jobs {
            assert!(j.inter > 0 && j.inter.is_multiple_of(32));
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
