//! MUL1 EXL3 experts (Qwen3.5-MoE, Ornith) on the performance cores, for multi-row waves with
//! more RAM misses than PCIe can bring over in time.
//!
//! Outputs match the GPU kernel's to about 1e-4 (relative RMS), as close as either is to exact
//! arithmetic, but not bit for bit: a layer's last bits then depend on which experts ran here.
//!
//! | variable | default | |
//! |---|---|---|
//! | `M3TIS_CPU_MUL1` | on | `0` turns it off and restores the GPU's bits |
//! | `M3TIS_CPU_MUL1_MIN_MISSES` | 4 | fewest misses in a layer that start the CPU |
//! | `M3TIS_CPU_MUL1_SHARE` | 0.45 | fraction of a layer's missed bytes the CPU takes |
//! | `M3TIS_CPU_MUL1_THREADS` | one per P-core, up to 6 | workers |

use std::ffi::c_void;

use crate::cpu_mxfp4::Budget;
use crate::{TieredExpertPool, scales::Exl3ScaleBank};

pub const MAX_ROWS: usize = 8;
pub const MAX_JOBS: usize = 64;

/// When a layer's RAM misses go to the CPU, and how many of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    /// Fewest RAM misses in a layer, promoted ones included, that make the CPU worth starting.
    pub min_misses: usize,
    /// Most rows a CPU expert may serve. One decode serves up to four rows, but the GPU gains more
    /// from every further row than the CPU does.
    pub max_rows: usize,
    /// Fraction of the layer's missed bytes the CPU takes. On a 13600K and a 3090 with Ornith's
    /// experts (3.5 MB) six P-cores need 210 us per expert of one or two rows and PCIe 165 us, so
    /// 0.45 lets both finish together. At 0.5 a busy machine leaves the GPU waiting for the CPU.
    pub share: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self { min_misses: 4, max_rows: 4, share: 0.45 }
    }
}

impl Policy {
    pub fn budget(self) -> Budget {
        Budget { max_rows: self.max_rows, share: self.share }
    }
}

/// One expert and the rows it serves. Row `r` reads input row `row_idx[r]` and writes its output,
/// not weighted, to output row `out_slot[r]`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuMul1Job {
    pub gate: *const u32,
    pub up: *const u32,
    pub down: *const u32,
    pub suh_g: *const u16,
    pub suh_u: *const u16,
    pub svh_g: *const u16,
    pub svh_u: *const u16,
    pub suh_d: *const u16,
    pub svh_d: *const u16,
    /// Twice the bits per weight of gate, up and down.
    pub k2: [u32; 3],
    pub rows: u32,
    pub row_idx: [u32; MAX_ROWS],
    pub out_slot: [u32; MAX_ROWS],
}

impl CpuMul1Job {
    /// Whether the kernel has a vectorised tile for this expert: 2 or 3 bits per weight in every
    /// matrix. Other widths run too, but far slower than PCIe would bring the expert over.
    pub fn is_fast(pool: &TieredExpertPool, key: usize) -> bool {
        pool.catalog.entries[key].components.iter().all(|c| matches!(c.k2, 4 | 6))
    }

    /// A job without rows for an expert in RAM. Waits for a write-back into its RAM slot, if one is
    /// still on its way. The slot must keep this expert until the job is done.
    pub fn for_expert(pool: &TieredExpertPool, scales: &Exl3ScaleBank, key: usize) -> Option<Self> {
        let ([gate, up, down], k2) = pool.ram_expert_ptrs(key)?;
        let [suh_g, suh_u, svh_g, svh_u, suh_d, svh_d] =
            std::array::from_fn(|i| scales.ram_scale_ptr(i, key));
        Some(Self {
            gate, up, down, suh_g, suh_u, svh_g, svh_u, suh_d, svh_d,
            k2: k2.map(|k| k as u32),
            rows: 0,
            row_idx: [0; MAX_ROWS],
            out_slot: [0; MAX_ROWS],
        })
    }

    pub fn push_row(&mut self, row: usize, out_slot: usize) {
        let r = self.rows as usize;
        self.row_idx[r] = row as u32;
        self.out_slot[r] = out_slot as u32;
        self.rows += 1;
    }

    pub fn out_slots(&self) -> &[u32] {
        &self.out_slot[..self.rows as usize]
    }
}

unsafe extern "C" {
    fn m3tis_cpu_mul1_create(threads: usize) -> *mut c_void;
    fn m3tis_cpu_mul1_destroy(pool: *mut c_void);
    fn m3tis_cpu_mul1_threads(pool: *const c_void) -> usize;
    fn m3tis_cpu_mul1_submit(
        pool: *mut c_void,
        x: *const u16,
        dims: usize,
        inter: usize,
        limit: f32,
        jobs: *const CpuMul1Job,
        count: usize,
        out: *mut f32,
    );
    fn m3tis_cpu_mul1_wait(pool: *mut c_void);
}

/// Persistent workers, one pinned to each performance core.
pub struct CpuMul1Engine {
    pool: *mut c_void,
}

// The pool has one submitting owner. A submission borrows it exclusively.
unsafe impl Send for CpuMul1Engine {}

/// Joins on early return too, before callers can reuse the pinned buffers.
#[must_use = "keep the batch alive while queuing GPU work"]
pub struct Batch<'a>(&'a mut CpuMul1Engine);

impl Batch<'_> {
    pub fn wait_async(self) {
        drop(self);
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        unsafe { m3tis_cpu_mul1_wait(self.0.pool) };
    }
}

impl CpuMul1Engine {
    pub fn configured(setting: impl Fn(&str) -> Option<String>) -> Option<(Policy, Self)> {
        if setting("M3TIS_CPU_MUL1").as_deref() == Some("0")
            || !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || !is_x86_feature_detected!("f16c")
        {
            return None;
        }
        let count = |name: &str| setting(name).and_then(|v| v.parse::<usize>().ok());
        let default = Policy::default();
        let share = setting("M3TIS_CPU_MUL1_SHARE")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(default.share)
            .clamp(0., 1.);
        if share == 0. {
            return None;
        }
        let min_misses = count("M3TIS_CPU_MUL1_MIN_MISSES").unwrap_or(default.min_misses).max(1);
        let threads = count("M3TIS_CPU_MUL1_THREADS").filter(|&n| n <= 64).unwrap_or(0);
        Some((Policy { min_misses, share, ..default }, Self::new(threads)))
    }

    /// Zero picks one worker per performance core, up to six. A larger count adds SMT siblings,
    /// never efficiency cores.
    pub fn new(threads: usize) -> Self {
        assert!(threads <= 64);
        let pool = unsafe { m3tis_cpu_mul1_create(threads) };
        assert!(!pool.is_null());
        Self { pool }
    }

    pub fn num_threads(&self) -> usize {
        unsafe { m3tis_cpu_mul1_threads(self.pool) }
    }

    /// Writes FP32 expert outputs to `out[out_slot[r] * dims..][..dims]`. Returns at once.
    ///
    /// # Safety
    /// The pointers of each job must address immutable, complete matrices and scales of an expert of
    /// `dims` by `inter` until the batch joins. Every `out_slot` across all jobs must be unique. Do
    /// not forget the batch guard.
    pub unsafe fn submit_async<'a>(
        &'a mut self,
        x: &'a [u16],
        dims: usize,
        inter: usize,
        swiglu_limit: f32,
        jobs: &'a [CpuMul1Job],
        out: &'a mut [f32],
    ) -> Batch<'a> {
        assert!(dims > 0 && dims.is_multiple_of(128) && inter > 0 && inter.is_multiple_of(128));
        assert!(jobs.len() <= MAX_JOBS);
        for j in jobs {
            assert!((1..=MAX_ROWS).contains(&(j.rows as usize)));
            assert!(j.k2.iter().all(|k2| (2..=16).contains(k2)));
            for r in 0..j.rows as usize {
                assert!((j.row_idx[r] as usize) < x.len() / dims);
                assert!((j.out_slot[r] as usize) < out.len() / dims);
            }
        }
        unsafe {
            m3tis_cpu_mul1_submit(
                self.pool, x.as_ptr(), dims, inter, swiglu_limit, jobs.as_ptr(), jobs.len(), out.as_mut_ptr(),
            );
        }
        Batch(self)
    }
}

impl Drop for CpuMul1Engine {
    fn drop(&mut self) {
        unsafe { m3tis_cpu_mul1_destroy(self.pool) };
    }
}

#[cfg(test)]
mod tests;
