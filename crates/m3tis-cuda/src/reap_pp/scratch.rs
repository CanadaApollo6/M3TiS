//! Stream-local scratch. Reuse is ordered by the solver's single CUDA stream.
//! Track logical lengths separately so a larger allocation can serve a smaller tile.
use super::{ReapPpSolver, Result};
use crate::DeviceBuf;
use std::{cell::RefCell, ops::Deref, rc::Rc};

#[derive(Default)]
pub(super) struct Pool {
    free: Vec<DeviceBuf>,
    bytes: usize,
    peak: usize,
}

pub(super) struct Buffer {
    pool: Rc<RefCell<Pool>>,
    buf: Option<DeviceBuf>,
    len: usize,
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Deref for Buffer {
    type Target = DeviceBuf;
    fn deref(&self) -> &DeviceBuf {
        self.buf.as_ref().unwrap()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.pool.borrow_mut().free.push(self.buf.take().unwrap());
    }
}

impl ReapPpSolver {
    /// High-water mark for solver-owned allocations, including cached buffers.
    /// Excludes the CUDA context and library-internal allocations.
    pub fn peak_scratch_bytes(&self) -> usize {
        self.pool.borrow().peak
    }

    pub(super) fn evict_free(&self) {
        let mut pool = self.pool.borrow_mut();
        while let Some(buf) = pool.free.pop() {
            pool.bytes -= buf.len();
        }
    }

    pub(super) fn scratch(&self, len: usize) -> Result<Buffer> {
        let mut pool = self.pool.borrow_mut();
        let best = pool
            .free
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() >= len && b.len() <= len + len / 8)
            .min_by_key(|(_, b)| b.len())
            .map(|(i, _)| i);
        let buf = if let Some(i) = best {
            pool.free.swap_remove(i)
        } else {
            // Evict cached buffers before growing the working set. Active buffers
            // belong to the caller and cannot be evicted (e.g. an FP64 retry).
            while pool.bytes + len > 896 << 20 || pool.free.len() > 48 {
                let Some(i) = pool
                    .free
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, b)| b.len())
                    .map(|(i, _)| i)
                else {
                    break;
                };
                pool.bytes -= pool.free.swap_remove(i).len();
            }
            let buf = self.ctx.alloc_device(len)?;
            pool.bytes += len;
            pool.peak = pool.peak.max(pool.bytes);
            buf
        };
        Ok(Buffer {
            pool: self.pool.clone(),
            buf: Some(buf),
            len,
        })
    }
}
