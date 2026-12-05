// Temporary device buffers are used only on the model's compute stream. Returning one to
// this list permits same-stream reuse after its last queued consumer without a host fence.
use super::Result;
use m3tis_cuda::{CudaContext, DeviceBuf};
use std::{cell::RefCell, collections::VecDeque, ops::Deref, rc::Rc, sync::Arc};

const MAX_IDLE_BUFFERS: usize = 64;
const MAX_IDLE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct Idle {
    buffers: VecDeque<DeviceBuf>,
    bytes: usize,
    fixed: bool,
}

#[derive(Default)]
pub(super) struct Scratch(Rc<RefCell<Idle>>);

pub(super) struct Temporary {
    buffer: Option<DeviceBuf>,
    idle: Rc<RefCell<Idle>>,
}

impl Scratch {
    /// Captured pointers must remain live for every replay, including intervening prefill.
    /// Each size is an output or intermediate of a single-row GDN, router or MoE launch.
    pub fn for_graph(ctx: &Arc<CudaContext>, max_ctx: usize) -> Result<Self> {
        let mut idle = Idle { fixed: true, ..Idle::default() };
        for bytes in [4, 16, 40, 128, 192, 1024, 1280, 2048, 5120, 10240, 12288, 20480, 24576, 40960] {
            for _ in 0..6 {
                idle.buffers.push_back(ctx.alloc_device(bytes)?);
                idle.bytes += bytes;
            }
        }
        // Single-row flash attention partials, dense and sparse regimes alike.
        let flash = m3tis_cuda::qwen35_ops::Qwen35Ops::q4_flash_scratch_bytes(1);
        idle.buffers.push_back(ctx.alloc_device(flash)?);
        idle.bytes += flash;
        if max_ctx > super::DENSE_LIMIT {
            for bytes in [super::SELECTED_VALUE_BYTES, 24 * 2052 * 12, (max_ctx / 4).next_power_of_two() * 4] {
                idle.buffers.push_back(ctx.alloc_device(bytes)?);
                idle.bytes += bytes;
            }
        }
        Ok(Self(Rc::new(RefCell::new(idle))))
    }

    pub fn take(&self, ctx: &Arc<CudaContext>, bytes: usize) -> Result<Temporary> {
        let mut idle = self.0.borrow_mut();
        let buffer = if let Some(index) = idle.buffers.iter().rposition(|b| b.len() == bytes) {
            idle.bytes -= bytes;
            idle.buffers.remove(index).unwrap()
        } else if idle.fixed {
            return Err(format!("decode graph needs more scratch buffers of {bytes} bytes").into());
        } else {
            match ctx.alloc_device(bytes) {
                Err(e) if e.code == 2 && !idle.buffers.is_empty() => {
                    // Release differently sized scratch before retrying CUDA_ERROR_OUT_OF_MEMORY.
                    idle.buffers.clear();
                    idle.bytes = 0;
                    ctx.alloc_device(bytes)?
                }
                result => result?,
            }
        };
        Ok(Temporary {
            buffer: Some(buffer),
            idle: Rc::clone(&self.0),
        })
    }
}

impl Deref for Temporary {
    type Target = DeviceBuf;
    fn deref(&self) -> &DeviceBuf {
        self.buffer.as_ref().unwrap()
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let buffer = self.buffer.take().unwrap();
        if buffer.len() > MAX_IDLE_BYTES {
            return;
        }
        let mut idle = self.idle.borrow_mut();
        while !idle.fixed && (idle.buffers.len() == MAX_IDLE_BUFFERS || idle.bytes + buffer.len() > MAX_IDLE_BYTES) {
            idle.bytes -= idle.buffers.pop_front().unwrap().len();
        }
        idle.bytes += buffer.len();
        idle.buffers.push_back(buffer);
    }
}
