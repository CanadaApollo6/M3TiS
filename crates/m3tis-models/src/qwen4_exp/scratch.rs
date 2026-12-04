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
}

#[derive(Default)]
pub(super) struct Scratch(Rc<RefCell<Idle>>);

pub(super) struct Temporary {
    buffer: Option<DeviceBuf>,
    idle: Rc<RefCell<Idle>>,
}

impl Scratch {
    pub fn take(&self, ctx: &Arc<CudaContext>, bytes: usize) -> Result<Temporary> {
        let mut idle = self.0.borrow_mut();
        let buffer = if let Some(index) = idle.buffers.iter().rposition(|b| b.len() == bytes) {
            idle.bytes -= bytes;
            idle.buffers.remove(index).unwrap()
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
        while idle.buffers.len() == MAX_IDLE_BUFFERS || idle.bytes + buffer.len() > MAX_IDLE_BYTES {
            idle.bytes -= idle.buffers.pop_front().unwrap().len();
        }
        idle.bytes += buffer.len();
        idle.buffers.push_back(buffer);
    }
}
