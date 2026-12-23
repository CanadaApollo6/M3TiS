// Temporary device buffers are used only on the model's compute stream. Returning one to
// this list permits same-stream reuse after its last queued consumer without a host fence.
use super::Result;
use m3tis_cuda::{CudaContext, DeviceBuf};
use std::{cell::RefCell, collections::VecDeque, ops::Deref, rc::Rc, sync::Arc};

const MAX_IDLE_BUFFERS: usize = 64;
const MAX_IDLE_BYTES: usize = 64 * 1024 * 1024;
// A layer-major prefill cycles mixer, attention or GDN, and MoE temporaries whose distinct
// sizes add up to more than the decode cap, so each layer evicted about fifteen of them.
// Every eviction is a cuMemFree, which waits for all streams on the device, including
// in-flight expert copies. `Scratch::widen` holds them for the length of one prefill.
const PREFILL_IDLE_BUFFERS: usize = 256;
const PREFILL_IDLE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Default)]
struct Idle {
    buffers: VecDeque<DeviceBuf>,
    bytes: usize,
    fixed: bool,
    wide: bool,
    /// Never free: every buffer handed out stays owned (see `Scratch::growing`).
    keep: bool,
}

impl Idle {
    fn limits(&self) -> (usize, usize) {
        if self.keep {
            (usize::MAX, usize::MAX)
        } else if self.wide {
            (PREFILL_IDLE_BUFFERS, PREFILL_IDLE_BYTES)
        } else {
            (MAX_IDLE_BUFFERS, MAX_IDLE_BYTES)
        }
    }
    /// Free the oldest buffers until `incoming` more bytes fit.
    fn trim(&mut self, incoming: usize) {
        let (count, bytes) = self.limits();
        while !self.fixed && !self.buffers.is_empty()
            && (self.buffers.len() + usize::from(incoming > 0) > count || self.bytes + incoming > bytes) {
            self.bytes -= self.buffers.pop_front().unwrap().len();
        }
    }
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
    pub fn for_graph(
        ctx: &Arc<CudaContext>,
        dims: super::Qwen4Dims,
        max_ctx: usize,
        is_ark_gdn: bool,
        has_attn_kv: bool,
        has_lora: bool,
    ) -> Result<Self> {
        let mut idle = Idle { fixed: true, ..Idle::default() };
        let mut sizes = vec![
            4,
            16,
            dims.top_k * 4,
            128,
            dims.gdn_v_heads * 4,
            1024,
            1280,
            dims.shared_inter * 2,
            dims.hc_lowrank * 4,
            dims.num_experts * 4,
            dims.d * 2,
            4 * dims.hc_lowrank * 4,
            dims.d * 4,
            dims.q_dim * 2,
            dims.gdn_v_dim * 2,
            dims.hd * 2,
            dims.qg_dim * 2,
            dims.gdn_v_dim * 4,
            dims.hd * 4,
        ];
        if is_ark_gdn && has_lora {
            sizes.extend_from_slice(&[2048, dims.q_dim * 4, dims.qg_dim * 4]);
        }
        sizes.sort_unstable();
        sizes.dedup();
        for bytes in sizes {
            // Multiple tensors share a byte size at D=2048 (e.g. 1024, 8192, 16384); allocate enough
            // distinct slots so simultaneous live temporaries never exhaust the fixed pool.
            let copies = if bytes <= 16384 { 10 } else { 6 };
            for _ in 0..copies {
                idle.buffers.push_back(ctx.alloc_device(bytes)?);
                idle.bytes += bytes;
            }
        }
        if has_attn_kv {
            // Single-row flash attention partials, dense and sparse regimes alike.
            let flash = m3tis_cuda::qwen35_ops::Qwen35Ops::q4_flash_scratch_bytes_for_heads(1, dims.attn_heads);
            idle.buffers.push_back(ctx.alloc_device(flash)?);
            idle.bytes += flash;
            if max_ctx > super::DENSE_LIMIT {
                for bytes in [
                    super::SELECTED_VALUE_BYTES,
                    dims.attn_heads * 2052 * 12,
                    (max_ctx / 4).next_power_of_two() * 4,
                ] {
                    idle.buffers.push_back(ctx.alloc_device(bytes)?);
                    idle.bytes += bytes;
                }
            }
        }
        Ok(Self(Rc::new(RefCell::new(idle))))
    }

    /// Scratch for a graph whose temporaries scale with its rows: a capture allocates each
    /// size it lacks (the capture must allow allocation) and nothing is freed until the
    /// scratch drops, so every captured pointer stays live. `seal` stops further growth.
    pub fn growing() -> Self {
        Self(Rc::new(RefCell::new(Idle { keep: true, ..Idle::default() })))
    }

    pub fn seal(&self) {
        self.0.borrow_mut().fixed = true;
    }

    /// Keep up to the prefill cap of idle buffers until the guard drops. The drop returns to
    /// the decode cap, and freeing the surplus waits for the device.
    pub fn widen(&self) -> Wide {
        self.0.borrow_mut().wide = true;
        Wide(Rc::clone(&self.0))
    }

    /// Release all non-fixed cached scratch buffers (caller must synchronize the stream first).
    pub fn clear(&self) {
        let mut idle = self.0.borrow_mut();
        if !idle.fixed && !idle.keep {
            idle.buffers.clear();
            idle.bytes = 0;
        }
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
                Err(e) if e.code == 2 && !idle.buffers.is_empty() && !idle.keep => {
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

pub(super) struct Wide(Rc<RefCell<Idle>>);

impl Drop for Wide {
    fn drop(&mut self) {
        let mut idle = self.0.borrow_mut();
        idle.wide = false;
        idle.trim(0);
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
        let mut idle = self.idle.borrow_mut();
        if buffer.len() > idle.limits().1 {
            return;
        }
        idle.trim(buffer.len());
        idle.bytes += buffer.len();
        idle.buffers.push_back(buffer);
    }
}
