use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const WORDS: usize = 16;
const ROUTES_READY: usize = 10;
const SLOTS_READY: usize = 11;

pub(super) struct CacheGraph {
    dense: CudaGraphExec,
    sparse: Option<CudaGraphExec>,
    rows: PinnedHostBuf,
    _miss: DeviceBuf,
    service: Stream,
    done: Event,
}

struct Grants<'a> {
    words: *mut u32,
    layers: usize,
    stream: &'a Stream,
    armed: bool,
}

impl Grants<'_> {
    fn word(&self, layer: usize, offset: usize) -> &AtomicU32 {
        // The allocation is page aligned, every layer has a distinct cache line, and
        // these words are shared with the device using system-scope atomic operations.
        unsafe { AtomicU32::from_ptr(self.words.add(layer * WORDS + offset)) }
    }
}

impl Drop for Grants<'_> {
    fn drop(&mut self) {
        if self.armed {
            for layer in 0..self.layers {
                self.word(layer, SLOTS_READY).store(1, Ordering::Release);
            }
            let _ = self.stream.synchronize();
        }
    }
}

impl CacheGraph {
    pub(super) fn capture(d: &Device, layers: &[Layer], state: &mut Qwen4ExpState, moe: &MoeRuntime,
                          ple: &Ple, b: &Buffers) -> Result<Self> {
        let rows = d.ctx.alloc_pinned(layers.len() * WORDS * 4)?;
        let mapped = rows.device_ptr()?;
        let missing = d.ctx.alloc_device(4)?;
        let routed = d.ctx.stream()?;
        let routes_ready = d.ctx.event()?;
        let experts_done = d.ctx.event()?;
        let mut capture = |pos| record(&d.s, || {
            for (i, l) in layers.iter().enumerate() {
                if i == 1 {
                    d.ple_from_device(&b.x, ple, b.packed.ptr(), state.ple_conv.ptr(), 1)?;
                }
                // Within a single capture the scratch owner keeps the producer's
                // pointer valid until its last same-stream consumer is enqueued.
                let (mixed, post) = d.mlp_input(&b.x, l, &mut state.mixers[i], pos, 1)?;
                d.route(&mixed, &l.moe, &b.picks, &b.weights, 1)?;
                let map = moe.pool.dev_map_ptr() + (i * 512 * 4) as u64;
                let row = mapped + (i * WORDS * 4) as u64;
                // In the sparse regime, compute resident routes while the host
                // fetches the rest. Both waves retain the original combine order.
                let split = pos >= DENSE_LIMIT;
                let groups = [b.slots.ptr(), d.es.uids.ptr(), d.es.ucount.ptr(), d.es.members.ptr()];
                d.op.publish_routes(&d.s, b.picks.ptr(), map, row, missing.ptr(), split.then_some(groups))?;
                // The routed branch owns ES and the output slots. The shared
                // expert uses dense scratch. Both read the same live mixed input.
                routes_ready.record(&d.s)?;
                routed.wait(&routes_ready)?;
                if split {
                    d.experts.run_moe_ext_pregrouped(&routed, &moe.view(D, 640, Codebook::Mul1), &d.es,
                        mixed.ptr(), D, InputDType::F32, b.slots.ptr(), 0, b.routed.ptr(), 1, 10, true, 10, false)?;
                }
                d.op.wait_routes(&routed, row, missing.ptr(), b.picks.ptr(), map, moe.pool.vram_slots(),
                    b.slots.ptr(), d.es.uids.ptr(), d.es.ucount.ptr(), d.es.members.ptr(), split)?;
                d.experts.run_moe_ext_pregrouped(&routed, &moe.view(D, 640, Codebook::Mul1), &d.es,
                    mixed.ptr(), D, InputDType::F32, b.slots.ptr(), b.weights.ptr(), b.routed.ptr(),
                    1, 10, true, 10, false)?;
                experts_done.record(&routed)?;
                let (shared, gate) = d.shared(&mixed, &l.moe, 1)?;
                d.s.wait(&experts_done)?;
                d.q.shared_residual_add(&d.s, b.routed.ptr(), shared.ptr(), gate.ptr(), 1, D)?;
                d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), D, HD)?;
            }
            Ok(())
        });
        let dense = capture(0)?;
        let sparse = if state.max_ctx > DENSE_LIMIT { Some(capture(state.max_ctx - 1)?) } else { None };
        Ok(Self { dense, sparse, rows, _miss: missing, service: d.ctx.stream()?, done: d.ctx.event()? })
    }

    pub(super) fn run(&mut self, model: &mut Qwen4ExpModel, pos: usize) -> Result<()> {
        let d = &model.dev;
        // The host never clears a flag from an earlier launch still using the mapped allocation.
        self.done.synchronize()?;
        self.rows.as_mut_slice().fill(0);
        let words = self.rows.as_mut_ptr().cast::<u32>();
        let mut grants = Grants { words, layers: model.layers.len(), stream: &d.s, armed: true };
        let runtime = &mut model.moe;
        runtime.pool.flush_dev_map_if_dirty(&d.s)?;
        let graph = if pos >= DENSE_LIMIT { self.sparse.as_ref().unwrap_or(&self.dense) } else { &self.dense };
        graph.launch(&d.s)?;
        self.done.record(&d.s)?;
        for layer in 0..model.layers.len() {
            let ready = grants.word(layer, ROUTES_READY);
            let mut spins = 0u32;
            let status = loop {
                let status = ready.load(Ordering::Acquire);
                if status != 0 { break status; }
                spins += 1;
                if spins == 2048 {
                    if d.s.is_complete()? && ready.load(Ordering::Acquire) == 0 {
                        return Err("Flash-Next graph completed before publishing a layer's routes".into());
                    }
                    spins = 0;
                }
                std::hint::spin_loop();
            };
            let mut keys = [0usize; 10];
            for (slot, key) in keys.iter_mut().enumerate() {
                // Only the GPU writes the IDs, before publishing this layer's ready flag.
                let id = unsafe { words.add(layer * WORDS + slot).read_volatile() } as usize;
                if id >= 512 { return Err("invalid Flash-Next graph expert ID".into()); }
                *key = layer * 512 + id;
            }
            if let Err(error) = runtime.pool.demand_with_scales(
                &self.service, layer * 512, 512, &keys, &mut runtime.scales,
            ) {
                // Finish any partially submitted transfers before the guard releases
                // the graph. The authoritative pack can supply aborted slots on reset.
                let _ = runtime.pool.copy_stream.synchronize();
                let _ = self.service.synchronize();
                return Err(error);
            }
            if status == 2 {
                runtime.pool.flush_dev_map_if_dirty(&self.service)?;
                self.service.synchronize()?;
                grants.word(layer, SLOTS_READY).store(1, Ordering::Release);
            }
        }
        runtime.pool.mark_compute_done(&d.s)?;
        grants.armed = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA mapped host memory and a physical graph replay"]
    fn unit5_graph_service_error_releases_later_layers() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let op = Qwen4ExpOps::load(&ctx)?;
        let picks = ctx.alloc_device(10 * 4)?;
        let map = ctx.alloc_device(512 * 4)?;
        let missing = ctx.alloc_device(4)?;
        let mut host = ctx.alloc_pinned(2 * WORDS * 4)?;
        let mapped = host.device_ptr()?;
        let groups = ctx.alloc_device(31 * 4)?;
        for i in 0..10 {
            stream.memset_d32_async(picks.at(i * 4), (7 + i) as u32, 1)?;
        }
        stream.memset_d32_async(map.ptr(), u32::MAX, 512)?;
        stream.synchronize()?;
        let graph = record(&stream, || {
            for layer in 0..2 {
                let row = mapped + (layer * WORDS * 4) as u64;
                op.publish_routes(&stream, picks.ptr(), map.ptr(), row, missing.ptr(), None)?;
                op.wait_routes(&stream, row, missing.ptr(), picks.ptr(), map.ptr(), 512,
                               groups.ptr(), groups.at(40), groups.at(80), groups.at(84), false)?;
            }
            Ok(())
        })?;
        for early_exit in [true, false] {
            host.as_mut_slice().fill(0);
            let words = host.as_mut_ptr().cast::<u32>();
            let mut grants = Grants { words, layers: 2, stream: &stream, armed: true };
            graph.launch(&stream)?;
            for layer in 0..2 {
                let started = std::time::Instant::now();
                while grants.word(layer, ROUTES_READY).load(Ordering::Acquire) == 0 {
                    assert!(started.elapsed() < std::time::Duration::from_secs(10));
                    std::hint::spin_loop();
                }
                assert_eq!(grants.word(layer, ROUTES_READY).load(Ordering::Acquire), 2);
                assert_eq!(unsafe { words.add(layer * WORDS + 9).read_volatile() }, 16);
                if early_exit { break; }
                grants.word(layer, SLOTS_READY).store(1, Ordering::Release);
            }
            grants.armed = early_exit;
            drop(grants);
            stream.synchronize()?;
            assert_eq!(host.as_i32_mut()[WORDS + ROUTES_READY], 2);
        }
        // The same captured graph handles all hits without a host grant.
        for i in 0..10 {
            stream.memset_d32_async(map.at((7 + i) * 4), (100 - i) as u32, 1)?;
        }
        host.as_mut_slice().fill(0);
        graph.launch(&stream)?;
        let mut result = ctx.alloc_pinned(31 * 4)?;
        unsafe { stream.dtoh_async(result.as_mut_ptr(), groups.ptr(), groups.len())?; }
        stream.synchronize()?;
        assert_eq!(host.as_i32_mut()[WORDS + ROUTES_READY], 1);
        let data = result.as_i32_mut();
        for i in 0..10 {
            assert_eq!((data[i], data[10 + i], data[21 + i]), (100 - i as i32, 100 - i as i32, i as i32));
        }
        assert_eq!(data[20], 10);
        Ok(())
    }
}
