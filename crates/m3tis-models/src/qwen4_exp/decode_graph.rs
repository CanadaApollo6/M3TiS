use super::*;
use m3tis_cuda::CudaGraphExec;

struct Buffers {
    x: DeviceBuf,
    mixed: DeviceBuf,
    post: DeviceBuf,
    picks: DeviceBuf,
    weights: DeviceBuf,
}

impl Buffers {
    fn prefix(&self, d: &Device, l: &Layer, state: &mut MixerState, pos: usize) -> Result<()> {
        let (mixed, post) = d.mlp_input(&self.x, l, state, pos, 1)?;
        d.s.dtod_async(self.mixed.ptr(), mixed.ptr(), self.mixed.len())?;
        d.s.dtod_async(self.post.ptr(), post.ptr(), self.post.len())?;
        d.route(&self.mixed, &l.moe, &self.picks, &self.weights, 1)
    }

    fn tail(&self, d: &Device, l: &Layer, pool: &MoeRuntime, i: usize) -> Result<()> {
        let routed = d.routed(&self.mixed, pool, i, &self.picks, &self.weights, 1, 10)?;
        let (shared, gate) = d.shared(&self.mixed, &l.moe, 1)?;
        d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), 1, D)?;
        d.op.apply(&d.s, self.x.ptr(), self.post.ptr(), routed.ptr(), D, HD)?;
        Ok(())
    }
}

// One bank per engine state. Graph kernels refer to its recurrent states, weights,
// fixed temporaries and mutable slot tables. Reset clears state in place.
pub(super) struct DecodeGraphs {
    prefix: Vec<Option<CudaGraphExec>>,
    tail: Vec<CudaGraphExec>,
    buffers: Buffers,
    _scratch: Scratch,
}

fn record(s: &Stream, operations: impl FnOnce() -> Result<()>) -> Result<CudaGraphExec> {
    s.begin_capture()?;
    if let Err(e) = operations() {
        s.abort_capture();
        return Err(e);
    }
    Ok(s.end_capture_instantiate()?)
}

impl DecodeGraphs {
    pub fn capture(model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState) -> Result<Self> {
        let d = &mut model.dev;
        let buffers = Buffers {
            x: d.ctx.alloc_device(HD * 4)?,
            mixed: d.ctx.alloc_device(D * 4)?,
            post: d.ctx.alloc_device(4 * 4)?,
            picks: d.ctx.alloc_device(10 * 4)?,
            weights: d.ctx.alloc_device(10 * 4)?,
        };
        let old = std::mem::replace(&mut d.scratch, Scratch::for_graph(&d.ctx)?);
        let mut prefix = Vec::with_capacity(model.layers.len());
        let mut tail = Vec::with_capacity(model.layers.len());
        let result = (|| -> Result<()> {
            for (i, l) in model.layers.iter().enumerate() {
                // GDN uses the same state addresses and arguments at every position.
                // Attention takes the current position and selection geometry by value.
                prefix.push(if matches!(l.mixer, Mixer::Gdn(_)) {
                    Some(record(&d.s, || buffers.prefix(d, l, &mut state.mixers[i], 0))?)
                } else {
                    None
                });
                tail.push(record(&d.s, || buffers.tail(d, l, &model.moe, i))?);
            }
            Ok(())
        })();
        let scratch = std::mem::replace(&mut d.scratch, old);
        result?;
        Ok(Self { prefix, tail, buffers, _scratch: scratch })
    }

    pub fn step(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, token: i32) -> Result<Vec<f32>> {
        if state.position >= state.max_ctx {
            return Err("Flash-Next decode exceeds allocated context".into());
        }
        let b = &self.buffers;
        let embedding = model.embedding(&[token])?;
        model.dev.op.expand(&model.dev.s, embedding.ptr(), b.x.ptr(), D, HD)?;
        for i in 0..model.layers.len() {
            if i == 1 {
                model.apply_ple(&b.x, &[token], state)?;
            }
            let d = &model.dev;
            if let Some(prefix) = &self.prefix[i] {
                prefix.launch(&d.s)?;
            } else {
                b.prefix(d, &model.layers[i], &mut state.mixers[i], state.position)?;
            }
            let ids = d.read::<i32>(&b.picks)?;
            d.demand(&mut model.moe, i, &ids)?;
            self.tail[i].launch(&d.s)?;
            model.moe.pool.mark_compute_done(&d.s)?;
        }
        state.position += 1;
        model.last_logits(&b.x, 1)
    }
}
