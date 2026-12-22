use super::{engram::NgramHashState, *};

pub(super) struct PartialGroup {
    pub kv: DeviceBuf,
    pub score: DeviceBuf,
}
pub(super) struct LayerState {
    pub ring: DeviceBuf,
    pub compressed: Option<DeviceBuf>,
    pub keys: Option<DeviceBuf>,
    pub pool: Option<PartialGroup>,
    pub index_pool: Option<PartialGroup>,
}
pub(super) struct State {
    pub layers: Vec<LayerState>,
    pub rope: DeviceBuf,
    pub compressed_rope: DeviceBuf,
    pub hash: Option<NgramHashState>,
    pub max_ctx: usize,
    pub pos: usize,
    pub prefix_tokens: Vec<i32>,
    pub last_logits: DeviceBuf,
    pub vision_spans: Vec<VisionSpanKey>,
    pub draft: Option<dspark::DraftState>,
    rollback: DeviceBuf,
}
impl State {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        c: &DeepseekV4Config,
        max: usize,
        w: &Weights,
    ) -> Result<Self> {
        let mut layers = vec![];
        for (l, &r) in c.ratios.iter().enumerate() {
            let owned = r > 0 && c.kv_owner[l] == l;
            let partial = |d: usize| -> Result<PartialGroup> {
                let bytes = d * r * 4 * if r == 4 { 4 } else { 1 };
                Ok(PartialGroup {
                    kv: ctx.alloc_device(bytes)?,
                    score: ctx.alloc_device(bytes)?,
                })
            };
            layers.push(LayerState {
                ring: ctx.alloc_device(c.window * 512 * 2)?,
                compressed: owned
                    .then(|| ctx.alloc_device((max / r).max(1) * 512 * 2))
                    .transpose()?,
                keys: (owned && c.index_source[l])
                    .then(|| ctx.alloc_device((max / r).max(1) * 128 * 2))
                    .transpose()?,
                pool: (owned && r > 1).then(|| partial(512)).transpose()?,
                index_pool: (r == 4).then(|| partial(128)).transpose()?,
            })
        }
        let rope_len = max + c.dspark.as_ref().map_or(0, |d| d.block_size);
        let rope = ctx.alloc_device(rope_len * 64 * 4)?;
        let compressed_rope = ctx.alloc_device(max * 64 * 4)?;
        upload(stream, &rope, &rope_table(rope_len, c.theta, None))?;
        upload(
            stream,
            &compressed_rope,
            &rope_table(max, c.compress_theta, Some(c)),
        )?;
        let mutable_bytes = layers
            .iter()
            .map(|l| {
                l.ring.len()
                    + l.pool
                        .iter()
                        .chain(&l.index_pool)
                        .map(|p| p.kv.len() + p.score.len())
                        .sum::<usize>()
            })
            .sum::<usize>()
            + c.vocab * 4;
        let mut state = Self {
            rollback: ctx.alloc_device(mutable_bytes)?,

            layers,
            rope,
            compressed_rope,
            hash: w.tables.clone().map(NgramHashState::new),
            max_ctx: max,
            pos: 0,
            prefix_tokens: vec![],
            vision_spans: vec![],
            draft: None,
            last_logits: ctx.alloc_device(c.vocab * 4)?,
        };
        state.reset(stream)?;
        Ok(state)
    }
    pub fn reset(&mut self, s: &Stream) -> Result<()> {
        self.pos = 0;
        self.prefix_tokens.clear();
        self.vision_spans.clear();
        if let Some(d) = &mut self.draft {
            d.pos = 0;
            d.valid_from = 0;
            for ring in &d.rings {
                s.memset_d32_async(ring.ptr(), 0, ring.len() / 4)?;
            }
        }
        if let Some(hash) = &mut self.hash {
            hash.reset()
        }
        for l in &self.layers {
            s.memset_d32_async(l.ring.ptr(), 0, l.ring.len() / 4)?;
            for p in l.pool.iter().chain(&l.index_pool) {
                s.memset_d32_async(p.kv.ptr(), 0, p.kv.len() / 4)?;
                s.memset_d32_async(
                    p.score.ptr(),
                    f32::NEG_INFINITY.to_bits(),
                    p.score.len() / 4,
                )?;
            }
        }
        Ok(())
    }
    // Compressed KV and index keys are append-only. Restoring the position hides
    // their speculative suffix. Only the rolling buffers need a physical copy.
    pub fn checkpoint(&self, s: &Stream, c: &DeepseekV4Config, restore: bool) -> Result<()> {
        let mut offset = 0;
        for (buf, len) in self.regions(c, 0) {
            if len == 0 {
                continue;
            }
            let saved = self.rollback.at(offset);
            if restore {
                s.dtod_async(buf.ptr(), saved, len)?
            } else {
                s.dtod_async(saved, buf.ptr(), len)?
            }
            offset += len;
        }
        debug_assert_eq!(offset, self.rollback.len());
        Ok(())
    }
    pub fn regions(&self, c: &DeepseekV4Config, pos: usize) -> Vec<(&DeviceBuf, usize)> {
        let mut out = vec![];
        for (l, &r) in self.layers.iter().zip(&c.ratios) {
            out.push((&l.ring, l.ring.len()));
            if let Some(buf) = &l.compressed {
                out.push((buf, pos / r * 512 * 2))
            }
            if let Some(buf) = &l.keys {
                out.push((buf, pos / r * 128 * 2))
            }
            for p in l.pool.iter().chain(&l.index_pool) {
                out.push((&p.kv, p.kv.len()));
                out.push((&p.score, p.score.len()));
            }
        }
        out.push((&self.last_logits, self.last_logits.len()));
        out
    }
}
const ROPE: usize = 64;
fn rope_table(len: usize, theta: f32, yarn: Option<&DeepseekV4Config>) -> Vec<f32> {
    let (low, high) = yarn.map_or((0.0, 1.0), |cfg| {
        let correction = |rotations: f64| {
            (ROPE as f64 * (f64::from(cfg.yarn[0]) / (rotations * std::f64::consts::TAU)).ln())
                / (2.0 * f64::from(theta).ln())
        };
        let low = correction(f64::from(cfg.yarn[2])).floor().max(0.0) as f32;
        let high = correction(f64::from(cfg.yarn[3]))
            .ceil()
            .min((ROPE - 1) as f64) as f32;
        (low, if low == high { high + 0.001 } else { high })
    });
    let frequencies: [f32; ROPE / 2] = std::array::from_fn(|i| {
        let base = theta.powf(i as f32 / (ROPE / 2) as f32);
        if let Some(cfg) = yarn {
            let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
            ramp / (cfg.yarn[1] * base) + (1.0 - ramp) / base
        } else {
            1.0 / base
        }
    });
    let mut table = vec![0.0; len * ROPE];
    for (pos, row) in table.chunks_exact_mut(ROPE).enumerate() {
        for (i, inv) in frequencies.iter().enumerate() {
            let (sin, cos) = (pos as f32 * inv).sin_cos();
            row[i] = cos;
            row[i + ROPE / 2] = sin;
        }
    }
    table
}
