use super::{engram::NgramHashState, *};

/// Longest verify batch that can be rolled back without a replay.
const JOURNAL_ROWS: usize = 32;
/// Bytes of one ring row.
const RING_ROW: usize = 512 * 2;

pub(super) struct PartialGroup {
    pub kv: DeviceBuf,
    pub score: DeviceBuf,
    /// Projected kv and score rows of the last verify batch. A rollback rebuilds the group
    /// from the accepted ones.
    pub journal: Option<[DeviceBuf; 2]>,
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
    /// Longest verify batch the compressor journals hold. Zero when rollbacks replay.
    pub journal_rows: usize,
    rollback: DeviceBuf,
}
impl State {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        c: &DeepseekV4Config,
        max: usize,
        w: &Weights,
        verify_rows: usize,
    ) -> Result<Self> {
        // A longer batch than the window reuses ring slots within itself.
        let journal_rows = verify_rows.min(JOURNAL_ROWS).min(c.window);
        let mut layers = vec![];
        for (l, &r) in c.ratios.iter().enumerate() {
            let owned = r > 0 && c.kv_owner[l] == l;
            let partial = |d: usize| -> Result<PartialGroup> {
                let halves = if r == 4 { 2 } else { 1 };
                let row = d * halves * 4;
                let rows = || ctx.alloc_device(journal_rows * row);
                Ok(PartialGroup {
                    kv: ctx.alloc_device(halves * r * row)?,
                    score: ctx.alloc_device(halves * r * row)?,
                    journal: (journal_rows > 0)
                        .then(|| Ok::<_, Box<dyn Error>>([rows()?, rows()?]))
                        .transpose()?,
                })
            };
            layers.push(LayerState {
                ring: ctx.alloc_device(c.window * RING_ROW)?,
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
            .sum::<usize>();
        let mut state = Self {
            rollback: ctx.alloc_device(mutable_bytes)?,
            journal_rows,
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
    /// Save what a verify batch of `n` rows overwrites.
    // Compressed KV and index keys are append-only. Restoring the position hides
    // their speculative suffix. Only the rolling buffers need a physical copy.
    pub fn save(&self, s: &Stream, n: usize) -> Result<()> {
        self.copy_rolling(n, 0, |buf, saved, len| s.dtod_async(saved, buf, len))
    }
    /// Put the saved bytes back, except for the ring slots of the leading `keep` rows.
    /// Every partial group returns to its state before the batch.
    pub fn restore(&self, s: &Stream, n: usize, keep: usize) -> Result<()> {
        debug_assert!(keep == 0 || n <= self.journal_rows);
        self.copy_rolling(n, keep, |buf, saved, len| s.dtod_async(buf, saved, len))
    }
    fn copy_rolling(
        &self,
        n: usize,
        keep: usize,
        copy: impl Fn(u64, u64, usize) -> m3tis_cuda::Result<()>,
    ) -> Result<()> {
        let mut offset = 0;
        for l in &self.layers {
            for (slot, count) in ring_spans(self.pos + keep, n - keep, l.ring.len() / RING_ROW) {
                if count > 0 {
                    let at = slot * RING_ROW;
                    copy(
                        l.ring.at(at),
                        self.rollback.at(offset + at),
                        count * RING_ROW,
                    )?
                }
            }
            offset += l.ring.len();
            for p in l.pool.iter().chain(&l.index_pool) {
                for buf in [&p.kv, &p.score] {
                    copy(buf.ptr(), self.rollback.at(offset), buf.len())?;
                    offset += buf.len();
                }
            }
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
/// The slots of `rows` consecutive positions as (first, count) runs, split where the ring wraps.
fn ring_spans(pos: usize, rows: usize, window: usize) -> [(usize, usize); 2] {
    let rows = rows.min(window);
    let first = pos % window;
    let head = rows.min(window - first);
    [(first, head), (0, rows - head)]
}
#[cfg(test)]
#[test]
fn ring_spans_cover_exactly_the_written_slots() {
    for window in [1, 5, 8] {
        for (pos, rows) in (0..20).flat_map(|p| (0..12).map(move |n| (p, n))) {
            let mut want: Vec<_> = (pos..pos + rows).map(|p| p % window).collect();
            want.sort_unstable();
            want.dedup();
            let mut got: Vec<_> = ring_spans(pos, rows, window)
                .into_iter()
                .flat_map(|(first, count)| first..first + count)
                .collect();
            got.sort_unstable();
            assert_eq!(got, want, "pos {pos} rows {rows} window {window}");
        }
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
