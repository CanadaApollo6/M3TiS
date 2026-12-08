use super::{Result, config::*, upload};
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use std::sync::Arc;

pub(crate) const PARTIAL_BANKS: usize = 2;

pub(crate) struct HcaState {
    pub(crate) comp_kv_cache: Option<DeviceBuf>,
    pub(crate) swa_kv_cache: DeviceBuf,
    // Alternate blocks so speculative tokens entering the next block cannot
    // overwrite the previous block's partial state before a rewind.
    pub(crate) partial_kv: [DeviceBuf; PARTIAL_BANKS],
    pub(crate) partial_score: [DeviceBuf; PARTIAL_BANKS],
}

pub(crate) struct MlaState {
    pub(crate) mla_cache: DeviceBuf,
    pub(crate) idx_k_cache: DeviceBuf,
}

pub(crate) enum LayerState {
    Hca(HcaState),
    Mla(MlaState),
}

pub(crate) struct Ernie55State {
    pub(crate) layers: Vec<LayerState>,
    pub(crate) hca_rope: DeviceBuf,
    pub(crate) mla_rope: DeviceBuf,
    pub(crate) max_ctx: usize,
    pub(crate) pos: usize,
    pub(crate) prefix_tokens: Vec<i32>,
    pub(crate) last_logits: DeviceBuf,
    // Physical ring rows may have been overwritten even after a logical rewind.
    ring_floor: usize,
    partial_blocks: [Option<usize>; PARTIAL_BANKS],
}

impl Ernie55State {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &Ernie55Config,
        max_ctx: usize,
    ) -> Result<Self> {
        if max_ctx == 0 || max_ctx > cfg.max_positions {
            return Err(format!("ERNIE-5.5 max_ctx must be in 1..={}", cfg.max_positions).into());
        }
        let partial = || ctx.alloc_device(C128 * KV_RANK * 4);
        let mut layers = Vec::with_capacity(LAYERS);
        for &ratio in &cfg.compress_ratios {
            layers.push(if ratio > 0 {
                LayerState::Hca(HcaState {
                    comp_kv_cache: Some(ctx.alloc_device((max_ctx / C128).max(1) * KV_RANK * 2)?),
                    swa_kv_cache: ctx.alloc_device(SWA_RING * KV_RANK * 2)?,
                    partial_kv: [partial()?, partial()?],
                    partial_score: [partial()?, partial()?],
                })
            } else {
                LayerState::Mla(MlaState {
                    mla_cache: ctx.alloc_device(max_ctx * MLA_STRIDE * 2)?,
                    idx_k_cache: ctx.alloc_device(max_ctx * IDX_DIM * 2)?,
                })
            });
        }
        let hca_rope = ctx.alloc_device(max_ctx * ROPE * 4)?;
        let mla_rope = ctx.alloc_device(max_ctx * ROPE * 4)?;
        for (table, theta, yarn) in [
            (&hca_rope, cfg.compress_rope_theta, Some(cfg)),
            (&mla_rope, cfg.rope_theta, None),
        ] {
            upload(stream, table, &rope_table(max_ctx, theta, yarn))?;
        }
        Ok(Self {
            layers,
            hca_rope,
            mla_rope,
            max_ctx,
            pos: 0,
            prefix_tokens: Vec::new(),
            last_logits: ctx.alloc_device(VOCAB * 4)?,
            ring_floor: 0,
            partial_blocks: [None; PARTIAL_BANKS],
        })
    }

    pub(crate) fn reset(&mut self) {
        self.pos = 0;
        self.ring_floor = 0;
        self.partial_blocks = [None; PARTIAL_BANKS];
        self.prefix_tokens.clear();
    }

    pub(super) fn restore_prefix(&mut self, tokens: &[i32]) {
        self.reset();
        self.pos = tokens.len();
        self.prefix_tokens.extend_from_slice(tokens);
        self.ring_floor = self.pos.saturating_sub(SWA);
        if self.pos % C128 != 0 {
            let block = self.pos / C128;
            self.partial_blocks[block % PARTIAL_BANKS] = Some(block);
        }
    }

    pub(super) fn commit(&mut self, tokens: &[i32]) {
        let end = self.pos + tokens.len();
        for block in self.pos / C128..=(end - 1) / C128 {
            self.partial_blocks[block % PARTIAL_BANKS] = Some(block);
        }
        self.pos = end;
        self.prefix_tokens.extend_from_slice(tokens);
        self.ring_floor = self.ring_floor.max(self.pos.saturating_sub(SWA_RING));
    }

    /// Earlier layers may write further than the retained verify rows before pruning.
    pub(super) fn record_partial_forward(&mut self, physical_end: usize) {
        self.ring_floor = self.ring_floor.max(physical_end.saturating_sub(SWA_RING));
        if physical_end > self.pos {
            for block in self.pos.div_ceil(C128)..=(physical_end - 1) / C128 {
                self.partial_blocks[block % PARTIAL_BANKS] = None;
            }
        }
    }

    pub(crate) fn reuse_prefix(&mut self, prompt: &[i32]) -> usize {
        let shared = self
            .prefix_tokens
            .iter()
            .zip(prompt)
            .take(prompt.len().saturating_sub(1))
            .take_while(|(a, b)| a == b)
            .count();
        if self.try_rewind(shared) {
            return shared;
        }
        // An older compression block can be replayed if its preceding SWA rows survive.
        let boundary = shared / C128 * C128;
        if self.try_rewind(boundary) {
            return boundary;
        }
        self.reset();
        0
    }

    /// Keep the exact cache rows for a committed prefix. The caller owns the logits
    /// corresponding to the accepted row, or must compute them on the next append.
    pub(crate) fn try_rewind(&mut self, target: usize) -> bool {
        if target > self.pos || !can_rewind(target, self.ring_floor, self.partial_blocks) {
            return false;
        }
        if target == 0 {
            self.reset();
        } else {
            self.pos = target;
            self.prefix_tokens.truncate(target);
        }
        true
    }
}

fn can_rewind(
    target: usize,
    ring_floor: usize,
    partial_blocks: [Option<usize>; PARTIAL_BANKS],
) -> bool {
    let block = target / C128;
    target == 0
        || (target.saturating_sub(SWA - 1) >= ring_floor
            && (target % C128 == 0 || partial_blocks[block % PARTIAL_BANKS] == Some(block)))
}

fn rope_table(len: usize, theta: f32, yarn: Option<&Ernie55Config>) -> Vec<f32> {
    let (low, high) = yarn.map_or((0.0, 1.0), |cfg| {
        let correction = |rotations: f64| {
            (ROPE as f64
                * (f64::from(cfg.yarn_orig_positions) / (rotations * std::f64::consts::TAU)).ln())
                / (2.0 * f64::from(theta).ln())
        };
        let low = correction(f64::from(cfg.yarn_beta_fast)).floor().max(0.0) as f32;
        let high = correction(f64::from(cfg.yarn_beta_slow))
            .ceil()
            .min((ROPE - 1) as f64) as f32;
        (low, if low == high { high + 0.001 } else { high })
    });
    let frequencies: [f32; ROPE / 2] = std::array::from_fn(|i| {
        let base = theta.powf(i as f32 / (ROPE / 2) as f32);
        if let Some(cfg) = yarn {
            let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
            ramp / (cfg.yarn_factor * base) + (1.0 - ramp) / base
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ernie55_rewind_uses_only_retained_ring_and_partial_rows() {
        let blocks = [Some(8), Some(7)];
        assert!(can_rewind(1024, 513, blocks));
        assert!(can_rewind(1023, 513, blocks));
        assert!(can_rewind(1009, 513, blocks));
        assert!(!can_rewind(884, 513, blocks));
        assert!(can_rewind(768, 513, blocks));
        assert!(can_rewind(640, 513, blocks));
        assert!(!can_rewind(640, 514, blocks));
        assert!(can_rewind(0, 514, blocks));
    }
}
