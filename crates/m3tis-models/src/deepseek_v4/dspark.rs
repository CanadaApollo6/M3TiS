//! The draft window is seeded only from committed backbone taps. No speculative
//! writes to this window need to participate in the target rollback journal.
use super::*;

pub(super) struct DraftState {
    pub rings: Vec<DeviceBuf>,
    pub pos: usize,
    pub valid_from: usize,
}
impl DraftState {
    pub fn new(ctx: &Arc<CudaContext>, s: &Stream, c: &DeepseekV4Config) -> Result<Self> {
        let mut rings = vec![];
        for _ in 0..c.layers {
            let buf = ctx.alloc_device(c.window * 512 * 2)?;
            s.memset_d32_async(buf.ptr(), 0, buf.len() / 4)?;
            rings.push(buf);
        }
        Ok(Self {
            rings,
            pos: 0,
            valid_from: 0,
        })
    }
}

pub(super) struct Dspark {
    pub cfg: DeepseekV4Config,
    pub weights: weights::DraftWeights,
    pub pool: TieredExpertPool,
    pub expert_inters: Vec<i32>,
    pub resident: bool,
    pub scratch: Scratch,
    pub wave: Option<layers::WaveIo>,
    pub taps: DeviceBuf,
    pub tail: DeviceBuf,
    pub logits: DeviceBuf,
    markov: DeviceBuf,
    bias: DeviceBuf,
    id: DeviceBuf,
    value: DeviceBuf,
    #[cfg(test)]
    confidence: Vec<f32>,
}
impl Dspark {
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Stream,
        cfg: DeepseekV4Config,
        weights: weights::DraftWeights,
        pool: TieredExpertPool,
        expert_inters: Vec<i32>,
        resident: bool,
        chunk: usize,
        early_router: bool,
    ) -> Result<Self> {
        let ds = cfg.dspark.as_ref().unwrap();
        let width = ds.target_layers.len() * cfg.h;
        Ok(Self {
            taps: ctx.alloc_device(2 * chunk * width)?,
            tail: ctx.alloc_device(2 * chunk.min(cfg.window) * width)?,
            scratch: Scratch::new(ctx, s, &cfg, ds.block_size, 1, &pool, &expert_inters)?,
            wave: layers::WaveIo::new(ctx, &cfg, ds.block_size, None, early_router)?,
            logits: ctx.alloc_device(ds.block_size * cfg.vocab * 4)?,
            markov: ctx.alloc_device(ds.markov_rank * 2)?,
            bias: ctx.alloc_device(cfg.vocab * 4)?,
            id: ctx.alloc_device(4)?,
            value: ctx.alloc_device(4)?,
            #[cfg(test)]
            confidence: vec![],
            cfg,
            weights,
            pool,
            expert_inters,
            resident,
        })
    }
    pub fn config(&self) -> &config::DsparkConfig {
        self.cfg.dspark.as_ref().unwrap()
    }
}

impl DeepseekV4Engine {
    pub(super) fn propose_block(
        &mut self,
        anchor: i32,
        want: usize,
        threshold: f64,
    ) -> Result<Vec<i32>> {
        let d = self.dspark.as_mut().ok_or("no DSpark drafter")?;
        let k = &self.kernels;
        let s = &self.stream;
        let hidden = d.forward(s, k, &self.state, &self.weights, anchor)?;
        let h = self.cfg.h;
        let vocab = self.cfg.vocab;
        let rank = d.config().markov_rank;
        let mut prev = anchor as usize;
        let mut tokens = vec![];
        #[cfg(test)]
        d.confidence.clear();
        for (row, x) in hidden.chunks_exact(h).take(want).enumerate() {
            let m = &d.weights.markov[prev * rank..(prev + 1) * rank];
            let score = x
                .iter()
                .chain(m)
                .zip(&d.weights.confidence)
                .map(|(&v, &w)| vision::bf16_to_f32(v) * w)
                .sum::<f32>();
            let conf = 1. / (1. + (-score).exp());
            if row > 0 && f64::from(conf) < threshold {
                break;
            }
            #[cfg(test)]
            d.confidence.push(conf);
            upload(s, &d.markov, m)?;
            k.linear.linear_bf16(
                s,
                d.markov.ptr(),
                rank,
                d.weights.markov_head.ptr(),
                d.bias.ptr(),
                vocab,
                1,
                vocab,
                rank,
                true,
            )?;
            let logits = d.logits.at(row * vocab * 4);
            k.glm.add_f32_inplace(s, logits, d.bias.ptr(), vocab)?;
            k.glm
                .argmax_f32(s, logits, d.id.ptr(), d.value.ptr(), 1, vocab)?;
            let next = download::<i32>(s, &d.id, 1)?[0];
            if next as usize >= vocab {
                return Err("invalid DSpark prediction".into());
            }
            tokens.push(next);
            prev = next as usize;
        }
        Ok(tokens)
    }
    #[cfg(test)]
    pub(super) fn draft_trace(&mut self, anchor: i32) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>)> {
        let tokens = self.propose_block(anchor, usize::MAX, 0.)?;
        let d = self.dspark.as_ref().unwrap();
        let logits = download(&self.stream, &d.logits, tokens.len() * self.cfg.vocab)?;
        Ok((tokens, logits, d.confidence.clone()))
    }
}
