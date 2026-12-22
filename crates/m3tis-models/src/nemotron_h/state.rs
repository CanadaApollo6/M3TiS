//! Mutable sequence state for Nemotron-H (`M` Mamba-2 recurrent states + `*` NoPE-GQA KV caches).

use super::config::NemotronHConfig;
use m3tis_cuda::nemotron_h_ops::{CONV_DIM, NemotronHKv, STATE_SIZE};
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use std::error::Error;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Rolling conv1d state (`[3, 6144]` FP32) and SSM state (`[64, 64, 128]` FP32).
pub struct MambaLayerState {
    pub conv_state: DeviceBuf,
    pub ssm_state: DeviceBuf,
}

/// Separate contiguous BF16 K and V caches, each `[max_ctx, 2, 128]`.
pub struct AttnLayerState {
    pub k_cache: DeviceBuf,
    pub v_cache: DeviceBuf,
}

impl AttnLayerState {
    #[inline]
    pub fn view(&self, max_ctx: usize) -> NemotronHKv {
        NemotronHKv {
            k: self.k_cache.ptr(),
            v: self.v_cache.ptr(),
            capacity: max_ctx,
        }
    }
}

pub struct NemotronHState {
    pub max_ctx: usize,
    pub pos: usize,
    pub prefix_tokens: Vec<i32>,
    pub has_logits: bool,
    pub mamba_layers: Vec<MambaLayerState>,
    pub attn_layers: Vec<AttnLayerState>,
    /// Last computed FP32 vocabulary logits `[vocab_size]`.
    pub last_logits: DeviceBuf,
    pub vram_bytes: usize,
}

impl NemotronHState {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &NemotronHConfig,
        max_ctx: usize,
    ) -> Result<Self> {
        if max_ctx == 0 {
            return Err("nemotron_h max_ctx must be > 0".into());
        }
        let mut vram_bytes = 0usize;
        let mut alloc = |bytes: usize| -> Result<DeviceBuf> {
            let b = ctx.alloc_device(bytes)?;
            vram_bytes += bytes;
            Ok(b)
        };

        let conv_bytes = (cfg.conv_kernel - 1) * CONV_DIM * 4;
        let ssm_bytes = STATE_SIZE * 4;
        let mut mamba_layers = Vec::with_capacity(cfg.num_mamba_layers);
        for _ in 0..cfg.num_mamba_layers {
            mamba_layers.push(MambaLayerState {
                conv_state: alloc(conv_bytes)?,
                ssm_state: alloc(ssm_bytes)?,
            });
        }

        let kv_bytes = max_ctx
            .checked_mul(cfg.attn_kv_dim())
            .and_then(|v| v.checked_mul(2))
            .ok_or("nemotron_h KV cache size overflow")?;
        let mut attn_layers = Vec::with_capacity(cfg.num_attn_layers);
        for _ in 0..cfg.num_attn_layers {
            attn_layers.push(AttnLayerState {
                k_cache: alloc(kv_bytes)?,
                v_cache: alloc(kv_bytes)?,
            });
        }

        let last_logits = alloc(cfg.vocab_size * 4)?;
        let mut st = Self {
            max_ctx,
            pos: 0,
            prefix_tokens: Vec::new(),
            has_logits: false,
            mamba_layers,
            attn_layers,
            last_logits,
            vram_bytes,
        };
        st.zero_recurrent(stream)?;
        stream.synchronize()?;
        Ok(st)
    }

    pub fn zero_recurrent(&mut self, stream: &Stream) -> Result<()> {
        for m in &self.mamba_layers {
            stream.memset_d32_async(m.conv_state.ptr(), 0, m.conv_state.len() / 4)?;
            stream.memset_d32_async(m.ssm_state.ptr(), 0, m.ssm_state.len() / 4)?;
        }
        Ok(())
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.pos = 0;
        self.prefix_tokens.clear();
        self.has_logits = false;
        self.zero_recurrent(stream)
    }
}
