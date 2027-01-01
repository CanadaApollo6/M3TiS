//! Live inference state for Mistral 5 (`NemoChonk`):
//! - 32 GDP layers (Nano) / 40 GDP layers (Flash): conv1d state `[C, 3]` BF16 + SSM state `[H, 64, 128]` FP32
//!   plus 4-step MTP verify rollback snapshots (`[MTP_MAX_VERIFY, ...]`)
//! - 8 DSA layers (Nano) / 12 DSA layers (Flash): 528-byte/row FP8 KV cache + 132-byte/row FP8 Indexer K cache
//! - MTP 1-layer DSA: BF16 `[K(256)|V(256)]` KV cache + 132-byte/row FP8 Indexer K cache + last trunk `h_final`

use super::config::{Mistral5Config, MixerKind};
use crate::vision::VisionSpanKey;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use std::error::Error;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Maximum tokens verified in a single MTP speculative step (`1 anchor + 3 drafts`).
pub const MTP_MAX_VERIFY: usize = 4;

pub struct GdpLayerState {
    /// `[conv_dim, 3]` BF16 rolling causal conv1d state.
    pub conv_state: DeviceBuf,
    /// `[n_v_heads, 64, 128]` FP32 recurrent delta-product state.
    pub ssm_state: DeviceBuf,
    /// Optional `[MTP_MAX_VERIFY, conv_dim, 3]` BF16 snapshots for O(1) MTP verify rollback.
    pub conv_snaps: Option<DeviceBuf>,
    /// Optional `[MTP_MAX_VERIFY, n_v_heads, 64, 128]` FP32 snapshots for O(1) MTP verify rollback.
    pub ssm_snaps: Option<DeviceBuf>,
}

pub struct DsaLayerState {
    /// FP8 KV cache `[max_ctx, 528]` u8 (when `fp8_kv_cache=true`) or BF16 `[max_ctx, 512]` u16 (when `false`).
    pub kv_cache: DeviceBuf,
    /// FP8 Indexer K cache `[max_ctx, 132]` u8 (`[128 x FP8 | 4B f32 UE8M0 scale]`).
    pub idx_k_cache: DeviceBuf,
    pub fp8_kv: bool,
}

pub struct MtpState {
    pub dsa: DsaLayerState,
    /// Number of tokens currently ingested into the MTP layer's KV & indexer cache (`0..=max_ctx`).
    pub pos: usize,
    /// Committed final trunk hidden state `[dim]` BF16 (post `wide_residual_readout` + `norm`) at `pos - 1`.
    pub last_h: DeviceBuf,
    /// Recent trunk hidden states `[MTP_MAX_VERIFY, dim]` BF16 captured during speculative verify.
    pub verify_h: DeviceBuf,
}

pub struct Mistral5State {
    pub max_ctx: usize,
    pub pos: usize,
    pub prefix_tokens: Vec<i32>,
    pub vision_spans: Vec<VisionSpanKey>,
    pub gdp_layers: Vec<GdpLayerState>,
    pub dsa_layers: Vec<DsaLayerState>,
    pub mtp: Option<MtpState>,
    /// Last computed FP32 vocabulary logits `[vocab_size]`.
    pub last_logits: DeviceBuf,
    /// Last computed final normed hidden state `[dim]` BF16 (always kept updated for MTP).
    pub last_h: DeviceBuf,
    /// Whether `last_logits` / `last_h` are valid for `pos`.
    pub has_logits: bool,
    pub vram_bytes: usize,
}

impl Mistral5State {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &Mistral5Config,
        max_ctx: usize,
        enable_mtp: bool,
    ) -> Result<Self> {
        let mut vram_bytes = 0usize;
        let mut alloc = |bytes: usize| -> Result<DeviceBuf> {
            let b = ctx.alloc_device(bytes)?;
            vram_bytes += bytes;
            Ok(b)
        };

        let conv_bytes = cfg.gdp_conv_dim() * 3 * 2;
        let ssm_bytes = cfg.gdp_n_v_heads * 64 * 128 * 4;
        let mut gdp_layers = Vec::with_capacity(cfg.num_gdp_layers);
        for _ in 0..cfg.num_gdp_layers {
            let conv_state = alloc(conv_bytes)?;
            let ssm_state = alloc(ssm_bytes)?;
            let (conv_snaps, ssm_snaps) = if enable_mtp {
                (
                    Some(alloc(MTP_MAX_VERIFY * conv_bytes)?),
                    Some(alloc(MTP_MAX_VERIFY * ssm_bytes)?),
                )
            } else {
                (None, None)
            };
            gdp_layers.push(GdpLayerState {
                conv_state,
                ssm_state,
                conv_snaps,
                ssm_snaps,
            });
        }

        let kv_row_bytes = if cfg.dsa_fp8_kv_cache { 528 } else { 512 * 2 };
        let mut dsa_layers = Vec::with_capacity(cfg.num_dsa_layers);
        for _ in 0..cfg.num_dsa_layers {
            let kv_cache = alloc(max_ctx * kv_row_bytes)?;
            let idx_k_cache = alloc(max_ctx * 132)?;
            dsa_layers.push(DsaLayerState {
                kv_cache,
                idx_k_cache,
                fp8_kv: cfg.dsa_fp8_kv_cache,
            });
        }

        let mtp = if let Some(mc) = cfg.mtp.as_ref().filter(|_| enable_mtp) {
            let mtp_kv_row = if mc.dsa_fp8_kv_cache { 528 } else { 512 * 2 };
            let kv_cache = alloc(max_ctx * mtp_kv_row)?;
            let idx_k_cache = alloc(max_ctx * 132)?;
            let last_h = alloc(cfg.dim * 2)?;
            let verify_h = alloc(MTP_MAX_VERIFY * cfg.dim * 2)?;
            Some(MtpState {
                dsa: DsaLayerState {
                    kv_cache,
                    idx_k_cache,
                    fp8_kv: mc.dsa_fp8_kv_cache,
                },
                pos: 0,
                last_h,
                verify_h,
            })
        } else {
            None
        };

        let last_logits = alloc(cfg.vocab_size * 4)?;
        let last_h = alloc(cfg.dim * 2)?;

        let mut st = Self {
            max_ctx,
            pos: 0,
            prefix_tokens: Vec::new(),
            vision_spans: Vec::new(),
            gdp_layers,
            dsa_layers,
            mtp,
            last_logits,
            last_h,
            has_logits: false,
            vram_bytes,
        };
        st.zero_recurrent(stream)?;
        stream.synchronize()?;
        Ok(st)
    }

    pub fn zero_gdp_layer(&mut self, stream: &Stream, gdp_idx: usize) -> Result<()> {
        let g = &self.gdp_layers[gdp_idx];
        stream.memset_d32_async(g.conv_state.ptr(), 0, g.conv_state.len() / 4)?;
        stream.memset_d32_async(g.ssm_state.ptr(), 0, g.ssm_state.len() / 4)?;
        Ok(())
    }

    pub fn zero_recurrent(&mut self, stream: &Stream) -> Result<()> {
        for i in 0..self.gdp_layers.len() {
            self.zero_gdp_layer(stream, i)?;
        }
        Ok(())
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.pos = 0;
        self.prefix_tokens.clear();
        self.vision_spans.clear();
        self.has_logits = false;
        if let Some(m) = &mut self.mtp {
            m.pos = 0;
        }
        self.zero_recurrent(stream)
    }

    /// Restore all GDP conv & SSM states from speculative verify snapshot `snap_idx` (`0..T-1`).
    pub fn restore_gdp_snapshot(&mut self, stream: &Stream, snap_idx: usize) -> Result<()> {
        debug_assert!(snap_idx < MTP_MAX_VERIFY);
        for g in &self.gdp_layers {
            let cs = g.conv_snaps.as_ref().ok_or("missing GDP conv snapshot")?;
            let ss = g.ssm_snaps.as_ref().ok_or("missing GDP ssm snapshot")?;
            let cbytes = g.conv_state.len();
            let sbytes = g.ssm_state.len();
            stream.dtod_async(g.conv_state.ptr(), cs.at(snap_idx * cbytes), cbytes)?;
            stream.dtod_async(g.ssm_state.ptr(), ss.at(snap_idx * sbytes), sbytes)?;
        }
        Ok(())
    }

    pub fn dsa_for(&self, mixer: MixerKind) -> Option<&DsaLayerState> {
        match mixer {
            MixerKind::Dsa { dsa_idx } => Some(&self.dsa_layers[dsa_idx]),
            MixerKind::Gdp { .. } => None,
        }
    }

    pub fn gdp_for(&self, mixer: MixerKind) -> Option<&GdpLayerState> {
        match mixer {
            MixerKind::Gdp { gdp_idx } => Some(&self.gdp_layers[gdp_idx]),
            MixerKind::Dsa { .. } => None,
        }
    }
}
