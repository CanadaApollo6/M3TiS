//! Hybrid SWA-2048 (BF16 ring) + Global NoPE (`fractional_q4` gs=32 or BF16) KV state,
//! reusable activation scratch, and RAM prefix cache for Muse-Glimmer-1.5.

use super::config::MuseGlimmerConfig;
use crate::vision::{vision_prefix_keys_compatible, VisionSpanKey};
use m3tis_cuda::muse_glimmer::{ActI8Scratch, MG_ARGMAX_PARTS, MG_GLOBAL_SPLITS};
use m3tis_cuda::{CudaContext, DeviceBuf, PinnedHostBuf, Stream};
use std::error::Error;
use std::sync::Arc;

/// Maximum prompt rows processed per prefill chunk (also bounds SWA ring safety margin).
pub const MAX_PREFILL_CHUNK: usize = 128;
/// Maximum rows verified in one speculative pass (`1 + 15 = 16` DFlash-2, up to `1 + 31 = 32`
/// confidence-gated wide BurstEdit).
pub const MAX_VERIFY_ROWS: usize = 32;

pub struct SwaRingKv {
    pub ring_k: DeviceBuf, // [ring_cap, kv_dim] bf16
    pub ring_v: DeviceBuf, // [ring_cap, kv_dim] bf16
    pub ring_cap: usize,
}

impl SwaRingKv {
    pub fn alloc(ctx: &Arc<CudaContext>, ring_cap: usize, kv_dim: usize) -> Result<Self, Box<dyn Error>> {
        let bytes = ring_cap * kv_dim * 2;
        Ok(Self {
            ring_k: ctx.alloc_device(bytes)?,
            ring_v: ctx.alloc_device(bytes)?,
            ring_cap,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.ring_k.len() + self.ring_v.len()
    }
}

pub struct GlobalKv {
    pub kv_q4: bool,
    /// When `kv_q4`: `uint16_t[max_ctx, kvh, 32]` (64 B/head).
    /// When `!kv_q4`: `bf16[max_ctx, kvh, 128]` (256 B/head).
    pub k_cache: DeviceBuf,
    pub v_cache: DeviceBuf,
    /// When `kv_q4`: `half2[max_ctx, kvh, 4]` (16 B/head).
    pub k_scales: Option<DeviceBuf>,
    pub v_scales: Option<DeviceBuf>,
}

impl GlobalKv {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        max_ctx: usize,
        kvh: usize,
        kv_q4: bool,
    ) -> Result<Self, Box<dyn Error>> {
        if kv_q4 {
            let q_bytes = max_ctx * kvh * 64;
            let s_bytes = max_ctx * kvh * 16;
            Ok(Self {
                kv_q4: true,
                k_cache: ctx.alloc_device(q_bytes)?,
                v_cache: ctx.alloc_device(q_bytes)?,
                k_scales: Some(ctx.alloc_device(s_bytes)?),
                v_scales: Some(ctx.alloc_device(s_bytes)?),
            })
        } else {
            let b_bytes = max_ctx * kvh * 128 * 2;
            Ok(Self {
                kv_q4: false,
                k_cache: ctx.alloc_device(b_bytes)?,
                v_cache: ctx.alloc_device(b_bytes)?,
                k_scales: None,
                v_scales: None,
            })
        }
    }

    pub fn vram_bytes(&self) -> usize {
        self.k_cache.len()
            + self.v_cache.len()
            + self.k_scales.as_ref().map_or(0, DeviceBuf::len)
            + self.v_scales.as_ref().map_or(0, DeviceBuf::len)
    }

    #[inline]
    pub fn k_scales_ptr(&self) -> u64 {
        self.k_scales.as_ref().map_or(0, DeviceBuf::ptr)
    }

    #[inline]
    pub fn v_scales_ptr(&self) -> u64 {
        self.v_scales.as_ref().map_or(0, DeviceBuf::ptr)
    }
}

pub struct MuseGlimmerState {
    pub max_ctx: usize,
    pub kv_q4: bool,
    /// Maps layer index `l` -> index in `swa_kv` (when `cfg.layer_is_sliding[l]`) or `global_kv`.
    pub layer_kv_idx: Vec<usize>,
    pub swa_kv: Vec<SwaRingKv>,
    pub global_kv: Vec<GlobalKv>,
    pub pos: usize,
    pub prefix_tokens: Vec<i32>,
    pub prefix_vision_spans: Vec<VisionSpanKey>,
    pub has_logits: bool,
    pub last_logits_f32: Vec<f32>,
    /// Running fused DFlash-2 context rows (`[pos, H] bf16` tail up to `drafter_max_ring`) for prefix snapshots.
    pub dflash_ctx_log: Vec<u16>,
    pub dflash_ctx_from_pos: usize,

    // Scratch buffers (sized for MAX_PREFILL_CHUNK = 128)
    pub x: DeviceBuf,           // [MAX_PREFILL_CHUNK, H] bf16
    pub h: DeviceBuf,           // [MAX_PREFILL_CHUNK, H] bf16
    pub qkvg: DeviceBuf,        // [MAX_PREFILL_CHUNK, 2*Q_DIM + 2*KV_DIM] bf16
    pub q_buf: DeviceBuf,       // [MAX_PREFILL_CHUNK, Q_DIM] bf16
    pub attn_out: DeviceBuf,    // [MAX_PREFILL_CHUNK, Q_DIM] bf16
    pub gated_attn: DeviceBuf,  // [MAX_PREFILL_CHUNK, Q_DIM] bf16
    pub mlp_gu: DeviceBuf,      // [MAX_PREFILL_CHUNK, 2*FF] bf16
    pub mlp_act: DeviceBuf,     // [MAX_PREFILL_CHUNK, FF] bf16
    pub act_i8: ActI8Scratch,   // [MAX_PREFILL_CHUNK, max(H, FF)] i8 + scales + group sums
    pub attn_pm: DeviceBuf,     // [MAX_PREFILL_CHUNK, QH, MG_GLOBAL_SPLITS] f32
    pub attn_pl: DeviceBuf,     // [MAX_PREFILL_CHUNK, QH, MG_GLOBAL_SPLITS] f32
    pub attn_pacc: DeviceBuf,   // [MAX_PREFILL_CHUNK, QH, MG_GLOBAL_SPLITS, 128] f32
    pub logits: DeviceBuf,      // [MAX_VERIFY_ROWS, vocab] f32
    pub d_taps: Option<DeviceBuf>, // [MAX_PREFILL_CHUNK, n_taps * H] bf16
    pub d_tok_ids: DeviceBuf,   // [MAX_PREFILL_CHUNK] i32
    pub h_tok_ids: PinnedHostBuf,
    pub d_draft_tok_ids: DeviceBuf, // [MAX_VERIFY_ROWS] i32 (for DFlash-2 GPU embed_fq4)
    pub h_draft_tok_ids: PinnedHostBuf,
    pub d_ctrl: DeviceBuf,      // [4] i64 (pos0 for CUDA graphs)
    pub h_ctrl: PinnedHostBuf,
    pub argmax_pval: DeviceBuf, // [MAX_VERIFY_ROWS, MG_ARGMAX_PARTS] f32
    pub argmax_pidx: DeviceBuf, // [MAX_VERIFY_ROWS, MG_ARGMAX_PARTS] i32
    pub argmax_out: DeviceBuf,  // [MAX_VERIFY_ROWS] i32
    pub h_argmax: PinnedHostBuf,
    pub h_logits: PinnedHostBuf, // [MAX_VERIFY_ROWS, vocab] f32
    pub vram_bytes: usize,
}

impl MuseGlimmerState {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        cfg: &MuseGlimmerConfig,
        max_ctx: usize,
        kv_q4: bool,
        n_dflash_taps: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let h_dim = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let qh = cfg.num_attention_heads;
        let kvh = cfg.num_key_value_heads;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let qkvg_dim = cfg.qkvg_dim();
        let ring_cap = cfg.sliding_window + MAX_PREFILL_CHUNK;

        let mut layer_kv_idx = Vec::with_capacity(cfg.num_layers);
        let mut swa_kv = Vec::with_capacity(cfg.num_swa_layers());
        let mut global_kv = Vec::with_capacity(cfg.num_global_layers());
        let mut vram_bytes = 0usize;

        for &is_swa in &cfg.layer_is_sliding {
            if is_swa {
                layer_kv_idx.push(swa_kv.len());
                let kv = SwaRingKv::alloc(ctx, ring_cap, kv_dim)?;
                vram_bytes += kv.vram_bytes();
                swa_kv.push(kv);
            } else {
                layer_kv_idx.push(global_kv.len());
                let kv = GlobalKv::alloc(ctx, max_ctx, kvh, kv_q4)?;
                vram_bytes += kv.vram_bytes();
                global_kv.push(kv);
            }
        }

        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes)?;
            vram_bytes += b.len();
            Ok(b)
        };

        let x = alloc_d(MAX_PREFILL_CHUNK * h_dim * 2)?;
        let h = alloc_d(MAX_PREFILL_CHUNK * h_dim * 2)?;
        let qkvg = alloc_d(MAX_PREFILL_CHUNK * qkvg_dim * 2)?;
        let q_buf = alloc_d(MAX_PREFILL_CHUNK * q_dim * 2)?;
        let attn_out = alloc_d(MAX_PREFILL_CHUNK * q_dim * 2)?;
        let gated_attn = alloc_d(MAX_PREFILL_CHUNK * q_dim * 2)?;
        let mlp_gu = alloc_d(MAX_PREFILL_CHUNK * 2 * ff * 2)?;
        let mlp_act = alloc_d(MAX_PREFILL_CHUNK * ff * 2)?;
        let max_k = h_dim.max(ff).max(q_dim);
        let act_i8 = ActI8Scratch::alloc(ctx, MAX_PREFILL_CHUNK, max_k)?;

        let attn_pm = alloc_d(MAX_PREFILL_CHUNK * qh * MG_GLOBAL_SPLITS * 4)?;
        let attn_pl = alloc_d(MAX_PREFILL_CHUNK * qh * MG_GLOBAL_SPLITS * 4)?;
        let attn_pacc = alloc_d(MAX_PREFILL_CHUNK * qh * MG_GLOBAL_SPLITS * 128 * 4)?;
        let logits = alloc_d(MAX_VERIFY_ROWS * cfg.vocab_size * 4)?;
        let d_taps = if n_dflash_taps > 0 {
            Some(alloc_d(MAX_PREFILL_CHUNK * n_dflash_taps * h_dim * 2)?)
        } else {
            None
        };
        let d_tok_ids = alloc_d(MAX_PREFILL_CHUNK * 4)?;
        let d_draft_tok_ids = alloc_d(MAX_VERIFY_ROWS * 4)?;
        let d_ctrl = alloc_d(4 * 8)?;
        let argmax_pval = alloc_d(MAX_VERIFY_ROWS * MG_ARGMAX_PARTS * 4)?;
        let argmax_pidx = alloc_d(MAX_VERIFY_ROWS * MG_ARGMAX_PARTS * 4)?;
        let argmax_out = alloc_d(MAX_VERIFY_ROWS * 4)?;
        drop(alloc_d);
        vram_bytes += act_i8.vram_bytes();

        let h_tok_ids = ctx.alloc_pinned(MAX_PREFILL_CHUNK * 4)?;
        let h_draft_tok_ids = ctx.alloc_pinned(MAX_VERIFY_ROWS * 4)?;
        let mut h_ctrl = ctx.alloc_pinned(4 * 8)?;
        h_ctrl.as_mut_slice().fill(0);
        let h_argmax = ctx.alloc_pinned(MAX_VERIFY_ROWS * 4)?;
        let h_logits = ctx.alloc_pinned(MAX_VERIFY_ROWS * cfg.vocab_size * 4)?;

        Ok(Self {
            max_ctx,
            kv_q4,
            layer_kv_idx,
            swa_kv,
            global_kv,
            pos: 0,
            prefix_tokens: Vec::new(),
            prefix_vision_spans: Vec::new(),
            has_logits: false,
            last_logits_f32: Vec::new(),
            dflash_ctx_log: Vec::new(),
            dflash_ctx_from_pos: 0,
            x,
            h,
            qkvg,
            q_buf,
            attn_out,
            gated_attn,
            mlp_gu,
            mlp_act,
            act_i8,
            attn_pm,
            attn_pl,
            attn_pacc,
            logits,
            d_taps,
            d_tok_ids,
            h_tok_ids,
            d_draft_tok_ids,
            h_draft_tok_ids,
            d_ctrl,
            h_ctrl,
            argmax_pval,
            argmax_pidx,
            argmax_out,
            h_argmax,
            h_logits,
            vram_bytes,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.prefix_tokens.clear();
        self.prefix_vision_spans.clear();
        self.has_logits = false;
        self.last_logits_f32.clear();
        self.dflash_ctx_log.clear();
        self.dflash_ctx_from_pos = 0;
    }

    /// Keep only the trailing `keep_rows` of `dflash_ctx_log` to bound host RAM (`<= sliding_window`).
    pub fn trim_dflash_ctx_log(&mut self, hidden_size: usize, keep_rows: usize) {
        let cur_rows = self.dflash_ctx_log.len() / hidden_size;
        if cur_rows > keep_rows {
            let drop_rows = cur_rows - keep_rows;
            self.dflash_ctx_log.drain(..drop_rows * hidden_size);
            self.dflash_ctx_from_pos += drop_rows;
        }
    }
}

// -----------------------------------------------------------------------------
// RAM Prefix Snapshot Cache (SWA BF16 live window + Global Q4/BF16 prefix + DFlash tail)
// -----------------------------------------------------------------------------

struct SwaSnap {
    lo: usize,
    live: usize,
    k: Vec<u8>,
    v: Vec<u8>,
}

struct GlobalSnap {
    k_cache: Vec<u8>,
    v_cache: Vec<u8>,
    k_scales: Option<Vec<u8>>,
    v_scales: Option<Vec<u8>>,
}

struct PrefixSnap {
    tokens: Vec<i32>,
    vision_spans: Vec<VisionSpanKey>,
    swa: Vec<SwaSnap>,
    global: Vec<GlobalSnap>,
    last_logits_f32: Vec<f32>,
    dflash_ctx_log: Vec<u16>,
    dflash_ctx_from_pos: usize,
    last_used: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct PrefixPrepHit {
    pub tokens: usize,
    pub restored_from_ram: bool,
}

pub struct MuseGlimmerPrefixCache {
    slots: usize,
    entries: Vec<PrefixSnap>,
    clock: u64,
}

impl MuseGlimmerPrefixCache {
    pub fn new(slots: usize) -> Self {
        Self {
            slots,
            entries: Vec::new(),
            clock: 0,
        }
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.slots > 0
    }

    pub fn prepare(
        &mut self,
        stream: &Stream,
        cfg: &MuseGlimmerConfig,
        state: &mut MuseGlimmerState,
        prompt: &[i32],
        req_vision_keys: &[VisionSpanKey],
    ) -> Result<PrefixPrepHit, Box<dyn Error>> {
        if self.slots == 0 {
            state.reset();
            return Ok(PrefixPrepHit {
                tokens: 0,
                restored_from_ram: false,
            });
        }

        // 1. Live-state exact prefix hit (zero-copy!).
        if state.pos > 0
            && state.pos == state.prefix_tokens.len()
            && prompt.len() >= state.pos
            && prompt[..state.pos] == state.prefix_tokens[..state.pos]
            && (prompt.len() > state.pos || state.has_logits)
            && vision_prefix_keys_compatible(state.pos, &state.prefix_vision_spans, req_vision_keys)
        {
            return Ok(PrefixPrepHit {
                tokens: state.pos,
                restored_from_ram: false,
            });
        }

        // 2. Best RAM snapshot prefix match (`snap.tokens` is a prefix of `prompt`).
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, snap) in self.entries.iter().enumerate() {
            let sl = snap.tokens.len();
            if sl <= prompt.len()
                && sl > best_len
                && prompt[..sl] == snap.tokens[..sl]
                && (prompt.len() > sl || !snap.last_logits_f32.is_empty())
                && vision_prefix_keys_compatible(sl, &snap.vision_spans, req_vision_keys)
            {
                best_len = sl;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            self.clock = self.clock.wrapping_add(1);
            self.entries[idx].last_used = self.clock;
            let snap = &self.entries[idx];
            restore_snapshot(stream, cfg, state, snap)?;
            return Ok(PrefixPrepHit {
                tokens: best_len,
                restored_from_ram: true,
            });
        }

        state.reset();
        Ok(PrefixPrepHit {
            tokens: 0,
            restored_from_ram: false,
        })
    }

    pub fn save(
        &mut self,
        stream: &Stream,
        cfg: &MuseGlimmerConfig,
        state: &MuseGlimmerState,
    ) -> Result<(), Box<dyn Error>> {
        if self.slots == 0 || state.pos == 0 || state.prefix_tokens.len() != state.pos {
            return Ok(());
        }
        // Skip if identical token + vision prefix is already cached.
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.tokens == state.prefix_tokens && e.vision_spans == state.prefix_vision_spans)
        {
            self.clock = self.clock.wrapping_add(1);
            existing.last_used = self.clock;
            return Ok(());
        }

        let snap = capture_snapshot(stream, cfg, state, {
            self.clock = self.clock.wrapping_add(1);
            self.clock
        })?;

        if self.entries.len() >= self.slots {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(evict_idx);
            }
        }
        self.entries.push(snap);
        Ok(())
    }
}

fn capture_snapshot(
    stream: &Stream,
    cfg: &MuseGlimmerConfig,
    state: &MuseGlimmerState,
    last_used: u64,
) -> Result<PrefixSnap, Box<dyn Error>> {
    let pos = state.pos;
    let lo = pos.saturating_sub(cfg.sliding_window);
    let live = pos - lo;
    let swa_row_bytes = cfg.kv_dim() * 2;
    let kvh = cfg.num_key_value_heads;

    let mut swa = Vec::with_capacity(state.swa_kv.len());
    for ring in &state.swa_kv {
        let mut k = vec![0u8; live * swa_row_bytes];
        let mut v = vec![0u8; live * swa_row_bytes];
        if live > 0 {
            let start = lo % ring.ring_cap;
            let first = live.min(ring.ring_cap - start);
            let second = live - first;
            unsafe {
                stream.dtoh_async(
                    k.as_mut_ptr(),
                    ring.ring_k.at(start * swa_row_bytes),
                    first * swa_row_bytes,
                )?;
                stream.dtoh_async(
                    v.as_mut_ptr(),
                    ring.ring_v.at(start * swa_row_bytes),
                    first * swa_row_bytes,
                )?;
                if second > 0 {
                    stream.dtoh_async(
                        k.as_mut_ptr().add(first * swa_row_bytes),
                        ring.ring_k.ptr(),
                        second * swa_row_bytes,
                    )?;
                    stream.dtoh_async(
                        v.as_mut_ptr().add(first * swa_row_bytes),
                        ring.ring_v.ptr(),
                        second * swa_row_bytes,
                    )?;
                }
            }
        }
        swa.push(SwaSnap { lo, live, k, v });
    }

    let mut global = Vec::with_capacity(state.global_kv.len());
    for gkv in &state.global_kv {
        let row_bytes = if gkv.kv_q4 { kvh * 64 } else { kvh * 128 * 2 };
        let mut k_cache = vec![0u8; pos * row_bytes];
        let mut v_cache = vec![0u8; pos * row_bytes];
        unsafe {
            stream.dtoh_async(k_cache.as_mut_ptr(), gkv.k_cache.ptr(), k_cache.len())?;
            stream.dtoh_async(v_cache.as_mut_ptr(), gkv.v_cache.ptr(), v_cache.len())?;
        }
        let (k_scales, v_scales) = if gkv.kv_q4 {
            let s_bytes = pos * kvh * 16;
            let mut ks = vec![0u8; s_bytes];
            let mut vs = vec![0u8; s_bytes];
            unsafe {
                stream.dtoh_async(ks.as_mut_ptr(), gkv.k_scales.as_ref().unwrap().ptr(), s_bytes)?;
                stream.dtoh_async(vs.as_mut_ptr(), gkv.v_scales.as_ref().unwrap().ptr(), s_bytes)?;
            }
            (Some(ks), Some(vs))
        } else {
            (None, None)
        };
        global.push(GlobalSnap {
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        });
    }

    stream.synchronize()?;

    Ok(PrefixSnap {
        tokens: state.prefix_tokens.clone(),
        vision_spans: state.prefix_vision_spans.clone(),
        swa,
        global,
        last_logits_f32: if state.has_logits {
            state.last_logits_f32.clone()
        } else {
            Vec::new()
        },
        dflash_ctx_log: state.dflash_ctx_log.clone(),
        dflash_ctx_from_pos: state.dflash_ctx_from_pos,
        last_used,
    })
}

fn restore_snapshot(
    stream: &Stream,
    cfg: &MuseGlimmerConfig,
    state: &mut MuseGlimmerState,
    snap: &PrefixSnap,
) -> Result<(), Box<dyn Error>> {
    let swa_row_bytes = cfg.kv_dim() * 2;
    for (ring, s) in state.swa_kv.iter().zip(&snap.swa) {
        if s.live > 0 {
            let start = s.lo % ring.ring_cap;
            let first = s.live.min(ring.ring_cap - start);
            let second = s.live - first;
            unsafe {
                stream.htod_async(
                    ring.ring_k.at(start * swa_row_bytes),
                    s.k.as_ptr(),
                    first * swa_row_bytes,
                )?;
                stream.htod_async(
                    ring.ring_v.at(start * swa_row_bytes),
                    s.v.as_ptr(),
                    first * swa_row_bytes,
                )?;
                if second > 0 {
                    stream.htod_async(
                        ring.ring_k.ptr(),
                        s.k.as_ptr().add(first * swa_row_bytes),
                        second * swa_row_bytes,
                    )?;
                    stream.htod_async(
                        ring.ring_v.ptr(),
                        s.v.as_ptr().add(first * swa_row_bytes),
                        second * swa_row_bytes,
                    )?;
                }
            }
        }
    }

    for (gkv, g) in state.global_kv.iter().zip(&snap.global) {
        unsafe {
            stream.htod_async(gkv.k_cache.ptr(), g.k_cache.as_ptr(), g.k_cache.len())?;
            stream.htod_async(gkv.v_cache.ptr(), g.v_cache.as_ptr(), g.v_cache.len())?;
            if let (Some(ks_dev), Some(ks_host)) = (&gkv.k_scales, &g.k_scales) {
                stream.htod_async(ks_dev.ptr(), ks_host.as_ptr(), ks_host.len())?;
            }
            if let (Some(vs_dev), Some(vs_host)) = (&gkv.v_scales, &g.v_scales) {
                stream.htod_async(vs_dev.ptr(), vs_host.as_ptr(), vs_host.len())?;
            }
        }
    }

    stream.synchronize()?;

    state.pos = snap.tokens.len();
    state.prefix_tokens = snap.tokens.clone();
    state.prefix_vision_spans = snap.vision_spans.clone();
    state.has_logits = !snap.last_logits_f32.is_empty();
    state.last_logits_f32 = snap.last_logits_f32.clone();
    state.dflash_ctx_log = snap.dflash_ctx_log.clone();
    state.dflash_ctx_from_pos = snap.dflash_ctx_from_pos;
    Ok(())
}
