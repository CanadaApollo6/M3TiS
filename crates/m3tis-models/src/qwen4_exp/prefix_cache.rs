//! Live, host-RAM, and persistent NVMe (`M3TISPFX` v2) prefix caching for `qwen4_exp`.
//!
//! Snapshots the full exact recurrent, PLE, n-gram, QSA FP16 KV, QSA index planes, and optional
//! MTP drafter state at a prompt or turn boundary. Lookup prefers Live > RAM > Disk on ties and
//! falls back cleanly to cold prefill on any invalid or corrupt disk entry.

use super::{Device, KV_BLOCK_BYTES, KV_BLOCK_TOKENS, KV_TOP_K, mtp, MixerState, Qwen4ExpModel, Qwen4ExpState, Result, DENSE_LIMIT, VOCAB};
use crate::prefix_disk::{
    digest_pack_identity, max_bytes_from_gib, read_blob, read_f32_vec, read_i32_le,
    read_tiered_kv_snapshot, read_u16_vec, read_u32_le, read_u64_le, read_u8, write_blob,
    write_f32_slice, write_i32_le, write_tiered_kv_snapshot, write_u16_slice, write_u32_le,
    write_u64_le, write_u8, DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader,
    StreamingHasher, MAX_DISK_BLOB_BYTES,
};
use crate::vision::{
    validate_vision_span_keys, vision_prefix_keys_compatible, VisionEmbedSpan, VisionSpanKey,
};
use m3tis_cache::kv_pool::GlobalSparseKvPool;
use m3tis_cuda::ark_gdn::{
    ark_tc_prefill_enabled, ark_wy_prefill_enabled, ArkGdnLayerSnapshot, ArkGdnParams,
};
use m3tis_cuda::tiered_kv::{TieredKvConfig, TieredKvSnapshot};
use m3tis_cuda::Stream;
use std::io::{self, Read};
use std::sync::Arc;
use std::path::Path;

const INDEX_ROW_BYTES: usize = 128 * 2;
const MIN_DISK_PREFIX_TOKENS: usize = 16;
// Qwen4 payload flags. The enclosing v2 header retains its existing layout.
const FLAG_KV_OFFLOAD: u8 = 1 << 3;
const FLAG_ARK_GDN: u8 = 1 << 4;
const FLAG_DDR5_KV: u8 = 1 << 5;

pub(super) fn env_enabled() -> bool {
    std::env::var("M3TIS_QWEN4_PREFIX_CACHE").map_or(true, |v| v != "0")
}

/// Optional MTP state captured at the end of a prompt of length `P`:
/// `kv` and index planes cover rows `0..mtp_pos`, and `last_stack` holds row `P - 1`'s trunk
/// residual stack (`[HD]` f32) needed to draft or bridge a suffix into `mtp_forward`.
#[derive(Clone)]
pub(super) struct MtpPrefixSnapshot {
    pub kv: TieredKvSnapshot,
    pub index_raw: Vec<u8>,
    pub index_pooled: Vec<u8>,
    pub mtp_pos: usize,
    pub last_stack: Vec<f32>,
    pub ddr5_cold_blocks: Vec<u8>,
}

/// Optional DFlash / DFlash2 drafter fused-context tail captured at a prefix boundary:
/// `drafter_ctx` holds `[rows, D]` BF16 vectors covering positions `drafter_from_pos..pos`
/// (up to the drafter's ring capacity) so the drafter KV rings replay in < 0.5 ms on hit.
#[derive(Clone)]
pub(super) struct DFlashPrefixSnapshot {
    pub drafter_ctx: Vec<u16>,
    pub drafter_from_pos: usize,
}

/// Which drafter state a prefix lookup requires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DrafterNeed {
    None,
    Mtp,
    DFlash(usize),
}

/// Exact Qwen4-Exp state snapshot at `tokens.len()` tokens.
#[derive(Clone)]
pub(super) struct Qwen4PrefixSnapshot {
    pub tokens: Vec<i32>,
    pub vision_spans: Vec<VisionSpanKey>,
    pub rope_delta: i32,
    pub history: [i32; 2],
    pub ple_conv: Vec<u8>,
    pub gdn_conv: Vec<Vec<u8>>,
    pub gdn_recurrent: Vec<Vec<u8>>,
    pub attn_kv: Vec<TieredKvSnapshot>,
    pub attn_index_raw: Vec<Vec<u8>>,
    pub attn_index_pooled: Vec<Vec<u8>>,
    pub ark_gdn: Vec<ArkGdnLayerSnapshot>,
    pub ddr5_cold_blocks: Vec<Vec<u8>>,
    pub mtp: Option<MtpPrefixSnapshot>,
    pub dflash: Option<DFlashPrefixSnapshot>,
    pub last_logits: Option<Vec<f32>>,
    pub kv_offload_session: Option<Arc<u64>>,
    pub kv_tail_warmup: Vec<(u16, u32)>,
}

struct Qwen4DiskBody {
    rope_delta: i32,
    history: [i32; 2],
    ple_conv: Vec<u8>,
    gdn_conv: Vec<Vec<u8>>,
    gdn_recurrent: Vec<Vec<u8>>,
    attn_kv: Vec<TieredKvSnapshot>,
    attn_index_raw: Vec<Vec<u8>>,
    attn_index_pooled: Vec<Vec<u8>>,
    ark_gdn: Vec<ArkGdnLayerSnapshot>,
    ddr5_cold_blocks: Vec<Vec<u8>>,
    mtp: Option<MtpPrefixSnapshot>,
    dflash: Option<DFlashPrefixSnapshot>,
    last_logits: Option<Vec<f32>>,
    kv_tail_warmup: Option<Vec<(u16, u32)>>,
}

fn write_payload(w: &mut dyn io::Write, snap: &Qwen4PrefixSnapshot) -> io::Result<()> {
    let mut flags = 0u8;
    if snap.last_logits.is_some() {
        flags |= 1 << 0;
    }
    if snap.mtp.is_some() {
        flags |= 1 << 1;
    }
    if snap.dflash.is_some() {
        flags |= 1 << 2;
    }
    if snap.kv_offload_session.is_some() {
        flags |= FLAG_KV_OFFLOAD;
    }
    if !snap.ark_gdn.is_empty() {
        flags |= FLAG_ARK_GDN;
    }
    if !snap.ddr5_cold_blocks.is_empty() {
        flags |= FLAG_DDR5_KV;
    }
    write_u8(w, flags)?;
    write_i32_le(w, snap.rope_delta)?;
    write_i32_le(w, snap.history[0])?;
    write_i32_le(w, snap.history[1])?;
    write_blob(w, &snap.ple_conv)?;
    write_u32_le(w, snap.gdn_conv.len() as u32)?;
    write_u32_le(w, snap.attn_kv.len() as u32)?;
    for b in &snap.gdn_conv {
        write_blob(w, b)?;
    }
    for b in &snap.gdn_recurrent {
        write_blob(w, b)?;
    }
    for kv in &snap.attn_kv {
        write_tiered_kv_snapshot(w, kv)?;
    }
    for raw in &snap.attn_index_raw {
        write_blob(w, raw)?;
    }
    for pooled in &snap.attn_index_pooled {
        write_blob(w, pooled)?;
    }
    if let Some(ref m) = snap.mtp {
        write_u64_le(w, m.mtp_pos as u64)?;
        write_tiered_kv_snapshot(w, &m.kv)?;
        write_blob(w, &m.index_raw)?;
        write_blob(w, &m.index_pooled)?;
        write_f32_slice(w, &m.last_stack)?;
    }
    if let Some(ref logits) = snap.last_logits {
        write_f32_slice(w, logits)?;
    }
    if let Some(ref df) = snap.dflash {
        write_u64_le(w, df.drafter_from_pos as u64)?;
        write_u16_slice(w, &df.drafter_ctx)?;
    }
    if flags & FLAG_KV_OFFLOAD != 0 {
        write_u32_le(w, snap.kv_tail_warmup.len().try_into()
            .map_err(|_| io::Error::other("KV tail warm-up count overflow"))?)?;
        for &(layer, block) in &snap.kv_tail_warmup {
            w.write_all(&layer.to_le_bytes())?;
            write_u32_le(w, block)?;
        }
    }
    if flags & FLAG_ARK_GDN != 0 {
        write_u32_le(
            w,
            snap.ark_gdn
                .len()
                .try_into()
                .map_err(|_| io::Error::other("Ark-GDN snapshot layer count overflow"))?,
        )?;
        for a in &snap.ark_gdn {
            write_blob(w, &a.fixed_state)?;
            write_u32_le(
                w,
                a.kv_lens
                    .len()
                    .try_into()
                    .map_err(|_| io::Error::other("Ark-GDN nh_kv overflow"))?,
            )?;
            for &kvl in &a.kv_lens {
                write_i32_le(w, kvl)?;
            }
            write_u32_le(
                w,
                a.used_blocks
                    .try_into()
                    .map_err(|_| io::Error::other("Ark-GDN used_blocks overflow"))?,
            )?;
            if a.block_table_used.len() != a.kv_lens.len() {
                return Err(io::Error::other("Ark-GDN block_table_used head count mismatch"));
            }
            for row in &a.block_table_used {
                write_u32_le(
                    w,
                    row.len()
                        .try_into()
                        .map_err(|_| io::Error::other("Ark-GDN block_table row overflow"))?,
                )?;
                for &phys in row {
                    write_i32_le(w, phys)?;
                }
            }
            write_blob(w, &a.global_k_used)?;
            write_blob(w, &a.global_v_used)?;
        }
    }
    if flags & FLAG_DDR5_KV != 0 {
        write_u32_le(
            w,
            snap.ddr5_cold_blocks
                .len()
                .try_into()
                .map_err(|_| io::Error::other("DDR5 KV layer count overflow"))?,
        )?;
        for layer_bytes in &snap.ddr5_cold_blocks {
            write_blob(w, layer_bytes)?;
        }
        if let Some(ref m) = snap.mtp {
            write_blob(w, &m.ddr5_cold_blocks)?;
        }
    }
    Ok(())
}

fn read_payload(r: &mut PayloadReader<'_>) -> io::Result<Qwen4DiskBody> {
    let flags = read_u8(r)?;
    if (flags & FLAG_KV_OFFLOAD) != 0 && (flags & FLAG_ARK_GDN) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Qwen4 snapshot combining KV offload and Ark-GDN flags",
        ));
    }
    if (flags & FLAG_DDR5_KV) != 0 && ((flags & FLAG_KV_OFFLOAD) != 0 || (flags & FLAG_ARK_GDN) != 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Qwen4 snapshot combining DDR5 KV with KV offload or Ark-GDN flags",
        ));
    }
    let has_logits = (flags & (1 << 0)) != 0;
    let has_mtp = (flags & (1 << 1)) != 0;
    let has_dflash = (flags & (1 << 2)) != 0;
    let rope_delta = read_i32_le(r)?;
    let h0 = read_i32_le(r)?;
    let h1 = read_i32_le(r)?;
    let ple_conv = read_blob(r, 4 * 1024 * 1024)?;
    let n_gdn = read_u32_le(r)? as usize;
    let n_attn = read_u32_le(r)? as usize;
    if n_gdn > 256 || n_attn > 256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid Qwen4 snapshot layer counts gdn={n_gdn} attn={n_attn}"),
        ));
    }
    let mut gdn_conv = Vec::with_capacity(n_gdn);
    for _ in 0..n_gdn {
        gdn_conv.push(read_blob(r, 16 * 1024 * 1024)?);
    }
    let mut gdn_recurrent = Vec::with_capacity(n_gdn);
    for _ in 0..n_gdn {
        gdn_recurrent.push(read_blob(r, 64 * 1024 * 1024)?);
    }
    let mut attn_kv = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        attn_kv.push(read_tiered_kv_snapshot(r)?);
    }
    let mut attn_index_raw = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        attn_index_raw.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
    }
    let mut attn_index_pooled = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        attn_index_pooled.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
    }
    let mtp = if has_mtp {
        let mtp_pos = usize::try_from(read_u64_le(r)?).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "MTP snapshot pos overflow")
        })?;
        let kv = read_tiered_kv_snapshot(r)?;
        let index_raw = read_blob(r, MAX_DISK_BLOB_BYTES)?;
        let index_pooled = read_blob(r, MAX_DISK_BLOB_BYTES)?;
        let last_stack = read_f32_vec(r, 1_048_576)?;
        Some(MtpPrefixSnapshot {
            kv,
            index_raw,
            index_pooled,
            mtp_pos,
            last_stack,
            ddr5_cold_blocks: Vec::new(),
        })
    } else {
        None
    };
    let last_logits = if has_logits {
        Some(read_f32_vec(r, 1_048_576)?)
    } else {
        None
    };
    let dflash = if has_dflash {
        let drafter_from_pos = usize::try_from(read_u64_le(r)?).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "DFlash drafter_from_pos overflow")
        })?;
        let drafter_ctx = read_u16_vec(r, MAX_DISK_BLOB_BYTES / 2)?;
        Some(DFlashPrefixSnapshot {
            drafter_ctx,
            drafter_from_pos,
        })
    } else {
        None
    };
    let kv_tail_warmup = if flags & FLAG_KV_OFFLOAD != 0 {
        let count = read_u32_le(r)? as usize;
        if count > (n_attn + usize::from(has_mtp)) * KV_TOP_K {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid KV tail warm-up count"));
        }
        let mut warmup = Vec::with_capacity(count);
        for _ in 0..count {
            let mut layer = [0; 2];
            r.read_exact(&mut layer)?;
            warmup.push((u16::from_le_bytes(layer), read_u32_le(r)?));
        }
        Some(warmup)
    } else {
        None
    };
    let ark_gdn = if flags & FLAG_ARK_GDN != 0 {
        let n_ark = read_u32_le(r)? as usize;
        if n_ark == 0 || n_ark > 256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid Qwen4 Ark-GDN layer count {n_ark}"),
            ));
        }
        let mut layers = Vec::with_capacity(n_ark);
        for _ in 0..n_ark {
            let fixed_state = read_blob(r, 64 * 1024 * 1024)?;
            let nh_kv = read_u32_le(r)? as usize;
            if nh_kv == 0 || nh_kv > 64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid Ark-GDN nh_kv {nh_kv}"),
                ));
            }
            let mut kv_lens = Vec::with_capacity(nh_kv);
            for _ in 0..nh_kv {
                kv_lens.push(read_i32_le(r)?);
            }
            let used_blocks = read_u32_le(r)? as usize;
            if used_blocks > 1_048_576 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid Ark-GDN used_blocks {used_blocks}"),
                ));
            }
            let mut block_table_used = Vec::with_capacity(nh_kv);
            for _ in 0..nh_kv {
                let n_blks = read_u32_le(r)? as usize;
                if n_blks > 1_048_576 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid Ark-GDN block_table len {n_blks}"),
                    ));
                }
                let mut row = Vec::with_capacity(n_blks.min(1024));
                for _ in 0..n_blks {
                    row.push(read_i32_le(r)?);
                }
                block_table_used.push(row);
            }
            let global_k_used = read_blob(r, MAX_DISK_BLOB_BYTES)?;
            let global_v_used = read_blob(r, MAX_DISK_BLOB_BYTES)?;
            layers.push(ArkGdnLayerSnapshot {
                fixed_state,
                kv_lens,
                used_blocks,
                block_table_used,
                global_k_used,
                global_v_used,
            });
        }
        layers
    } else {
        Vec::new()
    };
    let mut mtp = mtp;
    let ddr5_cold_blocks = if flags & FLAG_DDR5_KV != 0 {
        let n_ddr5 = read_u32_le(r)? as usize;
        if n_ddr5 > 256 || n_ddr5 != n_attn {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid Qwen4 DDR5 KV layer count {n_ddr5} (expected {n_attn})"),
            ));
        }
        let mut layers = Vec::with_capacity(n_ddr5);
        for _ in 0..n_ddr5 {
            layers.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
        }
        if let Some(ref mut m) = mtp {
            m.ddr5_cold_blocks = read_blob(r, MAX_DISK_BLOB_BYTES)?;
        }
        layers
    } else {
        Vec::new()
    };
    Ok(Qwen4DiskBody {
        rope_delta,
        history: [h0, h1],
        ple_conv,
        gdn_conv,
        gdn_recurrent,
        attn_kv,
        attn_index_raw,
        attn_index_pooled,
        ark_gdn,
        ddr5_cold_blocks,
        mtp,
        dflash,
        last_logits,
        kv_tail_warmup,
    })
}

/// Result of resolving the best reusable prefix before prefilling a prompt.
pub(super) struct PrefixHit {
    pub cached_len: usize,
    pub from_disk: bool,
    pub rope_delta: i32,
    pub last_logits: Option<Vec<f32>>,
    pub last_stack: Option<Vec<f32>>,
    pub dflash: Option<DFlashPrefixSnapshot>,
}

/// Manages live GPU prefix tracking, bounded host-RAM snapshots, and optional NVMe persistence.
pub(super) struct PrefixCache {
    slots: usize,
    snapshots: Vec<Qwen4PrefixSnapshot>,
    disk: Option<DiskPrefixStore>,
    pub live_tokens: Vec<i32>,
    pub live_vision: Vec<VisionSpanKey>,
    pub live_rope_delta: i32,
    pub live_logits: Option<Vec<f32>>,
    pub live_logits_tokens: Vec<i32>,
    pub live_last_stack: Option<Vec<f32>>,
    pub live_mtp_pos: Option<usize>,
    pub live_dflash: Option<DFlashPrefixSnapshot>,
    pub live_is_exact: bool,
}

impl PrefixCache {
    pub(super) fn new(slots: usize, disk: Option<DiskPrefixStore>) -> Self {
        Self {
            slots,
            snapshots: Vec::new(),
            disk,
            live_tokens: Vec::new(),
            live_vision: Vec::new(),
            live_rope_delta: 0,
            live_logits: None,
            live_logits_tokens: Vec::new(),
            live_last_stack: None,
            live_mtp_pos: None,
            live_dflash: None,
            live_is_exact: false,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        env_enabled() && (self.slots > 0 || self.disk.is_some())
    }

    pub(super) fn invalidate_live(&mut self) {
        self.live_tokens.clear();
        self.live_vision.clear();
        self.live_rope_delta = 0;
        self.live_logits = None;
        self.live_logits_tokens.clear();
        self.live_last_stack = None;
        self.live_mtp_pos = None;
        self.live_dflash = None;
        self.live_is_exact = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_live_after_prefill(
        &mut self,
        tokens: &[i32],
        vision_spans: &[VisionSpanKey],
        rope_delta: i32,
        last_logits: Option<Vec<f32>>,
        last_stack: Option<Vec<f32>>,
        mtp_pos: Option<usize>,
        dflash: Option<DFlashPrefixSnapshot>,
    ) {
        self.live_tokens = tokens.to_vec();
        self.live_vision = vision_spans.to_vec();
        self.live_rope_delta = rope_delta;
        self.live_logits_tokens = if last_logits.is_some() {
            tokens.to_vec()
        } else {
            Vec::new()
        };
        self.live_logits = last_logits;
        self.live_last_stack = last_stack;
        self.live_mtp_pos = mtp_pos;
        self.live_dflash = dflash;
        self.live_is_exact = true;
    }

    pub(super) fn push_live_token(&mut self, token: i32) {
        if self.live_is_exact {
            self.live_tokens.push(token);
            self.live_logits = None;
            self.live_logits_tokens.clear();
            self.live_last_stack = None;
            self.live_mtp_pos = None;
            self.live_dflash = None;
        }
    }

    fn persist_to_disk(
        &mut self,
        snap: &Qwen4PrefixSnapshot,
        has_tiered_kv: bool,
        mut pool: Option<&mut GlobalSparseKvPool>,
    ) {
        let Some(ref mut disk) = self.disk else {
            return;
        };
        if snap.tokens.len() < MIN_DISK_PREFIX_TOKENS {
            return;
        }
        let meta = DiskPrefixMeta {
            tokens: &snap.tokens,
            vision_spans: &snap.vision_spans,
            pos: snap.tokens.len(),
            has_logits: snap.last_logits.is_some(),
            has_drafter: snap.mtp.is_some() || snap.dflash.is_some(),
            has_tiered_kv,
        };
        if let Err(e) = disk.save_stream(&meta, |w| {
            write_payload(w, snap)?;
            if let Some(id) = &snap.kv_offload_session {
                pool.as_deref_mut().ok_or_else(|| io::Error::other("paged prefix has no KV pool"))?
                    .export_session_blocks(**id, w)?;
            }
            Ok(())
        }) {
            eprintln!("[prefix-disk] warning: failed to persist Qwen4Exp snapshot: {e}");
        }
    }

    fn push_ram(&mut self, mut snap: Qwen4PrefixSnapshot) {
        if self.slots == 0 {
            return;
        }
        if let Some(existing) = self
            .snapshots
            .iter_mut()
            .find(|s| s.tokens == snap.tokens && s.vision_spans == snap.vision_spans)
        {
            // A paged MTP snapshot needs its own cold pages and warm-up set.
            if existing.mtp.is_some() && snap.mtp.is_none()
                && (existing.kv_offload_session.is_some() || snap.kv_offload_session.is_some())
            {
                if existing.dflash.is_none() { existing.dflash = snap.dflash; }
                if existing.last_logits.is_none() { existing.last_logits = snap.last_logits; }
                return;
            }
            if (existing.mtp.is_none() && snap.mtp.is_some())
                || (existing.dflash.is_none() && snap.dflash.is_some())
            {
                if snap.last_logits.is_none() {
                    snap.last_logits = existing.last_logits.take();
                }
                if snap.mtp.is_none() {
                    snap.mtp = existing.mtp.take();
                }
                if snap.dflash.is_none() {
                    snap.dflash = existing.dflash.take();
                }
                *existing = snap;
            } else if existing.last_logits.is_none() && snap.last_logits.is_some() {
                existing.last_logits = snap.last_logits;
            }
            return;
        }
        if self.snapshots.len() >= self.slots {
            // Keep snapshot[0] when it is a shorter shared system prefix.
            let evict = if self.snapshots.len() > 1
                && self.snapshots[0].tokens.len() < self.snapshots[1].tokens.len()
            {
                1
            } else {
                0
            };
            self.snapshots.remove(evict);
        }
        self.snapshots.push(snap);
    }

    /// Capture live GPU state into RAM and/or NVMe disk at the current `state.position`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn save_current(
        &mut self,
        model: &Qwen4ExpModel,
        state: &Qwen4ExpState,
        tokens: &[i32],
        vision_spans: &[VisionSpanKey],
        rope_delta: i32,
        last_logits: Option<Vec<f32>>,
        last_stack: Option<Vec<f32>>,
        mtp_pos: Option<usize>,
        dflash: Option<DFlashPrefixSnapshot>,
    ) -> Result<()> {
        if !self.enabled()
            || !self.live_is_exact
            || state.position == 0
            || tokens.len() != state.position
            || state.position >= state.max_ctx
        {
            return Ok(());
        }
        let has_tiered_kv = state.first_kv().is_some_and(|kv| kv.has_eviction());
        let want_mtp = mtp_pos.is_some() && model.mtp.is_some() && last_stack.is_some();
        let want_dflash = dflash.is_some();
        if let Some(idx) = self.snapshots.iter().position(|s| {
            s.tokens == tokens
                && s.vision_spans == vision_spans
                && (s.mtp.is_some() || !want_mtp)
                && (s.dflash.is_some() || !want_dflash)
        }) {
            if self.snapshots[idx].last_logits.is_none() && last_logits.is_some() {
                self.snapshots[idx].last_logits = last_logits;
            }
            let clone_for_disk = if self.disk.is_some() && tokens.len() >= MIN_DISK_PREFIX_TOKENS {
                Some(self.snapshots[idx].clone())
            } else {
                None
            };
            if let Some(ref s) = clone_for_disk {
                let mut pool = model.dev.kv_pool.as_ref().map(|p| p.borrow_mut());
                self.persist_to_disk(s, has_tiered_kv, pool.as_deref_mut());
            }
            return Ok(());
        }
        if self.slots == 0 && tokens.len() < MIN_DISK_PREFIX_TOKENS {
            return Ok(());
        }

        let snap = capture_snapshot(
            &model.dev.s,
            model,
            state,
            tokens,
            vision_spans,
            rope_delta,
            last_logits,
            if want_mtp { last_stack } else { None },
            if want_mtp { mtp_pos } else { None },
            dflash,
        )?;
        {
            let mut pool = model.dev.kv_pool.as_ref().map(|p| p.borrow_mut());
            self.persist_to_disk(&snap, has_tiered_kv, pool.as_deref_mut());
        }
        self.push_ram(snap);
        model.dev.reap_kv_sessions()
    }

    /// Find and restore the longest valid prefix matching `prompt` (Live > RAM > Disk).
    /// When `cached_len == 0`, the caller must reset state before prefilling from position 0.
    pub(super) fn prepare_prefix(
        &mut self,
        model: &mut Qwen4ExpModel,
        state: &mut Qwen4ExpState,
        prompt: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
        need: DrafterNeed,
    ) -> Result<PrefixHit> {
        state.clear_prefill_tail(model);
        if let Some(ddr5) = &model.dev.ddr5_kv {
            let p = ddr5.borrow();
            if p.check_fault().is_err() {
                // Live GPU/DDR5 state may be poisoned by the faulted step; drop live eligibility
                // before clearing the fault so clean RAM/disk snapshots restore safely.
                self.invalidate_live();
                p.recover_from_fault(&model.dev.s)?;
            }
        }
        if !self.enabled() || prompt.is_empty() {
            return Ok(PrefixHit {
                cached_len: 0,
                from_disk: false,
                rope_delta: 0,
                last_logits: None,
                last_stack: None,
                dflash: None,
            });
        }
        let d = model.dev.dims.d;
        let need_mtp = matches!(need, DrafterNeed::Mtp);
        let need_drafter = !matches!(need, DrafterNeed::None);
        let req_vision: Vec<VisionSpanKey> =
            vision_spans.iter().map(VisionSpanKey::from_span).collect();
        let expected_mtp_pos = |n: usize| n.saturating_sub(1) + mtp::position_shift();
        let dflash_valid = |df: &DFlashPrefixSnapshot, n: usize, cap: usize| -> bool {
            if df.drafter_ctx.len() % d != 0 {
                return false;
            }
            let rows = df.drafter_ctx.len() / d;
            let req_rows = n.min(cap.max(1));
            rows >= req_rows && df.drafter_from_pos.checked_add(rows) == Some(n)
        };

        let mut best_cached = 0usize;
        let mut best_ram: Option<usize> = None;
        let mut live_exact = false;

        if self.slots > 0
            && self.live_is_exact
            && !self.live_tokens.is_empty()
            && self.live_tokens.len() <= prompt.len()
            && self.live_tokens.len() == state.position
            && prompt.starts_with(&self.live_tokens)
            && vision_prefix_keys_compatible(
                self.live_tokens.len(),
                &self.live_vision,
                &req_vision,
            )
        {
            let n = self.live_tokens.len();
            let dr_ok = match need {
                DrafterNeed::None => true,
                DrafterNeed::Mtp => {
                    self.live_last_stack.is_some()
                        && self.live_mtp_pos == Some(expected_mtp_pos(n))
                }
                DrafterNeed::DFlash(cap) => self
                    .live_dflash
                    .as_ref()
                    .is_some_and(|df| dflash_valid(df, n, cap)),
            };
            let logits_ok = n < prompt.len()
                || (self.live_logits.is_some() && self.live_logits_tokens == prompt);
            if dr_ok && logits_ok {
                best_cached = n;
                live_exact = true;
            }
        }

        for (idx, snap) in self.snapshots.iter().enumerate() {
            let n = snap.tokens.len();
            let dr_ok = match need {
                DrafterNeed::None => true,
                DrafterNeed::Mtp => snap
                    .mtp
                    .as_ref()
                    .is_some_and(|m| m.mtp_pos == expected_mtp_pos(n)),
                DrafterNeed::DFlash(cap) => snap
                    .dflash
                    .as_ref()
                    .is_some_and(|df| dflash_valid(df, n, cap)),
            };
            let usable = n < prompt.len() || (n == prompt.len() && snap.last_logits.is_some());
            if dr_ok
                && usable
                && n > best_cached
                && prompt.starts_with(&snap.tokens)
                && vision_prefix_keys_compatible(n, &snap.vision_spans, &req_vision)
            {
                best_cached = n;
                best_ram = Some(idx);
                live_exact = false;
            }
        }

        let disk_best = self.disk.as_ref().and_then(|d| {
            d.find_best_keys_filtered(
                prompt,
                &req_vision,
                state.max_ctx.saturating_sub(1),
                true,
                need_drafter,
            )
        });
        let disk_len = disk_best.map_or(0, |(_, n)| n);

        if disk_len > best_cached {
            let (d_idx, _) = disk_best.unwrap();
            let mut imported = None;
            let loaded = self.disk.as_mut().unwrap().load_stream(d_idx, |r| {
                let body = read_payload(r)?;
                if let Some(warmup) = &body.kv_tail_warmup {
                    let dev = &model.dev;
                    let owner = dev.new_kv_session()
                        .ok_or_else(|| io::Error::other("paged prefix has no KV pool"))?;
                    let id = *owner;
                    // Keep ownership outside the reader until after its checksum passes.
                    imported = Some(owner);
                    let cold_end_blocks: Vec<_> = body.attn_kv.iter().chain(body.mtp.iter().map(|m| &m.kv))
                        .map(|kv| kv.cold_end / KV_BLOCK_TOKENS).collect();
                    let first_kv = state.first_kv().or_else(|| match model.mtp.as_ref()?.state_ref()? {
                        MixerState::Attn { kv, .. } => Some(kv),
                        _ => None,
                    }).ok_or_else(|| io::Error::other("paged prefix has no attention layer"))?;
                    let start = first_kv.cfg.n_sink / KV_BLOCK_TOKENS;
                    if warmup.iter().any(|&(l, b)| (b as usize) < start
                        || cold_end_blocks.get(l as usize).is_none_or(|&end| b as usize >= end))
                    {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid KV tail warm-up block"));
                    }
                    let mut pool = dev.kv_pool.as_ref().unwrap().borrow_mut();
                    pool.import_session_blocks_with_warmup(&dev.s, id, r, warmup)
                        .and_then(|_| pool.validate_session_blocks(id, start, &cold_end_blocks))
                        .map_err(|e| io::Error::other(e.to_string()))?;
                }
                Ok(body)
            });
            match loaded {
                Ok((meta, body)) => {
                    let snap = Qwen4PrefixSnapshot {
                        tokens: meta.tokens,
                        vision_spans: meta.vision_spans,
                        rope_delta: body.rope_delta,
                        history: body.history,
                        ple_conv: body.ple_conv,
                        gdn_conv: body.gdn_conv,
                        gdn_recurrent: body.gdn_recurrent,
                        attn_kv: body.attn_kv,
                        attn_index_raw: body.attn_index_raw,
                        attn_index_pooled: body.attn_index_pooled,
                        ark_gdn: body.ark_gdn,
                        ddr5_cold_blocks: body.ddr5_cold_blocks,
                        mtp: body.mtp,
                        dflash: body.dflash,
                        last_logits: body.last_logits,
                        kv_offload_session: imported.take(),
                        kv_tail_warmup: body.kv_tail_warmup.unwrap_or_default(),
                    };
                    let n = snap.tokens.len();
                    let dr_ok = match need {
                        DrafterNeed::None => true,
                        DrafterNeed::Mtp => snap
                            .mtp
                            .as_ref()
                            .is_some_and(|m| m.mtp_pos == expected_mtp_pos(n)),
                        DrafterNeed::DFlash(cap) => snap
                            .dflash
                            .as_ref()
                            .is_some_and(|df| dflash_valid(df, n, cap)),
                    };
                    let usable = n < prompt.len() || (n == prompt.len() && snap.last_logits.is_some());
                    if dr_ok && usable {
                        if let Err(e) = validate_snapshot(model, state, need, &snap) {
                            eprintln!(
                                "[prefix-disk] warning: ignoring invalid Qwen4Exp snapshot: {e}"
                            );
                            if let Some(d) = self.disk.as_mut() {
                                d.drop_entry(d_idx);
                            }
                        } else {
                            // Clear live eligibility before the first GPU write so a mid-copy CUDA
                            // error can never leave stale live state marked valid.
                            self.invalidate_live();
                            restore_kv_session(&model.dev, state, &snap, self.slots > 0)?;
                            copy_snapshot_to_device(model, state, need_mtp, &snap)?;
                            let cached_len = snap.tokens.len();
                            let rope_delta = snap.rope_delta;
                            let last_logits = snap.last_logits.clone();
                            let (last_stack, mtp_pos) = if need_mtp {
                                (
                                    snap.mtp.as_ref().map(|m| m.last_stack.clone()),
                                    snap.mtp.as_ref().map(|m| m.mtp_pos),
                                )
                            } else {
                                (None, None)
                            };
                            let df_snap = if matches!(need, DrafterNeed::DFlash(_)) {
                                snap.dflash.clone()
                            } else {
                                None
                            };
                            self.record_live_after_prefill(
                                &snap.tokens,
                                &snap.vision_spans,
                                rope_delta,
                                last_logits.clone(),
                                last_stack.clone(),
                                mtp_pos,
                                df_snap.clone(),
                            );
                            self.push_ram(snap);
                            model.dev.reap_kv_sessions()?;
                            return Ok(PrefixHit {
                                cached_len,
                                from_disk: true,
                                rope_delta,
                                last_logits: if cached_len == prompt.len() {
                                    last_logits
                                } else {
                                    None
                                },
                                last_stack,
                                dflash: df_snap,
                            });
                        }
                    } else if let Some(d) = self.disk.as_mut() {
                        // Incompatible entry (e.g. missing logits for exact match or drafter); skip cleanly.
                        if snap.tokens.len() == prompt.len() && snap.last_logits.is_none() {
                            d.set_entry_has_logits(d_idx, false);
                        }
                        if !dr_ok {
                            d.set_entry_has_drafter(d_idx, false);
                        }
                    }
                }
                Err(e) => {
                    // `DiskPrefixStore::load_stream` already dropped `d_idx` on error.
                    eprintln!("[prefix-disk] warning: failed loading Qwen4Exp snapshot: {e}");
                }
            }
            drop(imported);
            model.dev.reap_kv_sessions()?;
        }

        if live_exact && best_cached > 0 {
            model.dev.warmup_kv_session(state)?;
            state.rope_delta = self.live_rope_delta;
            model.dev.rope_delta.set(self.live_rope_delta);
            return Ok(PrefixHit {
                cached_len: best_cached,
                from_disk: false,
                rope_delta: self.live_rope_delta,
                last_logits: if best_cached == prompt.len() {
                    self.live_logits.clone()
                } else {
                    None
                },
                last_stack: if need_mtp {
                    self.live_last_stack.clone()
                } else {
                    None
                },
                dflash: if matches!(need, DrafterNeed::DFlash(_)) {
                    self.live_dflash.clone()
                } else {
                    None
                },
            });
        }

        if let Some(idx) = best_ram {
            let snap = self.snapshots[idx].clone();
            validate_snapshot(model, state, need, &snap)?;
            self.invalidate_live();
            restore_kv_session(&model.dev, state, &snap, true)?;
            copy_snapshot_to_device(model, state, need_mtp, &snap)?;
            let cached_len = snap.tokens.len();
            let rope_delta = snap.rope_delta;
            let last_logits = snap.last_logits.clone();
            let (last_stack, mtp_pos) = if need_mtp {
                (
                    snap.mtp.as_ref().map(|m| m.last_stack.clone()),
                    snap.mtp.as_ref().map(|m| m.mtp_pos),
                )
            } else {
                (None, None)
            };
            let df_snap = if matches!(need, DrafterNeed::DFlash(_)) {
                snap.dflash.clone()
            } else {
                None
            };
            self.record_live_after_prefill(
                &snap.tokens,
                &snap.vision_spans,
                rope_delta,
                last_logits.clone(),
                last_stack.clone(),
                mtp_pos,
                df_snap.clone(),
            );
            return Ok(PrefixHit {
                cached_len,
                from_disk: false,
                rope_delta,
                last_logits: if cached_len == prompt.len() {
                    last_logits
                } else {
                    None
                },
                last_stack,
                dflash: df_snap,
            });
        }

        Ok(PrefixHit {
            cached_len: 0,
            from_disk: false,
            rope_delta: 0,
            last_logits: None,
            last_stack: None,
            dflash: None,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_snapshot(
    stream: &Stream,
    model: &Qwen4ExpModel,
    state: &Qwen4ExpState,
    tokens: &[i32],
    vision_spans: &[VisionSpanKey],
    rope_delta: i32,
    last_logits: Option<Vec<f32>>,
    last_stack: Option<Vec<f32>>,
    mtp_pos: Option<usize>,
    dflash: Option<DFlashPrefixSnapshot>,
) -> Result<Qwen4PrefixSnapshot> {
    let pos = state.position;
    let mut ple_conv = vec![0u8; state.ple_conv.len()];
    let mut gdn_conv = Vec::new();
    let mut gdn_recurrent = Vec::new();
    let mut attn_kv = Vec::new();
    let mut attn_index_raw = Vec::new();
    let mut attn_index_pooled = Vec::new();
    let mut ark_gdn = Vec::new();
    let mut ddr5_cold_blocks = Vec::new();
    let mut mtp_snap = None;

    let copy_res: Result<()> = (|| {
        unsafe {
            stream.dtoh_async(ple_conv.as_mut_ptr(), state.ple_conv.ptr(), ple_conv.len())?;
        }
        for mixer in &state.mixers {
            match mixer {
                MixerState::Gdn { conv, recurrent } => {
                    gdn_conv.push(vec![0u8; conv.len()]);
                    gdn_recurrent.push(vec![0u8; recurrent.len()]);
                    let cb = gdn_conv.last_mut().unwrap();
                    let rb = gdn_recurrent.last_mut().unwrap();
                    unsafe {
                        stream.dtoh_async(cb.as_mut_ptr(), conv.ptr(), cb.len())?;
                        stream.dtoh_async(rb.as_mut_ptr(), recurrent.ptr(), rb.len())?;
                    }
                }
                MixerState::Attn { kv, index, ddr5_layer } => {
                    attn_kv.push(if kv.is_paged() {
                        kv.snapshot_hot_sink(stream, pos)?
                    } else {
                        kv.snapshot(stream, pos)?
                    });
                    if let Some(layer) = *ddr5_layer {
                        let cold_lo = kv.cfg.n_sink / KV_BLOCK_TOKENS;
                        let cold_hi = kv.cold_end() / KV_BLOCK_TOKENS;
                        let n_blks = cold_hi.saturating_sub(cold_lo);
                        let bytes = model
                            .dev
                            .ddr5_kv
                            .as_ref()
                            .expect("DDR5 KV pool")
                            .borrow()
                            .export_layer_blocks(layer as usize, cold_lo, n_blks)?;
                        ddr5_cold_blocks.push(bytes);
                    }
                    if let Some(planes) = index {
                        let raw_bytes = pos * INDEX_ROW_BYTES;
                        let pooled_bytes = (pos / 4) * INDEX_ROW_BYTES;
                        let mut raw = vec![0u8; raw_bytes];
                        let mut pooled = vec![0u8; pooled_bytes];
                        if raw_bytes > 0 {
                            unsafe {
                                stream.dtoh_async(raw.as_mut_ptr(), planes.raw.ptr(), raw_bytes)?;
                            }
                        }
                        if pooled_bytes > 0 {
                            unsafe {
                                stream.dtoh_async(
                                    pooled.as_mut_ptr(),
                                    planes.pooled.ptr(),
                                    pooled_bytes,
                                )?;
                            }
                        }
                        attn_index_raw.push(raw);
                        attn_index_pooled.push(pooled);
                    } else {
                        attn_index_raw.push(Vec::new());
                        attn_index_pooled.push(Vec::new());
                    }
                }
                MixerState::ArkGdn { state: ark_st, .. } => {
                    ark_gdn.push(ark_st.snapshot_to_host(stream)?);
                }
            }
        }
        if let (Some(m), Some(m_pos), Some(stack)) = (&model.mtp, mtp_pos, last_stack) {
            if let Some(MixerState::Attn { kv, index, ddr5_layer }) = m.state_ref() {
                let kv_snap = if kv.is_paged() {
                    kv.snapshot_hot_sink(stream, m_pos)?
                } else {
                    kv.snapshot(stream, m_pos)?
                };
                let mtp_ddr5_cold = if let Some(layer) = *ddr5_layer {
                    let cold_lo = kv.cfg.n_sink / KV_BLOCK_TOKENS;
                    let cold_hi = kv.cold_end() / KV_BLOCK_TOKENS;
                    let n_blks = cold_hi.saturating_sub(cold_lo);
                    model
                        .dev
                        .ddr5_kv
                        .as_ref()
                        .expect("DDR5 KV pool")
                        .borrow()
                        .export_layer_blocks(layer as usize, cold_lo, n_blks)?
                } else {
                    Vec::new()
                };
                let (index_raw, index_pooled) = if let Some(planes) = index {
                    let raw_bytes = m_pos * INDEX_ROW_BYTES;
                    let pooled_bytes = (m_pos / 4) * INDEX_ROW_BYTES;
                    let mut raw = vec![0u8; raw_bytes];
                    let mut pooled = vec![0u8; pooled_bytes];
                    if raw_bytes > 0 {
                        unsafe {
                            stream.dtoh_async(raw.as_mut_ptr(), planes.raw.ptr(), raw_bytes)?;
                        }
                    }
                    if pooled_bytes > 0 {
                        unsafe {
                            stream.dtoh_async(
                                pooled.as_mut_ptr(),
                                planes.pooled.ptr(),
                                pooled_bytes,
                            )?;
                        }
                    }
                    (raw, pooled)
                } else {
                    (Vec::new(), Vec::new())
                };
                mtp_snap = Some(MtpPrefixSnapshot {
                    kv: kv_snap,
                    index_raw,
                    index_pooled,
                    mtp_pos: m_pos,
                    last_stack: stack,
                    ddr5_cold_blocks: mtp_ddr5_cold,
                });
            }
        }
        Ok(())
    })();
    let sync_res = stream.synchronize();
    copy_res?;
    sync_res?;

    let layers = attn_kv.len() + usize::from(mtp_snap.is_some());
    let kv_offload_session = state.kv_session.as_ref().map(|owner| fork_kv_session(&model.dev, **owner, layers))
        .transpose()?;
    Ok(Qwen4PrefixSnapshot {
        tokens: tokens.to_vec(),
        vision_spans: vision_spans.to_vec(),
        rope_delta,
        history: state.history,
        ple_conv,
        gdn_conv,
        gdn_recurrent,
        attn_kv,
        attn_index_raw,
        attn_index_pooled,
        ark_gdn,
        ddr5_cold_blocks,
        mtp: mtp_snap,
        dflash,
        last_logits,
        kv_offload_session,
        kv_tail_warmup: state.last_tail_warmup.iter().copied()
            .filter(|&(layer, _)| (layer as usize) < layers)
            .take(layers * KV_TOP_K)
            .collect(),
    })
}

fn fork_kv_session(dev: &Device, source: u64, layers: usize) -> Result<Arc<u64>> {
    let id = dev.kv_pool.as_ref().ok_or("paged prefix has no KV pool")?
        .borrow_mut().fork_session_layers(source, layers)?;
    Ok(dev.own_kv_session(id))
}

fn restore_kv_session(
    dev: &Device,
    state: &mut Qwen4ExpState,
    snap: &Qwen4PrefixSnapshot,
    fork: bool,
) -> Result<()> {
    if let Some(source) = &snap.kv_offload_session {
        let owner = if fork {
            fork_kv_session(dev, **source, snap.attn_kv.len() + usize::from(snap.mtp.is_some()))?
        } else {
            Arc::clone(source)
        };
        dev.kv_pool.as_ref().unwrap().borrow_mut()
            .activate_session_with_warmup(&dev.s, *owner, &snap.kv_tail_warmup)?;
        state.kv_session = Some(owner);
        state.last_tail_warmup.clone_from(&snap.kv_tail_warmup);
        dev.reap_kv_sessions()?;
    }
    Ok(())
}

fn validate_snapshot(
    model: &Qwen4ExpModel,
    state: &Qwen4ExpState,
    need: DrafterNeed,
    snap: &Qwen4PrefixSnapshot,
) -> std::result::Result<(), String> {
    if snap.kv_offload_session.is_some() != state.kv_session.is_some() {
        return Err("prefix snapshot uses a different KV backing mode".into());
    }
    let expect_ddr5 = model.dev.ddr5_kv.is_some();
    if expect_ddr5 != !snap.ddr5_cold_blocks.is_empty() {
        return Err("prefix snapshot uses a different DDR5 KV backing mode".into());
    }
    let pos = snap.tokens.len();
    if pos == 0 || pos >= state.max_ctx {
        return Err(format!(
            "invalid Qwen4Exp snapshot len {pos} for max_ctx {}",
            state.max_ctx
        ));
    }
    validate_vision_span_keys(pos, &snap.vision_spans)?;
    if snap.ple_conv.len() != state.ple_conv.len() {
        return Err(format!(
            "Qwen4Exp ple_conv len {} != {}",
            snap.ple_conv.len(),
            state.ple_conv.len()
        ));
    }
    let mut gdn_i = 0usize;
    let mut attn_i = 0usize;
    let mut ark_i = 0usize;
    let max_ark_evicted = model
        .dev
        .ark_gdn
        .as_deref()
        .map(|ark| pos.saturating_sub(ark.params.sink_tokens + ark.params.local_window))
        .unwrap_or(pos);
    for mixer in &state.mixers {
        match mixer {
            MixerState::Gdn { conv, recurrent } => {
                if gdn_i >= snap.gdn_conv.len() || gdn_i >= snap.gdn_recurrent.len() {
                    return Err("Qwen4Exp GDN layer count mismatch".to_owned());
                }
                if snap.gdn_conv[gdn_i].len() != conv.len()
                    || snap.gdn_recurrent[gdn_i].len() != recurrent.len()
                {
                    return Err(format!("Qwen4Exp GDN[{gdn_i}] buffer size mismatch"));
                }
                gdn_i += 1;
            }
            MixerState::Attn { kv, index, ddr5_layer } => {
                if attn_i >= snap.attn_kv.len()
                    || attn_i >= snap.attn_index_raw.len()
                    || attn_i >= snap.attn_index_pooled.len()
                {
                    return Err("Qwen4Exp Attn layer count mismatch".to_owned());
                }
                if snap.attn_kv[attn_i].cold_end != snap.attn_kv[0].cold_end {
                    return Err("Qwen4Exp trunk KV frontiers differ".to_owned());
                }
                kv.validate_snapshot(&snap.attn_kv[attn_i], pos)
                    .map_err(|e| format!("Qwen4Exp KV[{attn_i}] invalid: {e}"))?;
                if ddr5_layer.is_some() {
                    if attn_i >= snap.ddr5_cold_blocks.len() {
                        return Err("Qwen4Exp DDR5 KV layer count mismatch".to_owned());
                    }
                    let ce = snap.attn_kv[attn_i].cold_end;
                    if ce % KV_BLOCK_TOKENS != 0 || (ce != 0 && ce < kv.cfg.n_sink) {
                        return Err(format!("Qwen4Exp DDR5 KV[{attn_i}] invalid cold_end {ce}"));
                    }
                    let want_ddr5 = (ce.saturating_sub(kv.cfg.n_sink) / KV_BLOCK_TOKENS) * KV_BLOCK_BYTES;
                    if snap.ddr5_cold_blocks[attn_i].len() != want_ddr5 {
                        return Err(format!(
                            "Qwen4Exp DDR5 KV[{attn_i}] bytes {} != expected {want_ddr5}",
                            snap.ddr5_cold_blocks[attn_i].len()
                        ));
                    }
                }
                let (want_raw, want_pooled) = if index.is_some() {
                    (pos * INDEX_ROW_BYTES, (pos / 4) * INDEX_ROW_BYTES)
                } else {
                    (0, 0)
                };
                if snap.attn_index_raw[attn_i].len() != want_raw
                    || snap.attn_index_pooled[attn_i].len() != want_pooled
                {
                    return Err(format!("Qwen4Exp index[{attn_i}] byte length mismatch"));
                }
                attn_i += 1;
            }
            MixerState::ArkGdn { state: ark_st, .. } => {
                if ark_i >= snap.ark_gdn.len() {
                    return Err("Qwen4Exp Ark-GDN layer count mismatch".to_owned());
                }
                let a = &snap.ark_gdn[ark_i];
                ark_st
                    .validate_snapshot(a)
                    .map_err(|e| format!("Qwen4Exp Ark-GDN[{ark_i}] invalid: {e}"))?;
                if a.kv_lens.iter().any(|&kvl| (kvl as usize) > max_ark_evicted) {
                    return Err(format!(
                        "Qwen4Exp Ark-GDN[{ark_i}] kv_lens {:?} exceeds max_evicted {max_ark_evicted} at pos {pos}",
                        a.kv_lens
                    ));
                }
                ark_i += 1;
            }
        }
    }
    if gdn_i != snap.gdn_conv.len()
        || gdn_i != snap.gdn_recurrent.len()
        || attn_i != snap.attn_kv.len()
        || attn_i != snap.attn_index_raw.len()
        || attn_i != snap.attn_index_pooled.len()
        || (expect_ddr5 && attn_i != snap.ddr5_cold_blocks.len())
        || ark_i != snap.ark_gdn.len()
    {
        return Err("Qwen4Exp snapshot has extra layers".to_owned());
    }
    match need {
        DrafterNeed::None => {}
        DrafterNeed::Mtp => {
            let Some(ref ms) = snap.mtp else {
                return Err("Qwen4Exp snapshot lacks MTP state".to_owned());
            };
            let Some(ref m) = model.mtp else {
                return Err("MTP head not loaded".to_owned());
            };
            let hd = model.dev.dims.hd;
            if ms.last_stack.len() != hd {
                return Err(format!("MTP last_stack len {} != {hd}", ms.last_stack.len()));
            }
            let expected_mtp = pos.saturating_sub(1) + mtp::position_shift();
            if ms.mtp_pos != expected_mtp {
                return Err(format!(
                    "MTP mtp_pos {} != expected {expected_mtp}",
                    ms.mtp_pos
                ));
            }
            let Some(MixerState::Attn { kv, index, ddr5_layer }) = m.state_ref() else {
                return Err("MTP head missing attention state".to_owned());
            };
            kv.validate_snapshot(&ms.kv, ms.mtp_pos)
                .map_err(|e| format!("MTP KV invalid: {e}"))?;
            if ddr5_layer.is_some() {
                let ce = ms.kv.cold_end;
                if ce % KV_BLOCK_TOKENS != 0 || (ce != 0 && ce < kv.cfg.n_sink) {
                    return Err(format!("MTP DDR5 KV invalid cold_end {ce}"));
                }
                let want_ddr5 = (ce.saturating_sub(kv.cfg.n_sink) / KV_BLOCK_TOKENS) * KV_BLOCK_BYTES;
                if ms.ddr5_cold_blocks.len() != want_ddr5 {
                    return Err(format!(
                        "MTP DDR5 KV bytes {} != expected {want_ddr5}",
                        ms.ddr5_cold_blocks.len()
                    ));
                }
            } else if !ms.ddr5_cold_blocks.is_empty() {
                return Err("MTP snapshot has unexpected DDR5 KV bytes".to_owned());
            }
            let (want_raw, want_pooled) = if index.is_some() {
                (
                    ms.mtp_pos * INDEX_ROW_BYTES,
                    (ms.mtp_pos / 4) * INDEX_ROW_BYTES,
                )
            } else {
                (0, 0)
            };
            if ms.index_raw.len() != want_raw || ms.index_pooled.len() != want_pooled {
                return Err("MTP index plane byte length mismatch".to_owned());
            }
        }
        DrafterNeed::DFlash(cap) => {
            let Some(ref df) = snap.dflash else {
                return Err("Qwen4Exp snapshot lacks DFlash state".to_owned());
            };
            let d = model.dev.dims.d;
            if df.drafter_ctx.len() % d != 0 {
                return Err(format!(
                    "DFlash drafter_ctx len {} not divisible by d={d}",
                    df.drafter_ctx.len()
                ));
            }
            let rows = df.drafter_ctx.len() / d;
            let req_rows = pos.min(cap.max(1));
            if rows < req_rows {
                return Err(format!(
                    "DFlash drafter_ctx rows {rows} < required {req_rows} (pos={pos}, cap={cap})"
                ));
            }
            if df.drafter_from_pos.checked_add(rows) != Some(pos) {
                return Err(format!(
                    "DFlash drafter_ctx span {}..+{} != pos {pos}",
                    df.drafter_from_pos, rows
                ));
            }
        }
    }
    if let Some(ref logits) = snap.last_logits {
        if logits.len() != VOCAB {
            return Err(format!(
                "Qwen4Exp snapshot logits len {} != {VOCAB}",
                logits.len()
            ));
        }
    }
    Ok(())
}

fn copy_snapshot_to_device(
    model: &mut Qwen4ExpModel,
    state: &mut Qwen4ExpState,
    need_mtp: bool,
    snap: &Qwen4PrefixSnapshot,
) -> Result<()> {
    let pos = snap.tokens.len();
    if state.mixers.iter().any(|m| matches!(m, MixerState::ArkGdn { .. })) {
        // Force the next forward/decode step to re-verify Ark-GDN global KV pool headroom.
        state.ark_pool_safe_steps = 0;
    }
    let ctx = &model.dev.ctx;
    let stream = &model.dev.s;
    if model.dev.ddr5_kv.is_some() {
        // Ensure no prior async GPU decode graph is still reading the DDR5 arena before overwrite.
        stream.synchronize()?;
    }
    let ddr5_kv = model.dev.ddr5_kv.as_ref();
    let mixers = &mut state.mixers;
    let ark_pool_gen = &mut state.ark_pool_gen;
    let copy_res: Result<()> = (|| {
        unsafe {
            stream.htod_async(
                state.ple_conv.ptr(),
                snap.ple_conv.as_ptr(),
                snap.ple_conv.len(),
            )?;
        }
        let mut gdn_i = 0usize;
        let mut attn_i = 0usize;
        let mut ark_i = 0usize;
        for mixer in mixers.iter_mut() {
            match mixer {
                MixerState::Gdn { conv, recurrent } => {
                    unsafe {
                        stream.htod_async(
                            conv.ptr(),
                            snap.gdn_conv[gdn_i].as_ptr(),
                            snap.gdn_conv[gdn_i].len(),
                        )?;
                        stream.htod_async(
                            recurrent.ptr(),
                            snap.gdn_recurrent[gdn_i].as_ptr(),
                            snap.gdn_recurrent[gdn_i].len(),
                        )?;
                    }
                    gdn_i += 1;
                }
                MixerState::Attn { kv, index, ddr5_layer } => {
                    if kv.is_paged() {
                        kv.restore_hot_sink(stream, &snap.attn_kv[attn_i], pos)?;
                    } else {
                        kv.restore(stream, &snap.attn_kv[attn_i], pos)?;
                    }
                    if let Some(layer) = *ddr5_layer {
                        let start_blk = kv.cfg.n_sink / KV_BLOCK_TOKENS;
                        ddr5_kv
                            .expect("DDR5 KV pool")
                            .borrow_mut()
                            .import_layer_blocks(layer as usize, start_blk, &snap.ddr5_cold_blocks[attn_i])?;
                    }
                    if let Some(planes) = index {
                        let raw = &snap.attn_index_raw[attn_i];
                        let pooled = &snap.attn_index_pooled[attn_i];
                        if !raw.is_empty() {
                            unsafe {
                                stream.htod_async(planes.raw.ptr(), raw.as_ptr(), raw.len())?;
                            }
                        }
                        if !pooled.is_empty() {
                            unsafe {
                                stream.htod_async(
                                    planes.pooled.ptr(),
                                    pooled.as_ptr(),
                                    pooled.len(),
                                )?;
                            }
                        }
                    }
                    attn_i += 1;
                }
                MixerState::ArkGdn { state: ark_st, .. } => {
                    let will_grow = snap.ark_gdn[ark_i].used_blocks > ark_st.cap_blocks;
                    if will_grow {
                        *ark_pool_gen = ark_pool_gen.wrapping_add(1);
                    }
                    let grew = ark_st.restore_from_host(ctx, stream, &snap.ark_gdn[ark_i])?;
                    if grew && !will_grow {
                        *ark_pool_gen = ark_pool_gen.wrapping_add(1);
                    }
                    ark_i += 1;
                }
            }
        }
        if need_mtp {
            if let (Some(ms), Some(m)) = (&snap.mtp, &mut model.mtp) {
                if let Some(MixerState::Attn { kv, index, ddr5_layer }) = m.state_mut() {
                    if kv.is_paged() {
                        kv.restore_hot_sink(stream, &ms.kv, ms.mtp_pos)?;
                    } else {
                        kv.restore(stream, &ms.kv, ms.mtp_pos)?;
                    }
                    if let Some(layer) = *ddr5_layer {
                        let start_blk = kv.cfg.n_sink / KV_BLOCK_TOKENS;
                        ddr5_kv
                            .expect("DDR5 KV pool")
                            .borrow_mut()
                            .import_layer_blocks(layer as usize, start_blk, &ms.ddr5_cold_blocks)?;
                    }
                    if let Some(planes) = index {
                        if !ms.index_raw.is_empty() {
                            unsafe {
                                stream.htod_async(
                                    planes.raw.ptr(),
                                    ms.index_raw.as_ptr(),
                                    ms.index_raw.len(),
                                )?;
                            }
                        }
                        if !ms.index_pooled.is_empty() {
                            unsafe {
                                stream.htod_async(
                                    planes.pooled.ptr(),
                                    ms.index_pooled.as_ptr(),
                                    ms.index_pooled.len(),
                                )?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })();
    let sync_res = stream.synchronize();
    copy_res?;
    sync_res?;
    state.position = pos;
    state.history = snap.history;
    state.rope_delta = snap.rope_delta;
    model.dev.rope_delta.set(snap.rope_delta);
    Ok(())
}

/// Open a `DiskPrefixStore` for `qwen4_exp` when `prefix_cache_dir` is configured.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_disk_store(
    pack: &Path,
    pack_initial_meta: Option<&std::fs::Metadata>,
    model: &Qwen4ExpModel,
    max_ctx: usize,
    prefix_cache_dir: Option<&Path>,
    prefix_cache_max_gib: f64,
    vision_tag: &str,
    dflash_id: Option<(u64, u64, u8, u8)>,
) -> Option<DiskPrefixStore> {
    if !env_enabled() {
        return None;
    }
    let cache_dir = prefix_cache_dir?;
    let max_bytes = max_bytes_from_gib(prefix_cache_max_gib)?;
    let fp = match compute_fingerprint(pack, pack_initial_meta, model, max_ctx, vision_tag, dflash_id) {
        Ok(fp) => fp,
        Err(e) => {
            eprintln!(
                "[prefix-disk] warning: could not fingerprint qwen4_exp checkpoint ({e}); disabling disk cache"
            );
            return None;
        }
    };
    let arch = model.cfg.dims.arch.as_str();
    match DiskPrefixStore::open(
        cache_dir.to_path_buf(),
        DiskEngineKind::Qwen4Exp,
        fp,
        max_bytes,
    ) {
        Ok(mut store) => {
            store.set_direct_bounded_writeback(model.dev.kv_pool.is_some());
            if !store.is_empty() {
                eprintln!(
                    "[prefix-disk] {arch} loaded {} cached entries ({:.1} MiB / {:.1} GiB cap) from {}",
                    store.len(),
                    store.total_bytes() as f64 / (1024.0 * 1024.0),
                    prefix_cache_max_gib,
                    cache_dir.display(),
                );
            }
            Some(store)
        }
        Err(e) => {
            eprintln!(
                "[prefix-disk] warning: disabling {arch} disk cache at {}: {e}",
                cache_dir.display()
            );
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fingerprint_from_identities(
    arch_name: &str,
    hidden_dim: usize,
    cfg_digest: u64,
    idx_digest: u64,
    shards_meta_digest: u64,
    pack_digest: u64,
    max_ctx: usize,
    tiered_kv: TieredKvConfig,
    max_chunk_rows: usize,
    has_mtp: bool,
    num_layers: usize,
    vision_tag: &str,
    dflash_id: Option<(u64, u64, u8, u8)>,
) -> u64 {
    let mut h = StreamingHasher::new();
    h.update(b"M3TISPFX_QWEN4_V2");
    h.update(arch_name.as_bytes());
    h.update(&(hidden_dim as u64).to_le_bytes());
    h.update(&cfg_digest.to_le_bytes());
    h.update(&idx_digest.to_le_bytes());
    h.update(&shards_meta_digest.to_le_bytes());
    h.update(&pack_digest.to_le_bytes());
    let flags: [u8; 10] = [
        u8::from(max_ctx > DENSE_LIMIT),
        u8::from(super::hc_int8()),
        u8::from(super::hc_tc()),
        u8::from(super::hc_half()),
        u8::from(super::attn_tc()),
        u8::from(super::dense_tc()),
        u8::from(super::router_tc()),
        u8::from(super::flash_decode()),
        u8::from(has_mtp),
        u8::from(mtp::mean_tap()),
    ];
    h.update(&flags);
    h.update(&[u8::from(tiered_kv.is_active_for(max_ctx)),
        u8::from(tiered_kv.hot_dtype == m3tis_cuda::tiered_kv::KvHotDtype::Fp16)]);
    h.update(tiered_kv.cold_fmt.as_str().as_bytes());
    if tiered_kv.is_active_for(max_ctx) {
        // The snapshot stores live hot rows at their physical ring offsets.
        h.update(&(max_chunk_rows as u64).to_le_bytes());
    }
    for size in [tiered_kv.n_sink, tiered_kv.hot_window, tiered_kv.flush_block] {
        h.update(&(size as u64).to_le_bytes());
    }
    h.update(&(mtp::position_shift() as u64).to_le_bytes());
    h.update(&(num_layers as u64).to_le_bytes());
    h.update(vision_tag.as_bytes());
    if let Some((df_cfg, df_content, df_pack, tap_tag)) = dflash_id {
        h.update(b"DFLASH2");
        h.update(&df_cfg.to_le_bytes());
        h.update(&df_content.to_le_bytes());
        h.update(&[df_pack]);
        // Original DFlash2 snapshots already use NextAttnMix (tag 0).
        if tap_tag != 0 {
            h.update(&[tap_tag]);
        }
    }
    h.finish()
}

fn compute_fingerprint(
    pack: &Path,
    pack_initial_meta: Option<&std::fs::Metadata>,
    model: &Qwen4ExpModel,
    max_ctx: usize,
    vision_tag: &str,
    dflash_id: Option<(u64, u64, u8, u8)>,
) -> io::Result<u64> {
    let idx_digest = model.index_digest.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "missing pinned model.safetensors.index.json digest",
        )
    })?;
    let meta = pack_initial_meta.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "missing initial expert pack metadata",
        )
    })?;
    let pack_digest =
        digest_pack_identity(pack, model.moe.pool.pack_fd(), meta, &model.moe.pool.catalog)?;
    let chunk = model.dev.ds.max_rows.max(super::MAX_VERIFY_GRAPH_ROWS);
    let base = fingerprint_from_identities(
        model.cfg.dims.arch.as_str(),
        model.cfg.dims.d,
        model.cfg.config_digest,
        idx_digest,
        model.shards_meta_digest,
        pack_digest,
        max_ctx,
        model.tiered_kv,
        chunk,
        model.mtp.is_some(),
        model.layers.len(),
        vision_tag,
        dflash_id,
    );
    let fp = fingerprint_with_kv_offload(base, chunk, model.dev.kv_pool.is_some());
    let fp = fingerprint_with_lora(fp, model.lora_digest);
    let fp = fingerprint_with_ark_gdn(fp, model.dev.ark_gdn.as_deref());
    let fp = fingerprint_with_pruned_mask(fp, model.moe.pool.catalog.pruned_mask_hash());
    Ok(fingerprint_with_moe_routing(
        fp,
        model.cfg.dims.top_k,
        model.cfg.dims.k_train,
        model.cfg.dims.norm_k,
    ))
}

fn fingerprint_with_pruned_mask(base: u64, mask_hash: u64) -> u64 {
    if mask_hash == 0 {
        return base;
    }
    let mut h = StreamingHasher::new();
    h.update(b"QWEN4_PRUNED_MASK_V1");
    h.update(&base.to_le_bytes());
    h.update(&mask_hash.to_le_bytes());
    h.finish()
}

fn fingerprint_with_ark_gdn(base: u64, ark: Option<&super::ArkGdnRuntime>) -> u64 {
    let Some(ark) = ark else {
        return base;
    };
    fingerprint_with_ark_gdn_parts(
        base,
        ark.adapter_digest,
        &ark.params,
        ark.threshold_scale,
        &ark.keep_reader_layers,
        ark_tc_prefill_enabled(),
        ark_wy_prefill_enabled(),
    )
}

fn fingerprint_with_ark_gdn_parts(
    base: u64,
    adapter_digest: u64,
    params: &ArkGdnParams,
    threshold_scale: f32,
    keep_reader_layers: &[usize],
    tc_prefill: bool,
    wy_prefill: bool,
) -> u64 {
    let mut h = StreamingHasher::new();
    h.update(b"QWEN4_ARK_GDN_V2");
    h.update(&base.to_le_bytes());
    h.update(&adapter_digest.to_le_bytes());
    h.update(&threshold_scale.to_bits().to_le_bytes());
    h.update(&(params.min_evict_pos as u64).to_le_bytes());
    h.update(&(params.sink_tokens as u64).to_le_bytes());
    h.update(&(params.local_window as u64).to_le_bytes());
    h.update(&(params.block_span as u64).to_le_bytes());
    h.update(&(params.kv_block_size as u64).to_le_bytes());
    h.update(&(params.router_mlp_rank as u64).to_le_bytes());
    h.update(&params.router_prior_count.to_bits().to_le_bytes());
    h.update(&params.router_block_carry.to_bits().to_le_bytes());
    h.update(&[u8::from(params.allow_neg_eigval)]);
    h.update(&(keep_reader_layers.len() as u64).to_le_bytes());
    for &l in keep_reader_layers {
        h.update(&(l as u64).to_le_bytes());
    }
    h.update(&[u8::from(tc_prefill), u8::from(wy_prefill)]);
    h.finish()
}

fn fingerprint_with_moe_routing(base: u64, top_k: usize, k_train: usize, norm_k: usize) -> u64 {
    if top_k == k_train && norm_k == 0 {
        return base;
    }
    let mut h = StreamingHasher::new();
    h.update(b"QWEN4_MOE_ROUTING_V1");
    h.update(&base.to_le_bytes());
    h.update(&(top_k as u64).to_le_bytes());
    h.update(&(norm_k as u64).to_le_bytes());
    h.finish()
}

fn fingerprint_with_lora(base: u64, lora_digest: Option<u64>) -> u64 {
    let Some(digest) = lora_digest else {
        return base;
    };
    let mut h = StreamingHasher::new();
    h.update(b"QWEN4_LORA_V1");
    h.update(&base.to_le_bytes());
    h.update(&digest.to_le_bytes());
    h.finish()
}

fn fingerprint_with_kv_offload(base: u64, chunk: usize, kv_offload_active: bool) -> u64 {
    if !kv_offload_active {
        return base;
    }
    let mut h = StreamingHasher::new();
    h.update(b"QWEN4_PAGED_FP16");
    h.update(&base.to_le_bytes());
    h.update(&(chunk as u64).to_le_bytes());
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paged_engine(name: &str, mtp: bool, capacity: Option<(usize, usize)>) -> Result<super::super::Qwen4ExpEngine> {
        use super::super::{LoadOptions, Qwen4ExpEngine, parity};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target")
            .join(format!("qwen4-paging-{name}-{}", std::process::id()));
        let opts = LoadOptions {
            max_ctx: 3072, prefill_batch: 256, vram_gib: Some(2.0), ram_gib: 1.0,
            kv_offload_mib: 32, kv_offload_dir: Some(dir.clone()), disable_drafter: !mtp,
            ..Default::default()
        };
        let (mut model, opts) = parity::load_model_with(4, opts)?;
        if let Some((slots, pages)) = capacity {
            let mut cfg = model.dev.kv_pool.take().unwrap().into_inner().config().clone();
            cfg.max_nvme_bytes = (pages * cfg.block_bytes) as u64;
            cfg.pool_slots = slots;
            model.dev.kv_pool.replace(std::cell::RefCell::new(m3tis_cache::kv_pool::GlobalSparseKvPool::new(&model.dev.ctx, cfg)?));
            model.dev.kv_sessions.borrow_mut().clear();
        }
        let engine = Qwen4ExpEngine::from_model(model, &opts, std::time::Instant::now())?;
        std::fs::remove_dir(dir)?;
        Ok(engine)
    }

    fn generate_one(engine: &mut super::super::Qwen4ExpEngine, prompt: &[i32], max_drafts: usize) -> Result<()> {
        use crate::engine::{GenerateRequest, InferenceEngine};
        engine.generate_stream(&GenerateRequest {
            prompt_tokens: prompt, vision_spans: &[], max_tokens: 1, max_drafts,
            conf_threshold: 0.0, temperature: 0.0, top_p: 1.0, min_p: 0.0, seed: 1, fwd_opts: Default::default(),
        }, &mut |_| true)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen4 weights and GPU"]
    fn paged_live_resume_warms_active_session_and_prefill_failure_clears_tail() -> Result<()> {
        let mut engine = paged_engine("resume", false, Some((32, 64)))?;
        let kv = engine.state.first_kv().unwrap();
        let boundary = kv.cfg.n_sink + kv.cfg.hot_window + kv.cfg.flush_block;
        let prompt = vec![42; boundary + 16];
        generate_one(&mut engine, &prompt, 0)?;
        let dev = &engine.model.dev;
        let id = *engine.state.kv_session.as_deref().unwrap();
        let pool = dev.kv_pool.as_ref().unwrap();
        let warm = engine.state.last_tail_warmup.len() as u64;
        assert!(warm > 0);

        // Evict the prompt's cold pages, then return to its session without warming it.
        let other = dev.new_kv_session().unwrap();
        let data = dev.zeros(128 * 1024)?;
        pool.borrow_mut().activate_session_with_warmup(&dev.s, *other, &[])?;
        pool.borrow_mut().ingest_evicted_f16_blocks(&dev.s, *other, 0, data.ptr(), data.ptr(),
            128, 0, 32, true)?;
        pool.borrow_mut().activate_session_with_warmup(&dev.s, id, &[])?;
        dev.activate_kv_session(&engine.state)?;
        assert_eq!(pool.borrow().stats().warmup_blocks_loaded, 0);
        engine.state.start_prefill_tail(&mut engine.model, DENSE_LIMIT + 1)?;
        let tail = |state: &Qwen4ExpState| state.mixers.iter().any(|m| matches!(m,
            MixerState::Attn { index: Some(index), .. } if index.paging.as_ref().unwrap().tail_start.is_some()));
        assert!(tail(&engine.state));
        let longer = vec![42; prompt.len() + 256];
        let hit = engine.prefix_cache.prepare_prefix(&mut engine.model, &mut engine.state,
            &longer, &[], DrafterNeed::None)?;
        assert_eq!(hit.cached_len, prompt.len());
        assert_eq!(engine.model.dev.kv_pool.as_ref().unwrap().borrow().stats().warmup_blocks_loaded, warm);
        assert!(!tail(&engine.state));

        engine.chunk = super::super::CHUNK;
        let err = generate_one(&mut engine, &longer, 0).unwrap_err();
        assert!(err.to_string().contains("NVMe capacity exhausted"), "{err}");
        assert!(engine.state.position > prompt.len());
        assert!(!tail(&engine.state));
        engine.state.start_prefill_tail(&mut engine.model, longer.len())?;
        assert!(tail(&engine.state));
        let restored = engine.prefix_cache.prepare_prefix(&mut engine.model, &mut engine.state,
            &prompt, &[], DrafterNeed::None)?;
        assert_eq!(restored.cached_len, prompt.len());
        assert!(!tail(&engine.state));
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen4 weights and GPU"]
    fn paged_reaper_preserves_retirement_error_and_removes_dead_owners() -> Result<()> {
        use std::os::fd::AsRawFd;
        let engine = paged_engine("retirement", false, None)?;
        let dev = &engine.model.dev;
        let live = engine.state.kv_session.as_deref().copied().unwrap();
        let doomed = dev.new_kv_session().unwrap();
        let mut pool = dev.kv_pool.as_ref().unwrap().borrow_mut();
        let data = dev.zeros(4096)?;
        pool.ingest_evicted_f16_blocks(&dev.s, live, 0, data.ptr(), data.ptr(), 4, 0, 1, false)?;
        let mut image = Vec::new();
        pool.export_session_blocks(live, &mut image)?;
        // Fail the import write after offset reservation by replacing this
        // pool's private descriptor with a read-only reference to the same inode.
        let dir = pool.config().offload_dir.file_name().unwrap();
        let mut matches = Vec::new();
        for entry in std::fs::read_dir("/proc/self/fd")? {
            let entry = entry?;
            if let Ok(path) = std::fs::read_link(entry.path())
                && path.parent().and_then(Path::file_name) == Some(dir)
            {
                matches.push(entry);
            }
        }
        assert_eq!(matches.len(), 1);
        let fd = matches[0].file_name().to_str().unwrap().parse::<i32>()?;
        let read_only = std::fs::File::open(matches[0].path())?;
        unsafe extern "C" { fn dup3(old: i32, new: i32, flags: i32) -> i32; }
        assert_eq!(unsafe { dup3(read_only.as_raw_fd(), fd, 0o2000000) }, fd);
        let err = pool.import_session_blocks_with_warmup(&dev.s, *doomed, &mut image.as_slice(), &[])
            .unwrap_err();
        assert!(err.to_string().contains("writes could not be drained"), "{err}");
        assert!(!pool.has_session(*doomed));
        drop(pool);
        drop(doomed);
        let err = dev.reap_kv_sessions().unwrap_err();
        assert!(err.to_string().contains("pool retired"), "{err}");
        assert!(dev.kv_sessions.borrow().iter().all(|(id, w)| *id == live && w.strong_count() != 0));
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen4 weights, GPU and M3TIS_QWEN4_MTP=1"]
    fn paged_mtp_archives_only_commits_and_restores_its_own_frontier() -> Result<()> {
        let mut engine = paged_engine("mtp", true, None)?;
        engine.reset()?;
        let layer = engine.model.layers.len() / 4;
        let model = &mut engine.model;
        let dev = &model.dev;
        let pool = dev.kv_pool.as_ref().unwrap();
        assert_eq!(pool.borrow().config().n_layers, layer + 1);
        let mtp = model.mtp.as_ref().expect("enable M3TIS_QWEN4_MTP");
        let Some(MixerState::Attn { kv, index, .. }) = mtp.state_ref() else { panic!("MTP attention") };
        assert!(kv.is_paged());
        assert_eq!(index.as_ref().unwrap().paging.as_ref().unwrap().layer as usize, layer);
        // A zeroed prefix can be established without running thousands of identical draft rows.
        for buf in [&kv.hot_k, &kv.hot_v, &index.as_ref().unwrap().raw, &index.as_ref().unwrap().pooled] {
            dev.s.memset_d32_async(buf.ptr(), 0, buf.len() / 4)?;
        }
        let boundary = kv.cfg.n_sink + kv.cfg.hot_window + kv.cfg.flush_block;
        let start = kv.cfg.n_sink / KV_BLOCK_TOKENS;
        let first_end = (kv.cfg.n_sink + kv.cfg.flush_block) / KV_BLOCK_TOKENS;
        let pos = boundary - 1 - super::mtp::position_shift();
        let stack = dev.zeros(dev.dims.hd * 4)?;
        let session = dev.active_kv_session().unwrap();
        let writes = pool.borrow().stats().nvme_write_ops;
        model.mtp_forward_fast(stack.ptr(), &[42], pos, false, false, false)?;
        let pool = model.dev.kv_pool.as_ref().unwrap();
        assert_eq!(pool.borrow().stats().nvme_write_ops, writes);
        pool.borrow().validate_session_blocks(session, start, &[0, 0])?;
        model.mtp_forward_fast(stack.ptr(), &[42], pos, false, false, true)?;
        let pool = model.dev.kv_pool.as_ref().unwrap();
        assert!(pool.borrow().stats().nvme_write_ops > writes);
        pool.borrow().validate_session_blocks(session, start, &[0, first_end])?;
        let Some(MixerState::Attn { kv, .. }) = model.mtp.as_ref().unwrap().state_ref() else { unreachable!() };
        assert_eq!(kv.cold_end(), first_end * KV_BLOCK_TOKENS);
        let mut image = Vec::new();
        pool.borrow_mut().export_session_blocks(session, &mut image)?;
        assert_eq!(u16::from_le_bytes(image[24..26].try_into()?) as usize, layer);

        // The real prefill must also survive closing and reopening the disk store.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target")
            .join(format!("qwen4-mtp-prefix-{}", std::process::id()));
        let open = || -> io::Result<DiskPrefixStore> {
            let mut disk = DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, 42, 128 << 20)?;
            disk.set_direct_bounded_writeback(true);
            Ok(disk)
        };
        engine.prefix_cache = PrefixCache::new(1, Some(open()?));
        let prompt = vec![42; boundary + 1 - super::mtp::position_shift()];
        generate_one(&mut engine, &prompt, 1)?;
        let expected = engine.prefix_cache.snapshots[0].mtp.clone().unwrap();
        assert_eq!(expected.kv.cold_end, boundary - 2048);
        engine.reset()?;
        engine.prefix_cache = PrefixCache::new(0, Some(open()?));
        let hit = engine.prefix_cache.prepare_prefix(&mut engine.model, &mut engine.state,
            &prompt, &[], DrafterNeed::Mtp)?;
        assert!(hit.from_disk && hit.cached_len == prompt.len());
        let model = &engine.model;
        let Some(MixerState::Attn { kv, .. }) = model.mtp.as_ref().unwrap().state_ref() else { unreachable!() };
        let after = kv.snapshot_hot_sink(&model.dev.s, expected.mtp_pos)?;
        assert_eq!(after.hot_k, expected.kv.hot_k);
        assert_eq!(after.sink_v, expected.kv.sink_v);
        model.dev.kv_pool.as_ref().unwrap().borrow().validate_session_blocks(
            model.dev.active_kv_session().unwrap(), start, &[first_end, first_end])?;
        // A later trunk-only snapshot must omit the unaccompanied MTP pages.
        engine.state.last_tail_warmup = vec![(layer as u16, start as u32), (0, start as u32)];
        let trunk = capture_snapshot(&model.dev.s, model, &engine.state, &prompt, &[], 0,
            None, None, None, None)?;
        assert_eq!(trunk.kv_tail_warmup, [(0, start as u32)]);
        model.dev.kv_pool.as_ref().unwrap().borrow().validate_session_blocks(
            *trunk.kv_offload_session.as_deref().unwrap(), start, &[first_end])?;
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen4 weights, GPU and M3TIS_QWEN4_MTP=1"]
    fn paged_mtp_prefill_tail_warms_only_layers_owned_by_each_snapshot() -> Result<()> {
        let mut engine = paged_engine("mtp-tail", true, None)?;
        engine.prefix_cache = PrefixCache::new(1, None);
        let prompt = vec![42; 2561];
        generate_one(&mut engine, &prompt, 1)?;
        let snap = &engine.prefix_cache.snapshots[0];
        let mtp_layer = snap.attn_kv.len() as u16;
        assert!(snap.mtp.is_some());
        assert!(engine.state.last_tail_warmup.iter().any(|&(layer, _)| layer == mtp_layer));
        assert_eq!(snap.kv_tail_warmup, engine.state.last_tail_warmup);
        let mtp_owner = snap.kv_offload_session.clone();

        let model = &engine.model;
        let mut trunk = capture_snapshot(&model.dev.s, model, &engine.state, &prompt, &[], 0,
            None, None, None, None)?;
        let trunk_warm: Vec<_> = snap.kv_tail_warmup.iter().copied()
            .filter(|&(layer, _)| layer < mtp_layer).collect();
        assert!(!trunk_warm.is_empty());
        assert_eq!(trunk.kv_tail_warmup, trunk_warm);
        assert_ne!(trunk.kv_offload_session, mtp_owner);
        trunk.dflash = Some(DFlashPrefixSnapshot {
            drafter_ctx: vec![0; model.dev.dims.d], drafter_from_pos: prompt.len() - 1,
        });
        engine.prefix_cache.push_ram(trunk);
        let merged = &engine.prefix_cache.snapshots[0];
        assert!(merged.mtp.is_some() && merged.dflash.is_some());
        assert_eq!(merged.kv_offload_session, mtp_owner);
        assert_eq!(merged.kv_tail_warmup, engine.state.last_tail_warmup);
        let tail_start = |model: &mut Qwen4ExpModel| {
            model.mtp.as_mut().unwrap().state_mut().unwrap().paging_mut().unwrap().tail_start
        };
        assert_eq!(tail_start(&mut engine.model), None);
        // The first hit restores the RAM owner. The second reuses its live session.
        engine.prefix_cache.invalidate_live();
        for from_ram in [true, false] {
            let previous = engine.state.kv_session.clone();
            engine.state.start_prefill_tail(&mut engine.model, prompt.len())?;
            let expected = prompt.len() - 1 + mtp::position_shift() - super::super::KV_TAIL_WINDOW;
            assert_eq!(tail_start(&mut engine.model), Some(expected));
            let hit = engine.prefix_cache.prepare_prefix(&mut engine.model, &mut engine.state,
                &prompt, &[], DrafterNeed::Mtp)?;
            assert_eq!(hit.cached_len, prompt.len());
            assert_eq!(engine.state.kv_session != previous, from_ram);
            assert_eq!(tail_start(&mut engine.model), None);
        }
        engine.state.start_prefill_tail(&mut engine.model, prompt.len())?;
        engine.reset()?;
        assert_eq!(tail_start(&mut engine.model), None);
        Ok(())
    }

    fn sample_kv(pos: usize) -> TieredKvSnapshot {
        let row_bytes = 2 * 256 * 2;
        TieredKvSnapshot {
            cold_end: 0,
            hot_k: vec![0x3c; pos * row_bytes],
            hot_v: vec![0x40; pos * row_bytes],
            sink_k: Vec::new(),
            sink_v: Vec::new(),
            cold_k_q: Vec::new(),
            cold_k_s: Vec::new(),
            cold_v_q: Vec::new(),
            cold_v_s: Vec::new(),
            cold_k_ref: Vec::new(),
            cold_v_ref: Vec::new(),
        }
    }

    fn sample_snapshot(with_mtp: bool, with_logits: bool) -> Qwen4PrefixSnapshot {
        let pos = 20usize;
        Qwen4PrefixSnapshot {
            kv_offload_session: None,
            kv_tail_warmup: Vec::new(),
            tokens: (100..120).collect(),
            vision_spans: Vec::new(),
            rope_delta: -3,
            history: [118, 119],
            ple_conv: vec![7u8; 64],
            gdn_conv: vec![vec![1u8; 32], vec![2u8; 32]],
            gdn_recurrent: vec![vec![3u8; 64], vec![4u8; 64]],
            attn_kv: vec![sample_kv(pos)],
            attn_index_raw: vec![vec![5u8; pos * INDEX_ROW_BYTES]],
            attn_index_pooled: vec![vec![6u8; (pos / 4) * INDEX_ROW_BYTES]],
            ark_gdn: Vec::new(),
            ddr5_cold_blocks: Vec::new(),
            mtp: with_mtp.then(|| MtpPrefixSnapshot {
                kv: sample_kv(pos - 1),
                index_raw: vec![8u8; (pos - 1) * INDEX_ROW_BYTES],
                index_pooled: vec![9u8; ((pos - 1) / 4) * INDEX_ROW_BYTES],
                mtp_pos: pos - 1,
                last_stack: vec![0.25; 16],
                ddr5_cold_blocks: Vec::new(),
            }),
            dflash: None,
            last_logits: with_logits.then(|| vec![1.5f32; 32]),
        }
    }

    #[test]
    fn disk_prefix_store_qwen4_roundtrip_with_and_without_mtp() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_qwen4_pfx_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        for (idx, (with_mtp, with_logits)) in
            [(false, true), (true, true), (true, false)].into_iter().enumerate()
        {
            let fp = 0x4444_0000_0000_0001u64 + idx as u64;
            let snap = sample_snapshot(with_mtp, with_logits);
            {
                let mut store =
                    DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20)
                        .unwrap();
                let meta = DiskPrefixMeta {
                    tokens: &snap.tokens,
                    vision_spans: &snap.vision_spans,
                    pos: snap.tokens.len(),
                    has_logits: snap.last_logits.is_some(),
                    has_drafter: snap.mtp.is_some(),
                    has_tiered_kv: false,
                };
                store
                    .save_stream(&meta, |w| write_payload(w, &snap))
                    .unwrap();
            }
            let mut reopened =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
            let mut query = snap.tokens.clone();
            if !with_logits {
                assert!(
                    reopened.find_best(&snap.tokens, &[], 4096, true).is_none(),
                    "exact match without logits must not be selected"
                );
                query.push(999);
            }
            let (entry_idx, matched) = reopened
                .find_best(&query, &[], 4096, true)
                .expect("expected persisted Qwen4Exp entry");
            assert_eq!(matched, snap.tokens.len());
            let (loaded_meta, body) = reopened.load_stream(entry_idx, read_payload).unwrap();
            assert_eq!(loaded_meta.tokens, snap.tokens);
            assert_eq!(loaded_meta.has_logits, with_logits);
            assert_eq!(loaded_meta.has_drafter, with_mtp);
            assert_eq!(body.rope_delta, snap.rope_delta);
            assert_eq!(body.history, snap.history);
            assert_eq!(body.ple_conv, snap.ple_conv);
            assert_eq!(body.gdn_conv, snap.gdn_conv);
            assert_eq!(body.gdn_recurrent, snap.gdn_recurrent);
            assert_eq!(body.attn_kv[0].hot_k, snap.attn_kv[0].hot_k);
            assert!(body.kv_tail_warmup.is_none());
            assert_eq!(body.attn_index_raw, snap.attn_index_raw);
            assert_eq!(body.attn_index_pooled, snap.attn_index_pooled);
            assert_eq!(body.last_logits, snap.last_logits);
            match (&body.mtp, &snap.mtp) {
                (Some(got), Some(want)) => {
                    assert_eq!(got.mtp_pos, want.mtp_pos);
                    assert_eq!(got.kv.hot_k, want.kv.hot_k);
                    assert_eq!(got.index_raw, want.index_raw);
                    assert_eq!(got.index_pooled, want.index_pooled);
                    assert_eq!(got.last_stack, want.last_stack);
                }
                (None, None) => {}
                _ => panic!("MTP snapshot presence mismatch"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_qwen4_v2_offload_prefix_reopens_and_seeds_warmup() -> Result<()> {
        use m3tis_cache::kv_pool::SparseKvPoolConfig;
        use m3tis_cuda::CudaContext;

        let base = std::env::temp_dir().join(format!(
            "m3tis-qwen4-paged-prefix-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos(),
        ));
        let config = SparseKvPoolConfig {
            n_layers: 1,
            max_blocks_per_layer: 16,
            pool_slots: 2,
            block_bytes: 8192,
            block_tokens: 4,
            max_nvme_bytes: 16 * 8192,
            offload_dir: base.join("offload"),
            write_max_inflight: 0,
        };
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let fp = fingerprint_with_kv_offload(0x4444, 64, true);
        assert_eq!(fingerprint_with_kv_offload(0x4444, 64, false), 0x4444);
        assert_ne!(fp, 0x4444);
        assert_ne!(fp, fingerprint_with_kv_offload(0x4444, 256, true));
        let store = || DiskPrefixStore::open(base.join("prefix"), DiskEngineKind::Qwen4Exp, fp, 64 << 20);
        let mut snap = sample_snapshot(false, true);
        snap.attn_kv[0].cold_end = 8;
        snap.kv_tail_warmup = vec![(0, 1)];
        let mut expected = Vec::new();
        {
            let mut pool = GlobalSparseKvPool::new(&ctx, config.clone())?;
            let id = pool.new_session();
            snap.kv_offload_session = Some(Arc::new(id));
            let plane = ctx.alloc_device(8 * 1024)?;
            stream.memset_d32_async(plane.ptr(), 0x1212_1212, plane.len() / 8)?;
            stream.memset_d32_async(plane.at(4096), 0x3434_3434, plane.len() / 8)?;
            pool.ingest_evicted_f16_blocks(&stream, id, 0, plane.ptr(), plane.ptr(), 8, 0, 2, false)?;
            pool.export_session_blocks(id, &mut expected)?;
            let mut body = Vec::new();
            write_payload(&mut body, &snap)?;
            assert_eq!(body[0], FLAG_KV_OFFLOAD | 1);
            PrefixCache::new(0, Some(store()?)).persist_to_disk(&snap, true, Some(&mut pool));
        }
        {
            let mut pool = GlobalSparseKvPool::new(&ctx, config)?;
            let id = pool.new_session();
            let mut disk = store()?;
            let (idx, _) = disk.find_best_keys_filtered(&snap.tokens, &[], 64, true, false).unwrap();
            let (_, body) = disk.load_stream(idx, |r| {
                let body = read_payload(r)?;
                let warmup = body.kv_tail_warmup.as_ref().unwrap();
                assert_eq!(warmup, &snap.kv_tail_warmup);
                let warm = pool.import_session_blocks_with_warmup(&stream, id, r, warmup)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                assert_eq!(warm, 1);
                Ok(body)
            })?;
            pool.validate_session_blocks(id, 0, &[2])?;
            assert!(pool.validate_session_blocks(id, 0, &[3]).is_err());
            assert_eq!(body.attn_kv[0].cold_end, 8);
            assert_eq!(pool.active_session(), id);
            assert_eq!(pool.stats().nvme_read_ops, 0);
            assert_eq!(pool.stats().warmup_blocks_loaded, 1);
            let mut actual = Vec::new();
            pool.export_session_blocks(id, &mut actual)?;
            assert_eq!(actual, expected);
        }
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    #[test]
    fn disk_prefix_store_qwen4_roundtrip_with_dflash() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_qwen4_pfx_df_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let fp = 0x4444_0000_0000_0099u64;
        let mut snap = sample_snapshot(false, true);
        snap.dflash = Some(DFlashPrefixSnapshot {
            drafter_ctx: (0..20 * 16).map(|i| (0x3c00u16).wrapping_add(i as u16)).collect(),
            drafter_from_pos: 0,
        });
        {
            let mut store =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
            let meta = DiskPrefixMeta {
                tokens: &snap.tokens,
                vision_spans: &snap.vision_spans,
                pos: snap.tokens.len(),
                has_logits: true,
                has_drafter: true,
                has_tiered_kv: false,
            };
            store.save_stream(&meta, |w| write_payload(w, &snap)).unwrap();
        }
        let mut reopened =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
        let (idx, matched) = reopened
            .find_best_keys_filtered(&snap.tokens, &[], 4096, true, true)
            .expect("expected persisted DFlash entry");
        assert_eq!(matched, snap.tokens.len());
        let (meta, body) = reopened.load_stream(idx, read_payload).unwrap();
        assert!(meta.has_drafter);
        let got = body.dflash.expect("expected dflash snapshot");
        let want = snap.dflash.as_ref().unwrap();
        assert_eq!(got.drafter_from_pos, want.drafter_from_pos);
        assert_eq!(got.drafter_ctx, want.drafter_ctx);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_isolates_tiered_kv_layouts() {
        use m3tis_cuda::tiered_kv::ColdKvFormat::{Int8, KVarN2Nested, WhtQ4};
        let q4 = TieredKvConfig::tiered(WhtQ4, 64, 2048).with_fp16();
        let hash = |cfg, ctx, chunk| fingerprint_from_identities("qwen4_exp", 2560,
            11, 22, 33, 44, ctx, cfg, chunk, true, 48, "v", None);
        let configs = [
            TieredKvConfig::fp16(), q4, TieredKvConfig { cold_fmt: Int8, ..q4 },
            TieredKvConfig { cold_fmt: KVarN2Nested, ..q4 },
            TieredKvConfig { hot_window: 3072, ..q4 }, TieredKvConfig { n_sink: 0, ..q4 },
            TieredKvConfig { flush_block: 256, ..q4 }, TieredKvConfig::tiered(WhtQ4, 64, 2048),
        ];
        let unique: std::collections::HashSet<_> = configs.map(|cfg| hash(cfg, 8192, 64)).into();
        assert_eq!(unique.len(), configs.len());
        assert_ne!(hash(q4, 2100, 64), hash(q4, 8192, 64));
        assert_ne!(hash(q4, 8192, 64), hash(q4, 8192, 256));
        // Capacity alone does not change a sparse snapshot's layout. Restore
        // separately checks the saved length against the destination capacity.
        let moe = |ctx| fingerprint_from_identities("qwen4_moe", 2048,
            11, 22, 33, 44, ctx, q4, 256, false, 40, "v", None);
        assert_eq!(moe(262_144), moe(393_216));
    }

    #[test]
    fn disk_roundtrip_restores_fp16_trunk_and_mtp_after_ring_wrap() {
        use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvKernels, TieredKvLayer};
        use m3tis_cuda::CudaContext;
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();
        let dir = std::env::temp_dir().join(format!("m3tis_qwen4_tiered_{}", std::process::id()));
        let pos = 2563;
        for fmt in [ColdKvFormat::Int8, ColdKvFormat::WhtQ4, ColdKvFormat::KVarN2Nested] {
            let cfg = TieredKvConfig::tiered(fmt, 65, 2048).with_fp16();
            let alloc = || TieredKvLayer::alloc(&ctx, cfg, 4096, 2, 256, 16).unwrap();
            let mut snap = sample_snapshot(true, false);
            snap.tokens = (0..pos as i32).collect();
            let mut trunk = alloc();
            let mut mtp = alloc();
            for (layer, length, marker) in [(&mut trunk, pos, 0x3c00u32), (&mut mtp, pos-1, 0x4000)] {
                let mut start = 0;
                while start < length {
                    let slot = start % layer.hot_cap;
                    let rows = (length-start).min(16).min(layer.hot_cap-slot);
                    let data = marker + (start % 997) as u32;
                    stream.memset_d32_async(layer.hot_k.at(slot*1024), data | (data << 16), rows*256).unwrap();
                    stream.memset_d32_async(layer.hot_v.at(slot*1024), (data | (data << 16)) ^ 0x80008000, rows*256).unwrap();
                    layer.on_kv_written(&kernels, &stream, start, rows).unwrap();
                    start += rows;
                    layer.maybe_evict(&kernels, &stream, start).unwrap();
                }
            }
            assert!(pos > trunk.hot_cap && trunk.cold_end() > 0);
            snap.attn_kv[0] = trunk.snapshot(&stream, pos).unwrap();
            let m = snap.mtp.as_mut().unwrap();
            m.mtp_pos = pos - 1;
            m.kv = mtp.snapshot(&stream, pos-1).unwrap();
            stream.synchronize().unwrap();
            let store = || DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fmt as u64, 64 << 20).unwrap();
            PrefixCache::new(0, Some(store())).persist_to_disk(&snap, true, None);
            let mut reopened = store();
            let (meta, body) = reopened.load_stream(0, read_payload).unwrap();
            assert!(meta.has_tiered_kv && meta.has_drafter);
            for (written, stored, length) in [(&snap.attn_kv[0], &body.attn_kv[0], pos),
                (&snap.mtp.as_ref().unwrap().kv, &body.mtp.as_ref().unwrap().kv, pos-1)] {
                let mut fresh = alloc();
                fresh.restore(&stream, stored, length).unwrap();
                let restored = fresh.snapshot(&stream, length).unwrap();
                stream.synchronize().unwrap();
                assert_eq!(written.cold_end, restored.cold_end);
                for (a,b) in [(&written.sink_k, &restored.sink_k), (&written.sink_v, &restored.sink_v),
                    (&written.hot_k, &restored.hot_k), (&written.hot_v, &restored.hot_v),
                    (&written.cold_k_q, &restored.cold_k_q), (&written.cold_v_q, &restored.cold_v_q),
                    (&written.cold_k_s, &restored.cold_k_s), (&written.cold_v_s, &restored.cold_v_s)] {
                    assert!(!a.is_empty() && a == b);
                }
                assert_eq!(written.cold_k_ref, restored.cold_k_ref);
                assert_eq!(written.cold_v_ref, restored.cold_v_ref);
                assert_eq!(!written.cold_k_ref.is_empty(), fmt == ColdKvFormat::KVarN2Nested);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fingerprint_changes_when_dense_shards_change_and_ram_upgrades_to_mtp() {
        let fp1 = fingerprint_from_identities("qwen4_exp", 2560, 11, 22, 33, 44, 8192, TieredKvConfig::fp16(), 64, true, 48, "v", None);
        let fp2 = fingerprint_from_identities("qwen4_exp", 2560, 11, 22, 34, 44, 8192, TieredKvConfig::fp16(), 64, true, 48, "v", None);
        let fp3 = fingerprint_from_identities("qwen4_exp", 2560, 12, 22, 33, 44, 8192, TieredKvConfig::fp16(), 64, true, 48, "v", None);
        let fp4 = fingerprint_from_identities("qwen4_moe", 2048, 11, 22, 33, 44, 8192, TieredKvConfig::fp16(), 64, true, 40, "v", None);
        assert_ne!(fp1, fp4, "different Qwen4 architectures must have distinct prefix fingerprints");
        assert_ne!(
            fp1, fp2,
            "replacing a dense/embed/ngram shard must invalidate the NVMe prefix fingerprint"
        );
        assert_ne!(
            fp1, fp3,
            "changing the parsed config.json bytes (e.g. eos_token_id) must change the prefix fingerprint"
        );

        let mut cache = PrefixCache::new(2, None);
        let scalar = sample_snapshot(false, true);
        cache.push_ram(scalar);
        assert_eq!(cache.snapshots.len(), 1);
        assert!(cache.snapshots[0].mtp.is_none());

        let mtp = sample_snapshot(true, false);
        cache.push_ram(mtp);
        assert_eq!(cache.snapshots.len(), 1, "MTP snapshot must upgrade scalar entry in place");
        assert!(cache.snapshots[0].mtp.is_some());
        assert!(
            cache.snapshots[0].last_logits.is_some(),
            "upgrading to MTP must preserve cached logits"
        );
    }

    #[test]
    fn fingerprint_changes_with_dflash_tap_source() {
        use super::super::TapSource;

        let fingerprint = |source: Option<TapSource>| {
            fingerprint_from_identities(
                "qwen4_exp", 2560, 11, 22, 33, 44, 8192, TieredKvConfig::fp16(),
                64, false, 48, "v", source.map(|s| (100, 200, 1, s.fingerprint_tag())),
            )
        };
        assert_ne!(fingerprint(None), fingerprint(Some(TapSource::NextAttnMix)));
        assert_ne!(
            fingerprint(Some(TapSource::NextAttnMix)),
            fingerprint(Some(TapSource::CompletedHcMean))
        );
    }

    #[test]
    fn fingerprint_isolates_lora_adapter_digest() {
        let base = 0x1234_5678_9abc_def0u64;
        assert_eq!(fingerprint_with_lora(base, None), base);
        let a = fingerprint_with_lora(base, Some(0xdead_beef));
        let b = fingerprint_with_lora(base, Some(0xcafe_babe));
        assert_ne!(a, base);
        assert_ne!(a, b);
    }

    #[test]
    fn fingerprint_isolates_moe_routing_overrides() {
        let base = 0x1234_5678_9abc_def0u64;
        assert_eq!(fingerprint_with_moe_routing(base, 8, 8, 0), base);
        let k4_plain = fingerprint_with_moe_routing(base, 4, 8, 0);
        let k4_cal = fingerprint_with_moe_routing(base, 4, 8, 8);
        let k16_cal = fingerprint_with_moe_routing(base, 16, 8, 8);
        assert_ne!(k4_plain, base);
        assert_ne!(k4_cal, base);
        assert_ne!(k4_plain, k4_cal);
        assert_ne!(k4_cal, k16_cal);
    }

    #[test]
    fn disk_prefix_store_qwen4_roundtrip_with_ark_gdn_and_readers() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_qwen4_pfx_ark_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let fp = 0x4444_a2c0_0000_0001u64;
        let mut snap = sample_snapshot(false, true);
        snap.dflash = Some(DFlashPrefixSnapshot {
            drafter_ctx: (0..20 * 16).map(|i| (0x3c00u16).wrapping_add(i as u16)).collect(),
            drafter_from_pos: 0,
        });
        snap.ark_gdn = vec![
            ArkGdnLayerSnapshot {
                fixed_state: vec![0x5au8; 512],
                kv_lens: vec![32, 16],
                used_blocks: 3,
                block_table_used: vec![vec![0, 2], vec![1]],
                global_k_used: vec![0x11u8; 3 * 16 * 256 * 2],
                global_v_used: vec![0x22u8; 3 * 16 * 256 * 2],
            },
            ArkGdnLayerSnapshot {
                fixed_state: vec![0xa5u8; 512],
                kv_lens: vec![0, 0],
                used_blocks: 0,
                block_table_used: vec![vec![], vec![]],
                global_k_used: Vec::new(),
                global_v_used: Vec::new(),
            },
        ];
        let mut raw_body = Vec::new();
        write_payload(&mut raw_body, &snap).unwrap();
        assert_eq!(raw_body[0], FLAG_ARK_GDN | (1 << 2) | (1 << 0));
        {
            let mut store =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
            let meta = DiskPrefixMeta {
                tokens: &snap.tokens,
                vision_spans: &snap.vision_spans,
                pos: snap.tokens.len(),
                has_logits: true,
                has_drafter: true,
                has_tiered_kv: false,
            };
            store.save_stream(&meta, |w| write_payload(w, &snap)).unwrap();
        }
        let mut reopened =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
        let (idx, matched) = reopened
            .find_best_keys_filtered(&snap.tokens, &[], 4096, true, true)
            .expect("expected persisted Ark-GDN entry");
        assert_eq!(matched, snap.tokens.len());
        let (meta, body) = reopened.load_stream(idx, read_payload).unwrap();
        assert!(meta.has_logits && meta.has_drafter);
        assert_eq!(body.attn_kv.len(), 1, "kept Reader layer preserved alongside Ark-GDN");
        assert_eq!(body.ark_gdn.len(), 2);
        for (got, want) in body.ark_gdn.iter().zip(&snap.ark_gdn) {
            assert_eq!(got.fixed_state, want.fixed_state);
            assert_eq!(got.kv_lens, want.kv_lens);
            assert_eq!(got.used_blocks, want.used_blocks);
            assert_eq!(got.block_table_used, want.block_table_used);
            assert_eq!(got.global_k_used, want.global_k_used);
            assert_eq!(got.global_v_used, want.global_v_used);
        }

        // Corrupt wire check: combining FLAG_KV_OFFLOAD and FLAG_ARK_GDN must be rejected.
        let mut bad_wire = raw_body.clone();
        bad_wire[0] |= FLAG_KV_OFFLOAD;
        let fp_bad = fp ^ 0xff;
        {
            let mut store =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp_bad, 64 << 20)
                    .unwrap();
            let meta = DiskPrefixMeta {
                tokens: &snap.tokens,
                vision_spans: &snap.vision_spans,
                pos: snap.tokens.len(),
                has_logits: true,
                has_drafter: true,
                has_tiered_kv: false,
            };
            store.save_stream(&meta, |w| w.write_all(&bad_wire)).unwrap();
        }
        let mut reopened_bad =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp_bad, 64 << 20).unwrap();
        let (bad_idx, _) = reopened_bad
            .find_best_keys_filtered(&snap.tokens, &[], 4096, true, true)
            .expect("expected stored corrupt-flags entry");
        assert!(reopened_bad.load_stream(bad_idx, read_payload).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_isolates_ark_gdn_config() {
        let base = 0x1234_5678_9abc_def0u64;
        assert_eq!(fingerprint_with_ark_gdn(base, None), base);
        let p = ArkGdnParams {
            hidden_size: 2048,
            nh_q: 16,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 64,
            block_span: 16,
            kv_block_size: 32,
            r_q: 16,
            r_k: 16,
            r_v: 16,
            rope_theta: 1e7,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 1.0 / 16.0,
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 2048,
            router_mlp_rank: 64,
            router_prior_count: 16.0,
            router_block_carry: 0.25,
            allow_neg_eigval: true,
        };
        let fp_ref = fingerprint_with_ark_gdn_parts(base, 0xaaaa, &p, 1.0, &[27, 31], true, true);
        assert_ne!(fp_ref, base);
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xbbbb, &p, 1.0, &[27, 31], true, true),
            "adapter digest change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &p, 1.25, &[27, 31], true, true),
            "threshold_scale change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &ArkGdnParams { min_evict_pos: 0, ..p }, 1.0, &[27, 31], true, true),
            "min_evict_pos change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &ArkGdnParams { router_mlp_rank: 0, ..p }, 1.0, &[27, 31], true, true),
            "router_mlp_rank change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &ArkGdnParams { router_prior_count: 0.0, ..p }, 1.0, &[27, 31], true, true),
            "router_prior_count change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &ArkGdnParams { router_block_carry: 0.0, ..p }, 1.0, &[27, 31], true, true),
            "router_block_carry change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &ArkGdnParams { allow_neg_eigval: false, ..p }, 1.0, &[27, 31], true, true),
            "allow_neg_eigval change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &p, 1.0, &[31], true, true),
            "keep_reader_layers change must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &p, 1.0, &[27, 31], false, true),
            "tc_prefill toggle must change fingerprint"
        );
        assert_ne!(
            fp_ref,
            fingerprint_with_ark_gdn_parts(base, 0xaaaa, &p, 1.0, &[27, 31], true, false),
            "wy_prefill toggle must change fingerprint"
        );
    }

    #[test]
    fn gpu_disk_roundtrip_restores_ark_gdn_and_grows_pool() {
        use m3tis_cuda::ark_gdn::{ArkGdnForceMode, ArkGdnLayerState, ArkGdnLayerWeights, ArkGdnOps, ArkGdnScratch};
        use m3tis_cuda::linear::LinearKernels;
        use m3tis_cuda::CudaContext;
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();
        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 16,
            r_k: 16,
            r_v: 16,
            rope_theta: 1e7,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 1.0 / 16.0,
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 64,
            router_mlp_rank: 0,
            router_prior_count: 0.0,
            router_block_carry: 0.0,
            allow_neg_eigval: false,
        };
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;
        let t_pre = 112usize;
        let bf16_one = 0x3f80u16;
        let bf16_small = 0x3c80u16; // ~0.015625
        let w = ArkGdnLayerWeights::upload(
            &ctx,
            &stream,
            &vec![bf16_small; params.r_q * params.hidden_size],
            &vec![bf16_small; params.r_q * q_dim],
            &vec![bf16_small; params.r_k * params.hidden_size],
            &vec![bf16_small; params.r_k * kv_dim],
            &vec![bf16_small; params.r_v * params.hidden_size],
            &vec![bf16_small; params.r_v * kv_dim],
            Some(&vec![bf16_one; 256]),
            Some(&vec![bf16_one; 256]),
            &vec![bf16_small; params.nh_kv * params.hidden_size],
            &[-1.0; 2],
            &[-1.0; 2],
            &vec![bf16_small; params.nh_kv * params.hidden_size],
            &[-0.5; 2],
            &vec![0.7; q_dim],
            &vec![bf16_small; params.nh_kv * params.hidden_size],
            &[0.0; 2],
            &[0.2; 10],
            &[-0.5, 0.2],
            &vec![bf16_small; params.nh_q * params.hidden_size],
            &[0.0; 8],
            &[0.1; 8],
        )
        .unwrap();

        let d_x = ctx.alloc_device(t_pre * params.hidden_size * 2).unwrap();
        let d_qkv = ctx.alloc_device(t_pre * qkv_stride * 2).unwrap();
        let d_qn = ctx.alloc_device(256 * 2).unwrap();
        let d_kn = ctx.alloc_device(256 * 2).unwrap();
        let d_out = ctx.alloc_device(t_pre * q_dim * 2).unwrap();
        stream.memset_d32_async(d_x.ptr(), 0x3d80_3d80, d_x.len() / 4).unwrap();
        stream.memset_d32_async(d_qkv.ptr(), 0x3d00_3d00, d_qkv.len() / 4).unwrap();
        stream.memset_d32_async(d_qn.ptr(), 0, d_qn.len() / 4).unwrap();
        stream.memset_d32_async(d_kn.ptr(), 0, d_kn.len() / 4).unwrap();

        let scratch = ArkGdnScratch::new(&ctx, &params, 64).unwrap();
        let mut st_src = ArkGdnLayerState::new(&ctx, &stream, &params, 256, 4).unwrap();
        for pos in (0..t_pre).step_by(64) {
            let c = (t_pre - pos).min(64);
            st_src.ensure_pool_blocks(&ctx, &stream, params.nh_kv * 5).unwrap();
            ops.forward_ark_gdn_prefill_chunk_d256(
                &linear,
                &stream,
                &params,
                &w,
                &st_src,
                &scratch,
                d_x.at(pos * params.hidden_size * 2),
                d_qkv.at(pos * qkv_stride * 2),
                d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                0,
                d_out.at(pos * q_dim * 2),
                c,
                pos,
                0,
                ArkGdnForceMode::Learned,
                1.0,
            )
            .unwrap();
        }
        let ark_snap = st_src.snapshot_to_host(&stream).unwrap();
        assert!(ark_snap.used_blocks >= 8);

        let dir = std::env::temp_dir().join(format!(
            "m3tis_qwen4_gpu_ark_pfx_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let fp = fingerprint_with_ark_gdn_parts(0x9999, 0x1111, &params, 1.0, &[27, 31], true, true);
        let mut snap = sample_snapshot(false, true);
        snap.tokens = (0..t_pre as i32).collect();
        snap.ark_gdn = vec![ark_snap.clone()];
        {
            let mut store =
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
            let meta = DiskPrefixMeta {
                tokens: &snap.tokens,
                vision_spans: &snap.vision_spans,
                pos: snap.tokens.len(),
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: false,
            };
            store.save_stream(&meta, |w| write_payload(w, &snap)).unwrap();
        }
        let mut reopened =
            DiskPrefixStore::open(dir.clone(), DiskEngineKind::Qwen4Exp, fp, 64 << 20).unwrap();
        let (idx, matched) = reopened
            .find_best_keys_filtered(&snap.tokens, &[], 256, true, false)
            .expect("expected persisted GPU Ark-GDN entry");
        assert_eq!(matched, t_pre);
        let (_, body) = reopened.load_stream(idx, read_payload).unwrap();
        let mut st_dst = ArkGdnLayerState::new(&ctx, &stream, &params, 256, 1).unwrap();
        let grew = st_dst.restore_from_host(&ctx, &stream, &body.ark_gdn[0]).unwrap();
        assert!(grew, "restoring disk Ark-GDN snapshot into cap=1 must grow pool");
        let after = st_dst.snapshot_to_host(&stream).unwrap();
        assert_eq!(after.fixed_state, ark_snap.fixed_state);
        assert_eq!(after.kv_lens, ark_snap.kv_lens);
        assert_eq!(after.used_blocks, ark_snap.used_blocks);
        assert_eq!(after.block_table_used, ark_snap.block_table_used);
        assert_eq!(after.global_k_used, ark_snap.global_k_used);
        assert_eq!(after.global_v_used, ark_snap.global_v_used);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_prefix_store_qwen4_ddr5_kv_roundtrip_and_isolation() {
        use m3tis_cuda::tiered_kv::ColdKvFormat;

        // 1. Fingerprint isolation across DDR5 vs BF16 vs WHT-Q4.
        let mk_fp = |fmt: ColdKvFormat| {
            fingerprint_from_identities(
                "qwen4_moe",
                2048,
                0x1111,
                0x2222,
                0x3333,
                0x4444,
                16384,
                TieredKvConfig::tiered(fmt, 64, 2048).with_fp16(),
                64,
                true,
                40,
                "",
                None,
            )
        };
        let fp_ddr5 = mk_fp(ColdKvFormat::CpuDdr5);
        assert_ne!(fp_ddr5, mk_fp(ColdKvFormat::Bf16));
        assert_ne!(fp_ddr5, mk_fp(ColdKvFormat::WhtQ4));
        assert_ne!(fp_ddr5, mk_fp(ColdKvFormat::Int8));
        assert_ne!(fp_ddr5, mk_fp(ColdKvFormat::KVarN2Nested));

        // 2. M3TISPFX v2 disk roundtrip with FLAG_DDR5_KV (with and without MTP cold blocks).
        let dir = std::env::temp_dir().join(format!(
            "m3tis_qwen4_ddr5_pfx_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        for (i, with_mtp) in [false, true].into_iter().enumerate() {
            let sub = dir.join(format!("case_{i}"));
            let mut snap = sample_snapshot(with_mtp, true);
            snap.ddr5_cold_blocks = vec![vec![0x5Au8; 2 * KV_BLOCK_BYTES]];
            if let Some(ref mut m) = snap.mtp {
                m.ddr5_cold_blocks = vec![0xA5u8; KV_BLOCK_BYTES];
            }
            {
                let mut store =
                    DiskPrefixStore::open(sub.clone(), DiskEngineKind::Qwen4Exp, fp_ddr5, 64 << 20)
                        .unwrap();
                let meta = DiskPrefixMeta {
                    tokens: &snap.tokens,
                    vision_spans: &snap.vision_spans,
                    pos: snap.tokens.len(),
                    has_logits: true,
                    has_drafter: with_mtp,
                    has_tiered_kv: true,
                };
                store.save_stream(&meta, |w| write_payload(w, &snap)).unwrap();
            }
            let mut reopened =
                DiskPrefixStore::open(sub.clone(), DiskEngineKind::Qwen4Exp, fp_ddr5, 64 << 20)
                    .unwrap();
            let (idx, matched) = reopened
                .find_best_keys_filtered(&snap.tokens, &[], 64, true, with_mtp)
                .expect("expected persisted DDR5 KV entry");
            assert_eq!(matched, snap.tokens.len());
            let (_, body) = reopened.load_stream(idx, read_payload).unwrap();
            assert_eq!(body.ddr5_cold_blocks, snap.ddr5_cold_blocks);
            if with_mtp {
                assert_eq!(
                    body.mtp.as_ref().unwrap().ddr5_cold_blocks,
                    snap.mtp.as_ref().unwrap().ddr5_cold_blocks
                );
            }
        }

        // 3. Corrupt flag combinations (DDR5 + KV_OFFLOAD or DDR5 + ARK_GDN) must be rejected.
        for (j, bad_flags) in [FLAG_DDR5_KV | FLAG_KV_OFFLOAD, FLAG_DDR5_KV | FLAG_ARK_GDN]
            .into_iter()
            .enumerate()
        {
            let sub = dir.join(format!("bad_{j}"));
            let tokens: Vec<i32> = (0..20).collect();
            let mut store =
                DiskPrefixStore::open(sub.clone(), DiskEngineKind::Qwen4Exp, fp_ddr5, 64 << 20)
                    .unwrap();
            let meta = DiskPrefixMeta {
                tokens: &tokens,
                vision_spans: &[],
                pos: tokens.len(),
                has_logits: true,
                has_drafter: false,
                has_tiered_kv: true,
            };
            store.save_stream(&meta, |w| write_u8(w, bad_flags)).unwrap();
            let (idx, _) = store
                .find_best_keys_filtered(&tokens, &[], 64, true, false)
                .unwrap();
            let err = store.load_stream(idx, read_payload).err().expect("conflicting flags must fail");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
