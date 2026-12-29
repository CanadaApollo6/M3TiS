//! RAM + `M3TISPFX` v2 NVMe disk prefix cache for Mistral 5 (`NemoChonk`).
//!
//! Snapshots all recurrent GDP conv/SSM states, DSA FP8/BF16 KV + indexer K caches,
//! `last_h` / `last_logits`, and optional MTP DSA KV/indexer + `mtp.pos` + `mtp.last_h`.
//! Supports multimodal prompts via `VisionSpanKey` compatibility checks.

use super::config::Mistral5Config;
use super::state::Mistral5State;
use super::weights::Mistral5Weights;
use crate::engine::LoadOptions;
use crate::prefix_disk::{
    DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader, StreamingHasher,
    digest_pack_identity, max_bytes_from_gib, read_u8, read_u32_le, write_u32_le,
};
use crate::vision::{VisionSpanKey, VisionSpec, vision_prefix_keys_compatible};
use m3tis_cache::TieredExpertPool;
use m3tis_cuda::{DeviceBuf, Stream};
use std::collections::VecDeque;
use std::error::Error;
use std::io::{self, Read, Write};
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MIN_TOKENS: usize = 16;

#[derive(Clone, Copy, Default)]
pub(super) struct PrefixHit {
    pub(super) tokens: usize,
    pub(super) disk: bool,
}

pub(super) struct PrefixCache {
    slots: usize,
    ram: VecDeque<Snapshot>,
    disk: Option<DiskPrefixStore>,
}

/// Everything a saved prefix depends on. Loads without an adapter keep the fingerprint they had
/// before adapters existed.
fn fingerprint(
    params_raw: &[u8],
    source_content_digest: u64,
    pack_id: u64,
    mask_hash: u64,
    settings: [u8; 4],
    vision_tag: Option<&str>,
    adapter_digest: Option<u64>,
) -> u64 {
    let mut h = StreamingHasher::new();
    h.update(b"mistral5_pfx_v1");
    h.update(&crate::prefix_disk::fnv1a_u64(params_raw).to_le_bytes());
    h.update(&source_content_digest.to_le_bytes());
    h.update(&pack_id.to_le_bytes());
    if mask_hash != 0 {
        h.update(&mask_hash.to_le_bytes());
    }
    h.update(&settings);
    if let Some(tag) = vision_tag {
        h.update(tag.as_bytes());
    }
    if let Some(digest) = adapter_digest {
        h.update(b"peft_lora");
        h.update(&digest.to_le_bytes());
    }
    h.finish()
}

impl PrefixCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        opts: &LoadOptions,
        params_raw: &[u8],
        weights: &Mistral5Weights,
        vision: Option<&VisionSpec>,
        pack: &Path,
        pack_meta: Option<&std::fs::Metadata>,
        pool: &TieredExpertPool,
    ) -> Self {
        let disk = (|| {
            let meta = pack_meta?;
            let dir = opts.prefix_cache_dir.as_ref()?;
            let cap = max_bytes_from_gib(opts.prefix_cache_max_gib)?;
            let open = || {
                let pack_id = digest_pack_identity(pack, pool.pack_fd(), meta, &pool.catalog)?;
                let settings = [
                    weights.dense_mode as u8,
                    u8::from(weights.head_q4),
                    u8::from(weights.mtp.is_some()),
                    weights.prune_dense_exp,
                ];
                let digest = fingerprint(
                    params_raw,
                    weights.source_content_digest,
                    pack_id,
                    pool.catalog.pruned_mask_hash(),
                    settings,
                    vision.map(VisionSpec::fingerprint_tag).as_deref(),
                    weights.adapter_digest,
                );
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Mistral5, digest, cap)
            };
            match open() {
                Ok(store) => Some(store),
                Err(err) => {
                    eprintln!("[prefix-disk] Mistral 5 cache unavailable: {err}");
                    None
                }
            }
        })();
        Self {
            slots: opts.prefix_cache_slots,
            ram: VecDeque::new(),
            disk,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.slots != 0
    }

    fn remember(&mut self, snapshot: Snapshot) {
        self.ram
            .retain(|s| !(s.tokens == snapshot.tokens && s.vision_spans == snapshot.vision_spans));
        if self.ram.len() == self.slots {
            self.ram.pop_front();
        }
        self.ram.push_back(snapshot);
    }

    pub(super) fn prepare(
        &mut self,
        stream: &Stream,
        cfg: &Mistral5Config,
        state: &mut Mistral5State,
        prompt: &[i32],
        req_keys: &[VisionSpanKey],
    ) -> Result<PrefixHit> {
        let mut live = PrefixHit::default();
        if self.slots != 0
            && state.pos > 0
            && state.pos <= prompt.len()
            && prompt[..state.pos] == state.prefix_tokens[..state.pos]
            && vision_prefix_keys_compatible(state.pos, &state.vision_spans, req_keys)
            && (state.pos < prompt.len() || state.has_logits)
        {
            live.tokens = state.pos;
        }
        if live.tokens == prompt.len() {
            return Ok(live);
        }
        if live.tokens == 0 {
            state.reset(stream)?;
        }
        if self.slots == 0 {
            return Ok(live);
        }

        let ram = self
            .ram
            .iter()
            .enumerate()
            .filter(|(_, snap)| {
                let n = snap.tokens.len();
                n > live.tokens
                    && n <= prompt.len()
                    && prompt[..n] == snap.tokens[..]
                    && vision_prefix_keys_compatible(n, &snap.vision_spans, req_keys)
                    && (n < prompt.len() || snap.layout.has_logits)
            })
            .max_by_key(|(_, snap)| snap.tokens.len())
            .map(|(i, snap)| (i, snap.tokens.len()));

        let resident_tokens = ram.map_or(live.tokens, |(_, n)| n);
        let has_mtp = state.mtp.is_some();

        while let Some((index, matched)) = self.disk.as_ref().and_then(|disk| {
            disk.find_best_keys_filtered(prompt, req_keys, state.max_ctx, true, has_mtp)
                .filter(|&(_, n)| n > resident_tokens)
        }) {
            let disk = self.disk.as_mut().unwrap();
            let loaded = disk.load_stream(index, |r| Snapshot::read(r, cfg, matched, has_mtp));
            match loaded {
                Ok((meta, body))
                    if !meta.has_tiered_kv
                        && meta.has_logits == body.layout.has_logits
                        && meta.has_drafter == body.layout.has_mtp
                        && (matched < prompt.len() || meta.has_logits)
                        && prompt.starts_with(&meta.tokens)
                        && vision_prefix_keys_compatible(matched, &meta.vision_spans, req_keys) =>
                {
                    let snapshot = Snapshot {
                        tokens: meta.tokens,
                        vision_spans: meta.vision_spans,
                        ..body
                    };
                    snapshot.restore(stream, cfg, state)?;
                    self.remember(snapshot);
                    return Ok(PrefixHit {
                        tokens: matched,
                        disk: true,
                    });
                }
                Ok(_) => disk.drop_entry(index),
                Err(err) => eprintln!("[prefix-disk] Mistral 5 skipped record: {err}"),
            }
        }

        if let Some((index, tokens)) = ram {
            let snapshot = self.ram.remove(index).unwrap();
            let res = snapshot.restore(stream, cfg, state);
            self.remember(snapshot);
            res?;
            return Ok(PrefixHit {
                tokens,
                disk: false,
            });
        }
        Ok(live)
    }

    pub(super) fn save(
        &mut self,
        stream: &Stream,
        cfg: &Mistral5Config,
        state: &Mistral5State,
        hit: PrefixHit,
    ) -> Result<()> {
        if self.slots == 0 || state.pos < MIN_TOKENS || state.pos == hit.tokens || !state.has_logits
        {
            return Ok(());
        }
        let snapshot = Snapshot::capture(stream, cfg, state)?;
        if let Some(disk) = &mut self.disk
            && let Err(err) = disk.save_stream(
                &DiskPrefixMeta {
                    tokens: &snapshot.tokens,
                    vision_spans: &snapshot.vision_spans,
                    pos: snapshot.layout.pos,
                    has_logits: snapshot.layout.has_logits,
                    has_drafter: snapshot.layout.has_mtp,
                    has_tiered_kv: false,
                },
                |w| snapshot.write(w),
            )
        {
            eprintln!("[prefix-disk] Mistral 5 could not save snapshot: {err}");
        }
        self.remember(snapshot);
        Ok(())
    }
}

struct Snapshot {
    tokens: Vec<i32>,
    vision_spans: Vec<VisionSpanKey>,
    layout: Layout,
    payload: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
struct Layout {
    pos: usize,
    has_logits: bool,
    has_mtp: bool,
    mtp_pos: usize,
}

impl Layout {
    fn payload_bytes(&self, cfg: &Mistral5Config) -> usize {
        let conv_bytes = cfg.gdp_conv_dim() * 3 * 2;
        let ssm_bytes = cfg.gdp_n_v_heads * 64 * 128 * 4;
        let gdp_total = cfg.num_gdp_layers * (conv_bytes + ssm_bytes);
        let kv_row = if cfg.dsa_fp8_kv_cache { 528 } else { 512 * 2 };
        let dsa_total = cfg.num_dsa_layers * self.pos * (kv_row + 132);
        let tail = cfg.dim * 2 + usize::from(self.has_logits) * cfg.vocab_size * 4;
        let mtp_total = if self.has_mtp {
            let mtp_kv_row = cfg
                .mtp
                .as_ref()
                .map_or(512 * 2, |m| if m.dsa_fp8_kv_cache { 528 } else { 512 * 2 });
            self.mtp_pos * (mtp_kv_row + 132) + cfg.dim * 2
        } else {
            0
        };
        gdp_total + dsa_total + tail + mtp_total
    }

    fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        write_u32_le(w, self.pos as u32)?;
        w.write_all(&[u8::from(self.has_logits), u8::from(self.has_mtp)])?;
        write_u32_le(w, self.mtp_pos as u32)
    }

    fn for_each_region(
        &self,
        cfg: &Mistral5Config,
        state: &Mistral5State,
        mut copy: impl FnMut(&DeviceBuf, usize) -> Result<()>,
    ) -> Result<()> {
        let conv_bytes = cfg.gdp_conv_dim() * 3 * 2;
        let ssm_bytes = cfg.gdp_n_v_heads * 64 * 128 * 4;
        for g in &state.gdp_layers {
            copy(&g.conv_state, conv_bytes)?;
            copy(&g.ssm_state, ssm_bytes)?;
        }
        let kv_row = if cfg.dsa_fp8_kv_cache { 528 } else { 512 * 2 };
        for d in &state.dsa_layers {
            copy(&d.kv_cache, self.pos * kv_row)?;
            copy(&d.idx_k_cache, self.pos * 132)?;
        }
        copy(&state.last_h, cfg.dim * 2)?;
        if self.has_logits {
            copy(&state.last_logits, cfg.vocab_size * 4)?;
        }
        if self.has_mtp {
            let mtp = state.mtp.as_ref().ok_or("missing MTP state in snapshot")?;
            let mtp_kv_row = if mtp.dsa.fp8_kv { 528 } else { 512 * 2 };
            copy(&mtp.dsa.kv_cache, self.mtp_pos * mtp_kv_row)?;
            copy(&mtp.dsa.idx_k_cache, self.mtp_pos * 132)?;
            copy(&mtp.last_h, cfg.dim * 2)?;
        }
        Ok(())
    }
}

impl Snapshot {
    fn capture(stream: &Stream, cfg: &Mistral5Config, state: &Mistral5State) -> Result<Self> {
        let layout = Layout {
            pos: state.pos,
            has_logits: state.has_logits,
            has_mtp: state.mtp.is_some(),
            mtp_pos: state.mtp.as_ref().map_or(0, |m| m.pos),
        };
        let mut payload = vec![0u8; layout.payload_bytes(cfg)];
        let mut off = 0usize;
        layout.for_each_region(cfg, state, |buf, bytes| {
            if bytes > 0 {
                unsafe {
                    stream.dtoh_async(payload[off..].as_mut_ptr(), buf.ptr(), bytes)?;
                }
                off += bytes;
            }
            Ok(())
        })?;
        stream.synchronize()?;
        debug_assert_eq!(off, payload.len());
        Ok(Self {
            tokens: state.prefix_tokens[..state.pos].to_vec(),
            vision_spans: state.vision_spans.clone(),
            layout,
            payload,
        })
    }

    fn restore(&self, stream: &Stream, cfg: &Mistral5Config, state: &mut Mistral5State) -> Result<()> {
        let mut off = 0usize;
        self.layout.for_each_region(cfg, state, |buf, bytes| {
            if bytes > 0 {
                unsafe {
                    stream.htod_async(buf.ptr(), self.payload[off..].as_ptr(), bytes)?;
                }
                off += bytes;
            }
            Ok(())
        })?;
        stream.synchronize()?;
        debug_assert_eq!(off, self.payload.len());
        state.pos = self.layout.pos;
        state.prefix_tokens = self.tokens.clone();
        state.vision_spans = self.vision_spans.clone();
        state.has_logits = self.layout.has_logits;
        if let Some(m) = &mut state.mtp {
            m.pos = self.layout.mtp_pos;
        }
        Ok(())
    }

    fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        self.layout.write(w)?;
        w.write_all(&self.payload)
    }

    fn read(
        r: &mut PayloadReader<'_>,
        cfg: &Mistral5Config,
        pos: usize,
        has_mtp: bool,
    ) -> io::Result<Self> {
        fn read_bool(r: &mut PayloadReader<'_>) -> io::Result<bool> {
            match read_u8(r)? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid Mistral 5 prefix flag",
                )),
            }
        }
        let layout = Layout {
            pos: read_u32_le(r)? as usize,
            has_logits: read_bool(r)?,
            has_mtp: read_bool(r)?,
            mtp_pos: read_u32_le(r)? as usize,
        };
        if layout.pos != pos
            || layout.has_mtp != has_mtp
            || layout.mtp_pos > pos
            || r.remaining() != layout.payload_bytes(cfg) as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Mistral 5 prefix layout",
            ));
        }
        let mut payload = vec![0u8; layout.payload_bytes(cfg)];
        r.read_exact(&mut payload)?;
        Ok(Self {
            tokens: Vec::new(),
            vision_spans: Vec::new(),
            layout,
            payload,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_prefix_fingerprint_separates_adapters_and_keeps_the_old_one() {
        let (params, source, pack) = (b"{\"dim\": 256}".as_slice(), 0x1122_3344_5566_7788u64, 0x99aau64);
        let settings = [1u8, 0, 1, 112];
        for (mask, vision) in [(0, None), (7, None), (0, Some("pixtral")), (7, Some("pixtral"))] {
            let print = |adapter| fingerprint(params, source, pack, mask, settings, vision, adapter);
            // The bytes hashed before adapters existed. Changing them orphans every saved prefix.
            let mut old = b"mistral5_pfx_v1".to_vec();
            old.extend(crate::prefix_disk::fnv1a_u64(params).to_le_bytes());
            old.extend(source.to_le_bytes());
            old.extend(pack.to_le_bytes());
            if mask != 0 {
                old.extend(mask.to_le_bytes());
            }
            old.extend(settings);
            old.extend(vision.unwrap_or("").as_bytes());
            let mut h = StreamingHasher::new();
            h.update(&old);
            assert_eq!(print(None), h.finish());

            // An adapter always counts, even with a digest of zero.
            let all = [print(None), print(Some(0)), print(Some(1)), print(Some(2))];
            for (i, a) in all.iter().enumerate() {
                assert!(all[..i].iter().all(|b| a != b), "{all:x?}");
            }
            assert_eq!(print(Some(1)), all[2]);
        }
    }
}
