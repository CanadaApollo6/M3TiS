//! RAM + `M3TISPFX` v2 persistent NVMe disk prefix cache for Nemotron-H.
//!
//! Snapshots every Mamba-2 `(conv_state, ssm_state)`, every NoPE-GQA `(k_cache[..pos], v_cache[..pos])`,
//! and `last_logits` keyed by config, shard filesystem metadata, and loaded tensor content fingerprint.

use super::config::NemotronHConfig;
use super::state::NemotronHState;
use super::weights::NemotronHWeights;
use crate::engine::LoadOptions;
use crate::prefix_disk::{
    DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader, StreamingHasher,
    fnv1a_u64, max_bytes_from_gib, read_u8, read_u32_le, write_u32_le,
};
use m3tis_cuda::nemotron_h_ops::{CONV_DIM, STATE_SIZE};
use m3tis_cuda::{DeviceBuf, Stream};
use std::collections::VecDeque;
use std::error::Error;
use std::io::{self, Read, Write};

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

impl PrefixCache {
    pub(super) fn new(opts: &LoadOptions, cfg: &NemotronHConfig, weights: &NemotronHWeights) -> Self {
        let disk = (|| {
            let dir = opts.prefix_cache_dir.as_ref()?;
            let cap = max_bytes_from_gib(opts.prefix_cache_max_gib)?;
            let mut h = StreamingHasher::new();
            h.update(b"nemotron_h_pfx_v2");
            h.update(&fnv1a_u64(&cfg.config_raw).to_le_bytes());
            h.update(&fnv1a_u64(&cfg.gen_config_raw).to_le_bytes());
            h.update(&weights.source_content_digest.to_le_bytes());
            h.update(&[weights.dense_mode as u8, u8::from(weights.is_exl3)]);
            match DiskPrefixStore::open(dir.clone(), DiskEngineKind::NemotronH, h.finish(), cap) {
                Ok(store) => Some(store),
                Err(err) => {
                    eprintln!("[prefix-disk] Nemotron-H cache unavailable: {err}");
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
        self.ram.retain(|s| s.tokens != snapshot.tokens);
        if self.ram.len() == self.slots {
            self.ram.pop_front();
        }
        self.ram.push_back(snapshot);
    }

    pub(super) fn prepare(
        &mut self,
        stream: &Stream,
        cfg: &NemotronHConfig,
        state: &mut NemotronHState,
        prompt: &[i32],
    ) -> Result<PrefixHit> {
        let mut live = PrefixHit::default();
        if self.slots != 0
            && state.pos > 0
            && state.pos <= prompt.len()
            && prompt[..state.pos] == state.prefix_tokens[..state.pos]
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
                    && (n < prompt.len() || snap.layout.has_logits)
            })
            .max_by_key(|(_, snap)| snap.tokens.len())
            .map(|(i, snap)| (i, snap.tokens.len()));

        let resident_tokens = ram.map_or(live.tokens, |(_, n)| n);

        while let Some((index, matched)) = self.disk.as_ref().and_then(|disk| {
            disk.find_best_keys_filtered(prompt, &[], state.max_ctx, true, false)
                .filter(|&(_, n)| n > resident_tokens)
        }) {
            let disk = self.disk.as_mut().unwrap();
            let loaded = disk.load_stream(index, |r| Snapshot::read(r, cfg, matched));
            match loaded {
                Ok((meta, body))
                    if !meta.has_tiered_kv
                        && !meta.has_drafter
                        && meta.vision_spans.is_empty()
                        && meta.has_logits == body.layout.has_logits
                        && (matched < prompt.len() || meta.has_logits)
                        && prompt.starts_with(&meta.tokens) =>
                {
                    let snapshot = Snapshot {
                        tokens: meta.tokens,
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
                Err(err) => eprintln!("[prefix-disk] Nemotron-H skipped record: {err}"),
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
        cfg: &NemotronHConfig,
        state: &NemotronHState,
        hit: PrefixHit,
    ) -> Result<()> {
        if self.slots == 0 || state.pos < MIN_TOKENS || state.pos == hit.tokens || !state.has_logits {
            return Ok(());
        }
        let snapshot = Snapshot::capture(stream, cfg, state)?;
        if let Some(disk) = &mut self.disk
            && let Err(err) = disk.save_stream(
                &DiskPrefixMeta {
                    tokens: &snapshot.tokens,
                    vision_spans: &[],
                    pos: snapshot.layout.pos,
                    has_logits: snapshot.layout.has_logits,
                    has_drafter: false,
                    has_tiered_kv: false,
                },
                |w| snapshot.write(w),
            )
        {
            eprintln!("[prefix-disk] Nemotron-H could not save snapshot: {err}");
        }
        self.remember(snapshot);
        Ok(())
    }
}

struct Snapshot {
    tokens: Vec<i32>,
    layout: Layout,
    payload: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
struct Layout {
    pos: usize,
    has_logits: bool,
}

impl Layout {
    fn payload_bytes(&self, cfg: &NemotronHConfig) -> usize {
        let conv_bytes = (cfg.conv_kernel - 1) * CONV_DIM * 4;
        let ssm_bytes = STATE_SIZE * 4;
        let mamba_total = cfg.num_mamba_layers * (conv_bytes + ssm_bytes);
        let kv_bytes = self.pos * cfg.attn_kv_dim() * 2;
        let attn_total = cfg.num_attn_layers * 2 * kv_bytes;
        let logits_bytes = usize::from(self.has_logits) * cfg.vocab_size * 4;
        mamba_total + attn_total + logits_bytes
    }

    fn for_each_region(
        &self,
        cfg: &NemotronHConfig,
        state: &NemotronHState,
        mut copy: impl FnMut(&DeviceBuf, usize) -> Result<()>,
    ) -> Result<()> {
        let conv_bytes = (cfg.conv_kernel - 1) * CONV_DIM * 4;
        let ssm_bytes = STATE_SIZE * 4;
        for m in &state.mamba_layers {
            copy(&m.conv_state, conv_bytes)?;
            copy(&m.ssm_state, ssm_bytes)?;
        }
        let kv_bytes = self.pos * cfg.attn_kv_dim() * 2;
        for a in &state.attn_layers {
            copy(&a.k_cache, kv_bytes)?;
            copy(&a.v_cache, kv_bytes)?;
        }
        if self.has_logits {
            copy(&state.last_logits, cfg.vocab_size * 4)?;
        }
        Ok(())
    }
}

impl Snapshot {
    fn capture(stream: &Stream, cfg: &NemotronHConfig, state: &NemotronHState) -> Result<Self> {
        let layout = Layout {
            pos: state.pos,
            has_logits: state.has_logits,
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
            layout,
            payload,
        })
    }

    fn restore(&self, stream: &Stream, cfg: &NemotronHConfig, state: &mut NemotronHState) -> Result<()> {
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
        debug_assert_eq!(off, payload_len_check(&self.payload));
        state.pos = self.layout.pos;
        state.prefix_tokens = self.tokens.clone();
        state.has_logits = self.layout.has_logits;
        Ok(())
    }

    fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        write_u32_le(w, self.layout.pos as u32)?;
        w.write_all(&[u8::from(self.layout.has_logits)])?;
        w.write_all(&self.payload)
    }

    fn read(r: &mut PayloadReader<'_>, cfg: &NemotronHConfig, pos: usize) -> io::Result<Self> {
        let layout_pos = read_u32_le(r)? as usize;
        let has_logits = match read_u8(r)? {
            0 => false,
            1 => true,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid Nemotron-H prefix flag",
                ));
            }
        };
        let layout = Layout {
            pos: layout_pos,
            has_logits,
        };
        let expect = layout.payload_bytes(cfg);
        if layout.pos != pos || r.remaining() != expect as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Nemotron-H prefix layout",
            ));
        }
        let mut payload = vec![0u8; expect];
        r.read_exact(&mut payload)?;
        Ok(Self {
            tokens: Vec::new(),
            layout,
            payload,
        })
    }
}

#[inline]
fn payload_len_check(p: &[u8]) -> usize {
    p.len()
}
