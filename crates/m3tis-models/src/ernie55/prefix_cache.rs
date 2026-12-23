use super::{
    Dspark, Ernie55Engine, Ernie55State, LoadOptions, Result,
    config::*,
    state::{LayerState, PARTIAL_BANKS},
    weights::{Ernie55Weights, Head},
};
use crate::prefix_disk::{
    DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader, StreamingHasher,
    digest_pack_identity, max_bytes_from_gib,
};
use m3tis_cache::TieredExpertPool;
use m3tis_cuda::{DeviceBuf, Stream};
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::path::Path;

const MIN_TOKENS: usize = 16;
const SWA_ROW_BYTES: usize = KV_RANK * 2;

pub(super) struct PrefixCache {
    slots: usize,
    ram: VecDeque<Snapshot>,
    disk: Option<DiskPrefixStore>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrefixHit {
    pub(super) tokens: usize,
    pub(super) disk: bool,
}

impl PrefixCache {
    pub(super) fn new(
        opts: &LoadOptions,
        config: &[u8],
        weights: &Ernie55Weights,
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
                let mut h = StreamingHasher::new();
                h.update(b"ernie55_pfx_v1");
                h.update(opts.dsa_cache_tag().as_bytes());
                h.update(&crate::prefix_disk::fnv1a_u64(config).to_le_bytes());
                h.update(&weights.source_content_digest.to_le_bytes());
                h.update(&pack_id.to_le_bytes());
                h.update(&[
                    weights.dense_mode as u8,
                    u8::from(matches!(weights.dense.head, Head::Bf16(_))),
                    u8::from(weights.dspark.is_some()),
                    u8::from(weights.has_flashindexer),
                ]);
                let pruned_hash = pool.catalog.pruned_mask_hash();
                if pruned_hash != 0 {
                    h.update(b"reap");
                    h.update(&pruned_hash.to_le_bytes());
                }
                DiskPrefixStore::open(dir.clone(), DiskEngineKind::Ernie55, h.finish(), cap)
            };
            match open() {
                Ok(store) => Some(store),
                Err(err) => {
                    eprintln!("[prefix-disk] ERNIE-5.5 cache unavailable: {err}");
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

    fn remember(&mut self, snapshot: Snapshot) {
        self.ram.retain(|s| s.tokens != snapshot.tokens);
        if self.ram.len() == self.slots {
            self.ram.pop_front();
        }
        self.ram.push_back(snapshot);
    }

    fn restore_longer(
        &mut self,
        stream: &Stream,
        state: &mut Ernie55State,
        draft: Option<&mut Dspark>,
        prompt: &[i32],
        live: PrefixHit,
    ) -> Result<PrefixHit> {
        let ram = self
            .ram
            .iter()
            .enumerate()
            .filter(|(_, snapshot)| {
                snapshot.tokens.len() > live.tokens
                    && prompt.starts_with(&snapshot.tokens)
                    && (prompt.len() > snapshot.tokens.len() || snapshot.layout.has_logits)
            })
            .max_by_key(|(_, snapshot)| snapshot.tokens.len())
            .map(|(i, snapshot)| (i, snapshot.tokens.len()));
        let resident_tokens = ram.map_or(live.tokens, |(_, tokens)| tokens);
        while let Some((index, matched)) = self.disk.as_ref().and_then(|disk| {
            disk.find_best_keys_filtered(prompt, &[], state.max_ctx, true, draft.is_some())
                .filter(|&(_, tokens)| tokens > resident_tokens)
        }) {
            let disk = self.disk.as_mut().unwrap();
            let loaded = disk.load_stream(index, |r| Snapshot::read(r, matched, draft.is_some()));
            match loaded {
                Ok((meta, body))
                    if meta.vision_spans.is_empty()
                        && !meta.has_tiered_kv
                        && meta.has_logits == body.layout.has_logits
                        && meta.has_drafter == body.layout.has_dspark
                        && (matched < prompt.len() || meta.has_logits)
                        && prompt.starts_with(&meta.tokens) =>
                {
                    let snapshot = Snapshot {
                        tokens: meta.tokens,
                        ..body
                    };
                    snapshot.restore(stream, state, draft)?;
                    self.remember(snapshot);
                    return Ok(PrefixHit {
                        tokens: matched,
                        disk: true,
                    });
                }
                Ok(_) => disk.drop_entry(index),
                Err(err) => eprintln!("[prefix-disk] ERNIE-5.5 skipped record: {err}"),
            }
        }
        if let Some((index, tokens)) = ram {
            let snapshot = self.ram.remove(index).unwrap();
            let restored = snapshot.restore(stream, state, draft);
            self.remember(snapshot);
            restored?;
            return Ok(PrefixHit {
                tokens,
                disk: false,
            });
        }
        Ok(live)
    }
}

impl Ernie55Engine {
    pub(super) fn prepare_prefix(&mut self, prompt: &[i32]) -> Result<PrefixHit> {
        let mut live = PrefixHit::default();
        if self.prefix_cache.slots != 0 {
            if self.state.prefix_tokens == prompt
                && self.dspark.as_ref().is_none_or(|draft| {
                    draft.pos == self.state.pos && draft.valid_from <= draft.pos.saturating_sub(SWA)
                })
            {
                return Ok(PrefixHit {
                    tokens: prompt.len(),
                    disk: false,
                });
            }
            let count = self.state.reuse_prefix(prompt);
            if count != 0
                && self
                    .dspark
                    .as_mut()
                    .is_none_or(|draft| draft.rewind(count, prompt.len()))
            {
                live.tokens = count;
            }
        }
        if live.tokens == 0 {
            self.state.reset();
            if let Some(draft) = &mut self.dspark {
                draft.reset();
            }
        }
        if self.prefix_cache.slots == 0 {
            return Ok(live);
        }
        // Give live state precedence on a tie. A longer snapshot can retain the
        // exact prefill logits when the live sequence has already decoded past them.
        self.prefix_cache.restore_longer(
            &self.stream,
            &mut self.state,
            self.dspark.as_mut(),
            prompt,
            live,
        )
    }

    pub(super) fn save_prefix(&mut self, hit: PrefixHit) -> Result<()> {
        let state = &self.state;
        let cache = &mut self.prefix_cache;
        if cache.slots == 0 || state.pos < MIN_TOKENS || state.pos == hit.tokens {
            return Ok(());
        }
        let snapshot = Snapshot::capture(&self.stream, state, self.dspark.as_ref())?;
        if let Some(disk) = &mut cache.disk
            && let Err(err) = disk.save_stream(
                &DiskPrefixMeta {
                    tokens: &snapshot.tokens,
                    vision_spans: &[],
                    pos: snapshot.layout.pos,
                    has_logits: true,
                    has_drafter: snapshot.layout.has_dspark,
                    has_tiered_kv: false,
                },
                |w| snapshot.write(w),
            )
        {
            eprintln!("[prefix-disk] ERNIE-5.5 could not save snapshot: {err}");
        }
        cache.remember(snapshot);
        Ok(())
    }
}

pub(super) struct Snapshot {
    tokens: Vec<i32>,
    layout: Layout,
    payload: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
struct Layout {
    pos: usize,
    nc: usize,
    rem: usize,
    swa_len: usize,
    has_dspark: bool,
    dspark_swa_len: usize,
    has_logits: bool,
}

impl Layout {
    fn new(pos: usize, has_dspark: bool, has_logits: bool) -> Self {
        Self {
            pos,
            nc: pos / C128,
            rem: pos % C128,
            swa_len: pos.min(SWA),
            has_dspark,
            dspark_swa_len: if has_dspark { pos.min(SWA) } else { 0 },
            has_logits,
        }
    }

    fn bytes(&self) -> usize {
        37 * (self.nc * SWA_ROW_BYTES + self.swa_len * SWA_ROW_BYTES + self.rem * KV_RANK * 8)
            + 6 * self.pos * (MLA_STRIDE + IDX_DIM) * 2
            + usize::from(self.has_logits) * VOCAB * 4
            + DRAFT_LAYERS * self.dspark_swa_len * SWA_ROW_BYTES
    }

    fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        for n in [self.pos, self.nc, self.rem, self.swa_len] {
            crate::prefix_disk::write_u32_le(w, n as u32)?;
        }
        w.write_all(&[u8::from(self.has_dspark)])?;
        crate::prefix_disk::write_u32_le(w, self.dspark_swa_len as u32)?;
        w.write_all(&[u8::from(self.has_logits)])
    }

    fn for_each_region(
        &self,
        state: &Ernie55State,
        draft: Option<&Dspark>,
        mut copy: impl FnMut(&DeviceBuf, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let ring = |copy: &mut dyn FnMut(&DeviceBuf, usize, usize) -> Result<()>,
                    buf: &DeviceBuf,
                    len: usize|
         -> Result<()> {
            let start = (self.pos - len) % SWA_RING;
            let first = len.min(SWA_RING - start);
            copy(buf, start * SWA_ROW_BYTES, first * SWA_ROW_BYTES)?;
            copy(buf, 0, (len - first) * SWA_ROW_BYTES)
        };
        for layer in &state.layers {
            if let LayerState::Hca(hca) = layer {
                if self.nc != 0 {
                    copy(
                        hca.comp_kv_cache
                            .as_ref()
                            .ok_or("missing ERNIE-5.5 compressed cache")?,
                        0,
                        self.nc * SWA_ROW_BYTES,
                    )?;
                }
                ring(&mut copy, &hca.swa_kv_cache, self.swa_len)?;
                let bank = self.nc % PARTIAL_BANKS;
                copy(&hca.partial_kv[bank], 0, self.rem * KV_RANK * 4)?;
                copy(&hca.partial_score[bank], 0, self.rem * KV_RANK * 4)?;
            }
        }
        for layer in &state.layers {
            if let LayerState::Mla(mla) = layer {
                copy(&mla.mla_cache, 0, self.pos * MLA_STRIDE * 2)?;
                copy(&mla.idx_k_cache, 0, self.pos * IDX_DIM * 2)?;
            }
        }
        if self.has_logits {
            copy(&state.last_logits, 0, VOCAB * 4)?;
        }
        if let Some(draft) = draft {
            for buf in &draft.rings {
                ring(&mut copy, buf, self.dspark_swa_len)?;
            }
        }
        Ok(())
    }
}

impl Snapshot {
    fn read(r: &mut PayloadReader<'_>, pos: usize, has_dspark: bool) -> io::Result<Self> {
        use crate::prefix_disk::{read_u8, read_u32_le};
        fn read_bool(r: &mut PayloadReader<'_>) -> io::Result<bool> {
            match read_u8(r)? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid ERNIE-5.5 prefix flag",
                )),
            }
        }
        let layout = Layout {
            pos: read_u32_le(r)? as usize,
            nc: read_u32_le(r)? as usize,
            rem: read_u32_le(r)? as usize,
            swa_len: read_u32_le(r)? as usize,
            has_dspark: read_bool(r)?,
            dspark_swa_len: read_u32_le(r)? as usize,
            has_logits: read_bool(r)?,
        };
        if layout != Layout::new(pos, has_dspark, layout.has_logits)
            || r.remaining() != layout.bytes() as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ERNIE-5.5 prefix layout",
            ));
        }
        let mut payload = vec![0; layout.bytes()];
        r.read_exact(&mut payload)?;
        Ok(Self {
            tokens: Vec::new(),
            layout,
            payload,
        })
    }

    fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        self.layout.write(w)?;
        w.write_all(&self.payload)
    }

    pub(super) fn capture(
        stream: &Stream,
        state: &Ernie55State,
        draft: Option<&Dspark>,
    ) -> Result<Self> {
        let layout = Layout::new(state.pos, draft.is_some(), true);
        let mut payload = vec![0; layout.bytes()];
        let mut next = payload.as_mut_slice();
        let copied = layout.for_each_region(state, draft, |buf, off, n| {
            if n != 0 {
                let (bytes, tail) = std::mem::take(&mut next).split_at_mut(n);
                next = tail;
                // The snapshot owns the destination until the stream drains.
                unsafe { stream.dtoh_async(bytes.as_mut_ptr(), buf.at(off), n)? };
            }
            Ok(())
        });
        let synced = stream.synchronize();
        copied?;
        synced?;
        debug_assert!(next.is_empty());
        Ok(Self {
            tokens: state.prefix_tokens.clone(),
            layout,
            payload,
        })
    }

    pub(super) fn restore(
        &self,
        stream: &Stream,
        state: &mut Ernie55State,
        draft: Option<&mut Dspark>,
    ) -> Result<()> {
        let mut next = self.payload.as_slice();
        let copied = self
            .layout
            .for_each_region(state, draft.as_deref(), |buf, off, n| {
                if n != 0 {
                    let (bytes, tail) = next.split_at(n);
                    next = tail;
                    // The snapshot keeps the source alive until the stream drains.
                    unsafe { stream.htod_async(buf.at(off), bytes.as_ptr(), n)? };
                }
                Ok(())
            });
        let synced = stream.synchronize();
        copied?;
        synced?;
        debug_assert!(next.is_empty());
        state.restore_prefix(&self.tokens);
        if let Some(draft) = draft {
            draft.pos = self.layout.pos;
            draft.valid_from = draft.pos - self.layout.dspark_swa_len;
        }
        Ok(())
    }
}
