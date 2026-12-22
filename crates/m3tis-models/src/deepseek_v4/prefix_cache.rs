use super::{engram::NgramHashSnapshot, *};
use crate::prefix_disk::{
    DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader, StreamingHasher,
    digest_pack_identity, max_bytes_from_gib,
};
use std::collections::VecDeque;
use std::io::{self, Read};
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
    pub fn new(
        opts: &LoadOptions,
        raw: &[u8],
        weights: &Weights,
        pack: &Path,
        meta: &std::fs::Metadata,
        pool: &TieredExpertPool,
    ) -> Self {
        let disk = (|| {
            if opts.prefix_cache_slots == 0 {
                return None;
            }
            let dir = opts.prefix_cache_dir.as_ref()?;
            let cap = max_bytes_from_gib(opts.prefix_cache_max_gib)?;
            let mut h = StreamingHasher::new();
            h.update(b"deepseek_v4_pfx_v2");
            h.update(raw);
            h.update(&weights.digest.to_le_bytes());
            h.update(&pool.catalog.pruned_mask_hash().to_le_bytes());
            let pack_id = digest_pack_identity(pack, pool.pack_fd(), meta, &pool.catalog)
                .inspect_err(|e| eprintln!("[deepseek_v4] disk prefix disabled: {e}"))
                .ok()?;
            h.update(&pack_id.to_le_bytes());
            match DiskPrefixStore::open(dir.clone(), DiskEngineKind::DeepseekV4, h.finish(), cap) {
                Ok(store) => Some(store),
                Err(err) => {
                    eprintln!("[prefix-disk] DeepSeek cache unavailable: {err}");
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
        cfg: &DeepseekV4Config,
        state: &mut State,
        prompt: &[i32],
    ) -> Result<PrefixHit> {
        let mut live = PrefixHit::default();
        if self.slots != 0
            && state.pos > 0
            && state.pos <= prompt.len()
            && prompt[..state.pos] == state.prefix_tokens[..state.pos]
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
                n > live.tokens && n <= prompt.len() && prompt[..n] == snap.tokens[..]
            })
            .max_by_key(|(_, snap)| snap.tokens.len())
            .map(|(i, snap)| (i, snap.tokens.len()));

        let resident_tokens = ram.map_or(live.tokens, |(_, n)| n);

        while let Some((index, matched)) = self.disk.as_ref().and_then(|disk| {
            disk.find_best_keys_filtered(prompt, &[], state.max_ctx, true, false)
                .filter(|&(_, n)| n > resident_tokens)
        }) {
            let disk = self.disk.as_mut().unwrap();
            let loaded = disk.load_stream(index, |r| Snapshot::read(r, cfg, state, matched));
            match loaded {
                Ok((meta, body))
                    if !meta.has_tiered_kv
                        && !meta.has_drafter
                        && meta.vision_spans.is_empty()
                        && meta.has_logits
                        && meta.tokens.len() == matched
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
                Err(err) => eprintln!("[prefix-disk] DeepSeek skipped record: {err}"),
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
        cfg: &DeepseekV4Config,
        state: &State,
        hit: PrefixHit,
    ) -> Result<()> {
        if self.slots == 0 || state.pos == 0 || state.pos == hit.tokens {
            return Ok(());
        }
        let snapshot = Snapshot::capture(stream, cfg, state)?;
        if let Some(disk) = &mut self.disk
            && let Err(err) = disk.save_stream(
                &DiskPrefixMeta {
                    tokens: &snapshot.tokens,
                    vision_spans: &[],
                    pos: state.pos,
                    has_logits: true,
                    has_drafter: false,
                    has_tiered_kv: false,
                },
                |w| w.write_all(&snapshot.payload),
            )
        {
            eprintln!("[prefix-disk] DeepSeek could not save snapshot: {err}");
        }
        self.remember(snapshot);
        Ok(())
    }
}

struct Snapshot {
    tokens: Vec<i32>,
    payload: Vec<u8>,
}
impl Snapshot {
    fn size(c: &DeepseekV4Config, state: &State, pos: usize) -> usize {
        let tail = state
            .hash
            .as_ref()
            .map_or(0, |h| pos.min(h.tables().layout.max_ngram_size - 1) * 4);
        tail + state.regions(c, pos).iter().map(|(_, n)| n).sum::<usize>()
    }
    fn capture(stream: &Stream, c: &DeepseekV4Config, state: &State) -> Result<Self> {
        let len = Self::size(c, state, state.pos);
        let mut payload = Vec::new();
        payload.try_reserve_exact(len)?;
        payload.resize(len, 0u8);
        let mut off = 0;
        for (buf, n) in state.regions(c, state.pos) {
            if n > 0 {
                unsafe { stream.dtoh_async(payload[off..off + n].as_mut_ptr(), buf.ptr(), n)? };
                off += n
            }
        }
        stream.synchronize()?;
        if let Some(hash) = &state.hash {
            for v in hash.snapshot_tail().tail {
                payload[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4
            }
        }
        Ok(Self {
            tokens: state.prefix_tokens.clone(),
            payload,
        })
    }
    fn restore(&self, stream: &Stream, c: &DeepseekV4Config, state: &mut State) -> Result<()> {
        let pos = self.tokens.len();
        let mut off = 0;
        for (buf, n) in state.regions(c, pos) {
            if n > 0 {
                unsafe { stream.htod_async(buf.ptr(), self.payload[off..off + n].as_ptr(), n)? };
                off += n
            }
        }
        stream.synchronize()?;
        if let Some(hash) = &mut state.hash {
            let tail = self.payload[off..]
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            hash.restore_tail(&NgramHashSnapshot { pos, tail })
                .map_err(|e| e.to_string())?;
        }
        state.pos = pos;
        state.prefix_tokens.clone_from(&self.tokens);
        Ok(())
    }
    fn read(
        r: &mut PayloadReader<'_>,
        c: &DeepseekV4Config,
        state: &State,
        pos: usize,
    ) -> io::Result<Self> {
        let n = Self::size(c, state, pos);
        if r.remaining() != n as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid DeepSeek prefix size",
            ));
        }
        let mut payload = Vec::new();
        payload.try_reserve_exact(n).map_err(io::Error::other)?;
        payload.resize(n, 0u8);
        r.read_exact(&mut payload)?;
        Ok(Self {
            tokens: vec![],
            payload,
        })
    }
}
