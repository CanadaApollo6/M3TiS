use super::{PLE, Qwen4Dims, Result};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_io::{DirectFile, IoRing, IoStats, ReadOp};
use std::{
    collections::{BTreeSet, HashMap},
    os::unix::{fs::FileExt, io::AsRawFd},
    path::Path,
};

const PAGE: usize = 4096;
const BATCH: usize = 128;
pub(super) const TABLE: &str = "ple_embedding.ngram_embedding";
// Leave room for the hash index and LRU in the 256 MiB host budget.
const CAPACITY: usize = 1_000_000;
#[repr(align(4096))]
#[derive(Clone)]
struct Buffer([u8; 2 * PAGE]);

struct Reader {
    // Retire the ring before its destination buffers in case of an undrained I/O error.
    ring: IoRing,
    pages: Vec<Buffer>,
    file: DirectFile,
    tail: Vec<u8>,
    shards: Vec<u64>,
    shard_rows: usize,
    row_bytes: usize,
    sizes: [i64; 16],
    offsets: [i64; 16],
    mult: [i64; 3],
    eos: i32,
    cache: HashMap<usize, (Box<[u8]>, u64)>,
    recent: BTreeSet<(u64, usize)>,
    clock: u64,
}

type Completed = std::result::Result<(Vec<u8>, [i32; 2]), String>;
type Request = (Vec<i32>, [i32; 2], std::sync::mpsc::SyncSender<Completed>);

pub(super) struct Pending(std::sync::mpsc::Receiver<Completed>);
impl Pending {
    pub fn finish(self, history: &mut [i32; 2]) -> Result<Vec<u8>> {
        let (rows, next) = self.0.recv()??;
        *history = next;
        Ok(rows)
    }
    /// `finish` if the worker is done, otherwise hand `self` back.
    pub fn try_finish(self, history: &mut [i32; 2]) -> Result<std::result::Result<Vec<u8>, Self>> {
        match self.0.try_recv() {
            Ok(done) => {
                let (rows, next) = done?;
                *history = next;
                Ok(Ok(rows))
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(Err(self)),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Err("n-gram worker exited".into()),
        }
    }
}

pub(super) struct NgramStore {
    tx: Option<std::sync::mpsc::SyncSender<Request>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for NgramStore {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() { let _ = worker.join(); }
    }
}
impl NgramStore {
    pub fn open(st: &SafetensorsIndex, dir: &Path, eos: i32, dims: Qwen4Dims) -> Result<Self> {
        let base = format!("{PLE}.{TABLE}");
        let path = dir.join("ngram_embedding.safetensors");
        let row_words = dims.ngram_row_words;
        let row_bytes = dims.ngram_row_bytes;
        let mut shards = Vec::with_capacity(128);
        let mut ngram_shard_idx: Option<usize> = None;
        let mut shard_rows: Option<usize> = None;
        for i in 0..128 {
            let loc = st.get(&format!("{base}.shard_{i}.trellis"))?;
            if loc.shape.len() != 2
                || loc.shape[0] == 0
                || loc.shape[1] != row_words
                || loc.dtype != "I16"
                || st.shards[loc.shard_idx] != path
            {
                return Err(format!("invalid n-gram shard {i}").into());
            }
            if let Some(expected_rows) = shard_rows {
                if loc.shape[0] != expected_rows {
                    return Err(format!("n-gram shard {i} row count mismatch").into());
                }
            } else {
                shard_rows = Some(loc.shape[0]);
            }
            if let Some(prev) = ngram_shard_idx {
                if prev != loc.shard_idx {
                    return Err(format!("n-gram shard {i} spans multiple files").into());
                }
            } else {
                ngram_shard_idx = Some(loc.shard_idx);
            }
            shards.push(loc.file_offset);
        }
        let shard_rows = shard_rows.ok_or("missing n-gram shards")?;
        let st_file = st.shard_file(ngram_shard_idx.ok_or("missing n-gram shards")?)?;
        // Reopen O_DIRECT from the already-indexed shard fd so both the worker ring and tail
        // reads are pinned to the exact inode hashed by `st.shards_meta_digest()`.
        let file = DirectFile::open_from_fd(st_file.as_raw_fd())?;
        fn params<const N: usize>(st: &SafetensorsIndex, name: String) -> Result<[i64; N]> {
            let loc = st.get(&name)?;
            if loc.shape != [N] || loc.dtype != "I64" {
                return Err(format!("invalid {name}").into());
            }
            let raw = st.read_vec(&name)?;
            Ok(std::array::from_fn(|i| {
                i64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap())
            }))
        }
        let sizes = params(st, format!("{base}.head_vocab_sizes"))?;
        let offsets = params(st, format!("{base}.head_offsets"))?;
        for (&sz, &off) in sizes.iter().zip(&offsets) {
            if sz <= 0
                || off < 0
                || off
                    .checked_add(sz)
                    .is_none_or(|n| n > 128 * shard_rows as i64)
            {
                return Err("n-gram head outside table".into());
            }
        }
        // O_DIRECT cannot return a full page past EOF. Keep the final partial page once from
        // the same indexed descriptor (no pathname reopen).
        let mut tail = vec![0; file.len as usize % PAGE];
        let tail_start = file.len - tail.len() as u64;
        if !tail.is_empty() {
            st_file.read_exact_at(&mut tail, tail_start)?;
        }
        let mult = params(st, format!("{base}.layer_multipliers"))?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Request>(1);
        let (ready, started) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::Builder::new().name("m3tis-ngram".into()).spawn(move || {
            let ring = match IoRing::new(BATCH as u32, false) {
                Ok(ring) => ring,
                Err(e) => { let _ = ready.send(Err(e)); return; }
            };
            let mut reader = Reader {
                ring,
                pages: vec![Buffer([0; 2 * PAGE]); BATCH],
                file,
                tail,
                shards,
                shard_rows,
                row_bytes,
                sizes,
                offsets,
                mult,
                eos,
                cache: HashMap::new(),
                recent: BTreeSet::new(),
                clock: 0,
            };

            if ready.send(Ok(())).is_err() { return; }
            for (tokens, mut history, reply) in rx {
                let result = reader.gather(&tokens, &mut history)
                    .map(|bytes| (bytes, history)).map_err(|e| e.to_string());
                let _ = reply.send(result);
            }
        })?;
        started.recv()??;
        Ok(Self { tx: Some(tx), worker: Some(worker) })
    }

    pub fn start(&self, tokens: &[i32], history: [i32; 2]) -> Result<Pending> {
        let (reply, response) = std::sync::mpsc::sync_channel(1);
        self.tx.as_ref().expect("live n-gram worker").send((tokens.to_vec(), history, reply))
            .map_err(|_| "n-gram worker exited")?;
        Ok(Pending(response))
    }

    #[cfg(test)]
    pub fn gather(&self, tokens: &[i32], history: &mut [i32; 2]) -> Result<Vec<u8>> {
        self.start(tokens, *history)?.finish(history)
    }
}

impl Reader {
    fn ids(&self, tokens: &[i32], history: &mut [i32; 2]) -> Vec<usize> {
        let mut ids = Vec::with_capacity(tokens.len() * 16);
        for &t in tokens {
            let two = (t as i64).wrapping_mul(self.mult[0])
                ^ (history[1] as i64).wrapping_mul(self.mult[1]);
            let three = two ^ (history[0] as i64).wrapping_mul(self.mult[2]);
            for h in 0..16 {
                let hash = if h < 8 { two } else { three };
                ids.push((self.offsets[h] + hash.rem_euclid(self.sizes[h])) as usize);
            }
            *history = if t == self.eos {
                [t, t]
            } else {
                [history[1], t]
            };
        }
        ids
    }

    pub fn gather(&mut self, tokens: &[i32], history: &mut [i32; 2]) -> Result<Vec<u8>> {
        if self.ring.is_poisoned() {
            return Err("n-gram I/O ring retired".into());
        }
        let row_bytes = self.row_bytes;
        let shard_rows = self.shard_rows;
        let mut next = *history;
        let ids = self.ids(tokens, &mut next);
        // Copy hits into the output before inserting misses can evict them.
        let mut output = vec![0; ids.len() * row_bytes];
        let mut misses: HashMap<usize, Vec<usize>> = HashMap::new();
        for (r, &id) in ids.iter().enumerate() {
            if let Some((row, stamp)) = self.cache.get_mut(&id) {
                output[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(row);
                self.recent.remove(&(*stamp, id));
                self.clock += 1;
                *stamp = self.clock;
                self.recent.insert((*stamp, id));
            } else {
                misses.entry(id).or_default().push(r);
            }
        }
        let missing: Vec<_> = misses.into_iter().collect();
        for batch in missing.chunks(BATCH) {
            let mut ops = Vec::new();
            let tail_start = self.file.len - self.tail.len() as u64;
            for (i, (id, _)) in batch.iter().enumerate() {
                let off = self.shards[id / shard_rows] + ((id % shard_rows) * row_bytes) as u64;
                let aligned = off / PAGE as u64 * PAGE as u64;
                let end = (off + row_bytes as u64).div_ceil(PAGE as u64) * PAGE as u64;
                let whole = (end.min(tail_start) - aligned) as usize;
                if whole > 0 {
                    ops.push(ReadOp {
                        fd: self.file.fd(),
                        offset: aligned,
                        len: whole,
                        dst: self.pages[i].0.as_mut_ptr(),
                        fixed_buf_idx: -1,
                        user_data: i as u64,
                    });
                }
                if end > tail_start {
                    self.pages[i].0[whole..whole + self.tail.len()].copy_from_slice(&self.tail);
                }
            }
            self.ring.read_batch_sync(&ops, &mut IoStats::default())?;
            for (i, (id, positions)) in batch.iter().enumerate() {
                let start =
                    (self.shards[id / shard_rows] as usize + (id % shard_rows) * row_bytes) % PAGE;
                let row: Box<[u8]> = self.pages[i].0[start..start + row_bytes].into();
                for &r in positions {
                    output[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row);
                }
                if self.cache.len() >= CAPACITY {
                    let (_, old) = self.recent.pop_first().unwrap();
                    self.cache.remove(&old);
                }
                self.clock += 1;
                self.cache.insert(*id, (row, self.clock));
                self.recent.insert((self.clock, *id));
            }
        }
        *history = next;
        Ok(output)
    }
}
