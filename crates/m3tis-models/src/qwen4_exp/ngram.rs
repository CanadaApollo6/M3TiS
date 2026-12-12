use super::{PLE, Qwen4Dims, Result};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_io::{DirectFile, IoRing, IoStats, ReadOp};
use std::{
    collections::{HashMap, VecDeque},
    io::Write,
    os::unix::{fs::FileExt, io::AsRawFd},
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    time::Instant,
};

const PAGE: usize = 4096;
const IO_BATCH: usize = 256;
const _: () = assert!(IO_BATCH <= m3tis_io::MAX_BATCH_SQES);
const PREFETCH_WAVE: usize = 512;
const PARALLEL_MIN_MISSES: usize = 64;
const DEFAULT_CACHE_MB: usize = 256;
const MAX_IO_THREADS: usize = 8;
const WAYS: usize = 4;
const EMPTY_TAG: u32 = u32::MAX;
const EMPTY_POS: u32 = u32::MAX;
pub(super) const TABLE: &str = "ple_embedding.ngram_embedding";

#[repr(align(4096))]
#[derive(Clone)]
struct Buffer([u8; 2 * PAGE]);

#[derive(Debug, Clone, Copy)]
pub(super) struct NgramConfig {
    pub cache_bytes: usize,
    pub io_threads: usize,
    pub prefetch_enabled: bool,
    pub stats_enabled: bool,
}

impl NgramConfig {
    pub fn from_env() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(1);
        let cache_mb = std::env::var("M3TIS_PLE_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_CACHE_MB as u64);
        let cache_bytes = usize::try_from(cache_mb.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
        let io_threads = std::env::var("M3TIS_PLE_IO_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_IO_THREADS))
            .unwrap_or(default_threads);
        let prefetch_enabled = parse_env_bool("M3TIS_PLE_PREFETCH", true);
        let stats_enabled = parse_env_bool("M3TIS_PLE_STATS", false);
        Self {
            cache_bytes,
            io_threads,
            prefetch_enabled,
            stats_enabled,
        }
    }
}

fn parse_env_bool(name: &str, default: bool) -> bool {
    let Ok(raw) = std::env::var(name) else {
        return default;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => false,
        "1" | "true" | "on" | "yes" => true,
        _ => default,
    }
}

#[inline]
fn step_history(history: [i32; 2], token: i32, eos: i32) -> [i32; 2] {
    if token == eos {
        [token, token]
    } else {
        [history[1], token]
    }
}

/// Flat pre-allocated 4-way set-associative RAM row cache with exact per-set LRU.
/// Zero heap allocations after construction; O(1) lookup without hash-table or tree churn.
struct RowCache {
    num_sets: usize,
    row_bytes: usize,
    tags: Vec<u32>,
    ranks: Vec<u8>,
    data: Vec<u8>,
}

impl RowCache {
    fn try_new(budget_bytes: usize, row_bytes: usize) -> Result<Self> {
        let slot_bytes = row_bytes
            .checked_add(std::mem::size_of::<u32>() + std::mem::size_of::<u8>())
            .ok_or("n-gram cache slot size overflow")?;
        let set_bytes = slot_bytes
            .checked_mul(WAYS)
            .ok_or("n-gram cache set size overflow")?;
        let num_sets = if row_bytes == 0 || set_bytes == 0 {
            0
        } else {
            budget_bytes / set_bytes
        };
        if num_sets == 0 {
            return Ok(Self {
                num_sets: 0,
                row_bytes,
                tags: Vec::new(),
                ranks: Vec::new(),
                data: Vec::new(),
            });
        }
        let slots = num_sets
            .checked_mul(WAYS)
            .ok_or("n-gram cache slot count overflow")?;
        let data_bytes = slots
            .checked_mul(row_bytes)
            .ok_or("n-gram cache data size overflow")?;

        let mut tags = Vec::new();
        tags.try_reserve_exact(slots)
            .map_err(|_| "failed to allocate n-gram cache tag table")?;
        tags.resize(slots, EMPTY_TAG);

        let mut ranks = Vec::new();
        ranks
            .try_reserve_exact(slots)
            .map_err(|_| "failed to allocate n-gram cache rank table")?;
        for _ in 0..num_sets {
            for w in 0..WAYS {
                ranks.push(w as u8);
            }
        }

        let mut data = Vec::new();
        data.try_reserve_exact(data_bytes)
            .map_err(|_| "failed to allocate n-gram cache data slab")?;
        data.resize(data_bytes, 0);

        Ok(Self {
            num_sets,
            row_bytes,
            tags,
            ranks,
            data,
        })
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.num_sets * WAYS
    }

    #[inline]
    fn set_index(&self, id: u32) -> usize {
        // SplitMix64 finalizer + Lemire fast-range reduction (zero integer division).
        let mut z = (id as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z as u128) * (self.num_sets as u128)) >> 64) as usize
    }

    #[inline]
    fn touch(&mut self, base: usize, hit_way: usize) {
        let old_rank = self.ranks[base + hit_way];
        if old_rank == 0 {
            return;
        }
        for w in 0..WAYS {
            let r = &mut self.ranks[base + w];
            if *r < old_rank {
                *r += 1;
            }
        }
        self.ranks[base + hit_way] = 0;
    }

    #[inline]
    fn get_into(&mut self, id: u32, dst: &mut [u8]) -> bool {
        if self.num_sets == 0 {
            return false;
        }
        let base = self.set_index(id) * WAYS;
        for w in 0..WAYS {
            if self.tags[base + w] == id {
                let off = (base + w) * self.row_bytes;
                dst.copy_from_slice(&self.data[off..off + self.row_bytes]);
                self.touch(base, w);
                return true;
            }
        }
        false
    }

    #[inline]
    fn touch_if_present(&mut self, id: u32) -> bool {
        if self.num_sets == 0 {
            return false;
        }
        let base = self.set_index(id) * WAYS;
        for w in 0..WAYS {
            if self.tags[base + w] == id {
                self.touch(base, w);
                return true;
            }
        }
        false
    }

    #[inline]
    fn insert(&mut self, id: u32, row: &[u8]) {
        if self.num_sets == 0 {
            return;
        }
        debug_assert_ne!(id, EMPTY_TAG);
        debug_assert_eq!(row.len(), self.row_bytes);
        let base = self.set_index(id) * WAYS;
        let mut empty_way = None;
        let mut lru_way = 0usize;
        let mut max_rank = 0u8;
        for w in 0..WAYS {
            let tag = self.tags[base + w];
            if tag == id {
                let off = (base + w) * self.row_bytes;
                self.data[off..off + self.row_bytes].copy_from_slice(row);
                self.touch(base, w);
                return;
            }
            if tag == EMPTY_TAG && empty_way.is_none() {
                empty_way = Some(w);
            }
            let r = self.ranks[base + w];
            if r >= max_rank {
                max_rank = r;
                lru_way = w;
            }
        }
        let victim = empty_way.unwrap_or(lru_way);
        self.tags[base + victim] = id;
        let off = (base + victim) * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(row);
        self.touch(base, victim);
    }
}

struct TableLayout {
    file_len: u64,
    tail: Vec<u8>,
    shards: Vec<u64>,
    shard_rows: usize,
    total_rows: usize,
    row_bytes: usize,
}

impl TableLayout {
    #[inline]
    fn row_offset(&self, id: u32) -> u64 {
        let id = id as usize;
        self.shards[id / self.shard_rows] + ((id % self.shard_rows) * self.row_bytes) as u64
    }
}

struct IoLane {
    // Field order matters: drop/unregister the io_uring before freeing its registered bounce slab.
    ring: IoRing,
    pages: Option<Box<[Buffer]>>,
    fixed_buf_idx: i32,
    file: DirectFile,
    ops: Vec<ReadOp>,
}

impl IoLane {
    fn new(file: DirectFile) -> std::io::Result<Self> {
        let mut ring = IoRing::new(IO_BATCH as u32, false)?;
        let mut pages = vec![Buffer([0; 2 * PAGE]); IO_BATCH].into_boxed_slice();
        let slab_len = std::mem::size_of_val(pages.as_ref());
        let fixed_buf_idx = if ring
            .register_buffers(&[(pages.as_mut_ptr().cast::<u8>(), slab_len)])
            .is_ok()
        {
            0
        } else {
            -1
        };
        Ok(Self {
            ring,
            pages: Some(pages),
            fixed_buf_idx,
            file,
            ops: Vec::with_capacity(IO_BATCH),
        })
    }

    fn is_retired(&self) -> bool {
        self.ring.is_poisoned() || self.pages.is_none()
    }

    fn read_rows(&mut self, table: &TableLayout, miss_ids: &[u32], out: &mut [u8]) -> Result<u64> {
        if miss_ids.is_empty() {
            return Ok(0);
        }
        if self.is_retired() {
            return Err("n-gram I/O ring retired".into());
        }
        let row_bytes = table.row_bytes;
        if out.len() != miss_ids.len() * row_bytes {
            return Err("n-gram output buffer length mismatch".into());
        }
        let tail_start = table.file_len - table.tail.len() as u64;
        let mut total_bytes = 0u64;

        for (batch, out_chunk) in miss_ids.chunks(IO_BATCH).zip(out.chunks_mut(IO_BATCH * row_bytes)) {
            self.ops.clear();
            let pages = self.pages.as_mut().ok_or("n-gram I/O ring retired")?;
            for (i, &id) in batch.iter().enumerate() {
                if (id as usize) >= table.total_rows {
                    return Err("n-gram row id outside table".into());
                }
                let off = table.row_offset(id);
                let aligned = (off / PAGE as u64) * PAGE as u64;
                let end = (off + row_bytes as u64).div_ceil(PAGE as u64) * PAGE as u64;
                let whole = (end.min(tail_start) - aligned) as usize;
                if whole > 0 {
                    self.ops.push(ReadOp {
                        fd: self.file.fd(),
                        offset: aligned,
                        len: whole,
                        dst: pages[i].0.as_mut_ptr(),
                        fixed_buf_idx: self.fixed_buf_idx,
                        user_data: i as u64,
                    });
                }
                if end > tail_start {
                    pages[i].0[whole..whole + table.tail.len()].copy_from_slice(&table.tail);
                }
            }
            let mut stats = IoStats::default();
            if let Err((err, drained)) = self.ring.read_batch_sync_checked(&self.ops, &mut stats) {
                if !drained && !self.ring.cancel_and_drain() {
                    // Kernel DMA may still reference the bounce slab; leak it rather than freeing.
                    if let Some(leaked) = self.pages.take() {
                        std::mem::forget(leaked);
                    }
                }
                return Err(err.into());
            }
            total_bytes += stats.bytes;
            let pages = self.pages.as_ref().ok_or("n-gram I/O ring retired")?;
            for (i, &id) in batch.iter().enumerate() {
                let start = (table.row_offset(id) % PAGE as u64) as usize;
                out_chunk[i * row_bytes..(i + 1) * row_bytes]
                    .copy_from_slice(&pages[i].0[start..start + row_bytes]);
            }
        }
        Ok(total_bytes)
    }
}

struct IoJob {
    ids_ptr: *const u32,
    ids_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
}

// SAFETY: IoPool::read_rows hands each helper a disjoint read-only slice of `miss_ids` and a
// disjoint mutable slice of `out`, and drains every dispatched helper (even on unwind via
// `DrainHelpers`) before either slice can be read, mutated, or dropped by the coordinator.
unsafe impl Send for IoJob {}

struct IoHelper {
    req_tx: Option<mpsc::SyncSender<IoJob>>,
    done_rx: mpsc::Receiver<std::result::Result<u64, (String, bool)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for IoHelper {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct IoPool {
    local: IoLane,
    helpers: Vec<IoHelper>,
    retired: bool,
}

struct DrainHelpers<'a> {
    helpers: &'a [IoHelper],
    dispatched: usize,
}

impl Drop for DrainHelpers<'_> {
    fn drop(&mut self) {
        while self.dispatched > 0 {
            self.dispatched -= 1;
            let _ = self.helpers[self.dispatched].done_rx.recv();
        }
    }
}

impl IoPool {
    fn new(file: DirectFile, table: Arc<TableLayout>, io_threads: usize) -> Result<Self> {
        let num_lanes = io_threads.clamp(1, MAX_IO_THREADS);
        let mut helpers = Vec::with_capacity(num_lanes.saturating_sub(1));
        for w in 1..num_lanes {
            let helper_file = file.try_clone()?;
            let helper_table = Arc::clone(&table);
            let (req_tx, req_rx) = mpsc::sync_channel::<IoJob>(1);
            let (done_tx, done_rx) = mpsc::sync_channel::<std::result::Result<u64, (String, bool)>>(1);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<std::io::Result<()>>(1);
            let thread = std::thread::Builder::new()
                .name(format!("m3tis-ngram-io-{w}"))
                .spawn(move || {
                    let mut lane = match IoLane::new(helper_file) {
                        Ok(lane) => lane,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                    if ready_tx.send(Ok(())).is_err() {
                        return;
                    }
                    for job in req_rx {
                        // SAFETY: Coordinator guarantees disjoint slices valid until `done_tx.send`.
                        let ids = unsafe { std::slice::from_raw_parts(job.ids_ptr, job.ids_len) };
                        let out = unsafe { std::slice::from_raw_parts_mut(job.out_ptr, job.out_len) };
                        let res = lane
                            .read_rows(&helper_table, ids, out)
                            .map_err(|e| (e.to_string(), lane.is_retired()));
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                })?;
            ready_rx.recv()??;
            helpers.push(IoHelper {
                req_tx: Some(req_tx),
                done_rx,
                thread: Some(thread),
            });
        }
        let local = IoLane::new(file)?;
        Ok(Self {
            local,
            helpers,
            retired: false,
        })
    }

    fn num_lanes(&self) -> usize {
        1 + self.helpers.len()
    }

    fn is_retired(&self) -> bool {
        self.retired || self.local.is_retired()
    }

    fn read_rows(&mut self, table: &TableLayout, miss_ids: &[u32], out: &mut [u8]) -> Result<u64> {
        if miss_ids.is_empty() {
            return Ok(0);
        }
        if self.is_retired() {
            return Err("n-gram I/O ring retired".into());
        }
        let row_bytes = table.row_bytes;
        if out.len() != miss_ids.len() * row_bytes {
            return Err("n-gram output buffer length mismatch".into());
        }
        let n_lanes = self.num_lanes();
        if n_lanes == 1 || miss_ids.len() < PARALLEL_MIN_MISSES {
            let res = self.local.read_rows(table, miss_ids, out);
            if self.local.is_retired() {
                self.retired = true;
            }
            return res;
        }

        let active_lanes = n_lanes.min(miss_ids.len());
        let base_chunk = miss_ids.len() / active_lanes;
        let extra = miss_ids.len() % active_lanes;
        let local_len = base_chunk + usize::from(extra > 0);
        let (local_ids, mut rem_ids) = miss_ids.split_at(local_len);
        let (local_out, mut rem_out) = out.split_at_mut(local_len * row_bytes);

        let mut guard = DrainHelpers {
            helpers: &self.helpers,
            dispatched: 0,
        };
        let mut first_err: Option<String> = None;
        for lane in 1..active_lanes {
            let len = base_chunk + usize::from(lane < extra);
            let (chunk_ids, next_ids) = rem_ids.split_at(len);
            let (chunk_out, next_out) = rem_out.split_at_mut(len * row_bytes);
            rem_ids = next_ids;
            rem_out = next_out;
            let job = IoJob {
                ids_ptr: chunk_ids.as_ptr(),
                ids_len: chunk_ids.len(),
                out_ptr: chunk_out.as_mut_ptr(),
                out_len: chunk_out.len(),
            };
            let helper = &self.helpers[lane - 1];
            match helper.req_tx.as_ref().expect("live io helper").send(job) {
                Ok(()) => guard.dispatched += 1,
                Err(_) => {
                    self.retired = true;
                    first_err.get_or_insert_with(|| "n-gram I/O helper exited".to_string());
                    break;
                }
            }
        }

        let mut total_bytes = 0u64;
        if first_err.is_none() {
            match self.local.read_rows(table, local_ids, local_out) {
                Ok(b) => total_bytes += b,
                Err(e) => {
                    if self.local.is_retired() {
                        self.retired = true;
                    }
                    first_err = Some(e.to_string());
                }
            }
        }

        // Drain in reverse so `guard.dispatched` always matches the exact prefix of
        // still-outstanding helpers even if an unwind happens mid-loop.
        while guard.dispatched > 0 {
            let idx = guard.dispatched - 1;
            let res = self.helpers[idx].done_rx.recv();
            guard.dispatched = idx;
            match res {
                Ok(Ok(b)) => total_bytes += b,
                Ok(Err((e, lane_retired))) => {
                    if lane_retired {
                        self.retired = true;
                    }
                    first_err.get_or_insert(e);
                }
                Err(_) => {
                    self.retired = true;
                    first_err.get_or_insert_with(|| "n-gram I/O helper exited".to_string());
                }
            }
        }

        if let Some(err) = first_err {
            Err(err.into())
        } else {
            Ok(total_bytes)
        }
    }
}

#[derive(Clone, Copy)]
struct MissEntry {
    file_off: u64,
    id: u32,
    head: u32,
}

struct GatherScratch {
    ids: Vec<u32>,
    next_pos: Vec<u32>,
    miss_entries: Vec<MissEntry>,
    miss_ids: Vec<u32>,
    miss_map: HashMap<u32, u32>,
    fetched: Vec<u8>,
}

impl GatherScratch {
    fn new() -> Self {
        Self {
            ids: Vec::new(),
            next_pos: Vec::new(),
            miss_entries: Vec::new(),
            miss_ids: Vec::new(),
            miss_map: HashMap::new(),
            fetched: Vec::new(),
        }
    }
}

struct Reader {
    pool: IoPool,
    table: Arc<TableLayout>,
    #[cfg(test)]
    shared: Arc<Shared>,
    sizes: [i64; 16],
    offsets: [i64; 16],
    mult: [i64; 3],
    eos: i32,
    cache: RowCache,
    scratch: GatherScratch,
    stats_enabled: bool,
}

#[derive(Clone, Copy)]
enum GatherKind {
    Single,
    Batch,
}

type Completed = std::result::Result<(Vec<u8>, [i32; 2]), String>;
type CompletedBatch = std::result::Result<(Vec<u8>, Vec<[i32; 2]>), String>;

enum DemandReq {
    Single {
        tokens: Vec<i32>,
        history: [i32; 2],
        reply: mpsc::SyncSender<Completed>,
    },
    Batch {
        items: Vec<(i32, [i32; 2])>,
        reply: mpsc::SyncSender<CompletedBatch>,
    },
}

struct DeferredPrefetch {
    token: u64,
    tokens: Vec<i32>,
    history: [i32; 2],
}

struct Mailbox {
    demands: VecDeque<DemandReq>,
    prefetch: Option<(Vec<i32>, [i32; 2])>,
    deferred_prefetch: Option<DeferredPrefetch>,
    closed: bool,
}

#[cfg(test)]
struct TestHooks {
    last_demand_unique_misses: AtomicUsize,
    prefetch_waves_done: AtomicUsize,
    prefetch_rows_loaded: AtomicUsize,
    prefetch_preempts: AtomicUsize,
    prefetch_done_mu: Mutex<usize>,
    prefetch_done_cv: Condvar,
    after_wave: Mutex<Option<Arc<dyn Fn(usize) + Send + Sync>>>,
}

#[cfg(test)]
impl TestHooks {
    fn new() -> Self {
        Self {
            last_demand_unique_misses: AtomicUsize::new(0),
            prefetch_waves_done: AtomicUsize::new(0),
            prefetch_rows_loaded: AtomicUsize::new(0),
            prefetch_preempts: AtomicUsize::new(0),
            prefetch_done_mu: Mutex::new(0),
            prefetch_done_cv: Condvar::new(),
            after_wave: Mutex::new(None),
        }
    }
}

struct Shared {
    mailbox: Mutex<Mailbox>,
    cv: Condvar,
    demand_pending: AtomicUsize,
    prefetch_gen: AtomicU64,
    next_deferred_token: AtomicU64,
    shutdown: AtomicBool,
    #[cfg(test)]
    test_hooks: TestHooks,
}

impl Shared {
    fn lock_mailbox(&self) -> std::sync::MutexGuard<'_, Mailbox> {
        match self.mailbox.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// Ensures any worker exit (normal or unwind) closes the mailbox and drops queued reply
/// senders so callers never block indefinitely waiting on a dead worker.
struct WorkerExitGuard(Arc<Shared>);

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let mut mb = self.0.lock_mailbox();
        mb.closed = true;
        mb.prefetch = None;
        mb.deferred_prefetch = None;
        let stranded = mb.demands.len();
        mb.demands.clear();
        if stranded > 0 {
            self.0.demand_pending.fetch_sub(stranded, Ordering::AcqRel);
        }
        self.0.cv.notify_all();
    }
}

fn write_stats_line(w: &mut dyn Write, msg: std::fmt::Arguments<'_>) {
    let _ = w.write_fmt(msg);
    let _ = w.write_all(b"\n");
}

enum Work {
    Demand(DemandReq),
    Prefetch {
        tokens: Vec<i32>,
        history: [i32; 2],
        epoch: u64,
    },
}

pub(super) struct Pending(mpsc::Receiver<Completed>);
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
            Err(mpsc::TryRecvError::Empty) => Ok(Err(self)),
            Err(mpsc::TryRecvError::Disconnected) => Err("n-gram worker exited".into()),
        }
    }
}

pub(super) struct PendingBatch(mpsc::Receiver<CompletedBatch>);
impl PendingBatch {
    pub fn finish(self) -> Result<(Vec<u8>, Vec<[i32; 2]>)> {
        let res = self.0.recv()??;
        Ok(res)
    }
}

/// Clears an unconsumed deferred prefetch if the surrounding chunk returns early before `start()`.
pub(super) struct DeferredPrefetchGuard {
    shared: Option<Arc<Shared>>,
    token: u64,
}

impl DeferredPrefetchGuard {
    pub(super) fn empty() -> Self {
        Self {
            shared: None,
            token: 0,
        }
    }
}

impl Drop for DeferredPrefetchGuard {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            let mut mb = match shared.mailbox.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if mb
                .deferred_prefetch
                .as_ref()
                .is_some_and(|p| p.token == self.token)
            {
                mb.deferred_prefetch = None;
            }
        }
    }
}

pub(super) struct NgramStore {
    shared: Arc<Shared>,
    worker: Option<std::thread::JoinHandle<()>>,
    eos: i32,
    prefetch_enabled: bool,
}

impl Drop for NgramStore {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut mb = match self.shared.mailbox.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            mb.closed = true;
            mb.prefetch = None;
            mb.deferred_prefetch = None;
            self.shared.cv.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl NgramStore {
    pub fn open(st: &SafetensorsIndex, dir: &Path, eos: i32, dims: Qwen4Dims) -> Result<Self> {
        Self::open_with_config(st, dir, eos, dims, NgramConfig::from_env())
    }

    pub(super) fn open_with_config(
        st: &SafetensorsIndex,
        dir: &Path,
        eos: i32,
        dims: Qwen4Dims,
        cfg: NgramConfig,
    ) -> Result<Self> {
        let base = format!("{PLE}.{TABLE}");
        let path = dir.join("ngram_embedding.safetensors");
        let row_words = dims.ngram_row_words;
        let row_bytes = dims.ngram_row_bytes;
        if row_bytes == 0 || row_bytes > PAGE {
            return Err("invalid n-gram row byte width".into());
        }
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
        let total_rows = 128usize
            .checked_mul(shard_rows)
            .ok_or("n-gram table row count overflow")?;
        if total_rows >= EMPTY_TAG as usize {
            return Err("n-gram table exceeds u32 row index capacity".into());
        }
        let st_file = st.shard_file(ngram_shard_idx.ok_or("missing n-gram shards")?)?;
        // Reopen O_DIRECT from the already-indexed shard fd so every I/O lane and tail read
        // stay pinned to the exact inode hashed by `st.shards_meta_digest()`.
        let file = DirectFile::open_from_fd(st_file.as_raw_fd())?;
        let shard_bytes = (shard_rows as u64)
            .checked_mul(row_bytes as u64)
            .ok_or("n-gram shard byte length overflow")?;
        for (i, &off) in shards.iter().enumerate() {
            if off.checked_add(shard_bytes).is_none_or(|end| end > file.len) {
                return Err(format!("n-gram shard {i} exceeds backing file length").into());
            }
        }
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
                    .is_none_or(|n| n > total_rows as i64)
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
        let table = Arc::new(TableLayout {
            file_len: file.len,
            tail,
            shards,
            shard_rows,
            total_rows,
            row_bytes,
        });
        let cache = RowCache::try_new(cfg.cache_bytes, row_bytes)?;
        let prefetch_enabled = cfg.prefetch_enabled && cache.capacity() > 0;

        let shared = Arc::new(Shared {
            mailbox: Mutex::new(Mailbox {
                demands: VecDeque::new(),
                prefetch: None,
                deferred_prefetch: None,
                closed: false,
            }),
            cv: Condvar::new(),
            demand_pending: AtomicUsize::new(0),
            prefetch_gen: AtomicU64::new(0),
            next_deferred_token: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            #[cfg(test)]
            test_hooks: TestHooks::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let (ready, started) = mpsc::sync_channel::<std::result::Result<(), String>>(1);
        let worker = std::thread::Builder::new()
            .name("m3tis-ngram".into())
            .spawn(move || {
                let _exit_guard = WorkerExitGuard(Arc::clone(&worker_shared));
                let pool = match IoPool::new(file, Arc::clone(&table), cfg.io_threads) {
                    Ok(pool) => pool,
                    Err(e) => {
                        let _ = ready.send(Err(e.to_string()));
                        return;
                    }
                };
                let mut reader = Reader {
                    pool,
                    table,
                    #[cfg(test)]
                    shared: Arc::clone(&worker_shared),
                    sizes,
                    offsets,
                    mult,
                    eos,
                    cache,
                    scratch: GatherScratch::new(),
                    stats_enabled: cfg.stats_enabled,
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                loop {
                    let work = {
                        let mut mb = worker_shared.lock_mailbox();
                        loop {
                            if let Some(req) = mb.demands.pop_front() {
                                worker_shared.demand_pending.fetch_sub(1, Ordering::AcqRel);
                                break Some(Work::Demand(req));
                            }
                            if let Some((tokens, history)) = mb.prefetch.take() {
                                let epoch = worker_shared.prefetch_gen.load(Ordering::Acquire);
                                break Some(Work::Prefetch {
                                    tokens,
                                    history,
                                    epoch,
                                });
                            }
                            if mb.closed {
                                break None;
                            }
                            mb = match worker_shared.cv.wait(mb) {
                                Ok(guard) => guard,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                        }
                    };
                    match work {
                        None => break,
                        Some(Work::Demand(DemandReq::Single {
                            tokens,
                            mut history,
                            reply,
                        })) => {
                            let result = reader
                                .gather(&tokens, &mut history)
                                .map(|bytes| (bytes, history))
                                .map_err(|e| e.to_string());
                            let _ = reply.send(result);
                        }
                        Some(Work::Demand(DemandReq::Batch { items, reply })) => {
                            let result = reader
                                .gather_batch(&items)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(result);
                        }
                        Some(Work::Prefetch {
                            tokens,
                            history,
                            epoch,
                        }) => {
                            reader.prefetch(&tokens, history, &worker_shared, epoch);
                        }
                    }
                }
            })?;
        match started.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = worker.join();
                return Err(e.into());
            }
            Err(_) => {
                let _ = worker.join();
                return Err("n-gram worker failed during startup".into());
            }
        }
        Ok(Self {
            shared,
            worker: Some(worker),
            eos,
            prefetch_enabled,
        })
    }

    #[inline]
    pub fn advance_history(&self, mut history: [i32; 2], tokens: &[i32]) -> [i32; 2] {
        for &t in tokens {
            history = step_history(history, t, self.eos);
        }
        history
    }

    pub fn start(&self, tokens: &[i32], history: [i32; 2]) -> Result<Pending> {
        let (reply, response) = mpsc::sync_channel(1);
        self.enqueue_demand(DemandReq::Single {
            tokens: tokens.to_vec(),
            history,
            reply,
        })?;
        Ok(Pending(response))
    }

    pub fn start_batch(&self, items: &[(i32, [i32; 2])]) -> Result<PendingBatch> {
        let (reply, response) = mpsc::sync_channel(1);
        self.enqueue_demand(DemandReq::Batch {
            items: items.to_vec(),
            reply,
        })?;
        Ok(PendingBatch(response))
    }

    fn enqueue_demand(&self, req: DemandReq) -> Result<()> {
        // Increment before locking so any in-flight background prefetch yields immediately.
        self.shared.demand_pending.fetch_add(1, Ordering::Release);
        let mut mb = self.shared.lock_mailbox();
        if mb.closed {
            self.shared.demand_pending.fetch_sub(1, Ordering::AcqRel);
            return Err("n-gram worker exited".into());
        }
        mb.demands.push_back(req);
        if let Some(def) = mb.deferred_prefetch.take() {
            mb.prefetch = Some((def.tokens, def.history));
            self.shared.prefetch_gen.fetch_add(1, Ordering::Release);
        }
        self.shared.cv.notify_one();
        Ok(())
    }

    /// Arm a best-effort prefetch for the next chunk that activates atomically once the
    /// upcoming demand `start()` is submitted (so it never delays the current chunk's demand).
    pub fn arm_next_prefetch(
        &self,
        cur_history: [i32; 2],
        cur_tokens: &[i32],
        next_tokens: Option<&[i32]>,
    ) -> DeferredPrefetchGuard {
        if !self.prefetch_enabled {
            return DeferredPrefetchGuard::empty();
        }
        let Some(next) = next_tokens.filter(|t| !t.is_empty()) else {
            return DeferredPrefetchGuard::empty();
        };
        let next_history = self.advance_history(cur_history, cur_tokens);
        let token = self
            .shared
            .next_deferred_token
            .fetch_add(1, Ordering::Relaxed)
            + 1;
        let mut mb = self.shared.lock_mailbox();
        if mb.closed {
            return DeferredPrefetchGuard::empty();
        }
        mb.deferred_prefetch = Some(DeferredPrefetch {
            token,
            tokens: next.to_vec(),
            history: next_history,
        });
        DeferredPrefetchGuard {
            shared: Some(Arc::clone(&self.shared)),
            token,
        }
    }

    /// Best-effort immediate background prefetch into the host RAM row cache.
    #[cfg(test)]
    pub fn prefetch(&self, tokens: &[i32], history: [i32; 2]) {
        if !self.prefetch_enabled || tokens.is_empty() {
            return;
        }
        let mut mb = self.shared.lock_mailbox();
        if mb.closed {
            return;
        }
        mb.prefetch = Some((tokens.to_vec(), history));
        self.shared.prefetch_gen.fetch_add(1, Ordering::Release);
        self.shared.cv.notify_one();
    }

    #[cfg(test)]
    pub fn gather(&self, tokens: &[i32], history: &mut [i32; 2]) -> Result<Vec<u8>> {
        self.start(tokens, *history)?.finish(history)
    }
}

impl Reader {
    #[inline]
    fn push_token_ids(&mut self, t: i32, history: &mut [i32; 2]) {
        let two = (t as i64).wrapping_mul(self.mult[0])
            ^ (history[1] as i64).wrapping_mul(self.mult[1]);
        let three = two ^ (history[0] as i64).wrapping_mul(self.mult[2]);
        for h in 0..16 {
            let hash = if h < 8 { two } else { three };
            let id = (self.offsets[h] + hash.rem_euclid(self.sizes[h])) as u32;
            self.scratch.ids.push(id);
        }
        *history = step_history(*history, t, self.eos);
    }

    fn gather(&mut self, tokens: &[i32], history: &mut [i32; 2]) -> Result<Vec<u8>> {
        if self.pool.is_retired() {
            return Err("n-gram I/O ring retired".into());
        }
        let n_ids = tokens
            .len()
            .checked_mul(16)
            .filter(|&n| n < EMPTY_POS as usize)
            .ok_or("n-gram gather exceeds u32 position capacity")?;
        let mut next = *history;
        self.scratch.ids.clear();
        self.scratch.ids.reserve(n_ids);
        for &t in tokens {
            self.push_token_ids(t, &mut next);
        }
        let output = self.gather_current_ids(GatherKind::Single)?;
        *history = next;
        Ok(output)
    }

    fn gather_batch(&mut self, items: &[(i32, [i32; 2])]) -> Result<(Vec<u8>, Vec<[i32; 2]>)> {
        if self.pool.is_retired() {
            return Err("n-gram I/O ring retired".into());
        }
        let n_ids = items
            .len()
            .checked_mul(16)
            .filter(|&n| n < EMPTY_POS as usize)
            .ok_or("n-gram gather exceeds u32 position capacity")?;
        self.scratch.ids.clear();
        self.scratch.ids.reserve(n_ids);
        let mut next_histories = Vec::with_capacity(items.len());
        for &(tok, mut hist) in items {
            self.push_token_ids(tok, &mut hist);
            next_histories.push(hist);
        }
        let output = self.gather_current_ids(GatherKind::Batch)?;
        Ok((output, next_histories))
    }

    fn gather_current_ids(&mut self, kind: GatherKind) -> Result<Vec<u8>> {
        let t0 = self.stats_enabled.then(Instant::now);
        let total_ids = self.scratch.ids.len();
        if total_ids >= EMPTY_POS as usize {
            return Err("n-gram gather exceeds u32 position capacity".into());
        }
        let row_bytes = self.table.row_bytes;
        let mut output = vec![0u8; total_ids * row_bytes];
        if total_ids == 0 {
            return Ok(output);
        }

        // Copy hits into output before inserting misses can evict them.
        self.scratch.next_pos.clear();
        self.scratch.next_pos.resize(total_ids, EMPTY_POS);
        self.scratch.miss_entries.clear();
        self.scratch.miss_map.clear();

        let mut hits = 0usize;
        for (r, &id) in self.scratch.ids.iter().enumerate() {
            if self
                .cache
                .get_into(id, &mut output[r * row_bytes..(r + 1) * row_bytes])
            {
                hits += 1;
            } else {
                let r_u32 = r as u32;
                if let Some(&miss_idx) = self.scratch.miss_map.get(&id) {
                    let entry = &mut self.scratch.miss_entries[miss_idx as usize];
                    self.scratch.next_pos[r] = entry.head;
                    entry.head = r_u32;
                } else {
                    let miss_idx = self.scratch.miss_entries.len() as u32;
                    self.scratch.miss_map.insert(id, miss_idx);
                    self.scratch.miss_entries.push(MissEntry {
                        file_off: self.table.row_offset(id),
                        id,
                        head: r_u32,
                    });
                }
            }
        }

        let unique_misses = self.scratch.miss_entries.len();
        let mut io_bytes = 0u64;
        let mut io_ms = 0.0f64;

        if unique_misses > 0 {
            if unique_misses >= PARALLEL_MIN_MISSES {
                self.scratch
                    .miss_entries
                    .sort_unstable_by_key(|e| e.file_off);
            }
            self.scratch.miss_ids.clear();
            self.scratch
                .miss_ids
                .extend(self.scratch.miss_entries.iter().map(|e| e.id));
            let fetch_bytes = unique_misses * row_bytes;
            if self.scratch.fetched.len() < fetch_bytes {
                self.scratch.fetched.resize(fetch_bytes, 0);
            }
            let t_io = self.stats_enabled.then(Instant::now);
            io_bytes = self.pool.read_rows(
                &self.table,
                &self.scratch.miss_ids,
                &mut self.scratch.fetched[..fetch_bytes],
            )?;
            if let Some(t_io) = t_io {
                io_ms = t_io.elapsed().as_secs_f64() * 1e3;
            }
            for (k, entry) in self.scratch.miss_entries.iter().enumerate() {
                let row = &self.scratch.fetched[k * row_bytes..(k + 1) * row_bytes];
                let mut pos = entry.head;
                while pos != EMPTY_POS {
                    let r = pos as usize;
                    output[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(row);
                    pos = self.scratch.next_pos[r];
                }
                self.cache.insert(entry.id, row);
            }
        }

        #[cfg(test)]
        self.shared
            .test_hooks
            .last_demand_unique_misses
            .store(unique_misses, Ordering::Release);

        if let Some(t0) = t0 {
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let hit_pct = (hits as f64) * 100.0 / (total_ids as f64);
            let label = match kind {
                GatherKind::Single => "demand",
                GatherKind::Batch => "batch",
            };
            write_stats_line(
                &mut std::io::stderr(),
                format_args!(
                    "[ple-ngram] kind={label} rows={total_ids} hits={hits} ({hit_pct:.1}%) uniq_miss={unique_misses} io={:.2}MiB total_ms={total_ms:.2} io_ms={io_ms:.2} lanes={}",
                    io_bytes as f64 / (1024.0 * 1024.0),
                    self.pool.num_lanes(),
                ),
            );
        }
        Ok(output)
    }

    fn prefetch(&mut self, tokens: &[i32], mut history: [i32; 2], shared: &Shared, my_gen: u64) {
        #[cfg(test)]
        struct NotifyPrefetchDone<'a>(&'a Shared);
        #[cfg(test)]
        impl Drop for NotifyPrefetchDone<'_> {
            fn drop(&mut self) {
                let mut n = self.0.test_hooks.prefetch_done_mu.lock().unwrap();
                *n += 1;
                self.0.test_hooks.prefetch_done_cv.notify_all();
            }
        }
        #[cfg(test)]
        let _done_guard = NotifyPrefetchDone(shared);

        if self.pool.is_retired() || self.cache.capacity() == 0 || tokens.is_empty() {
            return;
        }
        let should_yield = || {
            shared.demand_pending.load(Ordering::Acquire) > 0
                || shared.shutdown.load(Ordering::Acquire)
                || shared.prefetch_gen.load(Ordering::Acquire) != my_gen
        };
        if should_yield() {
            #[cfg(test)]
            shared.test_hooks.prefetch_preempts.fetch_add(1, Ordering::AcqRel);
            return;
        }

        let t0 = self.stats_enabled.then(Instant::now);
        self.scratch.ids.clear();
        self.scratch.ids.reserve(tokens.len() * 16);
        for &t in tokens {
            self.push_token_ids(t, &mut history);
        }
        self.scratch.miss_entries.clear();
        self.scratch.miss_map.clear();
        let cap = self.cache.capacity();
        for &id in &self.scratch.ids {
            if self.cache.touch_if_present(id) {
                continue;
            }
            if self.scratch.miss_map.contains_key(&id) {
                continue;
            }
            if self.scratch.miss_entries.len() >= cap {
                break;
            }
            let idx = self.scratch.miss_entries.len() as u32;
            self.scratch.miss_map.insert(id, idx);
            self.scratch.miss_entries.push(MissEntry {
                file_off: self.table.row_offset(id),
                id,
                head: EMPTY_POS,
            });
        }
        if self.scratch.miss_entries.is_empty() {
            return;
        }
        if self.scratch.miss_entries.len() >= PARALLEL_MIN_MISSES {
            self.scratch
                .miss_entries
                .sort_unstable_by_key(|e| e.file_off);
        }
        self.scratch.miss_ids.clear();
        self.scratch
            .miss_ids
            .extend(self.scratch.miss_entries.iter().map(|e| e.id));

        let row_bytes = self.table.row_bytes;
        let wave_bytes = PREFETCH_WAVE * row_bytes;
        if self.scratch.fetched.len() < wave_bytes {
            self.scratch.fetched.resize(wave_bytes, 0);
        }

        let mut loaded = 0usize;
        let mut io_bytes = 0u64;
        let mut preempted = false;
        let total_planned = self.scratch.miss_ids.len();

        for wave in self.scratch.miss_ids.chunks(PREFETCH_WAVE) {
            if should_yield() {
                preempted = true;
                #[cfg(test)]
                shared.test_hooks.prefetch_preempts.fetch_add(1, Ordering::AcqRel);
                break;
            }
            let bytes_len = wave.len() * row_bytes;
            match self
                .pool
                .read_rows(&self.table, wave, &mut self.scratch.fetched[..bytes_len])
            {
                Ok(b) => {
                    io_bytes += b;
                    for (k, &id) in wave.iter().enumerate() {
                        let row = &self.scratch.fetched[k * row_bytes..(k + 1) * row_bytes];
                        self.cache.insert(id, row);
                    }
                    loaded += wave.len();
                    #[cfg(test)]
                    {
                        let w = shared
                            .test_hooks
                            .prefetch_waves_done
                            .fetch_add(1, Ordering::AcqRel)
                            + 1;
                        shared
                            .test_hooks
                            .prefetch_rows_loaded
                            .fetch_add(wave.len(), Ordering::AcqRel);
                        let cb = shared.test_hooks.after_wave.lock().unwrap().clone();
                        if let Some(cb) = cb {
                            cb(w);
                        }
                    }
                }
                Err(_) => break,
            }
        }

        if let Some(t0) = t0 {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            write_stats_line(
                &mut std::io::stderr(),
                format_args!(
                    "[ple-ngram] kind=prefetch loaded={loaded}/{total_planned} preempted={preempted} io={:.2}MiB ms={ms:.2} lanes={}",
                    io_bytes as f64 / (1024.0 * 1024.0),
                    self.pool.num_lanes(),
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn row_cache_hits_evicts_lru_and_handles_zero_budget() {
        let mut disabled = RowCache::try_new(0, 16).unwrap();
        disabled.insert(0, &[7u8; 16]);
        let mut out = [0u8; 16];
        assert!(!disabled.get_into(0, &mut out));
        assert_eq!(disabled.capacity(), 0);
        assert!(RowCache::try_new(usize::MAX, 162).is_err());

        // Exactly 1 set of 4 ways: slot_bytes = 16 + 5 = 21, set_bytes = 84.
        let mut cache = RowCache::try_new(84, 16).unwrap();
        assert_eq!(cache.num_sets, 1);
        assert_eq!(cache.capacity(), 4);
        for id in 0..4u32 {
            cache.insert(id, &[id as u8 + 10; 16]);
        }
        // Touch id=0 so id=1 becomes the LRU victim.
        assert!(cache.get_into(0, &mut out));
        assert_eq!(out, [10u8; 16]);
        // Insert a 5th row -> must evict id=1 while keeping 0, 2, 3.
        cache.insert(4, &[44u8; 16]);
        assert!(!cache.get_into(1, &mut out), "id=1 should have been evicted as LRU");
        assert!(cache.get_into(0, &mut out));
        assert_eq!(out, [10u8; 16]);
        assert!(cache.get_into(2, &mut out));
        assert_eq!(out, [12u8; 16]);
        assert!(cache.get_into(3, &mut out));
        assert_eq!(out, [13u8; 16]);
        assert!(cache.get_into(4, &mut out));
        assert_eq!(out, [44u8; 16]);
        // Duplicate insert updates MRU without creating duplicate tags.
        cache.insert(4, &[99u8; 16]);
        assert!(cache.get_into(4, &mut out));
        assert_eq!(out, [99u8; 16]);
        assert!(cache.get_into(0, &mut out));
    }

    struct SyntheticFixture {
        dir: std::path::PathBuf,
        dims: Qwen4Dims,
        eos: i32,
        shard_offsets: Vec<u64>,
        shard_rows: usize,
        sizes: [i64; 16],
        offsets: [i64; 16],
        mult: [i64; 3],
        raw_file: Vec<u8>,
    }

    impl Drop for SyntheticFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    impl SyntheticFixture {
        fn create(tag: &str, shard_rows: usize, partial_tail_pad: usize) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "m3tis_ngram_test_{}_{}",
                std::process::id(),
                tag
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let dims = Qwen4Dims::EXP_125B;
            let row_words = dims.ngram_row_words;
            let row_bytes = dims.ngram_row_bytes;
            let total_rows = 128 * shard_rows;
            let head_size = (total_rows / 16) as i64;
            let sizes: [i64; 16] = std::array::from_fn(|i| head_size - (i as i64 % 3));
            let mut offsets = [0i64; 16];
            let mut cur = 0i64;
            for i in 0..16 {
                offsets[i] = cur;
                cur += sizes[i];
            }
            let mult = [23703573157769i64, 20109073645365i64, 8052911324071i64];
            let base = format!("{PLE}.{TABLE}");

            // Build tensor payload in deterministic order; put params first, then 128 shards,
            // plus optional trailing bytes so file length is not page-aligned (exercises EOF tail).
            let mut body = Vec::new();
            let mut header_entries = Vec::new();

            let push_i64 = |name: String, vals: &[i64], body: &mut Vec<u8>, hdr: &mut Vec<String>| {
                let start = body.len();
                for &v in vals {
                    body.extend_from_slice(&v.to_le_bytes());
                }
                let end = body.len();
                hdr.push(format!(
                    "\"{name}\":{{\"dtype\":\"I64\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    vals.len()
                ));
            };
            push_i64(format!("{base}.head_vocab_sizes"), &sizes, &mut body, &mut header_entries);
            push_i64(format!("{base}.head_offsets"), &offsets, &mut body, &mut header_entries);
            push_i64(format!("{base}.layer_multipliers"), &mult, &mut body, &mut header_entries);

            let mut rel_shard_offsets = Vec::with_capacity(128);
            for s in 0..128usize {
                let start = body.len();
                rel_shard_offsets.push(start as u64);
                for r in 0..shard_rows {
                    let row_id = (s * shard_rows + r) as u64;
                    let mut x = row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
                    for b in 0..row_bytes {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        body.push(((x >> 33) ^ (b as u64)) as u8);
                    }
                }
                let end = body.len();
                header_entries.push(format!(
                    "\"{base}.shard_{s}.trellis\":{{\"dtype\":\"I16\",\"shape\":[{shard_rows},{row_words}],\"data_offsets\":[{start},{end}]}}"
                ));
            }
            if partial_tail_pad > 0 {
                body.resize(body.len() + partial_tail_pad, 0xCC);
            }

            let header_json = format!("{{{}}}", header_entries.join(","));
            let header_bytes = header_json.as_bytes();
            let data_base = 8 + header_bytes.len() as u64;
            let mut raw_file = Vec::with_capacity(data_base as usize + body.len());
            raw_file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            raw_file.extend_from_slice(header_bytes);
            raw_file.extend_from_slice(&body);

            let st_path = dir.join("ngram_embedding.safetensors");
            std::fs::File::create(&st_path)
                .unwrap()
                .write_all(&raw_file)
                .unwrap();
            let shard_offsets = rel_shard_offsets.into_iter().map(|o| data_base + o).collect();
            Self {
                dir,
                dims,
                eos: 248044,
                shard_offsets,
                shard_rows,
                sizes,
                offsets,
                mult,
                raw_file,
            }
        }

        fn index(&self) -> SafetensorsIndex {
            SafetensorsIndex::open_file(&self.dir.join("ngram_embedding.safetensors")).unwrap()
        }

        fn reference_gather(&self, tokens: &[i32], history: &mut [i32; 2]) -> Vec<u8> {
            let rb = self.dims.ngram_row_bytes;
            let mut out = Vec::with_capacity(tokens.len() * 16 * rb);
            for &t in tokens {
                let two = (t as i64).wrapping_mul(self.mult[0])
                    ^ (history[1] as i64).wrapping_mul(self.mult[1]);
                let three = two ^ (history[0] as i64).wrapping_mul(self.mult[2]);
                for h in 0..16 {
                    let hash = if h < 8 { two } else { three };
                    let id = (self.offsets[h] + hash.rem_euclid(self.sizes[h])) as usize;
                    let off = self.shard_offsets[id / self.shard_rows] as usize
                        + (id % self.shard_rows) * rb;
                    out.extend_from_slice(&self.raw_file[off..off + rb]);
                }
                *history = if t == self.eos {
                    [t, t]
                } else {
                    [history[1], t]
                };
            }
            out
        }
    }

    #[test]
    fn parallel_lanes_cache_and_eof_tail_match_reference_bit_for_bit() {
        // 48 rows/shard * 128 shards = 6144 rows (~995 KiB) + 177-byte partial tail page.
        let fix = SyntheticFixture::create("parity", 48, 177);
        assert_ne!(fix.raw_file.len() % PAGE, 0, "must exercise non-page-aligned EOF tail");
        let st = fix.index();

        // Mix unique tokens, repeated tokens (dedup), and EOS resets.
        let mut tokens = Vec::with_capacity(600);
        for i in 0..600i32 {
            if i % 97 == 0 {
                tokens.push(fix.eos);
            } else if i % 5 == 0 {
                tokens.push(42);
            } else {
                tokens.push((i * 131 + 17) % 100_000);
            }
        }
        let mut ref_hist = [fix.eos; 2];
        let expected = fix.reference_gather(&tokens, &mut ref_hist);

        // Test matrix: (io_threads, cache_bytes) including 0-cache, tiny-cache (eviction), full-cache, 1 vs 4 lanes.
        for (io_threads, cache_bytes) in [(1, 0), (4, 0), (1, 128 * 1024), (4, 128 * 1024), (4, 4 * 1024 * 1024)] {
            let cfg = NgramConfig {
                cache_bytes,
                io_threads,
                prefetch_enabled: false,
                stats_enabled: false,
            };
            let store = NgramStore::open_with_config(&st, &fix.dir, fix.eos, fix.dims, cfg).unwrap();
            let mut h1 = [fix.eos; 2];
            let got1 = store.gather(&tokens, &mut h1).unwrap();
            assert_eq!(h1, ref_hist, "history mismatch for threads={io_threads} cache={cache_bytes}");
            assert_eq!(got1, expected, "cold gather mismatch for threads={io_threads} cache={cache_bytes}");

            // Repeat to exercise warm cache hits & split-chunk history continuity.
            let mut h2 = [fix.eos; 2];
            let mut split_got = Vec::with_capacity(expected.len());
            for chunk in tokens.chunks(73) {
                split_got.extend(store.gather(chunk, &mut h2).unwrap());
            }
            assert_eq!(h2, ref_hist);
            assert_eq!(split_got, expected, "warm split mismatch for threads={io_threads} cache={cache_bytes}");
        }
    }

    #[test]
    fn start_batch_matches_single_gathers_and_updates_each_history() {
        let fix = SyntheticFixture::create("batch", 32, 91);
        let st = fix.index();
        let cfg = NgramConfig {
            cache_bytes: 2 * 1024 * 1024,
            io_threads: 4,
            prefetch_enabled: false,
            stats_enabled: false,
        };
        let store = NgramStore::open_with_config(&st, &fix.dir, fix.eos, fix.dims, cfg).unwrap();

        let items: Vec<(i32, [i32; 2])> = (0..16i32)
            .map(|k| {
                let tok = if k == 5 { fix.eos } else { 1000 + k * 7 };
                let hist = [10 + k, 20 + k];
                (tok, hist)
            })
            .collect();

        let (batch_bytes, batch_hists) = store.start_batch(&items).unwrap().finish().unwrap();
        let mut ref_bytes = Vec::new();
        let mut ref_hists = Vec::new();
        for &(tok, mut h) in &items {
            ref_bytes.extend(fix.reference_gather(&[tok], &mut h));
            ref_hists.push(h);
        }
        assert_eq!(batch_hists, ref_hists);
        assert_eq!(batch_bytes, ref_bytes);
    }

    #[test]
    fn deferred_prefetch_arms_after_demand_preempts_cleanly_and_clears_on_drop() {
        // 128 rows/shard * 128 shards = 16,384 rows so multi-wave (> PREFETCH_WAVE=512)
        // prefetches have plenty of unique misses and fit comfortably in the 8 MiB test cache.
        let fix = SyntheticFixture::create("prefetch", 128, 33);
        let st = fix.index();
        let cfg = NgramConfig {
            cache_bytes: 8 * 1024 * 1024,
            io_threads: 4,
            prefetch_enabled: true,
            stats_enabled: false,
        };
        let store = NgramStore::open_with_config(&st, &fix.dir, fix.eos, fix.dims, cfg).unwrap();

        let chunk0: Vec<i32> = (1..97).collect();
        let chunk1: Vec<i32> = (200..296).collect();
        let h0 = [fix.eos; 2];

        // 1. Guard dropped without calling `start()` must clear deferred_prefetch.
        {
            let _guard = store.arm_next_prefetch(h0, &chunk0, Some(&chunk1));
            assert!(store.shared.lock_mailbox().deferred_prefetch.is_some());
        }
        assert!(store.shared.lock_mailbox().deferred_prefetch.is_none());

        // 2. Armed prefetch runs after chunk0 demand and genuinely warms chunk1 to 0 misses.
        let _guard = store.arm_next_prefetch(h0, &chunk0, Some(&chunk1));
        let mut h = h0;
        let got0 = store.gather(&chunk0, &mut h).unwrap();
        let mut ref_h = h0;
        let exp0 = fix.reference_gather(&chunk0, &mut ref_h);
        assert_eq!(h, ref_h);
        assert_eq!(got0, exp0);

        // Wait deterministically for the armed prefetch of chunk1 to complete.
        {
            let (done, wait_res) = store
                .shared
                .test_hooks
                .prefetch_done_cv
                .wait_timeout_while(
                    store.shared.test_hooks.prefetch_done_mu.lock().unwrap(),
                    std::time::Duration::from_secs(5),
                    |count| *count < 1,
                )
                .unwrap();
            assert!(
                !wait_res.timed_out() && *done >= 1,
                "timed out waiting for armed prefetch to complete"
            );
        }
        assert!(
            store
                .shared
                .test_hooks
                .prefetch_rows_loaded
                .load(Ordering::Acquire)
                > 0,
            "armed prefetch must load chunk1 rows into RowCache"
        );

        let got1 = store.gather(&chunk1, &mut h).unwrap();
        let exp1 = fix.reference_gather(&chunk1, &mut ref_h);
        assert_eq!(h, ref_h);
        assert_eq!(got1, exp1);
        assert_eq!(
            store
                .shared
                .test_hooks
                .last_demand_unique_misses
                .load(Ordering::Acquire),
            0,
            "chunk1 must be served entirely from cache after armed prefetch completed"
        );

        // 3. Deterministic mid-prefetch demand preemption between wave 1 and wave 2.
        let chunk2: Vec<i32> = (1000..1180).collect(); // 180 tokens -> > 2 waves of PREFETCH_WAVE=512
        let chunk3: Vec<i32> = (2000..2020).collect();
        store
            .shared
            .test_hooks
            .prefetch_waves_done
            .store(0, Ordering::Release);
        store
            .shared
            .test_hooks
            .prefetch_rows_loaded
            .store(0, Ordering::Release);
        store
            .shared
            .test_hooks
            .prefetch_preempts
            .store(0, Ordering::Release);

        let (wave1_tx, wave1_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
        let release_rx = Mutex::new(release_rx);
        *store.shared.test_hooks.after_wave.lock().unwrap() = Some(Arc::new(move |wave| {
            if wave == 1 {
                let _ = wave1_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        }));

        store.prefetch(&chunk2, h);
        wave1_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("prefetch must complete wave 1");

        // Submit demand while prefetch is paused between wave 1 and wave 2.
        let pending = store.start(&chunk3, h).unwrap();
        release_tx.send(()).unwrap();
        let mut h3 = h;
        let got3 = pending.finish(&mut h3).unwrap();
        let mut ref_h3 = ref_h;
        let exp3 = fix.reference_gather(&chunk3, &mut ref_h3);
        assert_eq!(h3, ref_h3);
        assert_eq!(got3, exp3);

        *store.shared.test_hooks.after_wave.lock().unwrap() = None;
        assert!(
            store
                .shared
                .test_hooks
                .prefetch_preempts
                .load(Ordering::Acquire)
                >= 1,
            "pending demand must preempt in-flight prefetch before wave 2"
        );
        assert_eq!(
            store
                .shared
                .test_hooks
                .prefetch_waves_done
                .load(Ordering::Acquire),
            1,
            "preempted prefetch must stop after wave 1"
        );
        assert_eq!(
            store
                .shared
                .test_hooks
                .prefetch_rows_loaded
                .load(Ordering::Acquire),
            PREFETCH_WAVE,
            "wave 1 rows must remain counted and cached before preemption"
        );

        // 4. Zero-byte cache disables prefetch automatically.
        let no_cache_cfg = NgramConfig {
            cache_bytes: 0,
            io_threads: 2,
            prefetch_enabled: true,
            stats_enabled: false,
        };
        let store_no_cache =
            NgramStore::open_with_config(&st, &fix.dir, fix.eos, fix.dims, no_cache_cfg).unwrap();
        assert!(!store_no_cache.prefetch_enabled);
        let _g = store_no_cache.arm_next_prefetch(h0, &chunk0, Some(&chunk1));
        assert!(store_no_cache
            .shared
            .lock_mailbox()
            .deferred_prefetch
            .is_none());
    }

    #[test]
    fn worker_exit_unblocks_queued_demands_and_stats_tolerates_write_errors() {
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::from_raw_os_error(28 /* ENOSPC */))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::from_raw_os_error(28 /* ENOSPC */))
            }
        }
        // Stats writes must never panic even when stderr hits ENOSPC (/dev/full) or EPIPE.
        write_stats_line(&mut FailingWriter, format_args!("[ple-ngram] test={}", 42));

        // Dropping WorkerExitGuard with queued demands must close the mailbox, reset
        // demand_pending, and drop queued reply senders so callers unblock with Err.
        let shared = Arc::new(Shared {
            mailbox: Mutex::new(Mailbox {
                demands: VecDeque::new(),
                prefetch: None,
                deferred_prefetch: None,
                closed: false,
            }),
            cv: Condvar::new(),
            demand_pending: AtomicUsize::new(0),
            prefetch_gen: AtomicU64::new(0),
            next_deferred_token: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            test_hooks: TestHooks::new(),
        });
        let (reply, rx) = mpsc::sync_channel::<Completed>(1);
        shared.demand_pending.fetch_add(1, Ordering::Release);
        shared.lock_mailbox().demands.push_back(DemandReq::Single {
            tokens: vec![1, 2, 3],
            history: [0, 0],
            reply,
        });
        let pending = Pending(rx);

        {
            let _exit = WorkerExitGuard(Arc::clone(&shared));
        }

        assert!(shared.lock_mailbox().closed);
        assert!(shared.lock_mailbox().demands.is_empty());
        assert_eq!(shared.demand_pending.load(Ordering::Acquire), 0);
        let mut h = [0, 0];
        assert!(pending.finish(&mut h).is_err());
    }

    #[test]
    #[ignore = "NVMe microbenchmark on real 49 GiB Qwen3.8-Flash-Next ngram_embedding.safetensors"]
    fn bench_real_ngram_store_nvme() {
        use std::collections::BTreeSet;
        let dir = std::path::PathBuf::from(std::env::var_os("M3TIS_QWEN4_DIR").unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
                .join(".cache/m3tis/models/Qwen3.8-Flash-Next-Uncensored-M3TiS-v2")
                .into_os_string()
        }));
        let path = dir.join("ngram_embedding.safetensors");
        assert!(path.exists(), "missing {}", path.display());
        let st = SafetensorsIndex::open_file(&path).unwrap();
        let dims = Qwen4Dims::EXP_125B;
        let eos = 248044;

        // Verify direct I/O is actually active so OS page cache cannot skew NVMe numbers.
        let probe_df = DirectFile::open(&path).unwrap();
        eprintln!(
            "[ngram-bench] file={} size={:.2}GiB direct={}",
            path.display(),
            probe_df.len as f64 / (1024.0 * 1024.0 * 1024.0),
            probe_df.direct
        );
        drop(probe_df);

        // Deterministic realistic-entropy 16K token prompt split into 4 x 4096 chunks.
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let prompt: Vec<i32> = (0..16384)
            .map(|_| {
                let r = next_u64();
                if r % 100 < 55 {
                    (r % 512) as i32 + 10
                } else if r % 100 < 85 {
                    (r % 8192) as i32 + 512
                } else {
                    (r % 200_000) as i32 + 8192
                }
            })
            .collect();
        let chunks: Vec<&[i32]> = prompt.chunks(4096).collect();

        // Warm up SSD power state & CPU clocks with an unrelated 1024-token read.
        {
            let warm_cfg = NgramConfig {
                cache_bytes: 0,
                io_threads: 4,
                prefetch_enabled: false,
                stats_enabled: false,
            };
            let warm_store = NgramStore::open_with_config(&st, &dir, eos, dims, warm_cfg).unwrap();
            let warm_toks: Vec<i32> = (190_000..191_024).collect();
            let mut h = [eos; 2];
            let _ = warm_store.gather(&warm_toks, &mut h).unwrap();
        }

        // Exact legacy baseline (QD=64, 1 thread, unregistered buffers, HashMap+BTreeSet+Box<[u8]>).
        let reference_digest = {
            let base = format!("{PLE}.{TABLE}");
            let mut shards = Vec::with_capacity(128);
            let mut shard_rows = 0usize;
            for i in 0..128 {
                let loc = st.get(&format!("{base}.shard_{i}.trellis")).unwrap();
                shard_rows = loc.shape[0];
                shards.push(loc.file_offset);
            }
            let read_i64 = |name: &str, n: usize| -> Vec<i64> {
                let raw = st.read_vec(name).unwrap();
                (0..n)
                    .map(|i| i64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()))
                    .collect()
            };
            let sizes: [i64; 16] = read_i64(&format!("{base}.head_vocab_sizes"), 16)
                .try_into()
                .unwrap();
            let offsets: [i64; 16] = read_i64(&format!("{base}.head_offsets"), 16)
                .try_into()
                .unwrap();
            let mult: [i64; 3] = read_i64(&format!("{base}.layer_multipliers"), 3)
                .try_into()
                .unwrap();
            let st_file = st.shard_file(0).unwrap();
            let file = DirectFile::open_from_fd(st_file.as_raw_fd()).unwrap();
            let mut tail = vec![0u8; file.len as usize % PAGE];
            let tail_start = file.len - tail.len() as u64;
            if !tail.is_empty() {
                st_file.read_exact_at(&mut tail, tail_start).unwrap();
            }
            // Declare `pages` before `ring` so `ring` drops before `pages`.
            let mut pages = Some(vec![Buffer([0; 2 * PAGE]); 64]);
            let mut ring = IoRing::new(64, false).unwrap();
            let mut cache: HashMap<usize, (Box<[u8]>, u64)> = HashMap::new();
            let mut recent: BTreeSet<(u64, usize)> = BTreeSet::new();
            let mut clock = 0u64;
            let rb = dims.ngram_row_bytes;

            let mut legacy_gather = |tokens: &[i32], history: &mut [i32; 2]| -> Vec<u8> {
                let mut next = *history;
                let mut ids = Vec::with_capacity(tokens.len() * 16);
                for &t in tokens {
                    let two = (t as i64).wrapping_mul(mult[0])
                        ^ (next[1] as i64).wrapping_mul(mult[1]);
                    let three = two ^ (next[0] as i64).wrapping_mul(mult[2]);
                    for h in 0..16 {
                        let hash = if h < 8 { two } else { three };
                        ids.push((offsets[h] + hash.rem_euclid(sizes[h])) as usize);
                    }
                    next = step_history(next, t, eos);
                }
                let mut output = vec![0u8; ids.len() * rb];
                let mut misses: HashMap<usize, Vec<usize>> = HashMap::new();
                for (r, &id) in ids.iter().enumerate() {
                    if let Some((row, stamp)) = cache.get_mut(&id) {
                        output[r * rb..(r + 1) * rb].copy_from_slice(row);
                        recent.remove(&(*stamp, id));
                        clock += 1;
                        *stamp = clock;
                        recent.insert((clock, id));
                    } else {
                        misses.entry(id).or_default().push(r);
                    }
                }
                let missing: Vec<_> = misses.into_iter().collect();
                for batch in missing.chunks(64) {
                    let mut ops = Vec::with_capacity(batch.len());
                    let page_bufs = pages.as_mut().expect("legacy bounce pages");
                    for (i, (id, _)) in batch.iter().enumerate() {
                        let off = shards[id / shard_rows] + ((id % shard_rows) * rb) as u64;
                        let aligned = off / PAGE as u64 * PAGE as u64;
                        let end = (off + rb as u64).div_ceil(PAGE as u64) * PAGE as u64;
                        let whole = (end.min(tail_start) - aligned) as usize;
                        if whole > 0 {
                            ops.push(ReadOp {
                                fd: file.fd(),
                                offset: aligned,
                                len: whole,
                                dst: page_bufs[i].0.as_mut_ptr(),
                                fixed_buf_idx: -1,
                                user_data: i as u64,
                            });
                        }
                        if end > tail_start {
                            page_bufs[i].0[whole..whole + tail.len()].copy_from_slice(&tail);
                        }
                    }
                    if let Err((err, drained)) =
                        ring.read_batch_sync_checked(&ops, &mut IoStats::default())
                    {
                        if !drained && !ring.cancel_and_drain() {
                            if let Some(leaked) = pages.take() {
                                std::mem::forget(leaked);
                            }
                        }
                        panic!("legacy read_batch_sync_checked failed: {err}");
                    }
                    let page_bufs = pages.as_ref().expect("legacy bounce pages");
                    for (i, (id, positions)) in batch.iter().enumerate() {
                        let start = (shards[id / shard_rows] as usize + (id % shard_rows) * rb) % PAGE;
                        let row: Box<[u8]> = page_bufs[i].0[start..start + rb].into();
                        for &r in positions {
                            output[r * rb..(r + 1) * rb].copy_from_slice(&row);
                        }
                        if cache.len() >= 1_000_000 {
                            let (_, old) = recent.pop_first().unwrap();
                            cache.remove(&old);
                        }
                        clock += 1;
                        cache.insert(*id, (row, clock));
                        recent.insert((clock, *id));
                    }
                }
                *history = next;
                output
            };

            let mut hist = [eos; 2];
            let mut digest = 0xcbf29ce484222325u64;
            let mut total_wait = std::time::Duration::ZERO;
            for chunk in &chunks {
                let t0 = Instant::now();
                let bytes = legacy_gather(chunk, &mut hist);
                total_wait += t0.elapsed();
                for &b in &bytes {
                    digest = (digest ^ u64::from(b)).wrapping_mul(0x100000001b3);
                }
            }
            let cold_ms = total_wait.as_secs_f64() * 1e3;

            let mut hist2 = [eos; 2];
            let t_warm = Instant::now();
            for chunk in &chunks {
                let _ = legacy_gather(chunk, &mut hist2);
            }
            let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;

            let mut dh = [eos; 2];
            let t_dec = Instant::now();
            for step in 0..64i32 {
                let _ = legacy_gather(&[210_000 + step], &mut dh);
            }
            let dec_us = t_dec.elapsed().as_secs_f64() * 1e6 / 64.0;

            let t_b16 = Instant::now();
            for k in 0..16i32 {
                let mut h = [eos, 220_000 + k * 31 + 1];
                let _ = legacy_gather(&[220_000 + k * 31], &mut h);
            }
            let b16_us = t_b16.elapsed().as_secs_f64() * 1e6;

            eprintln!(
                "[ngram-bench] {:22} cold_16k_wait={:7.1}ms  warm_16k={:6.1}ms  cold_dec1={:6.1}us  cold_batch16={:7.1}us",
                "LEGACY_1T_QD64_HM", cold_ms, warm_ms, dec_us, b16_us
            );
            digest
        };

        let configs = [
            ("NEW_1T_QD256_256MB", 1, 256 * 1024 * 1024, false),
            ("NEW_4T_QD256_0MB", 4, 0, false),
            ("NEW_4T_QD256_256MB", 4, 256 * 1024 * 1024, false),
            ("NEW_4T_QD256_256MB_PF", 4, 256 * 1024 * 1024, true),
            ("NEW_8T_QD256_256MB", 8, 256 * 1024 * 1024, false),
        ];

        for (name, io_threads, cache_bytes, sim_gpu_overlap) in configs {
            let cfg = NgramConfig {
                cache_bytes,
                io_threads,
                prefetch_enabled: sim_gpu_overlap,
                stats_enabled: false,
            };
            let store = NgramStore::open_with_config(&st, &dir, eos, dims, cfg).unwrap();

            // Cold 16K prefill (4 x 4096 chunks).
            let mut hist = [eos; 2];
            let mut digest = 0xcbf29ce484222325u64;
            let mut total_wait = std::time::Duration::ZERO;
            for (ci, chunk) in chunks.iter().enumerate() {
                let next = chunks.get(ci + 1).copied();
                let _pf = store.arm_next_prefetch(hist, chunk, next);
                let t0 = Instant::now();
                let bytes = store.gather(chunk, &mut hist).unwrap();
                total_wait += t0.elapsed();
                let t_window = Instant::now();
                for &b in &bytes {
                    digest = (digest ^ u64::from(b)).wrapping_mul(0x100000001b3);
                }
                if sim_gpu_overlap && next.is_some() {
                    // Simulate a 300 ms GPU Layers 1..47 compute window net of digest work.
                    let remaining =
                        std::time::Duration::from_millis(300).saturating_sub(t_window.elapsed());
                    if !remaining.is_zero() {
                        std::thread::sleep(remaining);
                    }
                }
            }
            assert_eq!(digest, reference_digest, "digest mismatch for {name}");

            // Warm repeat 16K prefill.
            let mut hist2 = [eos; 2];
            let t_warm = Instant::now();
            for chunk in &chunks {
                let _ = store.gather(chunk, &mut hist2).unwrap();
            }
            let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;

            // 64 cold single-token decode steps (unseen token ids).
            let mut dh = [eos; 2];
            let t_dec = Instant::now();
            for step in 0..64i32 {
                let _ = store.gather(&[210_000 + step], &mut dh).unwrap();
            }
            let dec_us = t_dec.elapsed().as_secs_f64() * 1e6 / 64.0;

            // 16-sequence batched decode (16 unseen tokens) in one batched call.
            let batch_items: Vec<(i32, [i32; 2])> = (0..16i32)
                .map(|k| (220_000 + k * 31, [eos, 220_000 + k * 31 + 1]))
                .collect();
            let t_b16 = Instant::now();
            let _ = store.start_batch(&batch_items).unwrap().finish().unwrap();
            let b16_us = t_b16.elapsed().as_secs_f64() * 1e6;

            eprintln!(
                "[ngram-bench] {:22} cold_16k_wait={:7.1}ms  warm_16k={:6.1}ms  cold_dec1={:6.1}us  cold_batch16={:7.1}us",
                name,
                total_wait.as_secs_f64() * 1e3,
                warm_ms,
                dec_us,
                b16_us,
            );
        }
    }
}
