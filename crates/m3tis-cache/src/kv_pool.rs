//! Global sparse KV residency, graph miss service, and session offload.
use m3tis_cuda::sparse_kv_pool::*;
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_io::{BoundedWriteRing, DirectFile, IoPriority, IoRing, IoStats, ReadOp, SECTOR_BYTES, WriteOp};
use std::collections::{HashMap, HashSet};
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const READ_BATCH: usize = 512;
const WRITE_BATCH: usize = 64;
const NONE: u32 = u32::MAX;
const TIMEOUT: Duration = Duration::from_secs(30);
const MAGIC: &[u8; 8] = b"M3TISKV1";

#[derive(Debug, Clone)]
pub struct SparseKvPoolConfig {
    pub n_layers: usize,
    pub max_blocks_per_layer: usize,
    pub block_tokens: usize,
    pub block_bytes: usize,
    pub pool_slots: usize,
    pub offload_dir: PathBuf,
    pub max_nvme_bytes: u64,
    /// Zero selects the default of four outstanding writes.
    pub write_max_inflight: usize,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SparseKvPoolStats {
    pub vram_hits: u64,
    pub vram_misses: u64,
    pub nvme_read_ops: u64,
    pub nvme_read_bytes: u64,
    pub nvme_write_ops: u64,
    pub nvme_write_bytes: u64,
    pub raw_write_barriers: u64,
    pub evictions: u64,
    pub warmup_blocks_loaded: u64,
    pub sessions_invalidated: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvBlockKey {
    pub session_id: u64,
    pub layer_id: u16,
    pub block_id: u32,
}

impl KvBlockKey {
    fn patch(self, slot: i32) -> KvTablePatch {
        KvTablePatch {
            layer: self.layer_id.into(),
            block_id: self.block_id,
            slot,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SlotMeta {
    key: Option<KvBlockKey>,
    generation: u32,
    pin_epoch: u64,
}

struct GlobalExactLru {
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    map: HashMap<KvBlockKey, u32>,
    free_slots: Vec<u32>,
    slots: Vec<SlotMeta>,
    session_gen: HashMap<u64, u32>,
    last_session: u64,
}

impl GlobalExactLru {
    fn new(capacity: usize) -> Self {
        Self {
            prev: vec![NONE; capacity],
            next: vec![NONE; capacity],
            head: NONE,
            tail: NONE,
            map: HashMap::new(),
            free_slots: (0..capacity as u32).rev().collect(),
            slots: vec![SlotMeta::default(); capacity],
            session_gen: HashMap::new(),
            last_session: 0,
        }
    }

    fn new_session(&mut self) -> u64 {
        self.last_session = self
            .last_session
            .checked_add(1)
            .expect("KV session IDs exhausted");
        self.session_gen.insert(self.last_session, 1);
        self.last_session
    }

    fn invalidate_session(&mut self, id: u64) {
        self.session_gen.remove(&id);
    }

    fn detach(&mut self, slot: u32) {
        let i = slot as usize;
        let (prev, next) = (self.prev[i], self.next[i]);
        if prev == NONE {
            self.head = next;
        } else {
            self.next[prev as usize] = next;
        }
        if next == NONE {
            self.tail = prev;
        } else {
            self.prev[next as usize] = prev;
        }
    }

    fn prepend(&mut self, slot: u32) {
        self.prev[slot as usize] = NONE;
        self.next[slot as usize] = self.head;
        if self.head == NONE {
            self.tail = slot;
        } else {
            self.prev[self.head as usize] = slot;
        }
        self.head = slot;
    }

    fn lookup_and_touch(&mut self, key: KvBlockKey, epoch: u64) -> Option<u32> {
        let slot = *self.map.get(&key)?;
        let meta = &mut self.slots[slot as usize];
        if self.session_gen.get(&key.session_id) != Some(&meta.generation) {
            self.map.remove(&key);
            return None;
        }
        meta.pin_epoch = epoch;
        if slot != self.head {
            self.detach(slot);
            self.prepend(slot);
        }
        Some(slot)
    }

    fn allocate_slot(&mut self, key: KvBlockKey, epoch: u64) -> Result<(u32, Option<KvBlockKey>)> {
        let generation = *self
            .session_gen
            .get(&key.session_id)
            .ok_or("inactive KV session")?;
        if let Some(slot) = self.lookup_and_touch(key, epoch) {
            return Ok((slot, None));
        }
        let mut evicted = None;
        let slot = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            let mut slot = self.tail;
            loop {
                if slot == NONE {
                    return Err("all KV slots pinned by this step".into());
                }
                let meta = self.slots[slot as usize];
                let old = meta.key.unwrap();
                let live = self.session_gen.get(&old.session_id) == Some(&meta.generation);
                if !live || meta.pin_epoch != epoch {
                    if self.map.get(&old) == Some(&slot) {
                        self.map.remove(&old);
                    }
                    self.detach(slot);
                    evicted = live.then_some(old);
                    break slot;
                }
                slot = self.prev[slot as usize];
            }
        };
        self.slots[slot as usize] = SlotMeta {
            key: Some(key),
            generation,
            pin_epoch: epoch,
        };
        self.prepend(slot);
        self.map.insert(key, slot);
        Ok((slot, evicted))
    }

    fn has_session(&self, id: u64) -> bool {
        self.session_gen.contains_key(&id)
    }

    fn resident_slot(&self, key: KvBlockKey) -> Option<u32> {
        let &slot = self.map.get(&key)?;
        (self.session_gen.get(&key.session_id) == Some(&self.slots[slot as usize].generation))
            .then_some(slot)
    }

    fn rekey_one_slot(&mut self, old: KvBlockKey, new: KvBlockKey) -> bool {
        let Some(slot) = self.resident_slot(old) else { return false };
        let Some(&generation) = self.session_gen.get(&new.session_id) else { return false };
        if self.resident_slot(new).is_some() {
            return false;
        }
        self.map.remove(&old);
        self.map.insert(new, slot);
        let meta = &mut self.slots[slot as usize];
        meta.key = Some(new);
        meta.generation = generation;
        true
    }
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn private_dir(path: &Path) -> io::Result<File> {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // Rebuild the path to remove a trailing slash or '/.' before O_NOFOLLOW.
    let clean: PathBuf = path.components().collect();
    DirBuilder::new().recursive(true).mode(0o700).create(&clean)?;
    #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
    let flags = 0o40000 | 0o100000;
    #[cfg(not(any(target_arch = "arm", target_arch = "aarch64")))]
    let flags = 0o200000 | 0o400000;
    let file = OpenOptions::new().read(true).custom_flags(flags).open(clean)?;
    let m = file.metadata()?;
    if m.uid() != unsafe { geteuid() } || m.mode() & 0o077 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "KV directory must be owner-only",
        ));
    }
    Ok(file)
}

struct BackingFile {
    file: DirectFile,
}

impl BackingFile {
    fn new(path: &Path) -> io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = private_dir(path)?;
        loop {
            let name = format!(
                "kv-{}-{}.bin",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            match DirectFile::create_unlinked_rw_at(dir.as_raw_fd(), &name, 0) {
                Ok(file) => {
                    let backing = Self { file };
                    if !backing.file.direct {
                        return Err(io::Error::other("KV offload requires O_DIRECT"));
                    }
                    return Ok(backing);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn grow(&mut self, end: u64, cap: u64, bytes: usize) -> io::Result<()> {
        if end > cap {
            return Err(io::Error::other("KV NVMe capacity exhausted"));
        }
        if end > self.file.len {
            let chunk = (64u64 << 20).next_multiple_of(bytes as u64);
            let len = end.next_multiple_of(chunk).min(cap);
            m3tis_io::fallocate_or_set_len(self.file.fd(), len)?;
            self.file.len = len;
        }
        Ok(())
    }
}

struct DiskPage {
    owners: Vec<KvBlockKey>,
    refs: usize,
    write_ud: Option<u64>,
}

struct WriteStage {
    buf: PinnedHostBuf,
    write_ud: Option<u64>,
}

struct KvNvmeStore {
    // Rings release registered buffers and descriptors before the backing allocations drop.
    read_ring: Option<IoRing>,
    prefetch_read_ring: Option<IoRing>,
    write_ring: Option<BoundedWriteRing>,
    h_read: Option<PinnedHostBuf>,
    writes: Vec<WriteStage>,
    next_stage: usize,
    last_ud: u64,
    backing: Option<Arc<BackingFile>>,
    ctx: Arc<CudaContext>,
    retired: bool,
    block_bytes: usize,
    cap: u64,
    pages: HashMap<KvBlockKey, u64>,
    backing_pages: HashMap<u64, DiskPage>,
    session_pages: HashMap<u64, Vec<(KvBlockKey, u64)>>,
    pending_free: Vec<(u64, u64)>,
    free_pages: Vec<u64>,
    next_page: u64,
    reads: IoStats,
    writes_submitted: u64,
    bytes_submitted: u64,
    barriers: u64,
}

impl KvNvmeStore {
    fn new(
        ctx: &Arc<CudaContext>,
        cfg: &SparseKvPoolConfig,
        read_batch: usize,
        write_batch: usize,
    ) -> Result<Self> {
        let bytes = cfg.block_bytes;
        let backing = BackingFile::new(&cfg.offload_dir)?;
        let mut buf = ctx.alloc_pinned(read_batch * bytes)?;
        let mut read_ring = IoRing::new_transferable_with_priority(64, false, IoPriority::CriticalRead)?;
        if buf.as_ptr() as usize % SECTOR_BYTES != 0 {
            return Err("unaligned KV read staging".into());
        }
        let mut prefetch_read_ring = IoRing::new_transferable_with_priority(64, false, IoPriority::PrefetchRead)?;
        match read_ring.register_buffers(&[(buf.as_mut_ptr(), buf.len())]) {
            Ok(()) => {
                // IoRing uses ordinary reads when the second registration exceeds RLIMIT_MEMLOCK.
                let _ = prefetch_read_ring.register_buffers(&[(buf.as_mut_ptr(), buf.len())]);
            }
            Err(e) if e.kind() == io::ErrorKind::OutOfMemory => {
                // Under default desktop RLIMIT_MEMLOCK (often 8 MiB), registering the full
                // pinned read staging buffer fails with ENOMEM. IoRing automatically falls back
                // to ordinary O_DIRECT reads when `registered_bufs == false`.
                static MEMLOCK_NOTE: std::sync::Once = std::sync::Once::new();
                MEMLOCK_NOTE.call_once(|| {
                    eprintln!(
                        "[kv-pool] note: register_buffers unavailable for {:.1} MiB staging ({e}); falling back to direct O_DIRECT reads",
                        buf.len() as f64 / (1024.0 * 1024.0),
                    );
                });
            }
            Err(e) => return Err(e.into()),
        }
        let depth = if cfg.write_max_inflight == 0 {
            4
        } else {
            cfg.write_max_inflight
        };
        let write_ring = BoundedWriteRing::new_transferable(32, depth)?;
        let mut writes = Vec::new();
        for _ in 0..write_ring.max_inflight() {
            let buf = ctx.alloc_pinned(write_batch * bytes)?;
            if buf.as_ptr() as usize % SECTOR_BYTES != 0 {
                return Err("unaligned KV write staging".into());
            }
            writes.push(WriteStage { buf, write_ud: None });
        }
        Ok(Self {
            backing: Some(Arc::new(backing)),
            ctx: Arc::clone(ctx),
            retired: false,
            read_ring: Some(read_ring),
            prefetch_read_ring: Some(prefetch_read_ring),
            write_ring: Some(write_ring),
            writes,
            h_read: Some(buf),
            next_stage: 0,
            last_ud: 0,
            block_bytes: bytes,
            cap: cfg.max_nvme_bytes.next_multiple_of(bytes as u64),
            pages: HashMap::new(),
            backing_pages: HashMap::new(),
            session_pages: HashMap::new(),
            pending_free: Vec::new(),
            free_pages: Vec::new(),
            next_page: 0,
            reads: IoStats::default(),
            writes_submitted: 0,
            bytes_submitted: 0,
            barriers: 0,
        })
    }

    fn next_write_buffer(&mut self) -> io::Result<usize> {
        let i = self.next_stage;
        if let Some(ud) = self.writes[i].write_ud {
            self.write_ring.as_mut().unwrap().drain_until(ud)?;
        }
        self.next_stage = (i + 1) % self.writes.len();
        Ok(i)
    }

    // One physical extent per SQE lets one completion protect every byte in a staging buffer.
    fn extent(&mut self, limit: usize) -> io::Result<(u64, usize)> {
        self.reap_pending_free()?;
        if self.free_pages.is_empty() && self.next_page >= self.cap / self.block_bytes as u64
            && let Some(&(_, ud)) = self.pending_free.iter().min_by_key(|(_, ud)| *ud)
        {
            self.write_ring.as_mut().unwrap().drain_until(ud)?;
            self.reap_pending_free()?;
        }
        if let Some(&first) = self.free_pages.last() {
            let n = self
                .free_pages
                .iter()
                .rev()
                .take(limit)
                .enumerate()
                .take_while(|(i, p)| **p == first + *i as u64)
                .count();
            Ok((first, n))
        } else {
            let left = self.cap / self.block_bytes as u64 - self.next_page;
            if left == 0 {
                return Err(io::Error::other("KV NVMe capacity exhausted"));
            }
            Ok((self.next_page, limit.min(left as usize)))
        }
    }

    fn submit(&mut self, first: u64, stage: usize, keys: &[KvBlockKey]) -> io::Result<()> {
        let n = keys.len();
        let bytes = self.block_bytes as u64;
        let backing = Arc::get_mut(self.backing.as_mut().unwrap()).expect("active KV backing");
        backing.grow((first + n as u64) * bytes, self.cap, self.block_bytes)?;
        self.last_ud = self
            .last_ud
            .checked_add(1)
            .ok_or_else(|| invalid("KV write ID overflow"))?;
        let ud = self.last_ud;
        self.writes[stage].write_ud = Some(ud);
        let op = WriteOp {
            fd: backing.file.fd(),
            offset: first * bytes,
            src: self.writes[stage].buf.as_ptr(),
            len: n * self.block_bytes,
            user_data: ud,
            fixed_buf_idx: -1,
        };
        unsafe {
            self.write_ring.as_mut().unwrap().submit_or_drain(op)?;
        }
        if self.free_pages.is_empty() {
            self.next_page += n as u64;
        } else {
            self.free_pages.truncate(self.free_pages.len() - n);
        }
        for (i, &key) in keys.iter().enumerate() {
            let page = first + i as u64;
            self.pages.insert(key, page);
            self.session_pages.entry(key.session_id).or_default().push((key, page));
            self.backing_pages.insert(page, DiskPage { refs: 1, write_ud: Some(ud), owners: vec![key] });
        }
        self.writes_submitted += 1;
        self.bytes_submitted += n as u64 * bytes;
        Ok(())
    }

    fn read_ops(
        &mut self, keys: &[KvBlockKey], deadline: Option<Instant>, should_abort: &impl Fn() -> bool,
    ) -> io::Result<Vec<ReadOp>> {
        let buf = self
            .h_read
            .as_mut()
            .ok_or_else(|| io::Error::other("KV read ring retired"))?;
        let write_ring = self.write_ring.as_mut().unwrap();
        let fd = self.backing.as_ref().unwrap().file.fd();
        let mut ops = Vec::with_capacity(keys.len());
        assert!(keys.len() <= buf.len() / self.block_bytes);
        for (i, key) in keys.iter().enumerate() {
            let &index = self.pages.get(key).ok_or_else(|| invalid("missing NVMe KV block"))?;
            let page = self.backing_pages.get_mut(&index).unwrap();
            if let Some(ud) = page.write_ud {
                if let Some(deadline) = deadline {
                    write_ring.drain_until_checked(ud, deadline, should_abort)?;
                } else {
                    write_ring.drain_until(ud)?;
                }
                page.write_ud = None;
                self.barriers += 1;
            }
            ops.push(ReadOp {
                fd,
                offset: index * self.block_bytes as u64,
                dst: unsafe { buf.as_mut_ptr().add(i * self.block_bytes) },
                len: self.block_bytes,
                user_data: i as u64,
                fixed_buf_idx: 0,
            });
        }
        Ok(ops)
    }

    fn read_critical_until(
        &mut self, keys: &[KvBlockKey], deadline: Instant, should_abort: impl Fn() -> bool,
    ) -> io::Result<&[u8]> {
        let ops = self.read_ops(keys, Some(deadline), &should_abort)?;
        if should_abort() || Instant::now() >= deadline {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "KV demand read aborted or timed out"));
        }
        // SAFETY: read_ops assigns disjoint ranges of h_read. read_result transfers that
        // allocation and both registrations to cleanup if the kernel still owns any range.
        let result = unsafe {
            self.read_ring.as_mut().unwrap().read_batch_sync_until(&ops, &mut self.reads, deadline, should_abort)
        };
        self.read_result(result, keys.len())
    }

    fn read_prefetch(&mut self, keys: &[KvBlockKey]) -> io::Result<&[u8]> {
        let ops = self.read_ops(keys, None, &|| false)?;
        let result = self.prefetch_read_ring.as_mut().unwrap().read_batch_sync_checked(&ops, &mut self.reads);
        self.read_result(result, keys.len())
    }

    fn read_result(&mut self, result: std::result::Result<(), (io::Error, bool)>, count: usize) -> io::Result<&[u8]> {
        if let Err((e, drained)) = result {
            if !drained {
                self.retired = true;
                let demand = self.read_ring.take().unwrap();
                let prefetch = self.prefetch_read_ring.take().unwrap();
                let backing = self.backing.as_ref().unwrap();
                let backing_dup = backing.file.try_clone().ok();
                // Unsubmitted SQEs still name the original fd. Keep it alive on a partial
                // submit, or if the fd limit prevented duplication.
                let original = (demand.sq_ready() != 0 || prefetch.sq_ready() != 0 || backing_dup.is_none())
                    .then(|| Arc::clone(backing));
                let mut demand = demand.into_retired();
                let mut prefetch = prefetch.into_retired();
                let buf = self.h_read.take().unwrap();
                let ctx = Arc::clone(&self.ctx);
                spawn_retirement(move || {
                    let drained = demand.cancel_and_drain() && prefetch.cancel_and_drain();
                    drop((demand, prefetch));
                    let _ = ctx.bind_current();
                    if drained { drop(buf) } else { std::mem::forget(buf) }
                    drop((backing_dup, original));
                });
            }
            return Err(e);
        }
        Ok(&self.h_read.as_ref().unwrap().as_slice()[..count * self.block_bytes])
    }

    fn fork_session(&mut self, src: u64, dst: u64, layers: usize) {
        let Some(entries) = self.session_pages.get(&src) else { return };
        let mut shared = Vec::with_capacity(entries.len());
        for &(parent, page) in entries {
            if parent.layer_id as usize >= layers { continue; }
            let key = KvBlockKey { session_id: dst, ..parent };
            let backing = self.backing_pages.get_mut(&page).unwrap();
            backing.refs += 1;
            backing.owners.push(key);
            self.pages.insert(key, page);
            shared.push((key, page));
        }
        if !shared.is_empty() {
            self.session_pages.insert(dst, shared);
        }
    }

    fn reap_pending_free(&mut self) -> io::Result<()> {
        if self.pending_free.is_empty() {
            return Ok(());
        }
        let write_ring = self.write_ring.as_mut().unwrap();
        write_ring.reap_ready()?;
        let before = self.free_pages.len();
        self.pending_free.retain(|&(page, ud)| {
            if write_ring.is_pending(ud) {
                return true;
            }
            self.free_pages.push(page);
            false
        });
        if self.free_pages.len() != before {
            self.free_pages.sort_unstable_by(|a, b| b.cmp(a));
        }
        Ok(())
    }

    fn release_session(&mut self, id: u64, drain_writes: bool) -> io::Result<()> {
        let write_ring = self.write_ring.as_mut().unwrap();
        if drain_writes {
            for &(_, index) in self.session_pages.get(&id).into_iter().flatten() {
                let page = &self.backing_pages[&index];
                if page.refs == 1 && let Some(ud) = page.write_ud {
                    write_ring.drain_until(ud)?;
                }
            }
        }
        let before = self.free_pages.len();
        for (key, index) in self.session_pages.remove(&id).unwrap_or_default() {
            self.pages.remove(&key);
            let page = self.backing_pages.get_mut(&index).unwrap();
            page.owners.swap_remove(page.owners.iter().position(|&owner| owner == key).unwrap());
            page.refs -= 1;
            if page.refs == 0 {
                let page = self.backing_pages.remove(&index).unwrap();
                if let Some(ud) = page.write_ud && write_ring.is_pending(ud) {
                    self.pending_free.push((index, ud));
                } else {
                    self.free_pages.push(index);
                }
            }
        }
        if self.free_pages.len() != before {
            self.free_pages.sort_unstable_by(|a, b| b.cmp(a));
        }
        self.reap_pending_free()
    }
}

// Builder drops its closure on spawn failure. In that case keep all kernel-owned
// memory alive and leave ring destruction off the replay thread.
fn spawn_retirement(cleanup: impl FnOnce() + Send + 'static) {
    let cleanup = std::mem::ManuallyDrop::new(cleanup);
    let _ = std::thread::Builder::new().name("m3tis-kv-retire".into())
        .spawn(move || std::mem::ManuallyDrop::into_inner(cleanup)());
}

impl Drop for KvNvmeStore {
    fn drop(&mut self) {
        let Some(mut ring) = self.write_ring.take() else { return };
        if self.retired || ring.is_failed() {
            let _ = ring.reap_ready();
        } else {
            let _ = ring.flush();
        }
        if ring.inflight() != 0 {
            let mut ring = ring.into_retired();
            let writes = std::mem::take(&mut self.writes);
            let backing = self.backing.take();
            let ctx = Arc::clone(&self.ctx);
            spawn_retirement(move || {
                let drained = ring.cancel_and_drain();
                drop(ring);
                let _ = ctx.bind_current();
                if drained { drop(writes) } else { std::mem::forget(writes) }
                drop(backing);
            });
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TailCollectLayer {
    pub layer_id: u16,
    pub blocks_dev: CuDevicePtr,
    pub rows: usize,
    pub tail_start_row: usize,
    pub top_k_blocks: usize,
    pub pos: usize,
    pub n_sink: usize,
    pub cold_end: usize,
}

pub struct GlobalSparseKvPool {
    ctx: Arc<CudaContext>,
    cfg: SparseKvPoolConfig,
    kernels: SparseKvPoolKernels,
    slab: DeviceBuf,
    table: DeviceBuf,
    staging: DeviceBuf,
    pack: DeviceBuf,
    dst_slots: DeviceBuf,
    patches: DeviceBuf,
    h_meta: PinnedHostBuf,
    doorbell: PinnedHostBuf,
    doorbell_ptr: CuDevicePtr,
    service: Stream,
    service_done: Event,
    lru: GlobalExactLru,
    nvme: KvNvmeStore,
    active_session: u64,
    epoch: u64,
    stats: SparseKvPoolStats,
    read_batch: usize,
    write_batch: usize,
    // A failed scatter or table update leaves device residency uncertain.
    residency_failed: bool,
}

#[allow(clippy::too_many_arguments)]
impl GlobalSparseKvPool {
    pub fn new(ctx: &Arc<CudaContext>, cfg: SparseKvPoolConfig) -> Result<Self> {
        let b = cfg.block_bytes;
        if !(1..=65536).contains(&cfg.n_layers)
            || cfg.block_tokens == 0
            || cfg.block_tokens > i32::MAX as usize
            || b == 0
            || b % SECTOR_BYTES != 0
            || b > i32::MAX as usize
            || !(1..=i32::MAX as usize).contains(&cfg.pool_slots)
            || !(1..=i32::MAX as usize).contains(&cfg.max_blocks_per_layer)
            || cfg.max_nvme_bytes == 0
            || cfg
                .max_nvme_bytes
                .checked_next_multiple_of(b as u64)
                .is_none_or(|cap| cap > i64::MAX as u64)
            || cfg.write_max_inflight > m3tis_io::MAX_WRITE_INFLIGHT
        {
            return Err("invalid sparse KV dimensions, backing capacity, or write queue depth".into());
        }
        let read_batch = cfg.pool_slots.min(READ_BATCH);
        let write_batch = WRITE_BATCH
            .min(cfg.max_blocks_per_layer)
            .min(i32::MAX as usize / b);
        let table_len = cfg
            .n_layers
            .checked_mul(cfg.max_blocks_per_layer)
            .and_then(|v| v.checked_mul(4))
            .ok_or("KV table too large")?;
        let slab_len = cfg
            .pool_slots
            .checked_mul(b)
            .and_then(|v| v.checked_add(SECTOR_BYTES - 1))
            .ok_or("KV slab too large")?;
        let meta_batch = read_batch.max(write_batch);
        let patches_len = 2 * meta_batch * size_of::<KvTablePatch>();
        let service = ctx.stream()?;
        let table = ctx.alloc_device(table_len)?;
        service.memset_d32_async(table.ptr(), u32::MAX, table_len / 4)?;
        service.synchronize()?;
        let mut doorbell = ctx.alloc_pinned((cfg.n_layers + 1) * KV_DOORBELL_ROW_WORDS * 4)?;
        doorbell.as_mut_slice().fill(0);
        let doorbell_ptr = doorbell.device_ptr()?;
        let nvme = KvNvmeStore::new(ctx, &cfg, read_batch, write_batch)?;
        static SCHEDULER_NOTE: std::sync::Once = std::sync::Once::new();
        SCHEDULER_NOTE.call_once(|| {
            if let Some((dev, scheduler)) = m3tis_io::backing_scheduler_for_path(&cfg.offload_dir)
                && scheduler != "mq-deadline" && scheduler != "bfq"
            {
                eprintln!("[kv-offload] {dev} uses {scheduler}. kyber/none ignore io_uring ioprio. O_DIRECT and at most four in-flight writes still isolate writeback.");
            }
        });
        Ok(Self {
            ctx: Arc::clone(ctx),
            kernels: SparseKvPoolKernels::load(ctx)?,
            slab: ctx.alloc_device(slab_len)?,
            table,
            staging: ctx.alloc_device(read_batch * b)?,
            pack: ctx.alloc_device(write_batch * b)?,
            dst_slots: ctx.alloc_device(meta_batch * 4)?,
            patches: ctx.alloc_device(patches_len)?,
            h_meta: ctx.alloc_pinned(meta_batch * 4 + patches_len)?,
            doorbell,
            doorbell_ptr,
            service,
            service_done: ctx.event()?,
            lru: GlobalExactLru::new(cfg.pool_slots),
            nvme,
            cfg,
            read_batch,
            write_batch,
            active_session: 0,
            epoch: 0,
            stats: SparseKvPoolStats::default(),
            residency_failed: false,
        })
    }

    pub fn config(&self) -> &SparseKvPoolConfig {
        &self.cfg
    }
    pub fn vram_bytes(&self) -> usize {
        self.slab.len() + self.table.len() + self.staging.len() + self.pack.len()
            + self.dst_slots.len() + self.patches.len()
    }

    pub fn stats(&self) -> SparseKvPoolStats {
        SparseKvPoolStats {
            nvme_read_ops: self.nvme.reads.ops,
            nvme_read_bytes: self.nvme.reads.bytes,
            nvme_write_ops: self.nvme.writes_submitted,
            nvme_write_bytes: self.nvme.bytes_submitted,
            raw_write_barriers: self.nvme.barriers,
            ..self.stats
        }
    }
    /// Use the same paging kernels to capture issue_misses and finish_wait on the compute stream.
    pub fn kernels(&self) -> &SparseKvPoolKernels {
        &self.kernels
    }
    pub fn slab_ptr(&self) -> CuDevicePtr {
        self.slab.ptr().next_multiple_of(SECTOR_BYTES as u64)
    }
    pub fn block_table_layer_ptr(&self, layer: usize) -> CuDevicePtr {
        assert!(layer < self.cfg.n_layers);
        self.table.at(layer * self.cfg.max_blocks_per_layer * 4)
    }
    pub fn doorbell_layer_dev_ptr(&self, layer: usize) -> CuDevicePtr {
        assert!(layer < self.cfg.n_layers);
        self.doorbell_ptr + (layer * KV_DOORBELL_ROW_WORDS * 4) as u64
    }
    pub fn fault_dev_ptr(&self) -> CuDevicePtr {
        self.doorbell_ptr + (self.cfg.n_layers * KV_DOORBELL_ROW_WORDS * 4) as u64
    }
    pub fn paged_f16_view(
        &self,
        layer: usize,
        hot_k: CuDevicePtr,
        hot_v: CuDevicePtr,
        sink_k: CuDevicePtr,
        sink_v: CuDevicePtr,
        hot_cap: usize,
        n_sink: usize,
        cold_end: usize,
    ) -> PagedKvF16View {
        assert_eq!((self.cfg.block_tokens, self.cfg.block_bytes), (4, 8192));
        PagedKvF16View {
            hot_k,
            hot_v,
            sink_k,
            sink_v,
            block_table: self.block_table_layer_ptr(layer),
            pool_slab: self.slab_ptr(),
            hot_cap: hot_cap.try_into().expect("hot_cap exceeds i32"),
            n_sink: n_sink.try_into().expect("n_sink exceeds i32"),
            cold_end: cold_end.try_into().expect("cold_end exceeds i32"),
            block_tokens: 4,
            pool_slots: self.cfg.pool_slots as i32,
            max_blocks: self.cfg.max_blocks_per_layer as i32,
        }
    }

    pub fn new_session(&mut self) -> u64 {
        self.lru.new_session()
    }

    /// Fork the immutable blocks present at this boundary. Future writes are
    /// scoped to the new session and never modify the shared backing pages.
    pub fn fork_session(&mut self, session_id: u64) -> Result<u64> {
        self.fork_session_layers(session_id, self.cfg.n_layers)
    }

    /// A trunk-only prefix has no MTP snapshot to own or restore the drafter's pages.
    pub fn fork_session_layers(&mut self, session_id: u64, layers: usize) -> Result<u64> {
        self.check_ready()?;
        self.require_session(session_id)?;
        let fork = self.new_session();
        self.nvme.fork_session(session_id, fork, layers);
        Ok(fork)
    }

    pub fn active_session(&self) -> u64 {
        self.active_session
    }

    /// Verify that an imported archive contains exactly the cold range for each layer.
    pub fn validate_session_blocks(
        &self,
        session_id: u64,
        start_block: usize,
        end_blocks: &[usize],
    ) -> Result<()> {
        self.require_session(session_id)?;
        let mut counts = vec![0; end_blocks.len()];
        for (key, _) in self.nvme.session_pages.get(&session_id).into_iter().flatten() {
            let layer = key.layer_id as usize;
            let block = key.block_id as usize;
            if layer >= end_blocks.len() || block < start_block || block >= end_blocks[layer] {
                return Err("paged prefix contains a block outside its cold range".into());
            }
            counts[layer] += 1;
        }
        if counts.iter().zip(end_blocks).any(|(&count, &end)| count != end.saturating_sub(start_block)) {
            return Err("paged prefix is missing cold blocks".into());
        }
        Ok(())
    }

    fn require_session(&self, id: u64) -> Result<()> {
        if !self.has_session(id) {
            return Err("unknown sparse KV session".into());
        }
        Ok(())
    }

    pub fn has_session(&self, id: u64) -> bool {
        self.lru.has_session(id)
    }

    pub fn check_ready(&self) -> Result<()> {
        if self.residency_failed {
            return Err("KV pool retired after a device residency error".into());
        }
        if self.nvme.retired || self.nvme.h_read.is_none()
            || self.nvme.write_ring.as_ref().is_none_or(BoundedWriteRing::is_failed)
        {
            return Err("KV pool retired after a storage error".into());
        }
        Ok(())
    }

    fn next_epoch(&mut self) -> Result<()> {
        self.epoch = self.epoch.checked_add(1).ok_or("KV pin epochs exhausted")?;
        Ok(())
    }

    fn key(&self, id: u64, layer: u16, block: u32) -> Result<KvBlockKey> {
        if layer as usize >= self.cfg.n_layers || block as usize >= self.cfg.max_blocks_per_layer {
            return Err("KV block outside configured table".into());
        }
        Ok(KvBlockKey {
            session_id: id,
            layer_id: layer,
            block_id: block,
        })
    }

    // Both host metadata arrays live through the event, including launch errors.
    fn patch(&mut self, patches: &[KvTablePatch]) -> Result<()> {
        if patches.is_empty() {
            return Ok(());
        }
        assert!(size_of_val(patches) <= self.patches.len());
        unsafe {
            let ptr = self.h_meta.as_mut_ptr().add(self.dst_slots.len());
            std::ptr::copy_nonoverlapping(patches.as_ptr(), ptr.cast(), patches.len());
            self.service
                .htod_async(self.patches.ptr(), ptr, size_of_val(patches))?;
        }
        self.kernels.patch_table(
            &self.service,
            self.patches.ptr(),
            patches.len() as i32,
            self.table.ptr(),
            self.cfg.n_layers as i32,
            self.cfg.max_blocks_per_layer as i32,
        )?;
        self.service_done.record(&self.service)?;
        self.service_done.synchronize()?;
        Ok(())
    }

    // Keys are distinct, absent, and fit this epoch alongside its protected hits.
    fn install(&mut self, keys: &[KvBlockKey], src: CuDevicePtr) -> Result<()> {
        let mut patches = Vec::with_capacity(keys.len() * 2);
        let mut slots = Vec::with_capacity(keys.len());
        self.residency_failed = true;
        for &key in keys {
            let (slot, evicted) = self.lru.allocate_slot(key, self.epoch)?;
            if let Some(old) = evicted {
                self.stats.evictions += 1;
                if old.session_id == self.active_session {
                    patches.push(old.patch(-1));
                }
            }
            slots.push(slot as i32);
            patches.push(key.patch(slot as i32));
        }
        unsafe {
            let ptr = self.h_meta.as_mut_ptr();
            std::ptr::copy_nonoverlapping(slots.as_ptr(), ptr.cast(), slots.len());
            self.service
                .htod_async(self.dst_slots.ptr(), ptr, slots.len() * 4)?;
        }
        self.kernels.scatter_blocks(
            &self.service,
            src,
            self.dst_slots.ptr(),
            self.slab_ptr(),
            keys.len() as i32,
            self.cfg.block_bytes as i32,
            self.cfg.pool_slots as i32,
        )?;
        self.patch(&patches)?;
        self.residency_failed = false;
        Ok(())
    }

    fn check_demand(&self, deadline: Instant) -> Result<()> {
        self.check_fault()?;
        if Instant::now() >= deadline {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "KV demand deadline expired").into());
        }
        Ok(())
    }

    fn load_missing_checked(&mut self, keys: &[KvBlockKey], deadline: Option<Instant>) -> Result<()> {
        for chunk in keys.chunks(self.read_batch) {
            let src = if let Some(deadline) = deadline {
                self.check_demand(deadline)?;
                // The mapped fault word is stable throughout this exclusive replay.
                let fault = unsafe { &*self.doorbell.as_ptr().cast::<AtomicU32>()
                    .add(self.cfg.n_layers * KV_DOORBELL_ROW_WORDS) };
                let src = self.nvme.read_critical_until(chunk, deadline, || fault.load(Ordering::Acquire) != 0)?.as_ptr();
                self.check_demand(deadline)?;
                src
            } else {
                self.nvme.read_prefetch(chunk)?.as_ptr()
            };
            unsafe {
                self.service.htod_async(self.staging.ptr(), src, chunk.len() * self.cfg.block_bytes)?;
            }
            if let Some(deadline) = deadline {
                self.check_demand(deadline)?;
            }
            self.install(chunk, self.staging.ptr())?;
        }
        Ok(())
    }

    fn switch_session(&mut self, compute: &Stream, id: u64) -> Result<()> {
        self.check_ready()?;
        compute.synchronize()?;
        if self.active_session != id {
            self.residency_failed = true;
            self.service
                .memset_d32_async(self.table.ptr(), u32::MAX, self.table.len() / 4)?;
            let mut patches = Vec::new();
            for &(key, page) in self.nvme.session_pages.get(&id).into_iter().flatten() {
                if self.lru.resident_slot(key).is_none() {
                    for &owner in &self.nvme.backing_pages[&page].owners {
                        if self.lru.rekey_one_slot(owner, key) { break; }
                    }
                }
                if let Some(slot) = self.lru.resident_slot(key) {
                    patches.push(key.patch(slot as i32));
                }
            }
            for chunk in patches.chunks(self.read_batch) {
                self.patch(chunk)?;
            }
            self.service.synchronize()?;
            self.active_session = id;
            self.word(self.cfg.n_layers, 0).store(0, Ordering::Release);
            self.residency_failed = false;
        }
        Ok(())
    }

    pub fn invalidate_session(&mut self, compute_stream: &Stream, session_id: u64) -> Result<()> {
        self.check_ready()?;
        self.require_session(session_id)?;
        if self.active_session == session_id {
            self.switch_session(compute_stream, 0)?;
        }
        for &(key, page) in self.nvme.session_pages.get(&session_id).into_iter().flatten() {
            if self.lru.resident_slot(key).is_none() { continue; }
            for &owner in &self.nvme.backing_pages[&page].owners {
                if owner != key && owner.session_id != self.active_session
                    && self.lru.rekey_one_slot(key, owner) { break; }
            }
        }
        self.lru.invalidate_session(session_id);
        self.nvme.release_session(session_id, false)?;
        self.stats.sessions_invalidated += 1;
        Ok(())
    }

    fn warm_keys(&self, id: u64, blocks: &[(u16, u32)]) -> Result<Vec<KvBlockKey>> {
        let mut seen = HashSet::new();
        let mut keys = Vec::new();
        for &(layer, block) in blocks {
            let key = self.key(id, layer, block)?;
            if seen.insert(key) {
                keys.push(key);
            }
            if keys.len() == self.cfg.pool_slots {
                break;
            }
        }
        Ok(keys)
    }

    pub fn activate_session_with_warmup(
        &mut self,
        compute_stream: &Stream,
        session_id: u64,
        warmup_blocks: &[(u16, u32)],
    ) -> Result<usize> {
        self.require_session(session_id)?;
        let keys = self.warm_keys(session_id, warmup_blocks)?;
        self.switch_session(compute_stream, session_id)?;
        self.next_epoch()?;
        let missing: Vec<_> = keys
            .into_iter()
            .filter(|k| {
                self.lru.lookup_and_touch(*k, self.epoch).is_none() && self.nvme.pages.contains_key(k)
            })
            .collect();
        self.load_missing_checked(&missing, None)?;
        self.stats.warmup_blocks_loaded += missing.len() as u64;
        Ok(missing.len())
    }

    /// Ingest complete four-token Qwen4 blocks before their hot-ring tokens are overwritten.
    /// Each logical block is immutable for the lifetime of its session.
    pub fn ingest_evicted_f16_blocks(
        &mut self,
        compute_stream: &Stream,
        session_id: u64,
        layer_id: u16,
        hot_k: CuDevicePtr,
        hot_v: CuDevicePtr,
        hot_cap: usize,
        pos0: usize,
        n_blocks: usize,
        keep_in_vram: bool,
    ) -> Result<()> {
        self.check_ready()?;
        self.require_session(session_id)?;
        let end = pos0
            .checked_add(n_blocks.checked_mul(4).ok_or("KV token count overflow")?)
            .ok_or("KV token range overflow")?;
        if (self.cfg.block_tokens, self.cfg.block_bytes) != (4, 8192)
            || pos0 % 4 != 0
            || hot_cap == 0
            || hot_cap > i32::MAX as usize
            || end > i32::MAX as usize
            || n_blocks * 4 > hot_cap
            || end / 4 > self.cfg.max_blocks_per_layer
            || layer_id as usize >= self.cfg.n_layers
            || (n_blocks > 0 && (hot_k == 0 || hot_v == 0))
        {
            return Err("invalid FP16 hot-ring block range".into());
        }
        let keep = keep_in_vram && self.active_session == session_id;
        let mut first = pos0 / 4;
        while first < end / 4 {
            let key = |i: usize| KvBlockKey {
                session_id,
                layer_id,
                block_id: i as u32,
            };
            if self.nvme.pages.contains_key(&key(first)) {
                if keep {
                    self.next_epoch()?;
                    if self.lru.lookup_and_touch(key(first), self.epoch).is_none() {
                        compute_stream.synchronize()?;
                        self.load_missing_checked(&[key(first)], None)?;
                    }
                }
                first += 1;
                continue;
            }
            let mut limit = self.write_batch.min(end / 4 - first);
            if keep {
                limit = limit.min(self.cfg.pool_slots);
            }
            let limit = (1..limit)
                .find(|i| self.nvme.pages.contains_key(&key(first + i)))
                .unwrap_or(limit);
            let (page, count) = self.nvme.extent(limit)?;
            let keys: Vec<_> = (first..first + count).map(key).collect();
            let stage = self.nvme.next_write_buffer()?;
            self.kernels.pack_f16_blocks(
                compute_stream,
                hot_k,
                hot_v,
                self.pack.ptr(),
                count as i32,
                (first * 4) as i32,
                hot_cap as i32,
            )?;
            unsafe {
                compute_stream.dtoh_async(
                    self.nvme.writes[stage].buf.as_mut_ptr(),
                    self.pack.ptr(),
                    count * 8192,
                )?;
            }
            // Only wait through the copy into this staging buffer.
            if let Err(e) = self
                .service_done
                .record(compute_stream)
                .and_then(|()| self.service_done.synchronize())
            {
                self.residency_failed = true;
                compute_stream.synchronize()?;
                return Err(e.into());
            }
            self.nvme.submit(page, stage, &keys)?;
            if keep {
                self.next_epoch()?;
                self.install(&keys, self.pack.ptr())?;
            }
            first += count;
        }
        Ok(())
    }

    fn word(&self, layer: usize, word: usize) -> &AtomicU32 {
        // GPU publication uses system-scope release/acquire on this mapped allocation.
        unsafe {
            &*self
                .doorbell
                .as_ptr()
                .cast::<AtomicU32>()
                .add(layer * KV_DOORBELL_ROW_WORDS + word)
        }
    }

    pub fn prepare_graph_replay<'a>(&'a mut self, compute_stream: &'a Stream) -> Result<KvDoorbellGuard<'a>> {
        self.prepare_graph_replay_with_timeout(compute_stream, TIMEOUT)
    }

    pub fn prepare_graph_replay_with_timeout<'a>(
        &'a mut self, compute_stream: &'a Stream, timeout: Duration,
    ) -> Result<KvDoorbellGuard<'a>> {
        let deadline = Instant::now().checked_add(timeout).ok_or("KV replay deadline overflow")?;
        self.check_ready()?;
        self.require_session(self.active_session)?;
        self.service_done.synchronize()?;
        self.doorbell.as_mut_slice().fill(0);
        Ok(KvDoorbellGuard {
            pool: self,
            compute: compute_stream,
            deadline,
            armed: true,
        })
    }

    pub fn check_fault(&self) -> Result<()> {
        if self.word(self.cfg.n_layers, 0).load(Ordering::Acquire) != 0 {
            return Err("sparse KV replay fault".into());
        }
        Ok(())
    }

    fn service_layer(&mut self, id: u64, layer: usize, compute: &Stream, deadline: Instant) -> Result<()> {
        if id != self.active_session || layer >= self.cfg.n_layers {
            return Err("wrong KV session or layer".into());
        }
        let ready = self.word(layer, KV_WORD_STATUS);
        let mut spins = 0;
        let status = loop {
            self.check_demand(deadline)?;
            let status = ready.load(Ordering::Acquire);
            if status != 0 {
                break status;
            }
            if spins == 2048 {
                if compute.is_complete()? && ready.load(Ordering::Acquire) == 0 {
                    return Err("compute completed before publishing the KV layer".into());
                }
                spins = 0;
            }
            spins += 1;
            std::hint::spin_loop();
        };
        self.check_fault()?;
        let field = |w| self.word(layer, w).load(Ordering::Relaxed) as usize;
        let misses = field(KV_WORD_MISS_COUNT);
        let count = field(KV_WORD_COLD_TOUCHED);
        if field(KV_WORD_OVERFLOW) != 0
            || count > KV_DOORBELL_MAX_MISSES
            || misses > count
            || status != if misses == 0 { 1 } else { 2 }
        {
            return Err("invalid or overflowing sparse KV doorbell".into());
        }
        if count > self.cfg.pool_slots {
            return Err("cold KV working set exceeds global pool capacity".into());
        }
        let keys: Vec<_> = (0..count)
            .map(|i| self.key(id, layer as u16, field(KV_WORD_MISSES_BASE + i) as u32))
            .collect::<Result<_>>()?;
        let last_rows: Vec<_> = (0..count).map(|i| {
            ((field(KV_WORD_LAST_ROWS_BASE + i / 8) >> ((i & 7) * 4)) & 0xf) as u8
        }).collect();
        self.next_epoch()?;
        for &k in &keys[misses..] {
            self.lru
                .lookup_and_touch(k, self.epoch)
                .ok_or("KV table hit absent from host LRU")?;
        }
        self.stats.vram_hits += (count - misses) as u64;
        if misses != 0 {
            self.load_missing_checked(&keys[..misses], Some(deadline))?;
        }
        self.check_demand(deadline)?;
        for row in 0..8u8 {
            for (&key, &last) in keys.iter().zip(&last_rows) {
                if last == row {
                    self.lru.lookup_and_touch(key, self.epoch);
                }
            }
        }
        if misses != 0 {
            self.check_demand(deadline)?;
            self.word(layer, KV_WORD_GRANT).store(1, Ordering::Release);
            self.stats.vram_misses += misses as u64;
        }
        Ok(())
    }

    pub fn ensure_blocks_eager(
        &mut self,
        compute_stream: &Stream,
        session_id: u64,
        layer_id: usize,
        blocks_dev: CuDevicePtr,
        rows: usize,
        top_k_blocks: usize,
        pos: usize,
        n_sink: usize,
        cold_end: usize,
    ) -> Result<()> {
        if layer_id >= self.cfg.n_layers
            || session_id != self.active_session
            || !(1..=8).contains(&rows)
            || !(1..=512).contains(&top_k_blocks)
        {
            return Err("invalid eager KV request".into());
        }
        let (pos, n_sink, cold_end) = (pos.try_into()?, n_sink.try_into()?, cold_end.try_into()?);
        let mut guard = self.prepare_graph_replay(compute_stream)?;
        let p = &guard.pool;
        let row = p.doorbell_layer_dev_ptr(layer_id);
        let fault = p.fault_dev_ptr();
        p.kernels.issue_misses(
            compute_stream,
            blocks_dev,
            p.block_table_layer_ptr(layer_id),
            row,
            fault,
            rows as i32,
            top_k_blocks as i32,
            p.cfg.block_tokens as i32,
            p.cfg.max_blocks_per_layer as i32,
            pos,
            n_sink,
            cold_end,
            0,
            KV_DOORBELL_MAX_MISSES as i32,
        )?;
        guard.service_graph_layer(session_id, layer_id)?;
        guard
            .pool
            .kernels
            .finish_wait(compute_stream, row, fault, TIMEOUT.as_nanos() as u64)?;
        guard.finish()
    }

    pub fn collect_and_extract_tail_union(
        &self,
        compute: &Stream,
        layers: &[TailCollectLayer],
        max_total_blocks: usize,
    ) -> Result<Vec<(u16, u32)>> {
        let mut by_layer = std::collections::BTreeMap::<_, Vec<_>>::new();
        for desc in layers {
            if desc.layer_id as usize >= self.cfg.n_layers
                || desc.tail_start_row > desc.rows
                || !(1..=512).contains(&desc.top_k_blocks)
            {
                return Err("invalid KV tail collection range".into());
            }
            by_layer.entry(desc.layer_id).or_default().push(desc);
        }
        if max_total_blocks == 0 || by_layer.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.cfg.max_blocks_per_layer;
        let counts = self.ctx.alloc_device(n * 8)?;
        let mut words = vec![0u32; n * 2];
        let mut ranked = Vec::new();
        for (layer_id, chunks) in by_layer {
            compute.memset_d32_async(counts.ptr(), 0, n * 2)?;
            for d in chunks {
                self.kernels.collect_tail_union(
                    compute,
                    d.blocks_dev,
                    d.rows.try_into()?,
                    d.tail_start_row.try_into()?,
                    d.top_k_blocks as i32,
                    self.cfg.block_tokens as i32,
                    d.pos.try_into()?,
                    d.n_sink.try_into()?,
                    d.cold_end.try_into()?,
                    n as i32,
                    counts.ptr(),
                    counts.at(n * 4),
                )?;
            }
            unsafe {
                compute.dtoh_async(words.as_mut_ptr().cast(), counts.ptr(), counts.len())?;
            }
            compute.synchronize()?;
            for (i, &hits) in words[..n].iter().enumerate() {
                if hits != 0 {
                    ranked.push((
                        std::cmp::Reverse(words[n + i]),
                        std::cmp::Reverse(hits),
                        layer_id,
                        i as u32,
                    ));
                }
            }
        }
        ranked.sort_unstable();
        Ok(ranked
            .into_iter()
            .take(max_total_blocks)
            .map(|(_, _, layer, id)| (layer, id))
            .collect())
    }

    /// M3TISKV1, little-endian block_bytes:u32, block_tokens:u32 and record count:u64.
    /// Each record is layer:u16, block:u32 and exactly block_bytes of packed KV.
    /// Returns bytes written. Order is stable across exports and runtime session IDs.
    pub fn export_session_blocks<W: Write + ?Sized>(&mut self, session_id: u64, w: &mut W) -> io::Result<u64> {
        self.require_session(session_id)
            .map_err(|_| invalid("unknown KV export session"))?;
        if self.residency_failed {
            // A failed launch can leave a read staging H2D pending.
            self.service.synchronize().map_err(io::Error::other)?;
        }
        let mut keys: Vec<_> = self.nvme.session_pages.get(&session_id)
            .into_iter().flatten().map(|&(key, _)| key).collect();
        keys.sort_unstable_by_key(|k| (k.layer_id, k.block_id));
        w.write_all(MAGIC)?;
        w.write_all(&(self.cfg.block_bytes as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.block_tokens as u32).to_le_bytes())?;
        w.write_all(&(keys.len() as u64).to_le_bytes())?;
        for chunk in keys.chunks(self.read_batch) {
            let data = self.nvme.read_prefetch(chunk)?;
            for (key, block) in chunk.iter().zip(data.chunks_exact(self.cfg.block_bytes)) {
                w.write_all(&key.layer_id.to_le_bytes())?;
                w.write_all(&key.block_id.to_le_bytes())?;
                w.write_all(block)?;
            }
        }
        Ok(24 + keys.len() as u64 * (6 + self.cfg.block_bytes as u64))
    }

    /// Restore into an empty live session and activate it. Malformed or incomplete
    /// input rolls back the destination so the same session ID can be retried.
    pub fn import_session_blocks_with_warmup<R: Read>(
        &mut self,
        compute: &Stream,
        session_id: u64,
        r: &mut R,
        warmup_blocks: &[(u16, u32)],
    ) -> Result<usize> {
        self.check_ready()?;
        self.require_session(session_id)?;
        if self.nvme.session_pages.contains_key(&session_id) {
            return Err("KV import requires an empty session".into());
        }
        let mut header = [0; 24];
        r.read_exact(&mut header)?;
        if &header[..8] != MAGIC
            || u32::from_le_bytes(header[8..12].try_into()?) as usize != self.cfg.block_bytes
            || u32::from_le_bytes(header[12..16].try_into()?) as usize != self.cfg.block_tokens
        {
            return Err("incompatible KV snapshot header".into());
        }
        let count = usize::try_from(u64::from_le_bytes(header[16..24].try_into()?))?;
        self.nvme.reap_pending_free()?;
        if count > self.table.len() / 4
            || count as u64 > self.nvme.cap / self.cfg.block_bytes as u64 - self.nvme.backing_pages.len() as u64
        {
            return Err("KV snapshot exceeds configured capacity".into());
        }
        let warm: HashSet<_> = self.warm_keys(session_id, warmup_blocks)?.into_iter().collect();
        let previous = self.active_session;
        self.switch_session(compute, session_id)?;
        self.next_epoch()?;
        let result = self.import_records(session_id, r, count, &warm);
        match result {
            Ok(n) => {
                self.stats.warmup_blocks_loaded += n as u64;
                Ok(n)
            }
            Err(e) => {
                if let Err(cleanup) = self.nvme.release_session(session_id, true) {
                    // Unconfirmed pages stay reserved until the ring is destroyed.
                    self.lru.invalidate_session(session_id);
                    self.residency_failed = true;
                    return Err(format!(
                        "KV import failed ({e}) and its writes could not be drained ({cleanup})"
                    )
                    .into());
                }
                let generation = self.lru.session_gen.get_mut(&session_id).unwrap();
                *generation = generation
                    .checked_add(1)
                    .ok_or("KV session generations exhausted")?;
                self.switch_session(compute, 0)?;
                if previous != 0 {
                    self.switch_session(compute, previous)?;
                }
                Err(e)
            }
        }
    }

    fn import_records<R: Read>(
        &mut self,
        id: u64,
        r: &mut R,
        mut remaining: usize,
        warm: &HashSet<KvBlockKey>,
    ) -> Result<usize> {
        let mut loaded = 0;
        let bytes = self.cfg.block_bytes;
        while remaining != 0 {
            let (page, n) = self.nvme.extent(remaining.min(self.write_batch))?;
            let stage = self.nvme.next_write_buffer()?;
            let mut keys = Vec::with_capacity(n);
            let mut seen = HashSet::with_capacity(n);
            for i in 0..n {
                let mut record = [0; 6];
                r.read_exact(&mut record)?;
                let key = self.key(
                    id,
                    u16::from_le_bytes(record[..2].try_into()?),
                    u32::from_le_bytes(record[2..].try_into()?),
                )?;
                if self.nvme.pages.contains_key(&key) || !seen.insert(key) {
                    return Err("duplicate KV snapshot block".into());
                }
                r.read_exact(&mut self.nvme.writes[stage].buf.as_mut_slice()[i * bytes..(i + 1) * bytes])?;
                keys.push(key);
            }
            self.nvme.submit(page, stage, &keys)?;
            // Copy selected runs directly from the write buffer while the kernel reads it.
            let mut i = 0;
            while i < n {
                if !warm.contains(&keys[i]) {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < n && i - start < self.read_batch && warm.contains(&keys[i]) {
                    i += 1;
                }
                let src = unsafe { self.nvme.writes[stage].buf.as_ptr().add(start * bytes) };
                unsafe {
                    self.service
                        .htod_async(self.staging.ptr(), src, (i - start) * bytes)?;
                }
                self.install(&keys[start..i], self.staging.ptr())?;
                loaded += i - start;
            }
            remaining -= n;
        }
        self.nvme.write_ring.as_mut().unwrap().flush()?;
        Ok(loaded)
    }
}

impl Drop for GlobalSparseKvPool {
    fn drop(&mut self) {
        let _ = self.service.synchronize();
    }
}

/// Exclusive replay scope. Launch the graph on the stream passed to prepare_graph_replay,
/// service each captured KV layer once in graph order, then call finish before consuming its output.
/// Capture the next issue after the previous layer has finished reading the slab. Each issue starts
/// a new pin epoch, so service may reuse the preceding layer's slots.
pub struct KvDoorbellGuard<'a> {
    pool: &'a mut GlobalSparseKvPool,
    compute: &'a Stream,
    deadline: Instant,
    armed: bool,
}

impl KvDoorbellGuard<'_> {
    pub fn service_graph_layer(&mut self, session_id: u64, layer_id: usize) -> Result<()> {
        let result = self.pool.service_layer(session_id, layer_id, self.compute, self.deadline);
        if result.is_err() {
            self.signal_abort();
        }
        result
    }

    pub fn finish(mut self) -> Result<()> {
        self.compute.synchronize()?;
        self.pool.check_fault()?;
        self.armed = false;
        Ok(())
    }

    /// Wake the device before draining a replay with another host-serviced dependency.
    pub fn signal_abort(&self) {
        self.pool
            .word(self.pool.cfg.n_layers, 0)
            .store(1, Ordering::Release);
        for layer in 0..self.pool.cfg.n_layers {
            self.pool.word(layer, KV_WORD_GRANT).store(2, Ordering::Release);
        }
    }
}

impl Drop for KvDoorbellGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.signal_abort();
            let _ = self.pool.service.synchronize();
            let _ = self.compute.synchronize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_cuda::qwen35_ops::Qwen35Ops;
    use m3tis_format::exl3_ref::f16_to_f32;

    fn key(session_id: u64, layer_id: u16, block_id: u32) -> KvBlockKey {
        KvBlockKey {
            session_id,
            layer_id,
            block_id,
        }
    }

    #[test]
    fn exact_lru_and_current_step_pins() -> Result<()> {
        let mut lru = GlobalExactLru::new(3);
        let id = lru.new_session();
        let (a, b, c, d, e) = (
            key(id, 0, 0),
            key(id, 1, 1),
            key(id, 1, 2),
            key(id, 0, 3),
            key(id, 0, 4),
        );
        for k in [a, b, c] {
            lru.allocate_slot(k, 1)?;
        }
        assert!(lru.allocate_slot(d, 1).is_err());
        assert_eq!(lru.lookup_and_touch(a, 2), Some(0));
        assert_eq!(lru.allocate_slot(d, 2)?, (1, Some(b)));
        assert_eq!(lru.allocate_slot(e, 2)?, (2, Some(c)));
        assert!(lru.allocate_slot(b, 2).is_err());
        assert_eq!(lru.allocate_slot(b, 3)?, (0, Some(a)));
        Ok(())
    }

    #[test]
    fn invalidation_leaves_links_in_place_and_reclaims_a_pinned_dead_slot() -> Result<()> {
        let mut lru = GlobalExactLru::new(3);
        let a = lru.new_session();
        let b = lru.new_session();
        let c = lru.new_session();
        for k in [key(a, 0, 1), key(b, 1, 1), key(a, 1, 2)] {
            lru.allocate_slot(k, 1)?;
        }
        let links = (lru.prev.clone(), lru.next.clone(), lru.head, lru.tail);
        lru.invalidate_session(b);
        assert_eq!(links, (lru.prev.clone(), lru.next.clone(), lru.head, lru.tail));
        assert_eq!(lru.map.len(), 3);
        assert_eq!(lru.lookup_and_touch(key(b, 1, 1), 1), None);
        assert!(!lru.has_session(b));
        assert_eq!(lru.allocate_slot(key(c, 1, 1), 1)?, (1, None));
        assert_eq!(lru.resident_slot(key(a, 0, 1)), Some(0));
        assert_eq!(lru.resident_slot(key(a, 1, 2)), Some(2));
        assert!(lru.allocate_slot(key(b, 0, 1), 2).is_err());
        Ok(())
    }

    struct TestDir(PathBuf);
    impl TestDir {
        fn new() -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            loop {
                let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../target")
                    .join(format!(
                        "kv-test-{}-{}",
                        std::process::id(),
                        SEQ.fetch_add(1, Ordering::Relaxed)
                    ));
                match DirBuilder::new().mode(0o700).create(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("{e}"),
                }
            }
        }
        fn config(&self, slots: usize, blocks: usize) -> SparseKvPoolConfig {
            SparseKvPoolConfig {
                n_layers: 2,
                max_blocks_per_layer: blocks,
                block_tokens: 4,
                block_bytes: 8192,
                pool_slots: slots,
                offload_dir: self.0.clone(),
                max_nvme_bytes: (blocks * 4 * 8192) as u64,
                write_max_inflight: 4,
            }
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn upload<T: Copy>(ctx: &Arc<CudaContext>, s: &Stream, data: &[T]) -> Result<DeviceBuf> {
        let d = ctx.alloc_device(size_of_val(data))?;
        unsafe {
            s.htod_async(d.ptr(), data.as_ptr().cast(), d.len())?;
        }
        s.synchronize()?;
        Ok(d)
    }
    fn download<T: Copy + Default>(s: &Stream, ptr: CuDevicePtr, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        unsafe {
            s.dtoh_async(v.as_mut_ptr().cast(), ptr, size_of_val(v.as_slice()))?;
        }
        s.synchronize()?;
        Ok(v)
    }
    fn plane(n: usize, mut seed: u32) -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as u16 & 0x83ff) | (0x3000 + ((seed >> 8) as u16 & 0xc00))
            })
            .collect()
    }

    #[test]
    fn gpu_raw_barrier_and_write_once_wrapped_fp16_blocks() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(3, 16))?;
        assert_eq!(pool.slab_ptr() % 4096, 0);
        let id = pool.new_session();
        pool.activate_session_with_warmup(&s, id, &[])?;
        let planes = [plane(13 * 512, 1), plane(13 * 512, 2)];
        let k = upload(&ctx, &s, &planes[0])?;
        let v = upload(&ctx, &s, &planes[1])?;
        pool.ingest_evicted_f16_blocks(&s, id, 0, k.ptr(), v.ptr(), 13, 8, 3, false)?;
        assert_eq!(pool.nvme.write_ring.as_ref().unwrap().inflight(), 1);
        pool.ensure_blocks_eager(&s, id, 0, 0, 1, 512, 20, 8, 20)?;
        let stats = pool.stats();
        assert_eq!(
            (
                stats.raw_write_barriers,
                stats.nvme_read_ops,
                stats.nvme_read_bytes
            ),
            (3, 3, 24576)
        );
        assert_eq!((stats.nvme_write_ops, stats.nvme_write_bytes), (1, 24576));
        let table = download::<i32>(&s, pool.block_table_layer_ptr(0), 16)?;
        for block in 2..5 {
            assert!(table[block] >= 0);
            let got = download::<u16>(&s, pool.slab_ptr() + table[block] as u64 * 8192, 4096)?;
            let mut expected = Vec::new();
            for p in &planes {
                for t in block * 4..block * 4 + 4 {
                    expected.extend_from_slice(&p[(t % 13) * 512..(t % 13 + 1) * 512]);
                }
            }
            assert_eq!(got, expected);
        }
        pool.ingest_evicted_f16_blocks(&s, id, 0, v.ptr(), k.ptr(), 13, 8, 3, true)?;
        pool.ensure_blocks_eager(&s, id, 0, 0, 1, 512, 20, 8, 20)?;
        assert_eq!(pool.stats().nvme_write_ops, 1);
        assert_eq!(pool.stats().nvme_read_ops, 3);
        assert_eq!(pool.stats().vram_hits, 3);
        let mut snapshot = Vec::new();
        pool.export_session_blocks(id, &mut snapshot)?;
        let expected: Vec<_> = planes[0][8 * 512..12 * 512]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert_eq!(snapshot[30..30 + 4096], expected);
        drop(pool);
        assert_eq!(std::fs::read_dir(&dir.0)?.count(), 0);
        Ok(())
    }

    #[test]
    fn gpu_session_forks_share_prefix_and_reclaim_pages_after_divergence() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(4, 8))?;
        let parent = pool.new_session();
        pool.activate_session_with_warmup(&stream, parent, &[])?;
        let prefix = upload(&ctx, &stream, &[0x1111u16; 8 * 512])?;
        let divergent_b = upload(&ctx, &stream, &[0x2222u16; 8 * 512])?;
        let divergent_c = upload(&ctx, &stream, &[0x3333u16; 8 * 512])?;
        pool.ingest_evicted_f16_blocks(&stream, parent, 0, prefix.ptr(), prefix.ptr(), 8, 0, 1, true)?;
        let b = pool.fork_session(parent)?;
        let c = pool.fork_session(parent)?;
        assert_eq!(pool.nvme.next_page, 1);
        assert_eq!(pool.nvme.backing_pages[&0].refs, 3);

        let empty = pool.new_session();
        pool.activate_session_with_warmup(&stream, empty, &[])?;
        pool.invalidate_session(&stream, parent)?;
        let shared = [(0, 0)];
        assert_eq!(pool.activate_session_with_warmup(&stream, b, &shared)?, 0);
        pool.ingest_evicted_f16_blocks(&stream, b, 0, divergent_b.ptr(), divergent_b.ptr(), 8, 4, 1, true)?;
        assert_eq!(pool.activate_session_with_warmup(&stream, c, &shared)?, 0);
        pool.ingest_evicted_f16_blocks(&stream, c, 0, divergent_c.ptr(), divergent_c.ptr(), 8, 4, 1, true)?;
        assert_eq!(pool.stats().nvme_read_ops, 0);
        assert_eq!(pool.nvme.next_page, 3);
        assert_eq!(pool.nvme.backing_pages.len(), 3);

        pool.invalidate_session(&stream, b)?;
        assert_eq!(pool.nvme.free_pages.len() + pool.nvme.pending_free.len(), 1);
        let keys = [key(c, 0, 0), key(c, 0, 1)];
        let cold = pool.nvme.read_prefetch(&keys)?;
        assert!(cold[..8192].iter().all(|&byte| byte == 0x11));
        assert!(cold[8192..].iter().all(|&byte| byte == 0x33));
        pool.invalidate_session(&stream, c)?;
        pool.invalidate_session(&stream, empty)?;
        assert!(pool.nvme.pages.is_empty() && pool.nvme.backing_pages.is_empty());
        pool.nvme.write_ring.as_mut().unwrap().flush()?;
        pool.nvme.reap_pending_free()?;
        assert_eq!(pool.nvme.free_pages, [2, 1, 0]);
        Ok(())
    }

    #[test]
    fn gpu_global_skewed_layers() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(4, 4))?;
        let id = pool.new_session();
        pool.activate_session_with_warmup(&s, id, &[])?;
        let k = upload(&ctx, &s, &plane(12 * 512, 2))?;
        let v = upload(&ctx, &s, &plane(12 * 512, 3))?;
        for (layer, n) in [(0, 3), (1, 1)] {
            pool.ingest_evicted_f16_blocks(&s, id, layer, k.ptr(), v.ptr(), 12, 0, n, false)?;
        }
        // Replay identical single-block accesses against two equal private two-slot LRUs.
        let mut local = [GlobalExactLru::new(2), GlobalExactLru::new(2)];
        for l in &mut local {
            assert_eq!(l.new_session(), id);
        }
        let mut local_hits = 0;
        for epoch in 0..5 {
            for (layer, b) in [(0, 0), (0, 1), (0, 2), (1, 0)] {
                pool.ensure_blocks_eager(&s, id, layer, 0, 1, 512, 12, b * 4, (b + 1) * 4)?;
                let k = key(id, layer as u16, b as u32);
                let l = &mut local[layer];
                let step = epoch * 4 + b as u64 + 1 + layer as u64 * 3;
                if l.lookup_and_touch(k, step).is_some() {
                    local_hits += 1;
                } else {
                    l.allocate_slot(k, step)?;
                }
            }
        }
        let stats = pool.stats();
        assert_eq!(
            (
                stats.vram_hits,
                stats.vram_misses,
                stats.evictions,
                stats.nvme_read_ops
            ),
            (16, 4, 0, 4)
        );
        assert_eq!(local_hits, 4);
        eprintln!(
            "skewed layers: global {}/20 hits, equal slices {local_hits}/20",
            stats.vram_hits
        );
        Ok(())
    }

    #[test]
    fn gpu_warm_switch_snapshot_and_retry() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut cfg = dir.config(3, 8);
        cfg.max_nvme_bytes = 4 * 8192;
        let mut p = GlobalSparseKvPool::new(&ctx, cfg)?;
        let a = p.new_session();
        let b = p.new_session();
        let k = upload(&ctx, &s, &plane(16 * 512, 12))?;
        let v = upload(&ctx, &s, &plane(16 * 512, 21))?;
        p.activate_session_with_warmup(&s, a, &[])?;
        p.ingest_evicted_f16_blocks(&s, a, 0, k.ptr(), v.ptr(), 16, 0, 2, true)?;
        p.ingest_evicted_f16_blocks(&s, a, 1, v.ptr(), k.ptr(), 16, 4, 1, true)?;
        assert_eq!(p.stats().nvme_read_ops, 0);
        p.activate_session_with_warmup(&s, b, &[])?;
        assert_eq!(download::<i32>(&s, p.table.ptr(), 16)?, vec![-1; 16]);
        p.ingest_evicted_f16_blocks(&s, b, 0, v.ptr(), k.ptr(), 16, 0, 1, true)?;
        assert_eq!(p.stats().evictions, 1);
        assert_eq!(p.activate_session_with_warmup(&s, a, &[])?, 0);
        let table = download::<i32>(&s, p.table.ptr(), 16)?;
        assert_eq!(table[0], -1);
        assert!(table[1] >= 0 && table[9] >= 0);
        let warm = [(0, 1), (1, 1), (0, 0), (0, 0)];
        assert_eq!(p.activate_session_with_warmup(&s, a, &warm)?, 1);
        assert_eq!(p.stats().nvme_read_ops, 1);
        let mut snapshot = Vec::new();
        assert_eq!(p.export_session_blocks(a, &mut snapshot)?, 24 + 3 * (6 + 8192));
        p.invalidate_session(&s, a)?;
        assert_eq!(download::<i32>(&s, p.table.ptr(), 16)?, vec![-1; 16]);
        assert!(p.activate_session_with_warmup(&s, a, &[]).is_err());
        p.activate_session_with_warmup(&s, b, &[])?;
        let c = p.new_session();
        let mut truncated = &snapshot[..snapshot.len() - 1];
        assert!(
            p.import_session_blocks_with_warmup(&s, c, &mut truncated, &warm)
                .is_err()
        );
        assert_eq!(p.active_session, b);
        assert!(p.nvme.pages.keys().all(|k| k.session_id != c));
        let before = p.stats();
        assert_eq!(
            p.import_session_blocks_with_warmup(&s, c, &mut snapshot.as_slice(), &warm)?,
            3
        );
        for (l, sink, end) in [(0, 0, 8), (1, 4, 8)] {
            p.ensure_blocks_eager(&s, c, l, 0, 1, 512, 9, sink, end)?;
        }
        assert_eq!(p.stats().nvme_read_ops, before.nvme_read_ops);
        assert_eq!(p.stats().vram_hits - before.vram_hits, 3);
        for record in snapshot[24..].chunks_exact(8198) {
            let layer = u16::from_le_bytes(record[..2].try_into()?) as usize;
            let block = u32::from_le_bytes(record[2..6].try_into()?) as usize;
            let slot = download::<i32>(&s, p.block_table_layer_ptr(layer) + (block * 4) as u64, 1)?[0];
            assert!(slot >= 0);
            assert_eq!(
                download::<u8>(&s, p.slab_ptr() + slot as u64 * 8192, 8192)?,
                &record[6..]
            );
        }
        let mut roundtrip = Vec::new();
        p.export_session_blocks(c, &mut roundtrip)?;
        assert_eq!(snapshot, roundtrip);
        Ok(())
    }

    #[test]
    fn gpu_collects_tail_rank_across_layers_and_caps_warmup() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut p = GlobalSparseKvPool::new(&ctx, dir.config(2, 8))?;
        let first = upload(&ctx, &s, &[3i32, 3, 1, 1, 2, 2])?;
        let second = upload(&ctx, &s, &[4i32, 4, 0, 0, 0, 1])?;
        let d = TailCollectLayer {
            layer_id: 0,
            blocks_dev: first.ptr(),
            rows: 3,
            tail_start_row: 1,
            top_k_blocks: 2,
            pos: 40,
            n_sink: 0,
            cold_end: 20,
        };
        let others = TailCollectLayer {
            layer_id: 1,
            blocks_dev: second.ptr(),
            ..d
        };
        let top = p.collect_and_extract_tail_union(&s, &[d, others], 4)?;
        assert_eq!(top, [(1, 0), (0, 2), (1, 1), (0, 1)]);
        assert_eq!(p.collect_and_extract_tail_union(&s, &[others, d], 2)?, &top[..2]);
        let id = p.new_session();
        let k = upload(&ctx, &s, &plane(12 * 512, 12))?;
        for l in 0..2 {
            p.ingest_evicted_f16_blocks(&s, id, l, k.ptr(), k.ptr(), 12, 0, 3, false)?;
        }
        assert_eq!(p.activate_session_with_warmup(&s, id, &top)?, 2);
        assert_eq!(p.stats().evictions, 0);
        assert_eq!(p.activate_session_with_warmup(&s, id, &top)?, 0);
        Ok(())
    }

    #[test]
    fn gpu_graph_replays_match_flat_flash_decode_and_abort_drains() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(2, 8))?;
        let id = pool.new_session();
        pool.activate_session_with_warmup(&s, id, &[])?;
        let ops = Qwen35Ops::load_fp16_attention_heads(&ctx, 16)?;
        let pos = 2063;
        let len = pos + 1;
        let planes = [plane(len * 512, 11), plane(len * 512, 12)];
        let k = upload(&ctx, &s, &planes[0])?;
        let v = upload(&ctx, &s, &planes[1])?;
        let hot_cap = len - 16;
        let ring = |plane: &[u16]| {
            let mut data = vec![0; hot_cap * 512];
            for t in 16..len {
                let start = (t % hot_cap) * 512;
                data[start..start + 512].copy_from_slice(&plane[t * 512..(t + 1) * 512]);
            }
            upload(&ctx, &s, &data)
        };
        let hot = [ring(&planes[0])?, ring(&planes[1])?];
        let sink = [
            upload(&ctx, &s, &planes[0][..4 * 512])?,
            upload(&ctx, &s, &planes[1][..4 * 512])?,
        ];
        let q = upload(&ctx, &s, &plane(16 * 256, 13))?;
        let gate = upload(&ctx, &s, &plane(16 * 512, 14))?;
        let picks = ctx.alloc_device(512 * 4)?;
        let scratch = ctx.alloc_device(ops.q4_flash_scratch_bytes_for(1))?;
        let marker = ctx.alloc_device(4)?;
        let out = ctx.alloc_device(q.len())?;
        let reference = ctx.alloc_device(q.len())?;
        pool.ingest_evicted_f16_blocks(&s, id, 0, k.ptr(), v.ptr(), len, 4, 3, false)?;
        let view = pool.paged_f16_view(
            0,
            hot[0].ptr(),
            hot[1].ptr(),
            sink[0].ptr(),
            sink[1].ptr(),
            hot_cap,
            4,
            16,
        );
        let row = pool.doorbell_layer_dev_ptr(0);
        let fault = pool.fault_dev_ptr();
        s.begin_capture()?;
        pool.kernels().issue_misses(
            &s,
            picks.ptr(),
            view.block_table,
            row,
            fault,
            1,
            512,
            4,
            8,
            pos as i32,
            4,
            16,
            0,
            4096,
        )?;
        s.memset_d32_async(marker.ptr(), 0xabcd, 1)?;
        pool.kernels()
            .finish_wait(&s, row, fault, TIMEOUT.as_nanos() as u64)?;
        ops.q4_flash_decode_paged(
            &s,
            q.ptr(),
            gate.ptr(),
            view,
            out.ptr(),
            picks.ptr(),
            scratch.ptr(),
            1,
            pos,
            0,
        )?;
        let graph = s.end_capture_instantiate()?;
        let mut previous = Vec::new();
        for (step, (a, b, misses, hits)) in [(1, 2, 2, 0), (1, 2, 0, 2), (2, 3, 1, 1)].into_iter().enumerate()
        {
            let ids: Vec<i32> = [0, a, b].into_iter().chain(4..513).collect();
            unsafe {
                s.htod_async(picks.ptr(), ids.as_ptr().cast(), picks.len())?;
            }
            ops.q4_flash_decode(
                &s,
                q.ptr(),
                gate.ptr(),
                k.ptr(),
                v.ptr(),
                reference.ptr(),
                picks.ptr(),
                scratch.ptr(),
                1,
                pos,
                len,
                0,
            )?;
            let expected = download::<u16>(&s, reference.ptr(), q.len() / 2)?;
            assert!(expected.iter().any(|x| x & 0x7fff != 0));
            if step == 2 {
                assert_ne!(previous, expected);
            }
            previous = expected.clone();
            let before = pool.stats();
            let mut guard = pool.prepare_graph_replay(&s)?;
            graph.launch(&s)?;
            guard.service_graph_layer(id, 0)?;
            guard.finish()?;
            let after = pool.stats();
            assert_eq!(
                (
                    after.vram_misses - before.vram_misses,
                    after.vram_hits - before.vram_hits
                ),
                (misses, hits)
            );
            assert_eq!(
                pool.word(0, KV_WORD_GRANT).load(Ordering::Acquire),
                u32::from(misses != 0)
            );
            assert_eq!(download::<u32>(&s, marker.ptr(), 1)?, [0xabcd]);
            let actual = download::<u16>(&s, out.ptr(), q.len() / 2)?;
            let max_abs = actual
                .iter()
                .zip(&expected)
                .map(|(&x, &y)| (f16_to_f32(x) - f16_to_f32(y)).abs())
                .fold(0.0f32, f32::max);
            eprintln!("captured flash replay {step}: hits={hits}, misses={misses}, max_abs={max_abs:.1}");
            assert_eq!(actual, expected);
            assert_eq!(max_abs, 0.0);
        }
        assert_eq!((pool.stats().nvme_read_ops, pool.stats().evictions), (3, 1));
        let table = download::<i32>(&s, view.block_table, 8)?;
        assert_eq!(table[1], -1);
        assert!(table[2] >= 0 && table[3] >= 0);
        let ids: Vec<i32> = (0..512).collect();
        unsafe {
            s.htod_async(picks.ptr(), ids.as_ptr().cast(), picks.len())?;
        }
        s.synchronize()?;
        let mut guard = pool.prepare_graph_replay(&s)?;
        graph.launch(&s)?;
        assert!(guard.service_graph_layer(id, 0).is_err());
        drop(guard);
        assert!(pool.check_fault().is_err());
        assert!(s.is_complete()?);
        let guard = pool.prepare_graph_replay(&s)?;
        graph.launch(&s)?;
        drop(guard);
        assert!(pool.check_fault().is_err());
        assert!(s.is_complete()?);
        Ok(())
    }
    #[test]
    fn gpu_chunked_misses_rotating_writes_and_partial_import_rollback() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let n = READ_BATCH + 1;
        let mut cfg = dir.config(n, n);
        cfg.max_nvme_bytes = (n * 8192 - 1) as u64;
        let mut p = GlobalSparseKvPool::new(&ctx, cfg)?;
        let id = p.new_session();
        p.activate_session_with_warmup(&s, id, &[])?;
        let plane = plane(n * 4 * 512, 87);
        let k = upload(&ctx, &s, &plane)?;
        p.ingest_evicted_f16_blocks(&s, id, 0, k.ptr(), k.ptr(), n * 4, 0, n, false)?;
        assert_eq!(p.stats().nvme_write_ops, n.div_ceil(WRITE_BATCH) as u64);
        p.ensure_blocks_eager(&s, id, 0, 0, 1, 512, n * 4, 0, n * 4)?;
        assert_eq!(p.stats().vram_misses, n as u64);
        assert_eq!(p.stats().raw_write_barriers, n as u64);
        let table = download::<i32>(&s, p.table.ptr(), n)?;
        let slab = download::<u16>(&s, p.slab_ptr(), n * 4096)?;
        for (block, slot) in table.iter().enumerate() {
            assert!(*slot >= 0);
            for half in 0..2 {
                let at = *slot as usize * 4096 + half * 2048;
                assert_eq!(slab[at..at + 2048], plane[block * 2048..(block + 1) * 2048]);
            }
        }
        let mut image = Vec::new();
        p.export_session_blocks(id, &mut image)?;
        p.invalidate_session(&s, id)?;
        let restore = p.new_session();
        let writes = p.stats().nvme_write_ops;
        assert!(
            p.import_session_blocks_with_warmup(&s, restore, &mut &image[..image.len() - 1], &[(0, 0)])
                .is_err()
        );
        assert!(p.stats().nvme_write_ops > writes);
        assert!(p.nvme.pages.is_empty());
        let reads = p.stats().nvme_read_ops;
        assert_eq!(
            p.import_session_blocks_with_warmup(&s, restore, &mut image.as_slice(), &[(0, 0), (0, 512)])?,
            2
        );
        let table = download::<i32>(&s, p.table.ptr(), n)?;
        assert!(table[0] >= 0 && table[512] >= 0);
        assert!(table[1..512].iter().all(|x| *x == -1));
        assert_eq!(p.stats().nvme_read_ops, reads);
        Ok(())
    }

    #[test]
    fn private_backing_files_are_exclusive_and_follow_the_directory_descriptor() -> Result<()> {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = TestDir::new();
        let private = dir.0.join("private");
        let a = BackingFile::new(&private)?;
        let b = BackingFile::new(&private)?;
        let descriptor = |file: &BackingFile| std::fs::metadata(format!("/proc/self/fd/{}", file.file.fd()));
        assert_ne!(descriptor(&a)?.ino(), descriptor(&b)?.ino());
        assert!(a.file.direct && b.file.direct);
        assert_eq!(std::fs::read_dir(&private)?.count(), 0);
        for backing in [&a, &b] {
            assert_eq!(descriptor(backing)?.mode() & 0o7777, 0o600);
        }
        assert_eq!(std::fs::metadata(&private)?.mode() & 0o777, 0o700);
        let moved = dir.0.join("renamed");
        std::fs::rename(&private, &moved)?;
        symlink(&moved, &private)?;
        assert!(BackingFile::new(&private.join("./")).is_err());
        drop(a);
        drop(b);
        assert_eq!(std::fs::read_dir(&moved)?.count(), 0);
        std::fs::set_permissions(&moved, std::fs::Permissions::from_mode(0o755))?;
        assert!(BackingFile::new(&moved).is_err());
        Ok(())
    }
    #[test]
    fn gpu_rejects_excess_write_depth_and_uses_anonymous_backing() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let mut cfg = dir.config(1, 1);
        cfg.write_max_inflight = 5;
        assert!(GlobalSparseKvPool::new(&ctx, cfg).err().unwrap().to_string().contains("write queue depth"));
        let pool = GlobalSparseKvPool::new(&ctx, dir.config(1, 1))?;
        assert_eq!(std::fs::read_dir(&dir.0)?.count(), 0);
        std::mem::forget(pool);
        assert_eq!(std::fs::read_dir(&dir.0)?.count(), 0);
        Ok(())
    }

    #[test]
    fn gpu_last_use_row_protects_later_hit_over_earlier_miss() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(2, 3))?;
        let id = pool.new_session();
        let data = upload(&ctx, &s, &[42u16; 12 * 512])?;
        pool.ingest_evicted_f16_blocks(&s, id, 0, data.ptr(), data.ptr(), 12, 0, 3, false)?;
        pool.activate_session_with_warmup(&s, id, &[(0, 1)])?;
        let picks = upload(&ctx, &s, &[0i32, 1, 2])?;
        pool.ensure_blocks_eager(&s, id, 0, picks.ptr(), 2, 1, 16, 0, 12)?;
        pool.ensure_blocks_eager(&s, id, 0, picks.at(8), 1, 1, 18, 0, 12)?;
        let table = download::<i32>(&s, pool.table.ptr(), 3)?;
        assert!(table[0] == -1 && table[1] >= 0 && table[2] >= 0, "{table:?}");
        let hits = pool.stats().vram_hits;
        pool.ensure_blocks_eager(&s, id, 0, picks.at(4), 1, 1, 19, 0, 12)?;
        assert_eq!(pool.stats().vram_hits, hits + 1);
        Ok(())
    }

    #[test]
    fn gpu_reclaims_unsorted_session_as_contiguous_extents() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(2, 128))?;
        let id = pool.new_session();
        for part in 0..2 {
            let (first, n) = pool.nvme.extent(64)?;
            assert_eq!(n, 64);
            let stage = pool.nvme.next_write_buffer()?;
            pool.nvme.writes[stage].buf.as_mut_slice().fill(42);
            let keys: Vec<_> = (0..64).map(|i| key(id, 0, (part * 64 + i) * 37 % 128)).collect();
            pool.nvme.submit(first, stage, &keys)?;
        }
        pool.nvme.write_ring.as_mut().unwrap().flush()?;
        pool.nvme.session_pages.get_mut(&id).unwrap().sort_unstable_by_key(|(key, _)| key.block_id);
        pool.invalidate_session(&s, id)?;
        assert_eq!(pool.nvme.extent(64)?, (0, 64));
        Ok(())
    }

    // Test I/O goes through the real submission and completion paths. Keep the
    // DirectFile's descriptor number, replacing only the open file it refers to.
    fn redirect_backing(pool: &GlobalSparseKvPool, file: &impl AsRawFd) -> io::Result<()> {
        unsafe extern "C" { fn dup3(old: i32, new: i32, flags: i32) -> i32; }
        if unsafe { dup3(file.as_raw_fd(), pool.nvme.backing.as_ref().unwrap().file.fd(), 0o2000000) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    #[test]
    fn gpu_graph_fault_retires_stalled_read_and_unrelated_write_without_leaking_staging() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(1, 1))?;
        let id = pool.new_session();
        pool.activate_session_with_warmup(&s, id, &[])?;
        let data = upload(&ctx, &s, &[42u16; 4 * 512])?;
        pool.ingest_evicted_f16_blocks(&s, id, 0, data.ptr(), data.ptr(), 4, 0, 1, false)?;
        pool.nvme.write_ring.as_mut().unwrap().flush()?;
        let (write_reader, write_writer, _) = full_pipe()?;
        redirect_backing(&pool, &write_writer)?;
        let other = pool.new_session();
        pool.ingest_evicted_f16_blocks(&s, other, 0, data.ptr(), data.ptr(), 4, 0, 1, false)?;
        assert!(pool.nvme.write_ring.as_ref().unwrap().is_pending(2));
        let (reader, writer) = io::pipe()?;
        redirect_backing(&pool, &reader)?;
        let row = pool.doorbell_layer_dev_ptr(0);
        let fault = pool.fault_dev_ptr();
        s.begin_capture()?;
        pool.kernels.issue_misses(&s, 0, pool.table.ptr(), row, fault, 1, 1, 4, 1, 4, 0, 4, 0, 1)?;
        pool.kernels.finish_wait(&s, row, fault, 150_000_000)?;
        let graph = s.end_capture_instantiate()?;
        let mut guard = pool.prepare_graph_replay_with_timeout(&s, Duration::from_secs(2))?;
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            drop((writer, write_reader));
        });
        let start = Instant::now();
        graph.launch(&s)?;
        let err = guard.service_graph_layer(id, 0).unwrap_err();
        drop(guard);
        let elapsed = start.elapsed();
        assert!(s.is_complete()?);
        assert_eq!(err.downcast_ref::<io::Error>().unwrap().kind(), io::ErrorKind::TimedOut);
        assert!(pool.nvme.h_read.is_none() && pool.nvme.read_ring.is_none() && pool.nvme.prefetch_read_ring.is_none());
        assert!(pool.check_ready().is_err());
        assert_eq!(download::<i32>(&s, pool.table.ptr(), 1)?, [-1]);
        let start = Instant::now();
        drop(pool);
        let drop_time = start.elapsed();
        assert!(!release.is_finished(), "pool drop waited for pipe release");
        release.join().unwrap();
        drop((s, graph, data));
        let limit = Instant::now() + Duration::from_secs(2);
        while Arc::strong_count(&ctx) != 1 && Instant::now() < limit {
            std::thread::sleep(Duration::from_millis(5));
        }
        eprintln!("GPU fault {elapsed:?}, pool drop {drop_time:?}, CUDA context owners {}", Arc::strong_count(&ctx));
        assert_eq!(Arc::strong_count(&ctx), 1);
        assert!((Duration::from_millis(145)..Duration::from_millis(220)).contains(&elapsed), "{elapsed:?}");
        assert!(drop_time < Duration::from_millis(50), "{drop_time:?}");
        Ok(())
    }

    fn full_pipe() -> io::Result<(io::PipeReader, io::PipeWriter, usize)> {
        let (reader, mut writer) = io::pipe()?;
        unsafe extern "C" { fn fcntl(fd: i32, cmd: i32) -> i32; }
        let capacity = unsafe { fcntl(writer.as_raw_fd(), 1032) }; // F_GETPIPE_SZ
        if capacity < 0 { return Err(io::Error::last_os_error()); }
        writer.write_all(&vec![0; capacity as usize])?;
        Ok((reader, writer, capacity as usize))
    }

    #[test]
    fn gpu_host_deadline_interrupts_pending_page_write_before_read() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut pool = GlobalSparseKvPool::new(&ctx, dir.config(1, 1))?;
        let id = pool.new_session();
        pool.activate_session_with_warmup(&s, id, &[])?;
        Arc::get_mut(pool.nvme.backing.as_mut().unwrap()).unwrap().grow(8192, 8192, 8192)?;
        let (reader, writer, _) = full_pipe()?;
        redirect_backing(&pool, &writer)?;
        let data = upload(&ctx, &s, &[42u16; 4 * 512])?;
        pool.ingest_evicted_f16_blocks(&s, id, 0, data.ptr(), data.ptr(), 4, 0, 1, false)?;
        let row = pool.doorbell_layer_dev_ptr(0);
        let fault = pool.fault_dev_ptr();
        s.begin_capture()?;
        pool.kernels.issue_misses(&s, 0, pool.table.ptr(), row, fault, 1, 1, 4, 1, 4, 0, 4, 0, 1)?;
        pool.kernels.finish_wait(&s, row, fault, TIMEOUT.as_nanos() as u64)?;
        let graph = s.end_capture_instantiate()?;
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            drop(reader);
        });
        let start = Instant::now();
        let mut guard = pool.prepare_graph_replay_with_timeout(&s, Duration::from_millis(100))?;
        graph.launch(&s)?;
        let err = guard.service_graph_layer(id, 0).unwrap_err();
        drop(guard);
        let elapsed = start.elapsed();
        assert!(s.is_complete()?);
        assert!(elapsed < Duration::from_millis(350), "{elapsed:?}");
        assert_eq!(err.downcast_ref::<io::Error>().unwrap().kind(), io::ErrorKind::TimedOut);
        assert!(pool.nvme.write_ring.as_ref().unwrap().is_pending(1));
        assert!(pool.nvme.h_read.is_some() && pool.check_ready().is_err());
        assert_eq!(pool.stats().nvme_read_ops, 0);
        release.join().unwrap();
        Ok(())
    }

    #[test]
    fn gpu_invalidation_defers_blocked_write_and_export_uses_prefetch() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut cfg = dir.config(1, 3);
        cfg.max_nvme_bytes = 2 * 8192;
        let mut pool = GlobalSparseKvPool::new(&ctx, cfg)?;
        let a = pool.new_session();
        let b = pool.new_session();
        let empty = pool.new_session();
        let data = upload(&ctx, &s, &[42u16; 4 * 512])?;
        pool.activate_session_with_warmup(&s, b, &[])?;
        pool.ingest_evicted_f16_blocks(&s, b, 0, data.ptr(), data.ptr(), 4, 0, 1, true)?;
        pool.nvme.write_ring.as_mut().unwrap().flush()?;
        let (mut reader, writer, capacity) = full_pipe()?;
        // Retain the backing inode for exports while a separate page write stalls.
        let original = File::open(format!("/proc/self/fd/{}", pool.nvme.backing.as_ref().unwrap().file.fd()))?;
        redirect_backing(&pool, &writer)?;
        pool.ingest_evicted_f16_blocks(&s, a, 0, data.ptr(), data.ptr(), 4, 0, 1, false)?;
        redirect_backing(&pool, &original)?;
        let (done, resume) = std::sync::mpsc::channel();
        let unblock = std::thread::spawn(move || {
            let _ = resume.recv_timeout(Duration::from_secs(2));
            let mut bytes = vec![0; capacity + 8192];
            reader.read_exact(&mut bytes)
        });
        assert_eq!(pool.export_session_blocks(empty, &mut Vec::new())?, 24);
        assert_eq!(pool.nvme.write_ring.as_ref().unwrap().inflight(), 1);
        let slot = pool.lru.resident_slot(key(b, 0, 0));
        pool.invalidate_session(&s, a)?;
        assert_eq!(pool.nvme.pending_free, [(1, 2)]);
        assert!(pool.nvme.free_pages.is_empty());
        assert_eq!(pool.active_session(), b);
        assert_eq!(pool.lru.resident_slot(key(b, 0, 0)), slot);
        // Export does not depend on an operational critical read ring.
        let mut busy = ctx.alloc_pinned(SECTOR_BYTES)?;
        let zero = File::open("/dev/zero")?;
        let op = ReadOp { fd: zero.as_raw_fd(), offset: 0, dst: busy.as_mut_ptr(),
            len: busy.len(), user_data: 7, fixed_buf_idx: -1 };
        pool.nvme.read_ring.as_mut().unwrap().submit_async(&[op], &mut IoStats::default())?;
        let mut image = Vec::new();
        assert_eq!(pool.export_session_blocks(b, &mut image)?, 24 + 6 + 8192);
        assert_eq!(&image[30..32], &42u16.to_ne_bytes());
        let mut ids = [0];
        pool.nvme.read_ring.as_mut().unwrap().reap_async(&mut ids, &mut [0], 1, &mut IoStats::default())?;
        assert_eq!(ids, [7]);
        assert_eq!(pool.nvme.write_ring.as_ref().unwrap().inflight(), 1);
        done.send(())?;
        unblock.join().unwrap()?;
        assert_eq!(pool.nvme.extent(1)?, (1, 1));
        assert!(pool.nvme.pending_free.is_empty());
        Ok(())
    }

    #[test]
    fn gpu_import_reuses_the_only_page_after_invalidated_write_completes() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut cfg = dir.config(1, 1);
        cfg.max_nvme_bytes = cfg.block_bytes as u64;
        let mut pool = GlobalSparseKvPool::new(&ctx, cfg)?;
        let a = pool.new_session();
        let b = pool.new_session();
        let backing = Arc::get_mut(pool.nvme.backing.as_mut().unwrap()).unwrap();
        backing.grow(8192, 8192, 8192)?;
        let original = backing.file.try_clone()?;
        let (mut reader, writer, capacity) = full_pipe()?;
        redirect_backing(&pool, &writer)?;
        let data = upload(&ctx, &s, &[42u16; 4 * 512])?;
        pool.ingest_evicted_f16_blocks(&s, a, 0, data.ptr(), data.ptr(), 4, 0, 1, false)?;
        let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(original.fd()) };
        redirect_backing(&pool, &fd)?;
        pool.invalidate_session(&s, a)?;
        assert!(pool.nvme.backing_pages.is_empty());
        assert_eq!(pool.nvme.pending_free, [(0, 1)]);

        let mut image = MAGIC.to_vec();
        image.extend(8192u32.to_le_bytes());
        image.extend(4u32.to_le_bytes());
        image.extend(1u64.to_le_bytes());
        image.extend([0; 6]);
        image.resize(image.len() + 8192, 0x5a);
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            reader.read_exact(&mut vec![0; capacity + 8192])
        });
        let result = pool.import_session_blocks_with_warmup(&s, b, &mut image.as_slice(), &[(0, 0)]);
        release.join().unwrap()?;
        assert_eq!(result?, 1);
        let mut exported = Vec::new();
        pool.export_session_blocks(b, &mut exported)?;
        assert_eq!(exported, image);
        Ok(())
    }

    #[test]
    fn gpu_write_failure_rejects_partial_import_and_keeps_offsets_reserved() -> Result<()> {
        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let mut p = GlobalSparseKvPool::new(&ctx, dir.config(1, 1))?;
        let id = p.new_session();
        // Inject a failed sibling CQE. Its untouched source lives through flush.
        let src = p.nvme.writes[3].buf.as_ptr();
        unsafe {
            p.nvme.write_ring.as_mut().unwrap().submit_or_drain(WriteOp {
                fd: -1,
                offset: 0,
                src,
                len: 8192,
                user_data: u64::MAX,
                fixed_buf_idx: -1,
            })?;
        }
        let mut image = MAGIC.to_vec();
        image.extend(8192u32.to_le_bytes());
        image.extend(4u32.to_le_bytes());
        image.extend(1u64.to_le_bytes());
        image.extend([0; 6]);
        image.resize(image.len() + 8192, 42);
        let err = p
            .import_session_blocks_with_warmup(&s, id, &mut image.as_slice(), &[(0, 0)])
            .unwrap_err();
        assert!(err.to_string().contains("writes could not be drained"), "{err}");
        assert!(p.require_session(id).is_err());
        assert!(p.prepare_graph_replay(&s).is_err());
        assert_eq!(p.nvme.pages.len(), 1);
        assert!(p.nvme.free_pages.is_empty());
        Ok(())
    }

    #[test]
    fn large_staging_pool_falls_back_on_memlock_and_roundtrips_blocks() -> Result<()> {
        #[repr(C)]
        struct RLimit {
            rlim_cur: u64,
            rlim_max: u64,
        }
        unsafe extern "C" {
            fn getrlimit(resource: i32, rlim: *mut RLimit) -> i32;
        }
        const RLIMIT_MEMLOCK: i32 = 8;
        let mut rlim = RLimit { rlim_cur: u64::MAX, rlim_max: u64::MAX };
        if unsafe { getrlimit(RLIMIT_MEMLOCK, &mut rlim) } != 0
            || rlim.rlim_cur == u64::MAX
            || rlim.rlim_cur >= 32 * 1024 * 1024
        {
            eprintln!(
                "skipping memlock fallback test: RLIMIT_MEMLOCK={} >= 32 MiB",
                rlim.rlim_cur
            );
            return Ok(());
        }

        let dir = TestDir::new();
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let block_bytes = 64 * 1024;
        let mut cfg = dir.config(1, 8);
        cfg.block_bytes = block_bytes;
        cfg.pool_slots = READ_BATCH; // 512 * 64 KiB = 32 MiB read staging (> RLIMIT_MEMLOCK)
        cfg.max_nvme_bytes = 64 * 1024 * 1024;
        let mut pool = GlobalSparseKvPool::new(&ctx, cfg)?;
        assert!(
            !pool.nvme.read_ring.as_ref().unwrap().registered_bufs,
            "expected ENOMEM fallback to leave read_ring unregistered"
        );
        assert!(
            !pool.nvme.prefetch_read_ring.as_ref().unwrap().registered_bufs,
            "expected ENOMEM fallback to leave prefetch_read_ring unregistered"
        );
        let id = pool.new_session();
        let mut image = MAGIC.to_vec();
        image.extend((block_bytes as u32).to_le_bytes());
        image.extend(4u32.to_le_bytes());
        image.extend(2u64.to_le_bytes());
        let payload0 = vec![0xA5u8; block_bytes];
        let payload1 = vec![0x3Cu8; block_bytes];
        image.extend(0u16.to_le_bytes());
        image.extend(0u32.to_le_bytes());
        image.extend(&payload0);
        image.extend(0u16.to_le_bytes());
        image.extend(1u32.to_le_bytes());
        image.extend(&payload1);
        assert_eq!(
            pool.import_session_blocks_with_warmup(&s, id, &mut image.as_slice(), &[(0, 0)])?,
            1
        );
        let k0 = KvBlockKey { session_id: id, layer_id: 0, block_id: 0 };
        let k1 = KvBlockKey { session_id: id, layer_id: 0, block_id: 1 };
        let deadline = Instant::now() + Duration::from_secs(5);
        let got_crit = pool.nvme.read_critical_until(&[k0, k1], deadline, || false)?;
        assert_eq!(&got_crit[..block_bytes], payload0.as_slice());
        assert_eq!(&got_crit[block_bytes..2 * block_bytes], payload1.as_slice());
        let got_pf = pool.nvme.read_prefetch(&[k1, k0])?;
        assert_eq!(&got_pf[..block_bytes], payload1.as_slice());
        assert_eq!(&got_pf[block_bytes..2 * block_bytes], payload0.as_slice());
        Ok(())
    }
}
