//! Split GPU+CPU DDR5 Cold-KV Engine (`--kv-tier ddr5`) for Qwen4 Sparse Attention.
//!
//! Keeps 0 MiB of cold KV blocks in GPU VRAM. Cold FP16 4-token blocks live in demand-paged
//! `MADV_HUGEPAGE` DDR5 host RAM (`8,192 B` per block = `2.44 GiB` @ 128K, `4.88 GiB` @ 256K,
//! `19.07 GiB` @ 1M for 10 QSA layers).
//!
//! - **Decode / DFlash2 / MTP verify (`rows = 1..=8`, inside captured CUDA Driver Graphs):**
//!   GPU publishes `q` FP16 + `blocks` via a mapped-pinned `Ddr5LayerDoorbell` (`st.release.sys`)
//!   and concurrently executes hot-ring + sink splits on GPU while the C++ AVX2+F16C+FMA SpinPool
//!   computes exact FP16 FlashAttention over cold blocks in DDR5 and writes `(out_o, out_ml)`.
//! - **Prefill (`rows > 8`):**
//!   Deduplicates cold blocks into sub-tiles of up to `2,048` blocks (`16 MiB` shared transient
//!   staging pool), parallel-gathers them into `PagedF16View` slab layout across CPU threads,
//!   uploads over PCIe, and runs `sparse_gqa_paged`.

use m3tis_cuda::sparse_kv_pool::{PagedKvF16View, SparseKvPoolKernels};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, PinnedHostBuf, Stream};
use std::ffi::c_void;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const DDR5_KV_BLOCK_TOKENS: usize = 4;
pub const DDR5_KV_BLOCK_BYTES: usize = 8192;
pub const DDR5_KV_TOP_K: usize = 512;
pub const DDR5_KV_MAX_ROWS: usize = 8;
pub const DDR5_KV_DOORBELL_BYTES: usize = 312_960;
pub const DDR5_KV_EVICT_STAGE_BLOCKS: usize = 64;
pub const DDR5_KV_PREFILL_STAGE_SLOTS: usize = 2048;
pub const DDR5_KV_GRANT_TIMEOUT_NS: u64 = 10_000_000_000;

#[repr(C)]
struct Ddr5KvHandle {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn m3tis_ddr5_kv_doorbell_bytes() -> usize;
    fn m3tis_ddr5_kv_create(
        n_layers: i32,
        max_blocks_per_layer: i32,
        requested_threads: i32,
        doorbells_ptr: *mut c_void,
        fault_ptr: *mut u32,
    ) -> *mut Ddr5KvHandle;
    fn m3tis_ddr5_kv_destroy(h: *mut Ddr5KvHandle);
    fn m3tis_ddr5_kv_num_threads(h: *const Ddr5KvHandle) -> i32;
    fn m3tis_ddr5_kv_guard_enter(h: *mut Ddr5KvHandle);
    fn m3tis_ddr5_kv_guard_exit(h: *mut Ddr5KvHandle);
    fn m3tis_ddr5_kv_sync_doorbells(h: *mut Ddr5KvHandle);
    fn m3tis_ddr5_kv_ingest_packed_blocks(
        h: *mut Ddr5KvHandle,
        layer: i32,
        block_start: i32,
        src_packed: *const u16,
        n_blocks: i32,
    ) -> i32;
    fn m3tis_ddr5_kv_gather_paged_slab(
        h: *mut Ddr5KvHandle,
        layer: i32,
        block_ids: *const i32,
        n_blocks: i32,
        dst_slab: *mut u16,
    ) -> i32;
    fn m3tis_ddr5_kv_export_blocks(
        h: *const Ddr5KvHandle,
        layer: i32,
        block_start: i32,
        n_blocks: i32,
        dst_bytes: *mut u8,
    ) -> i32;
    fn m3tis_ddr5_kv_import_blocks(
        h: *mut Ddr5KvHandle,
        layer: i32,
        block_start: i32,
        n_blocks: i32,
        src_bytes: *const u8,
    ) -> i32;
    #[cfg(test)]
    fn m3tis_ddr5_kv_eval_sync(
        h: *mut Ddr5KvHandle,
        layer: i32,
        q_f16: *const u16,
        blocks: *const i32,
        rows: i32,
        nh_q: i32,
        pos: i32,
        cold_end: i32,
        n_sink: i32,
        top_k: i32,
        out_o: *mut f32,
        out_ml: *mut f32,
        out_cold_blocks_used: *mut i32,
    ) -> i32;
    fn m3tis_ddr5_kv_get_stats(
        h: *const Ddr5KvHandle,
        requests_served: *mut u64,
        blocks_computed: *mut u64,
        total_compute_ns: *mut u64,
        prefills_gathered: *mut u64,
    );
}

#[derive(Debug, Clone)]
pub struct Ddr5KvPoolConfig {
    pub n_layers: usize,
    pub max_blocks_per_layer: usize,
    /// `0` selects automatic core-aware sizing (`16` threads on 20-thread CPUs, leaving 4 free).
    pub requested_threads: usize,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Ddr5KvStats {
    pub requests_served: u64,
    pub blocks_computed: u64,
    pub total_compute_ns: u64,
    pub prefills_gathered: u64,
    pub blocks_evicted: u64,
}

/// RAII guard keeping the DDR5 dispatcher + AVX2 SpinPool spinning at `~4.7 us` doorbell latency
/// across a CUDA graph replay (or eager decode step).
pub struct Ddr5ReplayGuard<'a> {
    pool: &'a Ddr5KvPool,
}

impl Drop for Ddr5ReplayGuard<'_> {
    fn drop(&mut self) {
        unsafe { m3tis_ddr5_kv_guard_exit(self.pool.handle) };
    }
}

pub struct Ddr5KvPool {
    // Destroyed FIRST in explicit `Drop::drop` before mapped-pinned `doorbells` / `fault` unmap!
    handle: *mut Ddr5KvHandle,
    cfg: Ddr5KvPoolConfig,
    _doorbells: PinnedHostBuf,
    doorbells_dev: CuDevicePtr,
    fault: PinnedHostBuf,
    fault_dev: CuDevicePtr,
    kernels: SparseKvPoolKernels,
    d_evict_stage: DeviceBuf,
    h_evict_stage: PinnedHostBuf,
    d_prefill_slab: DeviceBuf,
    h_prefill_slab: PinnedHostBuf,
    d_prefill_table: DeviceBuf,
    h_prefill_table: PinnedHostBuf,
    h_blocks_dtoh: PinnedHostBuf,
    evicted_blocks: u64,
    ctx: Arc<CudaContext>,
}

// Safety: all mutable access is synchronized via `&mut self` (or `RefCell` in callers), and the
// C++ dispatcher/worker pool uses internal atomics & mutexes exclusively.
unsafe impl Send for Ddr5KvPool {}

impl Drop for Ddr5KvPool {
    fn drop(&mut self) {
        // Ensure all GPU kernels using mapped-pinned doorbells have finished before stopping CPU threads
        // and unmapping the pinned buffers.
        let _ = self.ctx.synchronize();
        if !self.handle.is_null() {
            unsafe { m3tis_ddr5_kv_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Ddr5KvPool {
    pub fn new(ctx: &Arc<CudaContext>, cfg: Ddr5KvPoolConfig) -> Result<Self> {
        let abi_bytes = unsafe { m3tis_ddr5_kv_doorbell_bytes() };
        if abi_bytes != DDR5_KV_DOORBELL_BYTES {
            return Err(format!(
                "DDR5 KV doorbell ABI mismatch: C++={abi_bytes}, Rust={DDR5_KV_DOORBELL_BYTES}"
            )
            .into());
        }
        if cfg.n_layers == 0
            || cfg.max_blocks_per_layer == 0
            || cfg.n_layers > i32::MAX as usize
            || cfg.max_blocks_per_layer > i32::MAX as usize
        {
            return Err("invalid Ddr5KvPoolConfig dimensions".into());
        }

        let requested_threads = if cfg.requested_threads != 0 {
            cfg.requested_threads
        } else {
            std::env::var("M3TIS_DDR5_KV_THREADS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0)
        };

        let mut doorbells = ctx.alloc_pinned(cfg.n_layers * DDR5_KV_DOORBELL_BYTES)?;
        doorbells.as_mut_slice().fill(0);
        let doorbells_dev = doorbells.device_ptr()?;

        let mut fault = ctx.alloc_pinned(64)?;
        fault.as_mut_slice().fill(0);
        let fault_dev = fault.device_ptr()?;

        let kernels = SparseKvPoolKernels::load(ctx)?;
        let evict_bytes = DDR5_KV_EVICT_STAGE_BLOCKS * DDR5_KV_BLOCK_BYTES;
        let d_evict_stage = ctx.alloc_device(evict_bytes)?;
        let h_evict_stage = ctx.alloc_pinned(evict_bytes)?;

        let prefill_slab_bytes = DDR5_KV_PREFILL_STAGE_SLOTS * DDR5_KV_BLOCK_BYTES;
        let d_prefill_slab = ctx.alloc_device(prefill_slab_bytes)?;
        let h_prefill_slab = ctx.alloc_pinned(prefill_slab_bytes)?;

        let table_bytes = cfg.max_blocks_per_layer * 4;
        let d_prefill_table = ctx.alloc_device(table_bytes)?;
        let mut h_prefill_table = ctx.alloc_pinned(table_bytes)?;
        // Initialize every table entry to -1 (unmapped).
        h_prefill_table.as_mut_slice().fill(0xFF);
        let init_stream = ctx.stream()?;
        init_stream.memset_d32_async(d_prefill_table.ptr(), u32::MAX, cfg.max_blocks_per_layer)?;
        init_stream.synchronize()?;

        // Initial staging buffer for up to 512 prefill rows * 512 block IDs (1 MiB).
        let h_blocks_dtoh = ctx.alloc_pinned(512 * DDR5_KV_TOP_K * 4)?;

        let handle = unsafe {
            m3tis_ddr5_kv_create(
                cfg.n_layers as i32,
                cfg.max_blocks_per_layer as i32,
                requested_threads as i32,
                doorbells.as_mut_ptr().cast(),
                fault.as_mut_ptr().cast(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "failed to initialize DDR5 cold-KV arena and worker pool",
            )
            .into());
        }

        Ok(Self {
            handle,
            cfg,
            _doorbells: doorbells,
            doorbells_dev,
            fault,
            fault_dev,
            kernels,
            d_evict_stage,
            h_evict_stage,
            d_prefill_slab,
            h_prefill_slab,
            d_prefill_table,
            h_prefill_table,
            h_blocks_dtoh,
            evicted_blocks: 0,
            ctx: Arc::clone(ctx),
        })
    }

    #[inline]
    pub fn config(&self) -> &Ddr5KvPoolConfig {
        &self.cfg
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        unsafe { m3tis_ddr5_kv_num_threads(self.handle) as usize }
    }

    /// Total GPU VRAM owned by `Ddr5KvPool` (shared transient evict + prefill staging only;
    /// 0 bytes of resident cold KV).
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.d_evict_stage.len() + self.d_prefill_slab.len() + self.d_prefill_table.len()
    }

    /// Mapped-pinned device address of `layer`'s `Ddr5LayerDoorbell`.
    #[inline]
    pub fn doorbell_layer_dev_ptr(&self, layer: usize) -> CuDevicePtr {
        assert!(layer < self.cfg.n_layers, "DDR5 KV layer index out of bounds");
        self.doorbells_dev + (layer * DDR5_KV_DOORBELL_BYTES) as u64
    }

    /// Mapped-pinned device address of the shared `u32` fault flag.
    #[inline]
    pub fn fault_dev_ptr(&self) -> CuDevicePtr {
        self.fault_dev
    }

    #[inline]
    fn fault_word(&self) -> &AtomicU32 {
        unsafe { &*self.fault.as_ptr().cast::<AtomicU32>() }
    }

    pub fn check_fault(&self) -> Result<()> {
        if self.fault_word().load(Ordering::Acquire) != 0 {
            return Err("DDR5 cold-KV doorbell fault or timeout".into());
        }
        Ok(())
    }

    /// Synchronize the compute stream, wait for any in-flight CPU dispatch, align `req_seq`/`ack_seq`,
    /// and clear the fault flag.
    pub fn recover_from_fault(&self, stream: &Stream) -> Result<()> {
        stream.synchronize()?;
        unsafe { m3tis_ddr5_kv_sync_doorbells(self.handle) };
        self.fault_word().store(0, Ordering::Release);
        Ok(())
    }

    /// Wake the dispatcher & AVX2 SpinPool ahead of a graph replay or eager decode step.
    pub fn prepare_graph_replay(&self) -> Result<Ddr5ReplayGuard<'_>> {
        self.check_fault()?;
        unsafe { m3tis_ddr5_kv_guard_enter(self.handle) };
        Ok(Ddr5ReplayGuard { pool: self })
    }

    /// Evict complete 4-token blocks from the GPU hot ring (`hot_k`, `hot_v`) into the layer's
    /// DDR5 `MADV_HUGEPAGE` arena.
    #[allow(clippy::too_many_arguments)]
    pub fn evict_from_hot_ring(
        &mut self,
        stream: &Stream,
        layer: usize,
        hot_k: CuDevicePtr,
        hot_v: CuDevicePtr,
        hot_cap: usize,
        pos0: usize,
        n_blocks: usize,
    ) -> Result<()> {
        self.check_fault()?;
        if n_blocks == 0 {
            return Ok(());
        }
        let end_tok = pos0
            .checked_add(n_blocks.checked_mul(DDR5_KV_BLOCK_TOKENS).ok_or("DDR5 KV token overflow")?)
            .ok_or("DDR5 KV position overflow")?;
        if layer >= self.cfg.n_layers
            || pos0 % DDR5_KV_BLOCK_TOKENS != 0
            || hot_cap == 0
            || hot_cap > i32::MAX as usize
            || end_tok > i32::MAX as usize
            || n_blocks * DDR5_KV_BLOCK_TOKENS > hot_cap
            || end_tok / DDR5_KV_BLOCK_TOKENS > self.cfg.max_blocks_per_layer
            || hot_k == 0
            || hot_v == 0
        {
            return Err("invalid DDR5 KV hot-ring eviction range".into());
        }

        let mut done = 0usize;
        while done < n_blocks {
            let chunk = (n_blocks - done).min(DDR5_KV_EVICT_STAGE_BLOCKS);
            let cur_pos0 = pos0 + done * DDR5_KV_BLOCK_TOKENS;
            let blk0 = cur_pos0 / DDR5_KV_BLOCK_TOKENS;
            let bytes = chunk * DDR5_KV_BLOCK_BYTES;

            self.kernels.pack_f16_blocks(
                stream,
                hot_k,
                hot_v,
                self.d_evict_stage.ptr(),
                chunk as i32,
                cur_pos0 as i32,
                hot_cap as i32,
            )?;
            unsafe {
                stream.dtoh_async(self.h_evict_stage.as_mut_ptr(), self.d_evict_stage.ptr(), bytes)?;
            }
            stream.synchronize()?;

            let rc = unsafe {
                m3tis_ddr5_kv_ingest_packed_blocks(
                    self.handle,
                    layer as i32,
                    blk0 as i32,
                    self.h_evict_stage.as_ptr().cast(),
                    chunk as i32,
                )
            };
            if rc != 0 {
                return Err(format!("m3tis_ddr5_kv_ingest_packed_blocks failed (rc={rc})").into());
            }
            done += chunk;
            self.evicted_blocks += chunk as u64;
        }
        Ok(())
    }

    /// Execute prefill sparse attention (`rows > 8`) over DDR5 cold blocks by sub-tiling `0..rows`
    /// into chunks whose unique cold block union fits the `16 MiB` (`2,048`-slot) transient GPU
    /// staging pool, parallel-gathering from DDR5, uploading via async HtoD, and invoking `run_subtile`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_staged<F>(
        &mut self,
        stream: &Stream,
        layer: usize,
        hot_k: CuDevicePtr,
        hot_v: CuDevicePtr,
        sink_k: CuDevicePtr,
        sink_v: CuDevicePtr,
        hot_cap: usize,
        n_sink: usize,
        cold_end: usize,
        blocks_dev: CuDevicePtr,
        rows: usize,
        pos: usize,
        mut run_subtile: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize, PagedKvF16View) -> Result<()>,
    {
        self.check_fault()?;
        if rows == 0 {
            return Ok(());
        }
        if layer >= self.cfg.n_layers
            || n_sink % DDR5_KV_BLOCK_TOKENS != 0
            || cold_end % DDR5_KV_BLOCK_TOKENS != 0
            || cold_end / DDR5_KV_BLOCK_TOKENS > self.cfg.max_blocks_per_layer
        {
            return Err("invalid DDR5 KV prefill parameters".into());
        }

        let make_view = |pool_slab: CuDevicePtr, block_table: CuDevicePtr| PagedKvF16View {
            hot_k,
            hot_v,
            sink_k,
            sink_v,
            pool_slab,
            block_table,
            hot_cap: hot_cap as i32,
            n_sink: n_sink as i32,
            cold_end: cold_end as i32,
            block_tokens: DDR5_KV_BLOCK_TOKENS as i32,
            pool_slots: DDR5_KV_PREFILL_STAGE_SLOTS as i32,
            max_blocks: self.cfg.max_blocks_per_layer as i32,
        };

        let cold_lo = n_sink / DDR5_KV_BLOCK_TOKENS;
        let cold_hi = cold_end / DDR5_KV_BLOCK_TOKENS;
        if cold_hi <= cold_lo {
            let view = make_view(self.d_prefill_slab.ptr(), self.d_prefill_table.ptr());
            return run_subtile(0, rows, view);
        }

        // Copy selected block IDs for sparse rows down to host (also syncs any prior prefill layer
        // that used `d_prefill_slab` / `d_prefill_table` on `stream`).
        let need_sparse = (pos + rows) / DDR5_KV_BLOCK_TOKENS > DDR5_KV_TOP_K;
        let blocks_bytes = rows * DDR5_KV_TOP_K * 4;
        if need_sparse {
            if blocks_dev == 0 {
                return Err("sparse DDR5 prefill requires non-null block selection pointer".into());
            }
            if self.h_blocks_dtoh.len() < blocks_bytes {
                self.h_blocks_dtoh = self.ctx.alloc_pinned(blocks_bytes)?;
            }
            unsafe {
                stream.dtoh_async(self.h_blocks_dtoh.as_mut_ptr(), blocks_dev, blocks_bytes)?;
            }
        }
        stream.synchronize()?;

        let host_blocks: &[i32] = if need_sparse {
            unsafe { std::slice::from_raw_parts(self.h_blocks_dtoh.as_ptr().cast(), rows * DDR5_KV_TOP_K) }
        } else {
            &[]
        };

        let mut uniq: Vec<i32> = Vec::with_capacity(DDR5_KV_PREFILL_STAGE_SLOTS);
        let mut row_new: Vec<i32> = Vec::with_capacity(DDR5_KV_TOP_K);
        let mut r0 = 0usize;

        while r0 < rows {
            uniq.clear();
            let table: &mut [i32] = unsafe {
                std::slice::from_raw_parts_mut(
                    self.h_prefill_table.as_mut_ptr().cast(),
                    self.cfg.max_blocks_per_layer,
                )
            };

            let mut r1 = r0;
            while r1 < rows {
                row_new.clear();
                let length = pos + r1 + 1;
                if length / DDR5_KV_BLOCK_TOKENS <= DDR5_KV_TOP_K {
                    let lim = cold_hi.min(length / DDR5_KV_BLOCK_TOKENS);
                    for blk in cold_lo..lim {
                        if table[blk] < 0 {
                            row_new.push(blk as i32);
                        }
                    }
                } else {
                    let rb = &host_blocks[r1 * DDR5_KV_TOP_K..(r1 + 1) * DDR5_KV_TOP_K];
                    for &blk in rb {
                        if blk >= cold_lo as i32 && blk < cold_hi as i32 {
                            let bu = blk as usize;
                            if table[bu] == -1 {
                                // Mark temporarily with -2 to avoid counting same-row duplicates twice.
                                table[bu] = -2;
                                row_new.push(blk);
                            }
                        }
                    }
                    // Restore temporary -2 markers before deciding whether row `r1` fits.
                    for &blk in &row_new {
                        table[blk as usize] = -1;
                    }
                }

                if uniq.len() + row_new.len() > DDR5_KV_PREFILL_STAGE_SLOTS {
                    debug_assert!(r1 > r0, "single row cold blocks exceed prefill staging slots");
                    break;
                }
                for &blk in &row_new {
                    let slot = uniq.len() as i32;
                    table[blk as usize] = slot;
                    uniq.push(blk);
                }
                r1 += 1;
            }

            let step_res = (|| -> Result<()> {
                if !uniq.is_empty() {
                    let rc = unsafe {
                        m3tis_ddr5_kv_gather_paged_slab(
                            self.handle,
                            layer as i32,
                            uniq.as_ptr(),
                            uniq.len() as i32,
                            self.h_prefill_slab.as_mut_ptr().cast(),
                        )
                    };
                    if rc != 0 {
                        return Err(format!("m3tis_ddr5_kv_gather_paged_slab failed (rc={rc})").into());
                    }
                    let slab_bytes = uniq.len() * DDR5_KV_BLOCK_BYTES;
                    let tbl_off_bytes = cold_lo * 4;
                    let tbl_bytes = (cold_hi - cold_lo) * 4;
                    unsafe {
                        stream.htod_async(
                            self.d_prefill_slab.ptr(),
                            self.h_prefill_slab.as_ptr(),
                            slab_bytes,
                        )?;
                        stream.htod_async(
                            self.d_prefill_table.ptr() + tbl_off_bytes as u64,
                            self.h_prefill_table.as_ptr().add(tbl_off_bytes),
                            tbl_bytes,
                        )?;
                    }
                }
                let view = make_view(self.d_prefill_slab.ptr(), self.d_prefill_table.ptr());
                run_subtile(r0, r1, view)?;
                Ok(())
            })();

            // Always sync before mutating `h_prefill_table` / `h_prefill_slab` (required both
            // for multi-subtile loops AND on error paths so resetting `h_prefill_table` cannot
            // race with an in-flight HtoD transfer).
            let sync_res = stream.synchronize();
            {
                let table: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.h_prefill_table.as_mut_ptr().cast(),
                        self.cfg.max_blocks_per_layer,
                    )
                };
                for &blk in &uniq {
                    table[blk as usize] = -1;
                }
            }
            step_res?;
            sync_res?;
            r0 = r1;
        }

        Ok(())
    }

    /// Export raw cold blocks `[block_start .. block_start + n_blocks)` for prefix caching.
    pub fn export_layer_blocks(
        &self,
        layer: usize,
        block_start: usize,
        n_blocks: usize,
    ) -> Result<Vec<u8>> {
        if layer >= self.cfg.n_layers
            || block_start
                .checked_add(n_blocks)
                .is_none_or(|end| end > self.cfg.max_blocks_per_layer)
        {
            return Err("DDR5 KV export block range out of bounds".into());
        }
        let mut out = vec![0u8; n_blocks * DDR5_KV_BLOCK_BYTES];
        if n_blocks > 0 {
            let rc = unsafe {
                m3tis_ddr5_kv_export_blocks(
                    self.handle,
                    layer as i32,
                    block_start as i32,
                    n_blocks as i32,
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("m3tis_ddr5_kv_export_blocks failed (rc={rc})").into());
            }
        }
        Ok(out)
    }

    /// Import raw cold blocks `[block_start .. block_start + n_blocks)` from prefix cache.
    pub fn import_layer_blocks(
        &mut self,
        layer: usize,
        block_start: usize,
        src_bytes: &[u8],
    ) -> Result<()> {
        if src_bytes.len() % DDR5_KV_BLOCK_BYTES != 0 {
            return Err("DDR5 KV import byte length not a multiple of 8192".into());
        }
        let n_blocks = src_bytes.len() / DDR5_KV_BLOCK_BYTES;
        if layer >= self.cfg.n_layers
            || block_start
                .checked_add(n_blocks)
                .is_none_or(|end| end > self.cfg.max_blocks_per_layer)
        {
            return Err("DDR5 KV import block range out of bounds".into());
        }
        if n_blocks > 0 {
            let rc = unsafe {
                m3tis_ddr5_kv_import_blocks(
                    self.handle,
                    layer as i32,
                    block_start as i32,
                    n_blocks as i32,
                    src_bytes.as_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("m3tis_ddr5_kv_import_blocks failed (rc={rc})").into());
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> Ddr5KvStats {
        let mut s = Ddr5KvStats {
            blocks_evicted: self.evicted_blocks,
            ..Ddr5KvStats::default()
        };
        unsafe {
            m3tis_ddr5_kv_get_stats(
                self.handle,
                &mut s.requests_served,
                &mut s.blocks_computed,
                &mut s.total_compute_ns,
                &mut s.prefills_gathered,
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7fffff;
        if exp == 0xff {
            return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = (mant | 0x800000) >> (1 - e + 13);
            return sign | (m as u16);
        }
        let m = (mant + 0x1000) >> 13;
        if m == 0x400 {
            return sign | (((e + 1) as u16) << 10);
        }
        sign | ((e as u16) << 10) | (m as u16)
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f800000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_f16(&mut self, scale: f32) -> u16 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            f32_to_f16(u * scale)
        }
    }

    /// Exact scalar FP32 reference for cold blocks in `[n_sink/4, cold_end/4)`.
    #[allow(clippy::too_many_arguments)]
    fn ref_cold_attention(
        q_f16: &[u16],
        packed_blocks: &[u16], // [n_blocks][2(K,V)][4 tok][2 kv][256]
        blocks: &[i32],
        rows: usize,
        nh_q: usize,
        pos: usize,
        cold_end: usize,
        n_sink: usize,
        top_k: usize,
    ) -> (Vec<f32>, Vec<[f32; 2]>) {
        let g = nh_q / 2;
        let cold_lo = (n_sink / 4) as i32;
        let cold_hi = (cold_end / 4) as i32;
        let mut out_o = vec![0.0f32; rows * nh_q * 256];
        let mut out_ml = vec![[-1e30f32, 0.0f32]; rows * nh_q];
        for r in 0..rows {
            let length = pos + r + 1;
            let mut row_blks = Vec::new();
            if length / 4 <= 512 {
                let lim = cold_hi.min((length / 4) as i32);
                for b in cold_lo..lim {
                    row_blks.push(b);
                }
            } else {
                for &b in &blocks[r * top_k..(r + 1) * top_k] {
                    if b >= cold_lo && b < cold_hi {
                        row_blks.push(b);
                    }
                }
            }
            if row_blks.is_empty() {
                continue;
            }
            for h in 0..nh_q {
                let kv = h / g;
                let q_off = (r * nh_q + h) * 256;
                let mut qf = [0.0f32; 256];
                for d in 0..256 {
                    qf[d] = f16_to_f32(q_f16[q_off + d]) * (1.0 / 16.0);
                }
                let mut m = -1e30f32;
                let mut scores = Vec::with_capacity(row_blks.len() * 4);
                for &b in &row_blks {
                    let bbase = (b as usize) * 4096;
                    for t in 0..4 {
                        let kbase = bbase + (t * 2 + kv) * 256;
                        let mut dot = 0.0f32;
                        for d in 0..256 {
                            dot += qf[d] * f16_to_f32(packed_blocks[kbase + d]);
                        }
                        if dot > m {
                            m = dot;
                        }
                        scores.push(dot);
                    }
                }
                let mut l = 0.0f32;
                let mut acc = [0.0f32; 256];
                for (bi, &b) in row_blks.iter().enumerate() {
                    let bbase = (b as usize) * 4096 + 2048;
                    for t in 0..4 {
                        let w = (scores[bi * 4 + t] - m).exp();
                        l += w;
                        let vbase = bbase + (t * 2 + kv) * 256;
                        for d in 0..256 {
                            acc[d] += w * f16_to_f32(packed_blocks[vbase + d]);
                        }
                    }
                }
                out_ml[r * nh_q + h] = [m, l];
                out_o[q_off..q_off + 256].copy_from_slice(&acc);
            }
        }
        (out_o, out_ml)
    }

    #[test]
    fn cpu_avx2_ddr5_parity_h16_and_h24_m1_m4_m8_and_edge_cases() {
        assert_eq!(unsafe { m3tis_ddr5_kv_doorbell_bytes() }, DDR5_KV_DOORBELL_BYTES);

        let n_layers = 2;
        let n_blocks = 700;
        let mut rng = Lcg(0xCAFE_BABE_1234_5678);
        let mut packed = vec![0u16; n_blocks * 4096];
        for v in &mut packed {
            *v = rng.next_f16(0.5);
        }

        // Test both multi-threaded (default) and single-threaded (`nt = 1`) pools!
        for &nt in &[0i32, 1i32] {
            let handle = unsafe {
                m3tis_ddr5_kv_create(n_layers, n_blocks as i32, nt, std::ptr::null_mut(), std::ptr::null_mut())
            };
            assert!(!handle.is_null());

            // Ingest packed blocks into layer 1
            let rc = unsafe {
                m3tis_ddr5_kv_ingest_packed_blocks(handle, 1, 0, packed.as_ptr(), n_blocks as i32)
            };
            assert_eq!(rc, 0);

            // Check gather_paged_slab bitwise roundtrip on a shuffled subset of 64 blocks
            let subset: Vec<i32> = (0..64).map(|i| ((i * 37 + 11) % n_blocks) as i32).collect();
            let mut gathered = vec![0u16; subset.len() * 4096];
            let rc = unsafe {
                m3tis_ddr5_kv_gather_paged_slab(
                    handle, 1, subset.as_ptr(), subset.len() as i32, gathered.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            for (slot, &blk) in subset.iter().enumerate() {
                let b = blk as usize;
                assert_eq!(
                    &gathered[slot * 4096..(slot + 1) * 4096],
                    &packed[b * 4096..(b + 1) * 4096],
                    "gather_paged_slab mismatch at slot={slot}, blk={blk}"
                );
            }

            // Check export / import roundtrip into layer 0
            let mut exported = vec![0u8; 32 * DDR5_KV_BLOCK_BYTES];
            assert_eq!(
                unsafe { m3tis_ddr5_kv_export_blocks(handle, 1, 16, 32, exported.as_mut_ptr()) },
                0
            );
            assert_eq!(
                unsafe { m3tis_ddr5_kv_import_blocks(handle, 0, 16, 32, exported.as_ptr()) },
                0
            );
            let mut reexported = vec![0u8; 32 * DDR5_KV_BLOCK_BYTES];
            assert_eq!(
                unsafe { m3tis_ddr5_kv_export_blocks(handle, 0, 16, 32, reexported.as_mut_ptr()) },
                0
            );
            assert_eq!(exported, reexported);

            // Verify exact attention parity across NH_Q in {16, 24} and M in {1, 4, 8}
            for &nh_q in &[16usize, 24usize] {
                for &rows in &[1usize, 4usize, 8usize] {
                    let mut q_f16 = vec![0u16; rows * nh_q * 256];
                    for q in &mut q_f16 {
                        *q = rng.next_f16(1.0);
                    }
                    // Mix of sinks (<16), cold [16..600), and hot [600..700), plus 85% overlap across rows
                    let mut blocks = vec![0i32; rows * 512];
                    for k in 0..512 {
                        blocks[k] = ((k * 13 + 3) % n_blocks) as i32;
                    }
                    for r in 1..rows {
                        for k in 0..440 {
                            blocks[r * 512 + k] = blocks[k];
                        }
                        for k in 440..512 {
                            blocks[r * 512 + k] = (rng.next_u32() as usize % n_blocks) as i32;
                        }
                    }

                    let pos = 2700usize; // sparse (length/4 > 512)
                    let n_sink = 64usize; // block 16
                    let cold_end = 2400usize; // block 600
                    let (ref_o, ref_ml) = ref_cold_attention(
                        &q_f16, &packed, &blocks, rows, nh_q, pos, cold_end, n_sink, 512,
                    );
                    let mut out_o = vec![0.0f32; rows * nh_q * 256];
                    let mut out_ml = vec![0.0f32; rows * nh_q * 2];
                    let mut used = 0i32;
                    let rc = unsafe {
                        m3tis_ddr5_kv_eval_sync(
                            handle, 1, q_f16.as_ptr(), blocks.as_ptr(),
                            rows as i32, nh_q as i32, pos as i32, cold_end as i32, n_sink as i32,
                            512, out_o.as_mut_ptr(), out_ml.as_mut_ptr(), &mut used,
                        )
                    };
                    assert_eq!(rc, 0);
                    assert!(used > 0);

                    let mut max_o_err = 0.0f32;
                    let mut max_lse_err = 0.0f32;
                    for r in 0..rows {
                        for h in 0..nh_q {
                            let idx = r * nh_q + h;
                            let m_got = out_ml[idx * 2];
                            let l_got = out_ml[idx * 2 + 1];
                            let [m_ref, l_ref] = ref_ml[idx];
                            let lse_got = m_got + l_got.ln();
                            let lse_ref = m_ref + l_ref.ln();
                            max_lse_err = max_lse_err.max((lse_got - lse_ref).abs());
                            for d in 0..256 {
                                let o_got = out_o[idx * 256 + d] / l_got;
                                let o_ref = ref_o[idx * 256 + d] / l_ref;
                                max_o_err = max_o_err.max((o_got - o_ref).abs());
                            }
                        }
                    }
                    assert!(
                        max_o_err < 1e-5 && max_lse_err < 1e-4,
                        "nt={nt} nh_q={nh_q} rows={rows}: max_o_err={max_o_err}, max_lse_err={max_lse_err}"
                    );
                }

                // Dense mode with cold blocks (`pos = 800`, `cold_end = 512`, `n_sink = 64`)
                let rows = 4usize;
                let mut q_f16 = vec![0u16; rows * nh_q * 256];
                for q in &mut q_f16 {
                    *q = rng.next_f16(0.8);
                }
                let (ref_o, ref_ml) = ref_cold_attention(
                    &q_f16, &packed, &[], rows, nh_q, 800, 512, 64, 0,
                );
                let mut out_o = vec![0.0f32; rows * nh_q * 256];
                let mut out_ml = vec![0.0f32; rows * nh_q * 2];
                let mut used = 0i32;
                let rc = unsafe {
                    m3tis_ddr5_kv_eval_sync(
                        handle, 1, q_f16.as_ptr(), std::ptr::null(),
                        rows as i32, nh_q as i32, 800, 512, 64, 0,
                        out_o.as_mut_ptr(), out_ml.as_mut_ptr(), &mut used,
                    )
                };
                assert_eq!(rc, 0);
                assert_eq!(used, (512 - 64) / 4);
                for idx in 0..rows * nh_q {
                    let l_got = out_ml[idx * 2 + 1];
                    let l_ref = ref_ml[idx][1];
                    for d in 0..256 {
                        let diff = (out_o[idx * 256 + d] / l_got - ref_o[idx * 256 + d] / l_ref).abs();
                        assert!(diff < 1e-5, "dense mismatch nh_q={nh_q} idx={idx} d={d} diff={diff}");
                    }
                }

                // Empty cold (`cold_end == n_sink`) must return l=0, m=-1e30
                let rc = unsafe {
                    m3tis_ddr5_kv_eval_sync(
                        handle, 1, q_f16.as_ptr(), std::ptr::null(),
                        rows as i32, nh_q as i32, 800, 64, 64, 0,
                        out_o.as_mut_ptr(), out_ml.as_mut_ptr(), &mut used,
                    )
                };
                assert_eq!(rc, 0);
                assert_eq!(used, 0);
                for idx in 0..rows * nh_q {
                    assert_eq!(out_ml[idx * 2 + 1], 0.0f32);
                }
            }

            // Invalid bounds rejection (cold_end past max_blocks_per_layer)
            let q_dummy = vec![0u16; 16 * 256];
            let mut out_o = vec![0.0f32; 16 * 256];
            let mut out_ml = vec![0.0f32; 16 * 2];
            let rc = unsafe {
                m3tis_ddr5_kv_eval_sync(
                    handle, 1, q_dummy.as_ptr(), std::ptr::null(),
                    1, 16, 4000, ((n_blocks + 1) * 4) as i32, 64, 0,
                    out_o.as_mut_ptr(), out_ml.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            assert!(rc < 0, "out-of-range cold_end must be rejected");

            unsafe { m3tis_ddr5_kv_destroy(handle) };
        }
    }

    #[test]
    fn gpu_split_ddr5_decode_prefill_graph_and_fault_parity() {
        use m3tis_cuda::qwen35_ops::Qwen35Ops;
        use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer};

        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let tkv_kernels = TieredKvKernels::load(&ctx).unwrap();

        // Test BOTH Qwen4-35B-A3B (`nh_q = 16`) and Qwen3.8-Flash-Next (`nh_q = 24`)!
        for &nh_q in &[16usize, 24usize] {
            let ops = Qwen35Ops::load_fp16_attention_heads(&ctx, nh_q).unwrap();
            let n_sink = 64usize;
            let hot_window = 512usize;
            let flush_block = 256usize;
            let max_ctx = 3072usize;
            let max_blocks = max_ctx / 4;

            let cfg = TieredKvConfig {
                hot_dtype: m3tis_cuda::tiered_kv::KvHotDtype::Fp16,
                cold_fmt: ColdKvFormat::CpuDdr5,
                n_sink,
                hot_window,
                flush_block,
            };
            let mut layer_kv = TieredKvLayer::alloc_paged(&ctx, cfg, max_ctx, 2, 256, 64).unwrap();
            let mut pool = Ddr5KvPool::new(
                &ctx,
                Ddr5KvPoolConfig {
                    n_layers: 2,
                    max_blocks_per_layer: max_blocks,
                    requested_threads: 0,
                },
            )
            .unwrap();

            // Fill full ground-truth VRAM FP16 K/V for `total_tok = 2800` tokens (`700` blocks)
            let total_tok = 2800usize;
            let mut rng = Lcg(0xDEAD_BEEF_0000_0000 + nh_q as u64);
            let mut h_k_full = vec![0u16; total_tok * 2 * 256];
            let mut h_v_full = vec![0u16; total_tok * 2 * 256];
            for x in &mut h_k_full {
                *x = rng.next_f16(0.6);
            }
            for x in &mut h_v_full {
                *x = rng.next_f16(0.6);
            }
            let d_k_full = ctx.alloc_device(h_k_full.len() * 2).unwrap();
            let d_v_full = ctx.alloc_device(h_v_full.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_k_full.ptr(), h_k_full.as_ptr().cast(), d_k_full.len()).unwrap();
                stream.htod_async(d_v_full.ptr(), h_v_full.as_ptr().cast(), d_v_full.len()).unwrap();
            }

            // Stream tokens in 64-token chunks into `layer_kv` hot ring, triggering real evictions
            // into `Ddr5KvPool` layer 1 (with circular hot-ring wraparound!).
            let row_bytes = 2 * 256 * 2;
            for start in (0..total_tok).step_by(64) {
                let n = (total_tok - start).min(64);
                for i in 0..n {
                    let pos = start + i;
                    let slot = pos % layer_kv.hot_cap;
                    unsafe {
                        stream
                            .htod_async(
                                layer_kv.hot_k_ptr() + (slot * row_bytes) as u64,
                                h_k_full.as_ptr().add(pos * 2 * 256).cast(),
                                row_bytes,
                            )
                            .unwrap();
                        stream
                            .htod_async(
                                layer_kv.hot_v_ptr() + (slot * row_bytes) as u64,
                                h_v_full.as_ptr().add(pos * 2 * 256).cast(),
                                row_bytes,
                            )
                            .unwrap();
                    }
                }
                layer_kv.on_kv_written(&tkv_kernels, &stream, start, n).unwrap();
                if let Some((ev_start, ev_cnt, ev_end)) = layer_kv.pending_evict_range(start + n) {
                    pool.evict_from_hot_ring(
                        &stream,
                        1,
                        layer_kv.hot_k_ptr(),
                        layer_kv.hot_v_ptr(),
                        layer_kv.hot_cap,
                        ev_start,
                        ev_cnt / 4,
                    )
                    .unwrap();
                    layer_kv.advance_cold_end(ev_end);
                }
            }
            stream.synchronize().unwrap();
            assert!(layer_kv.cold_end() > n_sink, "expected eviction to populate DDR5 cold tier");

            // 1) Test decode & verify (`rows = 1, 4, 8`) with poisoned NaN scratch buffer,
            //    comparing GPU+CPU `q4_flash_decode_ddr5` vs full-VRAM `q4_flash_decode`!
            for &rows in &[1usize, 4usize, 8usize] {
                let pos = total_tok - rows;
                let mut h_q = vec![0u16; rows * nh_q * 256];
                let mut h_gate = vec![0u16; rows * nh_q * 512];
                for x in &mut h_q {
                    *x = rng.next_f16(0.9);
                }
                for x in &mut h_gate {
                    *x = rng.next_f16(0.7);
                }
                // Build distinct block selection mixing sinks (<16), cold [16..cold_end/4), and hot [cold_end/4..pos/4)
                let n_avail_blks = pos / 4;
                let mut h_blocks = vec![0i32; rows * 512];
                for r in 0..rows {
                    let mut chosen = Vec::with_capacity(512);
                    // Force a mix: 4 sink blocks, 450 cold blocks, 58 hot blocks (or all-cold for r==3!)
                    if r == 3 {
                        for k in 0..512 {
                            let c_lo = n_sink / 4;
                            let c_hi = layer_kv.cold_end() / 4;
                            chosen.push((c_lo + (k % (c_hi - c_lo))) as i32);
                        }
                    } else {
                        for k in 0..512 {
                            chosen.push(((k * 7 + r * 11) % n_avail_blks) as i32);
                        }
                    }
                    h_blocks[r * 512..(r + 1) * 512].copy_from_slice(&chosen);
                }

                let d_q = ctx.alloc_device(h_q.len() * 2).unwrap();
                let d_gate = ctx.alloc_device(h_gate.len() * 2).unwrap();
                let d_blocks = ctx.alloc_device(h_blocks.len() * 4).unwrap();
                let d_out_ref = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
                let d_out_ddr5 = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
                let scratch_bytes = ops.q4_flash_scratch_bytes_for(rows);
                let d_scratch = ctx.alloc_device(scratch_bytes).unwrap();
                // Poison scratch with 0x7FC0_0000 (quiet NaN!) to prove NaN-safety on skipped all-cold splits!
                stream.memset_d32_async(d_scratch.ptr(), 0x7FC0_0000, scratch_bytes / 4).unwrap();

                let mut h_ctrl = ctx.alloc_pinned(16).unwrap();
                unsafe {
                    let cp = h_ctrl.as_mut_ptr().cast::<i32>();
                    *cp.add(0) = pos as i32;
                    *cp.add(1) = 0;
                    *cp.add(2) = layer_kv.cold_end() as i32;
                    *cp.add(3) = n_sink as i32;
                }
                let d_ctrl = ctx.alloc_device(16).unwrap();

                unsafe {
                    stream.htod_async(d_q.ptr(), h_q.as_ptr().cast(), d_q.len()).unwrap();
                    stream.htod_async(d_gate.ptr(), h_gate.as_ptr().cast(), d_gate.len()).unwrap();
                    stream.htod_async(d_blocks.ptr(), h_blocks.as_ptr().cast(), d_blocks.len()).unwrap();
                    stream.htod_async(d_ctrl.ptr(), h_ctrl.as_ptr(), 16).unwrap();
                }

                // Reference: full-VRAM FP16 flash decode
                ops.q4_flash_decode(
                    &stream, d_q.ptr(), d_gate.ptr(), d_k_full.ptr(), d_v_full.ptr(),
                    d_out_ref.ptr(), d_blocks.ptr(), d_scratch.ptr(),
                    rows, pos, total_tok, 0,
                )
                .unwrap();

                // Re-poison scratch with NaN before DDR5 decode!
                stream.memset_d32_async(d_scratch.ptr(), 0x7FC0_0000, scratch_bytes / 4).unwrap();

                // Test inside a REAL captured CUDA Driver Graph (replayed twice!)
                stream.begin_capture_relaxed().unwrap();
                ops.q4_flash_decode_ddr5(
                    &stream,
                    d_q.ptr(),
                    d_gate.ptr(),
                    layer_kv.ddr5_hotsink_view(),
                    d_out_ddr5.ptr(),
                    d_blocks.ptr(),
                    d_scratch.ptr(),
                    pool.doorbell_layer_dev_ptr(1),
                    pool.fault_dev_ptr(),
                    DDR5_KV_GRANT_TIMEOUT_NS,
                    rows,
                    pos,
                    d_ctrl.ptr(),
                )
                .unwrap();
                let graph = stream.end_capture_instantiate().unwrap();

                for _replay in 0..2 {
                    let _guard = pool.prepare_graph_replay().unwrap();
                    graph.launch(&stream).unwrap();
                    stream.synchronize().unwrap();
                    pool.check_fault().unwrap();
                }

                let mut out_ref = vec![0u16; rows * nh_q * 256];
                let mut out_ddr5 = vec![0u16; rows * nh_q * 256];
                unsafe {
                    stream.dtoh_async(out_ref.as_mut_ptr().cast(), d_out_ref.ptr(), d_out_ref.len()).unwrap();
                    stream.dtoh_async(out_ddr5.as_mut_ptr().cast(), d_out_ddr5.ptr(), d_out_ddr5.len()).unwrap();
                }
                stream.synchronize().unwrap();

                let mut max_diff = 0.0f32;
                for (a, b) in out_ref.iter().zip(out_ddr5.iter()) {
                    let fa = f16_to_f32(*a);
                    let fb = f16_to_f32(*b);
                    assert!(fb.is_finite(), "NaN/Inf in DDR5 GPU+CPU output!");
                    max_diff = max_diff.max((fa - fb).abs());
                }
                assert!(
                    max_diff <= 2e-3,
                    "nh_q={nh_q} rows={rows}: max FP16 diff vs full-VRAM = {max_diff}"
                );
            }

            // 2) Test `run_prefill_staged` (`rows = 24`) parity vs full-VRAM `sparse_gqa`!
            let pf_rows = 24usize;
            let pf_pos = total_tok - pf_rows;
            let mut h_q = vec![0u16; pf_rows * nh_q * 256];
            let mut h_gate = vec![0u16; pf_rows * nh_q * 512];
            for x in &mut h_q {
                *x = rng.next_f16(0.8);
            }
            for x in &mut h_gate {
                *x = rng.next_f16(0.6);
            }
            let n_avail_blks = pf_pos / 4;
            let mut h_blocks = vec![0i32; pf_rows * 512];
            for r in 0..pf_rows {
                for k in 0..512 {
                    h_blocks[r * 512 + k] = ((k * 5 + r * 17) % n_avail_blks) as i32;
                }
            }
            let d_q = ctx.alloc_device(h_q.len() * 2).unwrap();
            let d_gate = ctx.alloc_device(h_gate.len() * 2).unwrap();
            let d_blocks = ctx.alloc_device(h_blocks.len() * 4).unwrap();
            let d_out_ref = ctx.alloc_device(pf_rows * nh_q * 256 * 2).unwrap();
            let d_out_pf = ctx.alloc_device(pf_rows * nh_q * 256 * 2).unwrap();
            unsafe {
                stream.htod_async(d_q.ptr(), h_q.as_ptr().cast(), d_q.len()).unwrap();
                stream.htod_async(d_gate.ptr(), h_gate.as_ptr().cast(), d_gate.len()).unwrap();
                stream.htod_async(d_blocks.ptr(), h_blocks.as_ptr().cast(), d_blocks.len()).unwrap();
            }
            ops.sparse_gqa(
                &stream, d_q.ptr(), d_gate.ptr(), d_k_full.ptr(), d_v_full.ptr(),
                d_out_ref.ptr(), d_blocks.ptr(), pf_rows, pf_pos, total_tok,
            )
            .unwrap();

            let (sink_k, sink_v) = layer_kv.sink_ptrs();
            let q_dim = nh_q * 256;
            let qg_dim = nh_q * 512;
            pool.run_prefill_staged(
                &stream, 1,
                layer_kv.hot_k_ptr(), layer_kv.hot_v_ptr(), sink_k, sink_v,
                layer_kv.hot_cap, n_sink, layer_kv.cold_end(),
                d_blocks.ptr(), pf_rows, pf_pos,
                |r0, r1, view| {
                    let cnt = r1 - r0;
                    ops.sparse_gqa_paged(
                        &stream,
                        d_q.ptr() + (r0 * q_dim * 2) as u64,
                        d_gate.ptr() + (r0 * qg_dim * 2) as u64,
                        view,
                        d_out_pf.ptr() + (r0 * q_dim * 2) as u64,
                        d_blocks.ptr() + (r0 * 512 * 4) as u64,
                        cnt,
                        pf_pos + r0,
                        0,
                    )?;
                    Ok(())
                },
            )
            .unwrap();
            let mut out_ref = vec![0u16; pf_rows * q_dim];
            let mut out_pf = vec![0u16; pf_rows * q_dim];
            unsafe {
                stream.dtoh_async(out_ref.as_mut_ptr().cast(), d_out_ref.ptr(), d_out_ref.len()).unwrap();
                stream.dtoh_async(out_pf.as_mut_ptr().cast(), d_out_pf.ptr(), d_out_pf.len()).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(out_ref, out_pf, "nh_q={nh_q}: staged prefill must be bit-exact with full-VRAM sparse_gqa");

            // 3) Verify fault detection + `recover_from_fault` on out-of-range cold_end!
            let mut bad_view = layer_kv.ddr5_hotsink_view();
            bad_view.cold_end = ((max_blocks + 4) * 4) as i32; // exceeds max_blocks_per_layer
            let d_scratch = ctx.alloc_device(ops.q4_flash_scratch_bytes_for(1)).unwrap();
            let _guard = pool.prepare_graph_replay().unwrap();
            ops.q4_flash_decode_ddr5(
                &stream, d_q.ptr(), d_gate.ptr(), bad_view, d_out_pf.ptr(),
                d_blocks.ptr(), d_scratch.ptr(),
                pool.doorbell_layer_dev_ptr(1), pool.fault_dev_ptr(),
                DDR5_KV_GRANT_TIMEOUT_NS, 1, pf_pos, 0,
            )
            .unwrap();
            stream.synchronize().unwrap();
            drop(_guard);
            assert!(pool.check_fault().is_err(), "out-of-range cold_end must latch GPU fault");
            pool.recover_from_fault(&stream).unwrap();
            pool.check_fault().unwrap();
        }
    }

    /// Regression test for R1-1 (idle dispatcher `park_workers()` racing `run_parallel_locked`
    /// during multi-subtile prefill), R1-3 (same-row duplicate block dedup), R1-5 (error-path sync),
    /// dense-with-cold prefill (`blocks_dev == 0`), and mixed dense+sparse decode across `DENSE_LIMIT`.
    #[test]
    fn gpu_prefill_multi_subtile_idle_dispatcher_dedup_and_dense_boundary() {
        use m3tis_cuda::qwen35_ops::Qwen35Ops;
        use m3tis_cuda::tiered_kv::{ColdKvFormat, KvHotDtype, TieredKvConfig, TieredKvKernels, TieredKvLayer};

        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let tkv_kernels = TieredKvKernels::load(&ctx).unwrap();
        let ops = Qwen35Ops::load_fp16_attention_heads(&ctx, 16).unwrap();

        let n_sink = 64usize;
        let hot_window = 512usize;
        let flush_block = 256usize;
        let total_tok = 12800usize; // 3200 blocks -> >2800 cold blocks so multi-subtile (>2048) triggers!
        let max_ctx = total_tok + 128;
        let max_blocks = max_ctx / 4;

        let cfg = TieredKvConfig {
            hot_dtype: KvHotDtype::Fp16,
            cold_fmt: ColdKvFormat::CpuDdr5,
            n_sink,
            hot_window,
            flush_block,
        };
        let mut layer_kv = TieredKvLayer::alloc_paged(&ctx, cfg, max_ctx, 2, 256, 64).unwrap();
        let mut pool = Ddr5KvPool::new(
            &ctx,
            Ddr5KvPoolConfig {
                n_layers: 2,
                max_blocks_per_layer: max_blocks,
                requested_threads: 0,
            },
        )
        .unwrap();

        let mut rng = Lcg(0x1357_9BDF_2468_ACE0);
        let mut h_k_full = vec![0u16; total_tok * 2 * 256];
        let mut h_v_full = vec![0u16; total_tok * 2 * 256];
        for x in &mut h_k_full {
            *x = rng.next_f16(0.5);
        }
        for x in &mut h_v_full {
            *x = rng.next_f16(0.5);
        }
        let d_k_full = ctx.alloc_device(h_k_full.len() * 2).unwrap();
        let d_v_full = ctx.alloc_device(h_v_full.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_k_full.ptr(), h_k_full.as_ptr().cast(), d_k_full.len()).unwrap();
            stream.htod_async(d_v_full.ptr(), h_v_full.as_ptr().cast(), d_v_full.len()).unwrap();
        }

        let row_bytes = 2 * 256 * 2;
        for start in (0..total_tok).step_by(64) {
            let n = (total_tok - start).min(64);
            for i in 0..n {
                let pos = start + i;
                let slot = pos % layer_kv.hot_cap;
                unsafe {
                    stream
                        .htod_async(
                            layer_kv.hot_k_ptr() + (slot * row_bytes) as u64,
                            h_k_full.as_ptr().add(pos * 2 * 256).cast(),
                            row_bytes,
                        )
                        .unwrap();
                    stream
                        .htod_async(
                            layer_kv.hot_v_ptr() + (slot * row_bytes) as u64,
                            h_v_full.as_ptr().add(pos * 2 * 256).cast(),
                            row_bytes,
                        )
                        .unwrap();
                }
            }
            layer_kv.on_kv_written(&tkv_kernels, &stream, start, n).unwrap();
            if let Some((ev_start, ev_cnt, ev_end)) = layer_kv.pending_evict_range(start + n) {
                pool.evict_from_hot_ring(
                    &stream,
                    0,
                    layer_kv.hot_k_ptr(),
                    layer_kv.hot_v_ptr(),
                    layer_kv.hot_cap,
                    ev_start,
                    ev_cnt / 4,
                )
                .unwrap();
                layer_kv.advance_cold_end(ev_end);
            }
        }
        stream.synchronize().unwrap();
        let cold_lo = n_sink / 4;
        let cold_hi = layer_kv.cold_end() / 4;
        assert!(cold_hi - cold_lo > DDR5_KV_PREFILL_STAGE_SLOTS + 512);

        // Wait past IDLE_GRACE_NS (50 ms) so the attached dispatcher enters its 1-ms idle park loop!
        std::thread::sleep(std::time::Duration::from_millis(80));

        // 1) Multi-subtile sparse prefill (64 rows spanning ~2,800 unique cold blocks, with intentional
        //    same-row duplicates to prove R1-3 `-2` dedup doesn't double-count slots!)
        let rows = 64usize;
        let pf_pos = total_tok - rows;
        let q_dim = 16 * 256;
        let qg_dim = 16 * 512;
        let mut h_q = vec![0u16; rows * q_dim];
        let mut h_gate = vec![0u16; rows * qg_dim];
        for x in &mut h_q {
            *x = rng.next_f16(0.7);
        }
        for x in &mut h_gate {
            *x = rng.next_f16(0.6);
        }
        let mut h_blocks = vec![0i32; rows * 512];
        let n_cold = cold_hi - cold_lo;
        for r in 0..rows {
            // Walk across all >2,800 cold blocks across rows, and repeat block `k=0` at `k=1..=3`
            // within each row to exercise same-row dedup (`table[bu] == -1`).
            let base = (r * 44) % n_cold;
            for k in 0..512 {
                let kk = if k < 4 { 0 } else { k };
                h_blocks[r * 512 + k] = (cold_lo + ((base + kk) % n_cold)) as i32;
            }
        }
        let d_q = ctx.alloc_device(h_q.len() * 2).unwrap();
        let d_gate = ctx.alloc_device(h_gate.len() * 2).unwrap();
        let d_blocks = ctx.alloc_device(h_blocks.len() * 4).unwrap();
        let d_out_ref = ctx.alloc_device(rows * q_dim * 2).unwrap();
        let d_out_pf = ctx.alloc_device(rows * q_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_q.ptr(), h_q.as_ptr().cast(), d_q.len()).unwrap();
            stream.htod_async(d_gate.ptr(), h_gate.as_ptr().cast(), d_gate.len()).unwrap();
            stream.htod_async(d_blocks.ptr(), h_blocks.as_ptr().cast(), d_blocks.len()).unwrap();
        }
        ops.sparse_gqa(
            &stream, d_q.ptr(), d_gate.ptr(), d_k_full.ptr(), d_v_full.ptr(),
            d_out_ref.ptr(), d_blocks.ptr(), rows, pf_pos, total_tok,
        )
        .unwrap();

        let (sink_k, sink_v) = layer_kv.sink_ptrs();
        for iter in 0..4 {
            let mut subtiles = 0usize;
            let mut expected_gathered = 0usize;
            let pre_gathered = pool.stats().prefills_gathered;
            pool.run_prefill_staged(
                &stream, 0,
                layer_kv.hot_k_ptr(), layer_kv.hot_v_ptr(), sink_k, sink_v,
                layer_kv.hot_cap, n_sink, layer_kv.cold_end(),
                d_blocks.ptr(), rows, pf_pos,
                |r0, r1, view| {
                    subtiles += 1;
                    let mut uniq_set = std::collections::HashSet::new();
                    for r in r0..r1 {
                        for &blk in &h_blocks[r * 512..(r + 1) * 512] {
                            if blk >= cold_lo as i32 && blk < cold_hi as i32 {
                                uniq_set.insert(blk);
                            }
                        }
                    }
                    expected_gathered += uniq_set.len();
                    ops.sparse_gqa_paged(
                        &stream,
                        d_q.ptr() + (r0 * q_dim * 2) as u64,
                        d_gate.ptr() + (r0 * qg_dim * 2) as u64,
                        view,
                        d_out_pf.ptr() + (r0 * q_dim * 2) as u64,
                        d_blocks.ptr() + (r0 * 512 * 4) as u64,
                        r1 - r0,
                        pf_pos + r0,
                        0,
                    )?;
                    Ok(())
                },
            )
            .unwrap();
            assert!(subtiles >= 2, "iter {iter}: expected >=2 subtiles, got {subtiles}");
            let gathered_this = (pool.stats().prefills_gathered - pre_gathered) as usize;
            // Exact deduplicated block count catches any regression of the `table[bu] == -1` dedup
            // (reverting to `< 0` adds +3 duplicate slab slots on the first row of each subtile).
            assert_eq!(
                gathered_this, expected_gathered,
                "iter {iter}: gathered {gathered_this} != exact deduplicated count {expected_gathered}"
            );
            if iter == 0 {
                let mut out_ref = vec![0u16; rows * q_dim];
                let mut out_pf = vec![0u16; rows * q_dim];
                unsafe {
                    stream.dtoh_async(out_ref.as_mut_ptr().cast(), d_out_ref.ptr(), d_out_ref.len()).unwrap();
                    stream.dtoh_async(out_pf.as_mut_ptr().cast(), d_out_pf.ptr(), d_out_pf.len()).unwrap();
                }
                stream.synchronize().unwrap();
                assert_eq!(out_ref, out_pf, "multi-subtile staged prefill must match sparse_gqa bit-for-bit");
            }
            // Also verify error path resets host table cleanly without racing HtoD (R1-5).
            if iter == 1 {
                let err = pool
                    .run_prefill_staged(
                        &stream, 0,
                        layer_kv.hot_k_ptr(), layer_kv.hot_v_ptr(), sink_k, sink_v,
                        layer_kv.hot_cap, n_sink, layer_kv.cold_end(),
                        d_blocks.ptr(), rows, pf_pos,
                        |_r0, _r1, _view| Err("simulated subtile error".into()),
                    )
                    .unwrap_err();
                assert!(err.to_string().contains("simulated subtile error"));
            }
        }

        // 2) Dense-with-cold prefill (`blocks_dev == 0`, `pos = 1000`, `cold_end = 512`)
        let d_rows = 16usize;
        let d_pos = 1000usize;
        let d_cold_end = 512usize;
        // Write hot tokens [512..1016) into `layer_kv` hot ring for dense check
        for pos in d_cold_end..(d_pos + d_rows) {
            let slot = pos % layer_kv.hot_cap;
            unsafe {
                stream
                    .htod_async(
                        layer_kv.hot_k_ptr() + (slot * row_bytes) as u64,
                        h_k_full.as_ptr().add(pos * 2 * 256).cast(),
                        row_bytes,
                    )
                    .unwrap();
                stream
                    .htod_async(
                        layer_kv.hot_v_ptr() + (slot * row_bytes) as u64,
                        h_v_full.as_ptr().add(pos * 2 * 256).cast(),
                        row_bytes,
                    )
                    .unwrap();
            }
        }
        ops.sparse_gqa(
            &stream, d_q.ptr(), d_gate.ptr(), d_k_full.ptr(), d_v_full.ptr(),
            d_out_ref.ptr(), 0, d_rows, d_pos, total_tok,
        )
        .unwrap();
        pool.run_prefill_staged(
            &stream, 0,
            layer_kv.hot_k_ptr(), layer_kv.hot_v_ptr(), sink_k, sink_v,
            layer_kv.hot_cap, n_sink, d_cold_end,
            0, d_rows, d_pos,
            |r0, r1, view| {
                ops.sparse_gqa_paged(
                    &stream,
                    d_q.ptr() + (r0 * q_dim * 2) as u64,
                    d_gate.ptr() + (r0 * qg_dim * 2) as u64,
                    view,
                    d_out_pf.ptr() + (r0 * q_dim * 2) as u64,
                    0,
                    r1 - r0,
                    d_pos + r0,
                    0,
                )?;
                Ok(())
            },
        )
        .unwrap();
        let mut out_ref = vec![0u16; d_rows * q_dim];
        let mut out_pf = vec![0u16; d_rows * q_dim];
        unsafe {
            stream.dtoh_async(out_ref.as_mut_ptr().cast(), d_out_ref.ptr(), out_ref.len() * 2).unwrap();
            stream.dtoh_async(out_pf.as_mut_ptr().cast(), d_out_pf.ptr(), out_pf.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(out_ref, out_pf, "dense-with-cold prefill must be bit-exact with sparse_gqa");

        // 3) Mixed dense+sparse decode across DENSE_LIMIT (pos = 2044, rows = 8 -> rows 0..6 dense, row 7 sparse)
        // Use m_cold_end = 1536 so all hot tokens [1536..2052) (516 <= hot_cap 896) fit without ring wraparound.
        let m_pos = 2044usize;
        let m_rows = 8usize;
        let m_cold_end = 1536usize;
        for pos in m_cold_end..(m_pos + m_rows) {
            let slot = pos % layer_kv.hot_cap;
            unsafe {
                stream
                    .htod_async(
                        layer_kv.hot_k_ptr() + (slot * row_bytes) as u64,
                        h_k_full.as_ptr().add(pos * 2 * 256).cast(),
                        row_bytes,
                    )
                    .unwrap();
                stream
                    .htod_async(
                        layer_kv.hot_v_ptr() + (slot * row_bytes) as u64,
                        h_v_full.as_ptr().add(pos * 2 * 256).cast(),
                        row_bytes,
                    )
                    .unwrap();
            }
        }
        let mut m_blocks = vec![0i32; m_rows * 512];
        for r in 0..m_rows {
            for k in 0..512 {
                m_blocks[r * 512 + k] = k as i32;
            }
        }
        let d_m_blocks = ctx.alloc_device(m_blocks.len() * 4).unwrap();
        let d_scratch = ctx.alloc_device(ops.q4_flash_scratch_bytes_for(m_rows)).unwrap();
        unsafe {
            stream.htod_async(d_m_blocks.ptr(), m_blocks.as_ptr().cast(), d_m_blocks.len()).unwrap();
        }
        ops.q4_flash_decode(
            &stream, d_q.ptr(), d_gate.ptr(), d_k_full.ptr(), d_v_full.ptr(),
            d_out_ref.ptr(), d_m_blocks.ptr(), d_scratch.ptr(),
            m_rows, m_pos, total_tok, 0,
        )
        .unwrap();
        let mut m_view = layer_kv.ddr5_hotsink_view();
        m_view.cold_end = m_cold_end as i32;
        let _guard = pool.prepare_graph_replay().unwrap();
        ops.q4_flash_decode_ddr5(
            &stream, d_q.ptr(), d_gate.ptr(), m_view, d_out_pf.ptr(),
            d_m_blocks.ptr(), d_scratch.ptr(),
            pool.doorbell_layer_dev_ptr(0), pool.fault_dev_ptr(),
            DDR5_KV_GRANT_TIMEOUT_NS, m_rows, m_pos, 0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        drop(_guard);
        pool.check_fault().unwrap();
        let mut m_ref = vec![0u16; m_rows * q_dim];
        let mut m_got = vec![0u16; m_rows * q_dim];
        unsafe {
            stream.dtoh_async(m_ref.as_mut_ptr().cast(), d_out_ref.ptr(), m_ref.len() * 2).unwrap();
            stream.dtoh_async(m_got.as_mut_ptr().cast(), d_out_pf.ptr(), m_got.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let mut max_diff = 0.0f32;
        for (a, b) in m_ref.iter().zip(m_got.iter()) {
            max_diff = max_diff.max((f16_to_f32(*a) - f16_to_f32(*b)).abs());
        }
        assert!(max_diff <= 2e-3, "mixed dense+sparse boundary diff={max_diff}");
    }
}
