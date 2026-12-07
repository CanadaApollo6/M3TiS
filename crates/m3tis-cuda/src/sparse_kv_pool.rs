//! Sparse FP16 KV block transfers and a two-stage CUDA graph doorbell.
//!
//! Supply a 4 KiB-aligned slab base for the 8192-byte Qwen4 slots. Issue
//! protects whole blocks, so place both boundaries of the live cold tier on
//! four-token boundaries, including when supplying them via graph control.
//! Allocate one mapped row per layer plus a control row (fault at word zero).
//! Before a replay, clear the status words and the shared fault after prior GPU
//! and service work has retired. Issue resets its grant and release-publishes
//! status (1 = hit, 2 = service required). A hit needs no CPU acknowledgement.
//! After an acquire of status 2, abort on overflow. Otherwise protect every
//! listed block before picking victims. The first miss_count IDs need loading,
//! followed by the resident hits through cold_touched. Record a CUDA event on
//! the service stream after scatter and table patch. When the event completes,
//! release-store grant 1. Use grant 2 to abort. Discard faulted output and
//! drain both streams before reuse.

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::sync::Arc;

pub const KV_DOORBELL_HEADER_WORDS: usize = 16;
pub const KV_DOORBELL_MAX_MISSES: usize = 4096;
pub const KV_DOORBELL_ROW_WORDS: usize = 5120;
pub const KV_WORD_STATUS: usize = 0;
pub const KV_WORD_GRANT: usize = 1;
pub const KV_WORD_MISS_COUNT: usize = 2;
pub const KV_WORD_COLD_TOUCHED: usize = 3;
pub const KV_WORD_OVERFLOW: usize = 4;
/// Eight 4-bit last-use row indices per word, in payload order.
pub const KV_WORD_LAST_ROWS_BASE: usize = 4112;
pub const KV_WORD_MISSES_BASE: usize = KV_DOORBELL_HEADER_WORDS;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PagedKvF16View {
    pub hot_k: CuDevicePtr,
    pub hot_v: CuDevicePtr,
    pub sink_k: CuDevicePtr,
    pub sink_v: CuDevicePtr,
    pub pool_slab: CuDevicePtr,
    /// Device address of this layer's first i32 entry.
    pub block_table: CuDevicePtr,
    pub hot_cap: i32,
    pub n_sink: i32,
    pub cold_end: i32,
    pub block_tokens: i32,
    pub pool_slots: i32,
    pub max_blocks: i32,
}

impl PagedKvF16View {
    pub(crate) fn validate(self) {
        assert_eq!(self.block_tokens, 4);
        assert!(self.hot_cap > 0 && self.pool_slots >= 0 && self.max_blocks >= 0);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KvTablePatch {
    pub layer: u32,
    pub block_id: u32,
    pub slot: i32,
}

const _: () = assert!(size_of::<PagedKvF16View>() == 72 && size_of::<KvTablePatch>() == 12);

pub struct SparseKvPoolKernels {
    _module: CudaModule,
    issue: CudaFunction,
    finish: CudaFunction,
    pack: CudaFunction,
    scatter: CudaFunction,
    patch: CudaFunction,
    collect: CudaFunction,
}

#[allow(clippy::too_many_arguments)]
impl SparseKvPoolKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(include_bytes!(concat!(env!("OUT_DIR"), "/sparse_kv_pool.cubin")))?;
        Ok(Self {
            issue: module.function("m3tis_kv_issue_misses")?,
            finish: module.function("m3tis_kv_finish_wait")?,
            pack: module.function("m3tis_kv_pack_f16_blocks")?,
            scatter: module.function("m3tis_kv_scatter_blocks")?,
            patch: module.function("m3tis_kv_patch_table")?,
            collect: module.function("m3tis_kv_collect_tail_union")?,
            _module: module,
        })
    }

    /// Publish this layer's working set without waiting for the host.
    pub fn issue_misses(
        &self,
        stream: &Stream,
        mut blocks: CuDevicePtr,
        mut block_table: CuDevicePtr,
        mut doorbell_row: CuDevicePtr,
        mut fault_ptr: CuDevicePtr,
        mut rows: i32,
        mut top_k_blocks: i32,
        mut block_tokens: i32,
        mut max_blocks: i32,
        mut pos: i32,
        mut n_sink: i32,
        mut cold_end: i32,
        mut control: CuDevicePtr,
        mut max_misses: i32,
    ) -> Result<()> {
        assert!((1..=8).contains(&rows) && (1..=512).contains(&top_k_blocks));
        assert!(block_tokens > 0 && max_blocks >= 0);
        assert!(control != 0 || (pos >= 0 && n_sink >= 0 && cold_end >= 0));
        assert!((0..=KV_DOORBELL_MAX_MISSES as i32).contains(&max_misses));
        let mut args = [
            (&raw mut blocks).cast(),
            (&raw mut block_table).cast(),
            (&raw mut doorbell_row).cast(),
            (&raw mut fault_ptr).cast(),
            (&raw mut rows).cast(),
            (&raw mut top_k_blocks).cast(),
            (&raw mut block_tokens).cast(),
            (&raw mut max_blocks).cast(),
            (&raw mut pos).cast(),
            (&raw mut n_sink).cast(),
            (&raw mut cold_end).cast(),
            (&raw mut control).cast(),
            (&raw mut max_misses).cast(),
        ];
        unsafe { self.issue.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn finish_wait(
        &self,
        stream: &Stream,
        mut doorbell_row: CuDevicePtr,
        mut fault_ptr: CuDevicePtr,
        mut timeout_ns: u64,
    ) -> Result<()> {
        let mut args =
            [(&raw mut doorbell_row).cast(), (&raw mut fault_ptr).cast(), (&raw mut timeout_ns).cast()];
        unsafe { self.finish.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut args) }
    }

    /// Pack 4096 bytes of K followed by 4096 bytes of V for each four-token block.
    pub fn pack_f16_blocks(
        &self,
        stream: &Stream,
        mut hot_k: CuDevicePtr,
        mut hot_v: CuDevicePtr,
        mut dst_blocks: CuDevicePtr,
        n_blocks: i32,
        mut pos0: i32,
        mut hot_cap: i32,
    ) -> Result<()> {
        assert!(n_blocks >= 0 && pos0 >= 0 && pos0 % 4 == 0 && hot_cap > 0);
        if n_blocks == 0 {
            return Ok(());
        }
        let mut args = [
            (&raw mut hot_k).cast(),
            (&raw mut hot_v).cast(),
            (&raw mut dst_blocks).cast(),
            (&raw mut pos0).cast(),
            (&raw mut hot_cap).cast(),
        ];
        unsafe { self.pack.launch((n_blocks as u32, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Each valid destination slot must be unique within the batch.
    pub fn scatter_blocks(
        &self,
        stream: &Stream,
        mut src_staging: CuDevicePtr,
        mut dst_slots: CuDevicePtr,
        mut pool_slab: CuDevicePtr,
        n_blocks: i32,
        mut block_bytes: i32,
        mut pool_slots: i32,
    ) -> Result<()> {
        assert!(n_blocks >= 0 && block_bytes > 0 && block_bytes % 16 == 0 && pool_slots >= 0);
        if n_blocks == 0 {
            return Ok(());
        }
        let mut args = [
            (&raw mut src_staging).cast(),
            (&raw mut dst_slots).cast(),
            (&raw mut pool_slab).cast(),
            (&raw mut block_bytes).cast(),
            (&raw mut pool_slots).cast(),
        ];
        unsafe { self.scatter.launch((n_blocks as u32, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Supply one final slot per (layer, block_id) in the batch. Use -1 to evict.
    pub fn patch_table(
        &self,
        stream: &Stream,
        mut patches: CuDevicePtr,
        mut n_patches: i32,
        mut block_table: CuDevicePtr,
        mut n_layers: i32,
        mut max_blocks: i32,
    ) -> Result<()> {
        assert!(n_patches >= 0 && n_layers >= 0 && max_blocks >= 0);
        if n_patches == 0 {
            return Ok(());
        }
        let mut args = [
            (&raw mut patches).cast(),
            (&raw mut n_patches).cast(),
            (&raw mut block_table).cast(),
            (&raw mut n_layers).cast(),
            (&raw mut max_blocks).cast(),
        ];
        unsafe {
            self.patch.launch(((n_patches as u32).div_ceil(128), 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    /// Accumulate one hit per cold block per tail row and its latest absolute sequence length.
    pub fn collect_tail_union(
        &self,
        stream: &Stream,
        mut blocks: CuDevicePtr,
        mut rows: i32,
        mut tail_start_row: i32,
        mut top_k_blocks: i32,
        mut block_tokens: i32,
        mut pos: i32,
        mut n_sink: i32,
        mut cold_end: i32,
        mut max_blocks: i32,
        mut out_hits: CuDevicePtr,
        mut out_last_row: CuDevicePtr,
    ) -> Result<()> {
        assert!((0..=rows).contains(&tail_start_row) && (1..=512).contains(&top_k_blocks));
        assert!(block_tokens > 0 && max_blocks >= 0 && pos >= 0 && n_sink >= 0 && cold_end >= 0);
        if tail_start_row == rows {
            return Ok(());
        }
        let mut args = [
            (&raw mut blocks).cast(),
            (&raw mut rows).cast(),
            (&raw mut tail_start_row).cast(),
            (&raw mut top_k_blocks).cast(),
            (&raw mut block_tokens).cast(),
            (&raw mut pos).cast(),
            (&raw mut n_sink).cast(),
            (&raw mut cold_end).cast(),
            (&raw mut max_blocks).cast(),
            (&raw mut out_hits).cast(),
            (&raw mut out_last_row).cast(),
        ];
        unsafe {
            self.collect.launch(((rows - tail_start_row) as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceBuf, PinnedHostBuf, qwen35_ops::Qwen35Ops};
    use m3tis_format::exl3_ref::f16_to_f32;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    fn write<T: Copy>(stream: &Stream, buf: &DeviceBuf, data: &[T]) -> Result<()> {
        assert!(size_of_val(data) <= buf.len());
        unsafe {
            stream.htod_async(buf.ptr(), data.as_ptr().cast(), size_of_val(data))?;
        }
        stream.synchronize()
    }

    fn upload<T: Copy>(ctx: &Arc<CudaContext>, stream: &Stream, data: &[T]) -> Result<DeviceBuf> {
        let buf = ctx.alloc_device(size_of_val(data))?;
        write(stream, &buf, data)?;
        Ok(buf)
    }

    fn read<T: Copy + Default>(stream: &Stream, buf: &DeviceBuf) -> Result<Vec<T>> {
        assert_eq!(buf.len() % size_of::<T>(), 0);
        let mut data = vec![T::default(); buf.len() / size_of::<T>()];
        unsafe {
            stream.dtoh_async(data.as_mut_ptr().cast(), buf.ptr(), buf.len())?;
        }
        stream.synchronize()?;
        Ok(data)
    }

    fn halves(n: usize, mut seed: u32) -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as u16 & 0x83ff) | (0x3000 + ((seed >> 8) as u16 & 0x0c00))
            })
            .collect()
    }

    fn parity(label: &str, got: &[u16], expected: &[u16]) {
        assert_eq!(got.len(), expected.len());
        assert!(expected.iter().any(|&v| v & 0x7fff != 0));
        let max_abs = got
            .iter()
            .zip(expected)
            .map(|(&a, &b)| (f16_to_f32(a) - f16_to_f32(b)).abs())
            .fold(0.0f32, f32::max);
        eprintln!("{label} max_abs={max_abs:.1}");
        if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
            panic!("{label}: FP16 mismatch at {i}: {:#06x} vs {:#06x}", got[i], expected[i]);
        }
    }

    #[test]
    fn gpu_pack_scatter_patch_roundtrip() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let ops = SparseKvPoolKernels::load(&ctx)?;
        let k = halves(11 * 512, 11);
        let v = halves(11 * 512, 12);
        let dk = upload(&ctx, &s, &k)?;
        let dv = upload(&ctx, &s, &v)?;
        let packed = ctx.alloc_device(4 * 8192)?;
        ops.pack_f16_blocks(&s, dk.ptr(), dv.ptr(), packed.ptr(), 4, 8, 11)?;
        let mut expected = Vec::new();
        for blk in 0..4 {
            for plane in [&k, &v] {
                for i in 0..4 {
                    let a = (8 + blk * 4 + i) % 11 * 512;
                    expected.extend_from_slice(&plane[a..a + 512]);
                }
            }
        }
        assert_eq!(read::<u16>(&s, &packed)?, expected);
        let slots = upload(&ctx, &s, &[2i32, -1, 3, 0])?;
        for bytes in [4096, 8192] {
            let slab = upload(&ctx, &s, &vec![0xaaaa_u16; 3 * bytes / 2])?;
            ops.scatter_blocks(&s, packed.ptr(), slots.ptr(), slab.ptr(), 4, bytes as i32, 3)?;
            let data = read::<u16>(&s, &slab)?;
            let w = bytes / 2;
            assert_eq!(&data[..w], &expected[3 * w..4 * w]);
            assert!(data[w..2 * w].iter().all(|&x| x == 0xaaaa));
            assert_eq!(&data[2 * w..], &expected[..w]);
        }
        let table = upload(&ctx, &s, &[5i32; 8])?;
        let patches = [(1, 1, 2), (0, 3, -1), (2, 0, 20), (0, 4, 66)]
            .map(|(layer, block_id, slot)| KvTablePatch { layer, block_id, slot });
        let dp = upload(&ctx, &s, &patches)?;
        ops.patch_table(&s, dp.ptr(), 4, table.ptr(), 2, 4)?;
        assert_eq!(read::<i32>(&s, &table)?, [5, 5, 5, -1, 5, 2, 5, 5]);
        Ok(())
    }

    #[test]
    fn gpu_tail_union_counts_distinct_rows_and_latest_position() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let ops = SparseKvPoolKernels::load(&ctx)?;
        let picks = [
            [5, 5, 5, 5],
            [6, 6, 6, 6],
            [6, 6, 6, 6],
            [6, 6, 6, 6],
            [3, 3, 0, 4],
            [2, 4, -1, 8],
            [3, 5, 5, 1],
        ];
        let blocks = upload(&ctx, &s, &picks)?;
        let hits = upload(&ctx, &s, &[0u32; 8])?;
        let last = upload(&ctx, &s, &[0u32, 0, 0, 0, 0, 40, 0, 0])?;
        // Lengths 16..22; tail starts at 18. First two tail rows are dense.
        // A sink of 5 and cold_end of 26 exclude the two partial boundary blocks.
        ops.collect_tail_union(&s, blocks.ptr(), 7, 2, 4, 4, 15, 5, 26, 8, hits.ptr(), last.ptr())?;
        assert_eq!(read::<u32>(&s, &hits)?, [0, 0, 3, 4, 2, 1, 0, 0]);
        assert_eq!(read::<u32>(&s, &last)?, [0, 0, 21, 22, 21, 40, 0, 0]);
        Ok(())
    }

    struct Doorbell {
        host: PinnedHostBuf,
        row: CuDevicePtr,
        fault: CuDevicePtr,
    }

    impl Doorbell {
        fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
            let mut host = ctx.alloc_pinned(2 * KV_DOORBELL_ROW_WORDS * 4)?;
            host.as_mut_slice().fill(0);
            let row = host.device_ptr()?;
            Ok(Self { host, row, fault: row + (KV_DOORBELL_ROW_WORDS * 4) as u64 })
        }

        fn word(&self, i: usize) -> &AtomicU32 {
            assert!(i < self.host.len() / 4);
            unsafe { AtomicU32::from_ptr(self.host.as_ptr().cast_mut().cast::<u32>().add(i)) }
        }

        fn get(&self, i: usize) -> u32 {
            self.word(i).load(Ordering::Acquire)
        }

        fn ids(&self, start: usize, end: usize) -> Vec<u32> {
            (start..end).map(|i| self.get(KV_WORD_MISSES_BASE + i)).collect()
        }
    }

    #[test]
    fn gpu_doorbell_capacity_collisions_overflow_and_fault() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let ops = SparseKvPoolKernels::load(&ctx)?;
        let bell = Doorbell::new(&ctx)?;
        let max_blocks = 10240;
        // Pairs separated by 8192 collide in the shared hash.
        let ids: Vec<i32> = (0..4096).map(|i| i / 2 + i % 2 * 8192).collect();
        let blocks = upload(&ctx, &s, &ids)?;
        let table = upload(&ctx, &s, &vec![-1i32; max_blocks as usize])?;
        let guard = KV_WORD_LAST_ROWS_BASE + 4096 / 8;
        bell.word(guard).store(0xcafe, Ordering::Release);
        for (ptr, limit, end, touched, misses, overflow) in [
            (blocks.ptr(), 4096, 40960, 4096, 4096, 0),
            (blocks.ptr(), 7, 40960, 4096, 7, 1),
            (0, 4096, 40960, 10240, 4096, 1),
            (0, 4096, 0, 0, 0, 0),
        ] {
            ops.issue_misses(
                &s,
                ptr,
                table.ptr(),
                bell.row,
                bell.fault,
                8,
                512,
                4,
                max_blocks,
                40960,
                0,
                end,
                0,
                limit,
            )?;
            s.synchronize()?;
            assert_eq!(bell.get(KV_WORD_STATUS), if misses > 0 { 2 } else { 1 });
            assert_eq!(bell.get(KV_WORD_MISS_COUNT), misses);
            assert_eq!(bell.get(KV_WORD_COLD_TOUCHED), touched);
            assert_eq!(bell.get(KV_WORD_OVERFLOW), overflow);
            assert_eq!(bell.get(guard), 0xcafe);
            let listed: BTreeSet<_> = bell.ids(0, misses as usize).into_iter().collect();
            assert_eq!(listed.len(), misses as usize);
            if ptr != 0 && overflow == 0 {
                assert_eq!(listed, ids.iter().map(|&i| i as u32).collect());
            }
        }
        bell.word(KV_DOORBELL_ROW_WORDS).store(1, Ordering::Release);
        ops.issue_misses(&s, 0, 0, bell.row, bell.fault, 8, 512, 4, max_blocks, 40960, 0, 40960, 0, 4096)?;
        s.synchronize()?;
        for (word, val) in
            [(KV_WORD_STATUS, 1), (KV_WORD_MISS_COUNT, 0), (KV_WORD_COLD_TOUCHED, 0), (KV_WORD_OVERFLOW, 0)]
        {
            assert_eq!(bell.get(word), val);
        }
        Ok(())
    }

    #[test]
    fn gpu_last_use_rows_follow_each_hit_and_miss() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let ops = SparseKvPoolKernels::load(&ctx)?;
        let bell = Doorbell::new(&ctx)?;
        let picks =
            [[0, 1, 2], [3, 4, 0], [5, 1, 5], [6, 7, 3], [8, 8, 2], [9, 1, 4], [10, 8, 2], [11, 7, 0]];
        let blocks = upload(&ctx, &s, &picks)?;
        let table = upload(&ctx, &s, &[0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1])?;
        for (ptr, expected) in [(blocks.ptr(), [7, 5, 6, 3, 5, 2, 3, 7, 6, 5, 6, 7]), (0, [7; 12])] {
            ops.issue_misses(&s, ptr, table.ptr(), bell.row, bell.fault, 8, 3, 4, 12, 64, 0, 48, 0, 12)?;
            s.synchronize()?;
            assert_eq!(bell.get(KV_WORD_COLD_TOUCHED), 12);
            assert_eq!(bell.get(KV_WORD_MISS_COUNT), 6);
            let ids = bell.ids(0, 12);
            assert_eq!(ids.iter().copied().collect::<BTreeSet<_>>(), (0..12).collect());
            for (i, id) in ids.into_iter().enumerate() {
                assert_eq!(id % 2 == 1, i < 6);
                let packed = bell.get(KV_WORD_LAST_ROWS_BASE + i / 8);
                assert_eq!(packed >> (4 * (i % 8)) & 15, expected[id as usize]);
            }
            assert_eq!(bell.get(KV_WORD_LAST_ROWS_BASE + 1) >> 16, 0);
        }
        Ok(())
    }

    #[test]
    fn gpu_finish_honors_abort_and_fault_without_waiting_for_timeout() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let ops = SparseKvPoolKernels::load(&ctx)?;
        let bell = Doorbell::new(&ctx)?;
        bell.word(KV_WORD_STATUS).store(2, Ordering::Release);
        for (grant, fault, expected) in [(1, 0, 0), (2, 0, 1), (0, 1, 1), (1, 1, 1)] {
            bell.word(KV_WORD_GRANT).store(grant, Ordering::Release);
            bell.word(KV_DOORBELL_ROW_WORDS).store(fault, Ordering::Release);
            let start = Instant::now();
            ops.finish_wait(&s, bell.row, bell.fault, 5_000_000_000)?;
            s.synchronize()?;
            assert_eq!(bell.get(KV_DOORBELL_ROW_WORDS), expected);
            assert!(start.elapsed() < Duration::from_secs(4));
        }
        Ok(())
    }

    // The full cache is the oracle. Sink, wrapped ring, and reverse-ordered slab
    // are populated separately from the same host tokens.
    struct Attention {
        ops: Qwen35Ops,
        nh: usize,
        rows: usize,
        pos: usize,
        full: [DeviceBuf; 2],
        planes: [Vec<u16>; 2],
        _sink: [DeviceBuf; 2],
        _ring: [DeviceBuf; 2],
        _slab: DeviceBuf,
        table: DeviceBuf,
        ctrl: DeviceBuf,
        picks: DeviceBuf,
        q: DeviceBuf,
        gate: DeviceBuf,
        out: DeviceBuf,
        reference: DeviceBuf,
        scratch: DeviceBuf,
        view: PagedKvF16View,
    }

    impl Attention {
        fn new(
            ctx: &Arc<CudaContext>,
            s: &Stream,
            nh: usize,
            rows: usize,
            pos: usize,
            cold_end: usize,
        ) -> Result<Self> {
            let ops = Qwen35Ops::load_fp16_attention_heads(ctx, nh)?;
            let length = pos + rows;
            let n_sink = 4;
            let hot_cap = length - cold_end + 3;
            let nblocks = cold_end / 4;
            let planes = [halves(length * 512, 137), halves(length * 512, 237)];
            let full = [upload(ctx, s, &planes[0])?, upload(ctx, s, &planes[1])?];
            let sink =
                [upload(ctx, s, &planes[0][..n_sink * 512])?, upload(ctx, s, &planes[1][..n_sink * 512])?];
            let mut slab_words = vec![0xbabe; nblocks * 4096];
            let rings = planes.each_ref().map(|plane| {
                let mut ring = vec![0xbeef; hot_cap * 512];
                for t in cold_end..length {
                    ring[t % hot_cap * 512..(t % hot_cap + 1) * 512]
                        .copy_from_slice(&plane[t * 512..(t + 1) * 512]);
                }
                ring
            });
            let ring = [upload(ctx, s, &rings[0])?, upload(ctx, s, &rings[1])?];
            let mut table_words = vec![-1i32; 2 * nblocks];
            for blk in n_sink / 4..nblocks {
                let slot = nblocks - 1 - blk;
                table_words[nblocks + blk] = slot as i32;
                for (plane, words) in planes.iter().enumerate() {
                    let a = slot * 4096 + plane * 2048;
                    slab_words[a..a + 2048].copy_from_slice(&words[blk * 2048..(blk + 1) * 2048]);
                }
            }
            let slab = ctx.alloc_device(size_of_val(slab_words.as_slice()) + 4095)?;
            let pool_slab = slab.ptr().next_multiple_of(4096);
            unsafe {
                s.htod_async(pool_slab, slab_words.as_ptr().cast(), size_of_val(slab_words.as_slice()))?;
            }
            s.synchronize()?;
            let table = upload(ctx, s, &table_words)?;
            let ctrl = upload(ctx, s, &[pos as i32, -1, cold_end as i32, n_sink as i32])?;
            let picks: Vec<i32> = (0..rows)
                .flat_map(|r| {
                    let complete = (pos + r + 1) / 4;
                    (0..512).map(move |i| ((i + 3 * r) % complete) as i32)
                })
                .collect();
            let picks = upload(ctx, s, &picks)?;
            let q = upload(ctx, s, &halves(rows * nh * 256, 345))?;
            let gate = upload(ctx, s, &halves(rows * nh * 512, 456))?;
            let out = ctx.alloc_device(q.len())?;
            let reference = ctx.alloc_device(q.len())?;
            let scratch = ctx.alloc_device(ops.q4_flash_scratch_bytes_for(rows))?;
            let view = PagedKvF16View {
                hot_k: ring[0].ptr(),
                hot_v: ring[1].ptr(),
                sink_k: sink[0].ptr(),
                sink_v: sink[1].ptr(),
                pool_slab,
                block_table: table.at(nblocks * 4),
                hot_cap: hot_cap as i32,
                n_sink: n_sink as i32,
                cold_end: cold_end as i32,
                block_tokens: 4,
                pool_slots: nblocks as i32,
                max_blocks: nblocks as i32,
            };
            Ok(Self {
                ops,
                nh,
                rows,
                pos,
                full,
                planes,
                _sink: sink,
                _ring: ring,
                _slab: slab,
                table,
                ctrl,
                picks,
                q,
                gate,
                out,
                reference,
                scratch,
                view,
            })
        }

        fn blocks(&self) -> CuDevicePtr {
            if (self.pos + self.rows) / 4 > 512 { self.picks.ptr() } else { 0 }
        }

        fn flat(&self, s: &Stream, flash: bool, pos: usize) -> Result<Vec<u16>> {
            if flash {
                self.ops.q4_flash_decode(
                    s,
                    self.q.ptr(),
                    self.gate.ptr(),
                    self.full[0].ptr(),
                    self.full[1].ptr(),
                    self.reference.ptr(),
                    self.blocks(),
                    self.scratch.ptr(),
                    self.rows,
                    pos,
                    self.pos + self.rows,
                    0,
                )?;
            } else {
                self.ops.sparse_gqa(
                    s,
                    self.q.ptr(),
                    self.gate.ptr(),
                    self.full[0].ptr(),
                    self.full[1].ptr(),
                    self.reference.ptr(),
                    self.blocks(),
                    self.rows,
                    pos,
                    self.pos + self.rows,
                )?;
            }
            read(s, &self.reference)
        }

        fn zeroed_reference(&self, s: &Stream, missing: &[usize]) -> Result<Vec<u16>> {
            for (plane, buf) in self.planes.iter().zip(&self.full) {
                let mut zeroed = plane.clone();
                for &blk in missing {
                    zeroed[blk * 2048..(blk + 1) * 2048].fill(0);
                }
                write(s, buf, &zeroed)?;
            }
            self.flat(s, true, self.pos)
        }

        fn paged(&self, s: &Stream, flash: bool, dynamic: bool, mut view: PagedKvF16View) -> Result<()> {
            let (pos, control) = if dynamic {
                // Wrong static boundaries make stale graph parameters observable.
                view.cold_end = 0;
                view.n_sink = 0;
                (0, self.ctrl.ptr())
            } else {
                (self.pos, 0)
            };
            if flash {
                self.ops.q4_flash_decode_paged(
                    s,
                    self.q.ptr(),
                    self.gate.ptr(),
                    view,
                    self.out.ptr(),
                    self.blocks(),
                    self.scratch.ptr(),
                    self.rows,
                    pos,
                    control,
                )
            } else {
                self.ops.sparse_gqa_paged(
                    s,
                    self.q.ptr(),
                    self.gate.ptr(),
                    view,
                    self.out.ptr(),
                    self.blocks(),
                    self.rows,
                    pos,
                    control,
                )
            }
        }
    }

    #[test]
    fn gpu_paged_attention_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        for nh in [16, 24] {
            for rows in (1..=8).chain([17, 65]) {
                let (pos, end, dynamic) = match rows {
                    1 | 8 | 17 => (2068, 2048, true),
                    _ => (46, 32, false),
                };
                let a = Attention::new(&ctx, &s, nh, rows, pos, end)?;
                for flash in [false, true].into_iter().filter(|&f| !f || rows <= 8) {
                    let expected = a.flat(&s, flash, pos)?;
                    a.paged(&s, flash, dynamic, a.view)?;
                    parity(
                        &format!(
                            "{} heads={} rows={rows} pos={pos} dynamic={dynamic}",
                            if flash { "flash" } else { "prefill" },
                            a.nh
                        ),
                        &read::<u16>(&s, &a.out)?,
                        &expected,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gpu_replay_issue_service_finish_attention() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let s = ctx.stream()?;
        let service = ctx.stream()?;
        let filled = ctx.event()?;
        let kernels = SparseKvPoolKernels::load(&ctx)?;
        let a = Attention::new(&ctx, &s, 16, 2, 2068, 32)?;
        let bell = Doorbell::new(&ctx)?;
        let n = a.view.max_blocks as usize;
        let initial_table = read::<i32>(&s, &a.table)?;
        let expected = a.flat(&s, true, a.pos)?;
        let earlier_pos = a.pos - 4;
        let earlier = a.flat(&s, true, earlier_pos)?;
        let missing = [2usize, 5];
        let mut evicted = initial_table.clone();
        for &blk in &missing {
            evicted[n + blk] = -1;
        }
        let staging = ctx.alloc_device(missing.len() * 8192)?;
        let slot_buf = ctx.alloc_device(missing.len() * 4)?;
        let patch_buf = ctx.alloc_device(missing.len() * size_of::<KvTablePatch>())?;
        let marker = upload(&ctx, &s, &vec![0u32; n])?;
        let recency = upload(&ctx, &s, &vec![0u32; n])?;

        s.begin_capture()?;
        kernels.issue_misses(
            &s,
            a.blocks(),
            a.view.block_table,
            bell.row,
            bell.fault,
            a.rows as i32,
            512,
            4,
            n as i32,
            0,
            0,
            0,
            a.ctrl.ptr(),
            4096,
        )?;
        kernels.collect_tail_union(
            &s,
            a.blocks(),
            2,
            0,
            512,
            4,
            a.pos as i32,
            4,
            32,
            n as i32,
            marker.ptr(),
            recency.ptr(),
        )?;
        kernels.finish_wait(&s, bell.row, bell.fault, 100_000_000)?;
        a.paged(&s, true, true, a.view)?;
        let graph = s.end_capture_instantiate()?;

        // Each replay uses this single executable. No host poll or grant on a hit.
        write(&s, &a.ctrl, &[earlier_pos as i32, 0, 32, 4])?;
        graph.launch(&s)?;
        s.synchronize()?;
        assert_eq!(bell.get(KV_WORD_STATUS), 1);
        assert_eq!(bell.get(KV_WORD_GRANT), 0);
        assert_eq!(bell.get(KV_WORD_MISS_COUNT), 0);
        assert_eq!(bell.get(KV_WORD_COLD_TOUCHED), 7);
        let mut hits = bell.ids(0, 7);
        hits.sort_unstable();
        assert_eq!(hits, (1..8).collect::<Vec<_>>());
        parity("graph all hit", &read::<u16>(&s, &a.out)?, &earlier);
        assert!(read::<u32>(&s, &marker)?[1] > 0);

        write(&s, &a.ctrl, &[a.pos as i32, 0, 32, 4])?;
        write(&s, &a.table, &evicted)?;
        for &blk in &missing {
            let slot = initial_table[n + blk] as u64;
            s.memset_d32_async(a.view.pool_slab + slot * 8192, 0x7000_7000, 2048)?;
        }
        s.synchronize()?;
        let wait_for_request = || {
            let start = Instant::now();
            while bell.get(KV_WORD_STATUS) == 0 {
                assert!(start.elapsed() < Duration::from_secs(30), "issue did not publish");
                std::thread::yield_now();
            }
            assert_eq!(bell.get(KV_WORD_STATUS), 2);
            assert_eq!(bell.get(KV_WORD_OVERFLOW), 0);
        };
        bell.word(KV_WORD_STATUS).store(0, Ordering::Release);
        graph.launch(&s)?;
        wait_for_request();
        let count = bell.get(KV_WORD_MISS_COUNT) as usize;
        let touched = bell.get(KV_WORD_COLD_TOUCHED) as usize;
        let misses = bell.ids(0, count);
        let hits = bell.ids(count, touched);
        let mut sorted_misses = misses.clone();
        sorted_misses.sort_unstable();
        assert_eq!(sorted_misses, [2, 5]);
        let mut sorted_hits = hits.clone();
        sorted_hits.sort_unstable();
        assert_eq!(sorted_hits, [1, 3, 4, 6, 7]);
        let protected: BTreeSet<_> = hits.iter().map(|&blk| evicted[n + blk as usize]).collect();
        // Select actual unprotected slots, in a different order from the original map.
        let slots: Vec<i32> = (0..n as i32).rev().filter(|i| !protected.contains(i)).take(count).collect();
        let mut words = Vec::new();
        let mut patches = Vec::new();
        for (&blk, &slot) in misses.iter().zip(&slots) {
            for plane in &a.planes {
                words.extend_from_slice(&plane[blk as usize * 2048..(blk as usize + 1) * 2048]);
            }
            patches.push(KvTablePatch { layer: 1, block_id: blk, slot });
        }
        write(&service, &staging, &words)?;
        write(&service, &slot_buf, &slots)?;
        write(&service, &patch_buf, &patches)?;
        kernels.scatter_blocks(
            &service,
            staging.ptr(),
            slot_buf.ptr(),
            a.view.pool_slab,
            count as i32,
            8192,
            n as i32,
        )?;
        kernels.patch_table(&service, patch_buf.ptr(), count as i32, a.table.ptr(), 2, n as i32)?;
        filled.record(&service)?;
        filled.synchronize()?;
        bell.word(KV_WORD_GRANT).store(1, Ordering::Release);
        s.synchronize()?;
        assert_eq!(bell.get(KV_DOORBELL_ROW_WORDS), 0);
        parity("graph mixed service", &read::<u16>(&s, &a.out)?, &expected);

        let serviced = read::<i32>(&s, &a.table)?;
        for (abort, absent) in [(true, &missing[..1]), (false, &missing[..])] {
            let mut table = serviced.clone();
            for &blk in absent {
                table[n + blk] = -1;
            }
            write(&s, &a.table, &table)?;
            let fallback = a.zeroed_reference(&s, absent)?;
            assert!(fallback != expected, "the missing tokens must affect the oracle");
            bell.word(KV_WORD_STATUS).store(0, Ordering::Release);
            bell.word(KV_DOORBELL_ROW_WORDS).store(0, Ordering::Release);
            let start = Instant::now();
            graph.launch(&s)?;
            if abort {
                wait_for_request();
                bell.word(KV_WORD_GRANT).store(2, Ordering::Release);
            }
            s.synchronize()?;
            assert_eq!(bell.get(KV_WORD_STATUS), 2);
            assert_eq!(bell.get(KV_WORD_MISS_COUNT) as usize, absent.len());
            assert_eq!(bell.get(KV_DOORBELL_ROW_WORDS), 1);
            if !abort {
                assert_eq!(bell.get(KV_WORD_GRANT), 0);
                assert!(start.elapsed() >= Duration::from_millis(100));
            }
            parity(
                if abort { "graph abort" } else { "graph 100ms timeout" },
                &read::<u16>(&s, &a.out)?,
                &fallback,
            );
        }

        // Verify the two additional cold-loader bounds, including a block beyond the table slice.
        let mut shortened = a.view;
        shortened.max_blocks = 5;
        let mut invalid = evicted;
        invalid[n + 2] = a.view.pool_slots;
        write(&s, &a.table, &invalid)?;
        let bounds = a.zeroed_reference(&s, &[2, 5, 6, 7])?;
        a.paged(&s, true, false, shortened)?;
        parity("invalid slot and out-of-table block", &read::<u16>(&s, &a.out)?, &bounds);
        Ok(())
    }
}
