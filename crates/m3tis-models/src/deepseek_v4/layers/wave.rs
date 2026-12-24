//! MX decode and verification with complete VRAM + RAM coverage.
use super::*;
use m3tis_cache::{PF_RING_BUFS, PF_WAVE_SLOTS};
use m3tis_cuda::PinnedHostBuf;
use std::ops::Range;

pub struct WaveIo {
    ids: PinnedHostBuf,
    weights: PinnedHostBuf,
    host: PinnedHostBuf,
    device: DeviceBuf,
}

impl WaveIo {
    pub fn new(ctx: &Arc<CudaContext>, c: &DeepseekV4Config, rows: usize) -> Result<Option<Self>> {
        if c.kind == ExpertKind::Exl3 {
            return Ok(None);
        }
        let routes = rows * c.topk;
        // One upload for source rows, slots, widths, weights and the reduction order.
        let bytes = (5 * routes + rows) * 4;
        Ok(Some(Self {
            ids: ctx.alloc_pinned(routes * 4)?,
            weights: ctx.alloc_pinned(routes * 4)?,
            host: ctx.alloc_pinned(bytes)?,
            device: ctx.alloc_device(bytes)?,
        }))
    }
}

struct Picks<'a> {
    base: usize,
    widths: &'a [i32],
    ids: &'a [i32],
    keys: Vec<usize>,
    counts: Vec<usize>,
}

impl<'a> Picks<'a> {
    fn new(base: usize, widths: &'a [i32], ids: &'a [i32]) -> Result<Self> {
        let mut counts = vec![0; widths.len()];
        let mut keys = Vec::with_capacity(ids.len().min(widths.len()));
        for &id in ids {
            let id = id as usize;
            if widths.get(id).is_none_or(|&w| w <= 0) {
                return Err("invalid or pruned DeepSeek expert route".into());
            }
            if counts[id] == 0 {
                keys.push(base + id);
            }
            counts[id] += 1;
        }
        Ok(Self {
            base,
            widths,
            ids,
            keys,
            counts,
        })
    }

    /// Wave zero reads the split VRAM slabs. Each later wave uses one ring buffer.
    /// Every occurrence of a key reads the same slot, even across verification rows.
    fn pack(
        &self,
        ram: &[usize],
        mut vram_slot: impl FnMut(usize) -> Option<usize>,
        weights: &[f32],
        k: usize,
        shared: usize,
        dst: &mut [i32],
    ) -> Result<Vec<Range<usize>>> {
        let n = self.ids.len();
        let (tokens, dst) = dst.split_at_mut(n);
        let (slots, dst) = dst.split_at_mut(n);
        let (widths, dst) = dst.split_at_mut(n);
        let (gates, order) = dst.split_at_mut(n);
        let mut locations = vec![(0, 0); self.widths.len()];
        let mut waves = Vec::with_capacity(1 + ram.len().div_ceil(PF_WAVE_SLOTS));
        let mut end = 0;
        for &key in &self.keys {
            if let Some(slot) = vram_slot(key) {
                let id = key - self.base;
                locations[id] = (end, slot);
                end += self.counts[id];
            }
        }
        waves.push(0..end);
        for (wave, keys) in ram.chunks(PF_WAVE_SLOTS).enumerate() {
            let start = end;
            let first = wave % PF_RING_BUFS * PF_WAVE_SLOTS;
            for (i, &key) in keys.iter().enumerate() {
                let id = key - self.base;
                locations[id] = (end, first + i);
                end += self.counts[id];
            }
            waves.push(start..end);
        }
        if end != n {
            return Err("incomplete DeepSeek exclusive route coverage".into());
        }
        for (route, &id) in self.ids.iter().enumerate() {
            let id = id as usize;
            let (next, slot) = &mut locations[id];
            let row = route / k;
            tokens[*next] = row as i32;
            slots[*next] = *slot as i32;
            widths[*next] = self.widths[id];
            gates[*next] = weights[route].to_bits() as i32;
            order[route + row] = *next as i32;
            if route % k == k - 1 {
                order[route + row + 1] = (shared + row) as i32;
            }
            *next += 1;
        }
        Ok(waves)
    }
}

impl Block<'_> {
    pub(super) fn exclusive_wave(
        &self,
        l: usize,
        pool: &mut TieredExpertPool,
        io: &mut WaveIo,
    ) -> Result<()> {
        let result = self.run_waves(l, pool, io);
        if result.is_err() {
            // A partial DMA or launch can fail before its ring event is recorded.
            // Drain both streams before releasing slots or reusing pinned storage.
            let copy = pool.copy_stream.synchronize();
            let compute = self.s.synchronize();
            pool.vram_cache.release();
            copy?;
            compute?;
            pool.pf_end()?;
        } else {
            pool.vram_cache.release();
        }
        result
    }

    fn run_waves(&self, l: usize, pool: &mut TieredExpertPool, io: &mut WaveIo) -> Result<()> {
        let (s, b, c) = (self.s, self.b, self.c);
        let base = l * c.experts;
        let n = self.rows * c.topk;
        let bytes = (5 * n + self.rows) * 4;
        if n * 4 > io.ids.len() || bytes > io.device.len() {
            return Err("DeepSeek route batch exceeds wave scratch".into());
        }
        // Both downloads and the prior layer's metadata upload use this stream.
        // This single router fence also makes the pinned host schedule reusable.
        unsafe {
            s.dtoh_async(io.ids.as_mut_ptr(), b.ids.ptr(), n * 4)?;
            s.dtoh_async(io.weights.as_mut_ptr(), b.weights.ptr(), n * 4)?;
        }
        s.synchronize()?;
        let picks = Picks::new(
            base,
            &self.expert_inters[base..base + c.experts],
            &io.ids.as_i32_mut()[..n],
        )?;
        let (_, ram) = pool.prepare_exclusive_demand_raw(s, &picks.keys)?;
        for &key in &ram {
            if pool.ram_cache.peek(key).is_none() {
                return Err("missing DeepSeek RAM expert in exclusive decode".into());
            }
            pool.ram_cache.touch_hit(key);
        }
        // The pool counts one access per unique key. The traffic profile counts picks.
        for &key in &picks.keys {
            pool.expert_hits[key] += (picks.counts[key - base] - 1) as u64;
        }
        let waves = picks.pack(
            &ram,
            |key| pool.vram_cache.peek(key),
            &io.weights.as_f32_mut()[..n],
            c.topk,
            b.shared_offset / (c.h * 2),
            io.host.as_i32_mut(),
        )?;
        let dev = &io.device;
        unsafe { s.htod_async(dev.ptr(), io.host.as_ptr(), bytes)? };
        // Down projection overwrites the gathered inputs only after gate/up has
        // consumed them. Disjoint route ranges survive until the final FP32 sum.
        self.k
            .reduce
            .gather_rows_bf16(s, b.x.ptr(), dev.ptr(), b.combined.ptr(), n, c.h)?;
        let run = |pool: &TieredExpertPool, routes: Range<usize>, staged| -> Result<()> {
            let start = routes.start;
            let rows = routes.len();
            let data = Bf16::new(&b.combined)?.slice(start * c.h, rows * c.h)?;
            Block { rows, ..*self }.mx(
                pool,
                MxBatch::Grouped {
                    staged,
                    slots: I32::new(dev)?.slice(n + start, rows)?,
                    inters: I32::new(dev)?.slice(2 * n + start, rows)?,
                    x: data,
                    weights: Some(F32::new(dev)?.slice(3 * n + start, rows)?),
                    out: data,
                },
            )
        };
        if !waves[0].is_empty() {
            run(pool, waves[0].clone(), false)?;
        }
        for (wave, keys) in ram.chunks(PF_WAVE_SLOTS).enumerate() {
            let buf = wave % PF_RING_BUFS;
            // copy_stream waits for the last reader of this buffer. Compute waits
            // only after the preceding wave has already been enqueued.
            pool.pf_stage_htod_wave_raw(s, buf, keys, true)?;
            run(pool, waves[wave + 1].clone(), true)?;
            pool.pf_mark_wave_compute_done(s, buf)?;
        }
        pool.mark_compute_done(s)?;
        self.finish_with_order(dev.at(4 * n * 4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_split_keeps_pick_order_and_rejects_tombstones() -> Result<()> {
        let widths = [0, 32, 96, 64];
        for id in [0, -1, 4] {
            assert!(Picks::new(4, &widths, &[1, id]).is_err());
        }
        let picks = Picks::new(4, &widths, &[2, 1, 3])?;
        let slots = |key| (key == 5).then_some(12);
        let gates = [0.125, 0.25, 0.75];
        let mut dst = [-1; 16];
        assert!(picks.pack(&[6], slots, &gates, 3, 24, &mut dst).is_err());
        let waves = picks.pack(&[6, 7], slots, &gates, 3, 24, &mut dst)?;
        assert_eq!(waves, [0..1, 1..3]);
        assert_eq!(&dst[..9], &[0, 0, 0, 12, 0, 1, 32, 96, 64]);
        assert_eq!(&dst[12..], &[1, 0, 2, 24]);
        Ok(())
    }

    #[test]
    fn verify_deduplicates_both_tiers_and_reuses_ring_slots() -> Result<()> {
        // Four rows share experts 1 and 2. Seventeen RAM keys wrap the ring.
        let ids = [
            [1, 2, 3, 4, 5, 6],
            [7, 8, 1, 9, 10, 11],
            [12, 2, 13, 14, 15, 1],
            [16, 17, 18, 19, 1, 2],
        ];
        let ids = ids.as_flattened();
        let weights = std::array::from_fn::<_, 24, _>(|i| (i as f32 + 1.) / 31.);
        let widths: Vec<_> = (0..20).map(|i| 32 * i).collect();
        let picks = Picks::new(60, &widths, ids)?;
        assert_eq!(picks.keys, (61..80).collect::<Vec<_>>());
        assert_eq!(&picks.counts[..3], &[0, 4, 3]);
        let slots = |key| match key {
            61 => Some(37),
            76 => Some(5),
            _ => None,
        };
        let ram: Vec<_> = (62..76).chain(77..80).collect();
        let mut dst = [-1; 5 * 24 + 4];
        let waves = picks.pack(&ram, slots, &weights, 6, 48, &mut dst)?;
        assert_eq!(waves, [0..5, 5..15, 15..23, 23..24]);
        let mut seen = [false; 24];
        for (route, &id) in ids.iter().enumerate() {
            let row = route / 6;
            let pos = dst[96 + route + row] as usize;
            assert!(!std::mem::replace(&mut seen[pos], true));
            assert_eq!(dst[pos], row as i32);
            assert_eq!(dst[48 + pos], widths[id as usize]);
            assert_eq!(dst[72 + pos] as u32, weights[route].to_bits());
            assert_eq!(dst[96 + row * 7 + 6], 48 + row as i32);
            let key = 60 + id as usize;
            let (wave, slot) = match slots(key) {
                Some(slot) => (0, slot),
                None => {
                    let i = ram.iter().position(|&k| k == key).unwrap();
                    (1 + i / PF_WAVE_SLOTS, i % m3tis_cache::PF_STAGE_SLOTS)
                }
            };
            assert!(waves[wave].contains(&pos));
            assert_eq!(dst[24 + pos], slot as i32);
        }
        Ok(())
    }
}
