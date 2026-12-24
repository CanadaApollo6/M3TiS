//! MX decode and verification with complete VRAM + RAM coverage.
use super::*;
use m3tis_cache::cpu_mxfp4::{Budget, CpuMxfp4ExpertJob, MAX_ROWS, Miss};
use m3tis_cache::{PF_RING_BUFS, PF_WAVE_SLOTS};
use m3tis_cuda::{Event, PinnedHostBuf};
use std::ops::Range;

pub struct WaveIo {
    ids: PinnedHostBuf,
    weights: PinnedHostBuf,
    host: PinnedHostBuf,
    device: DeviceBuf,
    /// Recorded behind the router downloads. The compute stream is in order, so it also
    /// covers every earlier use of the pinned buffers here and in the CPU route.
    ready: Event,
    pub(super) early_router: bool,
    pub(in crate::deepseek_v4) cpu_route: Option<CpuRoute>,
}

impl WaveIo {
    pub fn new(
        ctx: &Arc<CudaContext>,
        c: &DeepseekV4Config,
        rows: usize,
        cpu_route: Option<CpuRoute>,
        early_router: bool,
    ) -> Result<Option<Self>> {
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
            ready: ctx.event()?,
            early_router,
            cpu_route,
        }))
    }
}

struct Schedule {
    waves: Vec<Range<usize>>,
    cpu_start: usize,
    cpu_jobs: Vec<CpuMxfp4ExpertJob>,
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

    fn partition(
        &self,
        ram: &mut Vec<usize>,
        budget: Budget,
        bytes: impl Fn(usize) -> usize,
    ) -> Vec<usize> {
        let mut misses: Vec<_> = ram
            .iter()
            .map(|&key| Miss {
                key,
                rows: self.counts[key - self.base],
                bytes: bytes(key),
            })
            .collect();
        let cpu = budget.select(&mut misses, 0);
        ram.retain(|key| !cpu.contains(key));
        cpu
    }

    /// Wave zero reads the split VRAM slabs. Each later wave uses one ring buffer.
    /// Every occurrence of a key reads the same slot, even across verification rows.
    #[allow(clippy::too_many_arguments)]
    fn pack(
        &self,
        ram: &[usize],
        cpu: &[usize],
        mut vram_slot: impl FnMut(usize) -> Option<usize>,
        weights: &[f32],
        k: usize,
        shared: usize,
        dst: &mut [i32],
    ) -> Result<Schedule> {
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
        let cpu_start = end;
        let mut cpu_jobs = Vec::with_capacity(cpu.len());
        for &key in cpu {
            let id = key - self.base;
            if self.counts[id] > MAX_ROWS {
                return Err("DeepSeek CPU expert exceeds row capacity".into());
            }
            locations[id] = (end, cpu_jobs.len());
            cpu_jobs.push(CpuMxfp4ExpertJob {
                inter: self.widths[id] as u32,
                ..Default::default()
            });
            end += self.counts[id];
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
            if *next >= cpu_start {
                let job = &mut cpu_jobs[*slot];
                let r = job.num_rows as usize;
                job.row_idx[r] = row as u32;
                job.out_slot[r] = (*next - cpu_start) as u32;
                job.weight[r] = weights[route];
                job.num_rows += 1;
            }
            order[route + row] = *next as i32;
            if route % k == k - 1 {
                order[route + row + 1] = (shared + row) as i32;
            }
            *next += 1;
        }
        Ok(Schedule {
            waves,
            cpu_start,
            cpu_jobs,
        })
    }
}

impl Block<'_> {
    pub(super) fn exclusive_wave(
        &self,
        l: usize,
        w: &Layer,
        pool: &mut TieredExpertPool,
        io: &mut WaveIo,
    ) -> Result<()> {
        let result = self.run_waves(l, w, pool, io);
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

    fn run_waves(
        &self,
        l: usize,
        w: &Layer,
        pool: &mut TieredExpertPool,
        io: &mut WaveIo,
    ) -> Result<()> {
        let (s, b, c) = (self.s, self.b, self.c);
        let base = l * c.experts;
        let n = self.rows * c.topk;
        let bytes = (5 * n + self.rows) * 4;
        if n * 4 > io.ids.len() || bytes > io.device.len() {
            return Err("DeepSeek route batch exceeds wave scratch".into());
        }
        // Only the backbone installs a CPU route. The caller already gated the
        // exclusive path on complete coverage and no REAP calibration or trace.
        let mut cpu = io.cpu_route.as_mut().filter(|_| self.rows <= MAX_ROWS);
        let x = if io.early_router { &b.xq } else { &b.x };
        if let Some(route) = &mut cpu {
            route.download(s, x.ptr(), self.rows * c.h)?;
        }
        // All downloads and the prior layer's uploads use this stream.
        // This single router fence also makes the pinned host schedule reusable.
        unsafe {
            s.dtoh_async(io.ids.as_mut_ptr(), b.ids.ptr(), n * 4)?;
            s.dtoh_async(io.weights.as_mut_ptr(), b.weights.ptr(), n * 4)?;
        }
        if io.early_router {
            // The GPU works on the shared expert while the host plans the waves.
            io.ready.record(s)?;
            self.shared_expert(w)?;
            io.ready.synchronize()?;
        } else {
            s.synchronize()?;
        }
        let picks = Picks::new(
            base,
            &self.expert_inters[base..base + c.experts],
            &io.ids.as_i32_mut()[..n],
        )?;
        let (_, mut ram) = pool.prepare_exclusive_demand_raw(s, &picks.keys)?;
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
        let cpu_keys = cpu.as_ref().map_or_else(Vec::new, |route| {
            picks.partition(&mut ram, route.budget, |key| pool.expert_aligned_bytes(key))
        });
        let Schedule {
            waves,
            cpu_start,
            mut cpu_jobs,
        } = picks.pack(
            &ram,
            &cpu_keys,
            |key| pool.vram_cache.peek(key).map(|slot| pool.vram_block(slot) as usize),
            &io.weights.as_f32_mut()[..n],
            c.topk,
            b.shared_offset / (c.h * 2),
            io.host.as_i32_mut(),
        )?;
        for (&key, job) in cpu_keys.iter().zip(&mut cpu_jobs) {
            let ([gate, up, down], _) = pool
                .ram_expert_ptrs(key)
                .ok_or("missing DeepSeek CPU expert in exclusive decode")?;
            job.first = gate.cast();
            job.second = up.cast();
            job.down = down.cast();
        }
        let dev = &io.device;
        // Keep the guard inside the dispatch. On any launch or DMA error the
        // workers join before exclusive_wave drains streams and releases slots.
        (|| -> Result<()> {
            let batch = (!cpu_jobs.is_empty()).then(|| unsafe {
                cpu.as_mut()
                    .unwrap()
                    .submit(&cpu_jobs, c, self.rows, self.qat_block(c.inter))
            });
            if io.early_router
                && let Some(keys) = ram.chunks(PF_WAVE_SLOTS).next()
            {
                pool.pf_copy_wave_raw(0, keys, true)?;
            }
            unsafe { s.htod_async(dev.ptr(), io.host.as_ptr(), bytes)? };
            // Down projection overwrites the gathered inputs only after gate/up has
            // consumed them. Disjoint route ranges survive until the final FP32 sum.
            self.k.reduce.gather_rows_bf16(
                s,
                x.ptr(),
                dev.ptr(),
                b.combined.ptr(),
                cpu_start,
                c.h,
            )?;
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
                if wave > 0 || !io.early_router {
                    pool.pf_copy_wave_raw(buf, keys, true)?;
                }
                pool.pf_wait_wave_copy(s, buf)?;
                run(pool, waves[wave + 1].clone(), true)?;
                pool.pf_mark_wave_compute_done(s, buf)?;
            }
            if let Some(batch) = batch {
                batch.wait_async();
            }
            Ok(())
        })()?;
        if cpu_start < n {
            cpu.unwrap()
                .upload(s, b.combined.at(cpu_start * c.h * 2), (n - cpu_start) * c.h)?;
            pool.stats.cpu_hits += cpu_jobs.len() as u64;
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
        assert!(
            picks
                .pack(&[6], &[], slots, &gates, 3, 24, &mut dst)
                .is_err()
        );
        let waves = picks
            .pack(&[6, 7], &[], slots, &gates, 3, 24, &mut dst)?
            .waves;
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
        let waves = picks
            .pack(&ram, &[], slots, &weights, 6, 48, &mut dst)?
            .waves;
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

    #[test]
    fn cpu_tail_tracks_input_rows_weights_and_original_order() -> Result<()> {
        let ids = [2, 1, 4, 3, 2, 1, 1, 5, 2];
        let widths = [0, 32, 96, 64, 128, 32];
        let weights = std::array::from_fn::<_, 9, _>(|i| (i + 1) as f32 / 11.);
        let picks = Picks::new(20, &widths, &ids)?;
        for max_rows in [1, 3] {
            let mut ram = vec![22, 24, 23, 25];
            let cpu = picks.partition(
                &mut ram,
                Budget {
                    max_rows,
                    share: 1.,
                },
                |key| widths[key - 20] as usize,
            );
            if max_rows == 1 {
                assert_eq!(ram, [22]);
                assert_eq!(cpu, [24, 23, 25]);
            } else {
                assert!(ram.is_empty());
                assert_eq!(cpu, [24, 23, 25, 22]);
            }
            let mut dst = [-1; 48];
            let plan = picks.pack(
                &ram,
                &cpu,
                |key| (key == 21).then_some(7),
                &weights,
                3,
                24,
                &mut dst,
            )?;
            let start = if max_rows == 1 { 6 } else { 3 };
            assert_eq!(plan.cpu_start, start);
            assert_eq!(plan.waves.last().unwrap().end, start);
            assert_eq!(plan.cpu_jobs.len(), cpu.len());
            let mut covered = vec![false; ids.len() - start];
            for (&key, job) in cpu.iter().zip(&plan.cpu_jobs) {
                assert_eq!(job.inter, widths[key - 20] as u32);
                let count = job.num_rows as usize;
                assert_eq!(count, picks.counts[key - 20]);
                assert!(count <= max_rows);
                for r in 0..count {
                    let offset = job.out_slot[r] as usize;
                    assert!(!std::mem::replace(&mut covered[offset], true));
                    let row = job.row_idx[r] as usize;
                    let route = weights.iter().position(|&w| w == job.weight[r]).unwrap();
                    assert_eq!((row, key), (route / 3, 20 + ids[route] as usize));
                    assert_eq!(dst[36 + route + row] as usize, start + offset);
                }
            }
            assert!(covered.into_iter().all(|v| v));
            let expected = if max_rows == 1 {
                [3, 0, 6, 24, 7, 4, 1, 25, 2, 8, 5, 26]
            } else {
                [6, 0, 3, 24, 4, 7, 1, 25, 2, 5, 8, 26]
            };
            assert_eq!(dst[36..], expected);
        }
        Ok(())
    }

    #[test]
    fn cpu_only_wave_needs_no_gpu_routes() -> Result<()> {
        let picks = Picks::new(0, &[32, 64], &[0, 1])?;
        let mut dst = [-1; 11];
        let plan = picks.pack(&[], &[1, 0], |_| None, &[0.2, 0.8], 2, 8, &mut dst)?;
        assert_eq!(plan.waves, [0..0]);
        assert_eq!(plan.cpu_start, 0);
        assert_eq!(&dst[8..], &[1, 0, 8]);
        Ok(())
    }
}
