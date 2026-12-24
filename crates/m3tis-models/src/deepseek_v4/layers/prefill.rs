//! Only the expert reads span the batch. Attention and both mHC mixes keep the
//! same tile boundaries, absolute positions and arithmetic as chunked ingest.
use super::*;
use m3tis_cache::{PF_RING_BUFS, PF_WAVE_SLOTS};
use std::ops::Range;

const RESERVE: usize = 256 << 20;

fn batch_rows(tokens: usize, limit: usize, tile: usize, free: usize, per_row: usize) -> usize {
    let cap = limit.min(free.saturating_sub(RESERVE) / per_row);
    if tokens <= cap {
        tokens
    } else {
        cap / tile * tile
    }
}

struct LayerMajorBufs {
    rows: usize,
    pos: DeviceBuf,
    token_ids: Option<DeviceBuf>,
    image_masks: Option<[DeviceBuf; 2]>,
    // Reuse the four streams for the attention residual until the FFN post-mix.
    h: DeviceBuf,
    pre: DeviceBuf,
    post: DeviceBuf,
    comb: DeviceBuf,
    x: DeviceBuf,
    shared: DeviceBuf,
    indices: Option<DeviceBuf>,
    mask: Option<DeviceBuf>,
    taps: Option<DeviceBuf>,
    tokens: DeviceBuf,
    weights: DeviceBuf,
    inverse: DeviceBuf,
    routed: DeviceBuf,
}

impl LayerMajorBufs {
    fn alloc(e: &DeepseekV4Engine, tokens: usize, images: bool) -> Result<Option<Self>> {
        let c = &e.cfg;
        let h = c.h * 2;
        let k = c.topk;
        let token_ids = if c.hash_layers > 0 { 4 } else { 0 };
        let shared_index = c.variant == Variant::V41
            && (0..c.layers).any(|l| c.ratios[l] > 0 && !c.index_source[l]);
        let indices = if shared_index { c.index_topk * 4 } else { 0 };
        let mask = c.candidate.map_or(0, |_| e.state.max_ctx);
        let taps = e
            .dspark
            .as_ref()
            .map_or(0, |d| d.config().target_layers.len() * h);
        let inputs = 4 + token_ids + usize::from(images) * 2;
        let per_row = inputs + (6 + k) * h + (4 + 4 + 16) * 4 + k * 12 + indices + mask + taps;
        let mut limit = e.prefill_batch;
        loop {
            let rows = batch_rows(tokens, limit, e.chunk_rows, e.ctx.mem_info()?.0, per_row);
            if rows <= e.chunk_rows {
                return Ok(None);
            }
            let alloc = |width| e.ctx.alloc_device(rows * width);
            let optional = |width| (width > 0).then(|| alloc(width)).transpose();
            let attempt = || -> Result<Self> {
                Ok(Self {
                    rows,
                    pos: alloc(4)?,
                    token_ids: optional(token_ids)?,
                    image_masks: if images {
                        Some([alloc(1)?, alloc(1)?])
                    } else {
                        None
                    },
                    h: alloc(4 * h)?,
                    pre: alloc(4 * 4)?,
                    post: alloc(4 * 4)?,
                    comb: alloc(16 * 4)?,
                    x: alloc(h)?,
                    shared: alloc(h)?,
                    indices: optional(indices)?,
                    mask: optional(mask)?,
                    taps: optional(taps)?,
                    tokens: alloc(k * 4)?,
                    weights: alloc(k * 4)?,
                    inverse: alloc(k * 4)?,
                    routed: alloc(k * h)?,
                })
            };
            // Other users can allocate between mem_info and cuMemAlloc. Retry
            // before touching the hash cursor, cache or expert pool.
            match attempt() {
                Ok(bufs) if e.ctx.mem_info()?.0 >= RESERVE => return Ok(Some(bufs)),
                Ok(_) => (),
                Err(err) if crate::engine::is_cuda_oom_error(err.as_ref()) => (),
                Err(err) => return Err(err),
            }
            limit = rows / 2;
        }
    }

    fn save(
        &self,
        s: &Stream,
        dst: &DeviceBuf,
        src: &DeviceBuf,
        start: usize,
        n: usize,
    ) -> Result<()> {
        let width = dst.len() / self.rows;
        s.dtod_async(dst.at(start * width), src.ptr(), n * width)?;
        Ok(())
    }

    fn restore(
        &self,
        s: &Stream,
        dst: &DeviceBuf,
        src: &DeviceBuf,
        start: usize,
        n: usize,
    ) -> Result<()> {
        let width = src.len() / self.rows;
        s.dtod_async(dst.ptr(), src.at(start * width), n * width)?;
        Ok(())
    }
}

/// Each nonempty range has one pool key, even if it takes many launches.
/// Keep routes stable within each expert for exact REAP accumulation order.
struct Routes {
    ranges: Vec<Range<usize>>,
    tokens: Vec<i32>,
    weights: Vec<f32>,
    inverse: Vec<i32>,
}

impl Routes {
    fn group(experts: usize, k: usize, ids: &[i32], weights: &[f32]) -> Self {
        let mut grouped = vec![Vec::new(); experts];
        for (route, &id) in ids.iter().enumerate() {
            grouped[id as usize].push(route);
        }
        let mut plan = Self {
            ranges: Vec::with_capacity(experts),
            tokens: Vec::with_capacity(ids.len()),
            weights: Vec::with_capacity(ids.len()),
            inverse: vec![0; ids.len()],
        };
        for group in grouped {
            let start = plan.tokens.len();
            for route in group {
                plan.inverse[route] = plan.tokens.len() as i32;
                plan.tokens.push((route / k) as i32);
                plan.weights.push(weights[route]);
            }
            plan.ranges.push(start..plan.tokens.len());
        }
        plan
    }

    fn micro_waves(&self, expert: usize, tile: usize) -> impl Iterator<Item = Range<usize>> {
        let routes = self.ranges[expert].clone();
        let end = routes.end;
        routes
            .step_by(tile)
            .map(move |start| start..end.min(start + tile))
    }
}

impl DeepseekV4Engine {
    pub(super) fn prefill_batches(
        &mut self,
        tokens: &[i32],
        spans: &[VisionEmbedSpan<'_>],
    ) -> Result<()> {
        let Some(bufs) = LayerMajorBufs::alloc(self, tokens.len(), !spans.is_empty())? else {
            return self.ingest_chunks(tokens, spans);
        };
        for batch in tokens.chunks(bufs.rows) {
            if batch.len() <= self.chunk_rows {
                self.ingest_chunks(batch, spans)?;
                continue;
            }
            #[cfg(test)]
            self.layer_major_batches.push(batch.len());
            self.pool.pf_begin(&self.stream)?;
            let mut tmp = self.scratch.exl.take();
            let run = self.prefill_layers(batch, spans, &bufs, tmp.as_mut());
            self.scratch.exl = tmp;
            if run.is_err() {
                let _ = self.pool.pf_reap_nvme_wave();
            }
            let drained = self.pool.pf_end();
            run?;
            drained?;

            // Catch up in the original tile sizes, including the sliding-window
            // tail inside ingest_draft. Publish only completed target + draft rows.
            for (t, chunk) in batch.chunks(self.chunk_rows).enumerate() {
                if let (Some(d), Some(taps)) = (&self.dspark, &bufs.taps) {
                    bufs.restore(
                        &self.stream,
                        &d.taps,
                        taps,
                        t * self.chunk_rows,
                        chunk.len(),
                    )?;
                    bufs.restore(
                        &self.stream,
                        &self.scratch.pos,
                        &bufs.pos,
                        t * self.chunk_rows,
                        chunk.len(),
                    )?;
                    self.ingest_draft(chunk.len())?;
                }
                self.state.pos += chunk.len();
                self.state.prefix_tokens.extend_from_slice(chunk);
                if let Some(profile) = &mut self.reap_profile {
                    profile.add_tokens(chunk.len() as u64);
                }
            }
        }
        self.stream.synchronize()?;
        Ok(())
    }

    fn prefill_layers(
        &mut self,
        batch: &[i32],
        spans: &[VisionEmbedSpan<'_>],
        bufs: &LayerMajorBufs,
        mut tmp: Option<&mut Exl3Weight>,
    ) -> Result<()> {
        let tile = self.chunk_rows;
        let pos = self.state.pos;
        let mut tiles = Vec::with_capacity(batch.len().div_ceil(tile));
        for (t, chunk) in batch.chunks(tile).enumerate() {
            let start = t * tile;
            let input = self.init_tile(chunk, pos + start, spans)?;
            let (s, b, n) = (&self.stream, &self.scratch, chunk.len());
            bufs.save(s, &bufs.pos, &b.pos, start, n)?;
            if let Some(ids) = &bufs.token_ids {
                bufs.save(s, ids, &b.tokens, start, n)?;
            }
            if input.images
                && let Some([image, engram]) = &bufs.image_masks
            {
                bufs.save(s, image, &b.image_mask, start, n)?;
                bufs.save(s, engram, &b.engram_mask, start, n)?;
            }
            bufs.save(s, &bufs.h, &b.h, start, n)?;
            if self.cfg.variant == Variant::V41 {
                bufs.save(s, &bufs.pre, &b.pre, start, n)?;
            }
            tiles.push(input);
        }
        let (s, b, c) = (&self.stream, &self.scratch, &self.cfg);
        let block = |rows| Block {
            s,
            c,
            b,
            rows,
            k: &self.kernels,
            expert_inters: &self.expert_inters,
        };
        let mut ids = Vec::with_capacity(batch.len() * c.topk);
        let mut weights = Vec::with_capacity(batch.len() * c.topk);
        for (l, w) in self.weights.layers.iter().enumerate() {
            ids.clear();
            weights.clear();
            for (t, chunk) in batch.chunks(tile).enumerate() {
                let start = t * tile;
                let n = chunk.len();
                let block = block(n);
                let input = &tiles[t];
                bufs.restore(s, &b.pos, &bufs.pos, start, n)?;
                if w.tid.is_some()
                    && let Some(ids) = &bufs.token_ids
                {
                    bufs.restore(s, &b.tokens, ids, start, n)?;
                }
                if input.images
                    && let Some([image, engram]) = &bufs.image_masks
                {
                    bufs.restore(s, &b.image_mask, image, start, n)?;
                    bufs.restore(s, &b.engram_mask, engram, start, n)?;
                }
                input.upload_engram(s, b, w)?;
                bufs.restore(s, &b.h, &bufs.h, start, n)?;
                if c.variant == Variant::V41 {
                    bufs.restore(s, &b.pre, &bufs.pre, start, n)?;
                }
                // V4.1 can reuse the last index selection as well as the KV
                // owner's keys. CED consumers need their own tile's source mask.
                if let Some(indices) = &bufs.indices
                    && c.ratios[l] > 0
                    && w.indexer.is_none()
                {
                    bufs.restore(s, &b.indices, indices, start, n)?;
                }
                if let (Some(mask), Some(source)) = (&bufs.mask, c.candidate)
                    && l > source
                    && w.indexer.is_some()
                {
                    bufs.restore(s, &b.mask, mask, start, n)?;
                }
                block.before_experts(
                    l,
                    w,
                    &self.state,
                    input.images,
                    self.dspark
                        .as_ref()
                        .zip(bufs.taps.as_ref())
                        .map(|(d, taps)| (d, taps, start)),
                )?;
                if let Some(indices) = &bufs.indices
                    && w.indexer.is_some()
                {
                    bufs.save(s, indices, &b.indices, start, n)?;
                }
                if let Some(mask) = &bufs.mask
                    && c.candidate == Some(l)
                {
                    bufs.save(s, mask, &b.mask, start, n)?;
                }
                for (dst, src) in [
                    (&bufs.h, &b.res),
                    (&bufs.pre, &b.pre),
                    (&bufs.post, &b.post),
                    (&bufs.comb, &b.comb),
                    (&bufs.x, &b.x),
                    (&bufs.shared, &b.shared),
                ] {
                    bufs.save(s, dst, src, start, n)?;
                }
                let (tags, gates) = block.routes(l, true, self.reap_traces.as_mut())?;
                ids.extend(tags);
                weights.extend(gates);
            }

            let routes = Routes::group(c.experts, c.topk, &ids, &weights);
            block(tile).prefill_experts(
                l,
                w,
                &mut self.pool,
                tmp.as_deref_mut(),
                self.reap_profile.as_mut(),
                bufs,
                &routes,
            )?;

            for (t, chunk) in batch.chunks(tile).enumerate() {
                let start = t * tile;
                let n = chunk.len();
                let block = block(n);
                for (dst, src) in [
                    (&b.res, &bufs.h),
                    (&b.post, &bufs.post),
                    (&b.comb, &bufs.comb),
                    (&b.shared, &bufs.shared),
                ] {
                    bufs.restore(s, dst, src, start, n)?;
                }
                // Restore pick order before the original FP32 routed + shared sum.
                self.kernels.reduce.gather_rows_bf16(
                    s,
                    bufs.routed.ptr(),
                    bufs.inverse.at(start * c.topk * 4),
                    b.combined.ptr(),
                    n * c.topk,
                    c.h,
                )?;
                block.finish()?;
                if l + 1 < c.layers {
                    bufs.save(s, &bufs.h, &b.h, start, n)?;
                } else if start + n == batch.len() {
                    if c.variant == Variant::V41 {
                        bufs.restore(s, &b.pre, &bufs.pre, start, n)?;
                    }
                    self.project_logits(&block, n - 1)?;
                }
            }
        }
        s.synchronize()?;
        Ok(())
    }
}

impl Block<'_> {
    #[allow(clippy::too_many_arguments)]
    fn prefill_experts(
        &self,
        l: usize,
        w: &Layer,
        pool: &mut TieredExpertPool,
        mut tmp: Option<&mut Exl3Weight>,
        mut reap: Option<&mut ReapProfile>,
        bufs: &LayerMajorBufs,
        routes: &Routes,
    ) -> Result<()> {
        let (s, c, b) = (self.s, self.c, self.b);
        let base = l * c.experts;
        let mut resident = Vec::new();
        let mut ram = Vec::new();
        let mut disk = Vec::new();
        for (id, range) in routes.ranges.iter().enumerate() {
            if range.is_empty() {
                continue;
            }
            let key = base + id;
            if pool.catalog.entries[key].is_pruned() {
                return Err("DeepSeek route selected a pruned expert".into());
            }
            pool.expert_hits[key] += range.len() as u64;
            if let Some(slot) = pool.vram_cache.peek(key) {
                pool.vram_cache.touch_hit(key);
                pool.record_pf_vram_hits(1);
                resident.push((key, slot));
            } else if pool.ram_cache.peek(key).is_some() {
                pool.ram_cache.touch_hit(key);
                ram.push(key);
            } else {
                disk.push(key);
            }
        }
        disk.sort_unstable_by_key(|&key| pool.catalog.entries[key].components[0].offset);
        let mut reads = disk.chunks(PF_WAVE_SLOTS).enumerate();
        if let Some((_, keys)) = reads.next() {
            pool.pf_submit_nvme_wave(0, keys)?;
        }
        upload(s, &bufs.tokens, &routes.tokens)?;
        upload(s, &bufs.weights, &routes.weights)?;
        upload(s, &bufs.inverse, &routes.inverse)?;

        // A slot belongs to this wave until every micro-wave that uses it
        // completes. No additional demand or cache eviction occurs inside it.
        let mut run =
            |pool: &TieredExpertPool, key: usize, slot: usize, staged: bool| -> Result<()> {
                let id = key - base;
                let entry = &pool.catalog.entries[key];
                if tmp.is_none() {
                    let n = self.rows.min(routes.ranges[id].len());
                    s.memset_d32_async(b.slots.ptr(), slot as u32, n)?;
                    s.memset_d32_async(b.inters.ptr(), self.expert_inters[key] as u32, n)?;
                }
                for range in routes.micro_waves(id, self.rows) {
                    let n = range.len();
                    let block = Block { rows: n, ..*self };
                    self.k.reduce.gather_rows_bf16(
                        s,
                        bufs.x.ptr(),
                        bufs.tokens.at(range.start * 4),
                        b.x.ptr(),
                        n,
                        c.h,
                    )?;
                    let weights = F32::new(&bufs.weights)?.slice(range.start, n)?;
                    let offset = range.start * c.h;
                    if let Some(tmp) = tmp.as_deref_mut() {
                        let copy = |p: usize, dst| -> Result<()> {
                            let hot = pool.vram_hot_slots();
                            let src = if staged {
                                pool.pf_stage_vram(p).at(slot * pool.hot_stride(p))
                            } else {
                                let off = slot.min(hot) * pool.hot_stride(p)
                                    + slot.saturating_sub(hot) * pool.cold_stride(p);
                                pool.vram_slab(p).at(off)
                            };
                            s.dtod_async(dst, src, entry.components[p].len)?;
                            Ok(())
                        };
                        block.exl_routes(
                            w,
                            entry,
                            tmp,
                            copy,
                            b.x.ptr(),
                            weights,
                            reap.as_deref_mut().map(|p| (p, &routes.weights[range])),
                        )?;
                        s.dtod_async(bufs.routed.at(offset * 2), b.y.ptr(), n * c.h * 2)?;
                    } else {
                        // Use the same warp reduction as streamed/resident MX.
                        // The grouped MMA path rounds differently, and its REAP
                        // statistics are computed before the BF16 output cast.
                        let slots = view(&b.slots)?;
                        let inters = view(&b.inters)?;
                        let x = view(&b.x)?;
                        let grouped = |weights, out| MxBatch::Grouped {
                            staged,
                            slots,
                            inters,
                            x,
                            weights,
                            out,
                        };
                        if let Some(profile) = reap.as_deref_mut() {
                            block.mx(pool, grouped(None, view(&b.y)?))?;
                            block.observe(profile, key, &b.y, &routes.weights[range])?;
                        }
                        block.mx(
                            pool,
                            grouped(
                                Some(weights),
                                Bf16::new(&bufs.routed)?.slice(offset, n * c.h)?,
                            ),
                        )?;
                    }
                }
                Ok(())
            };
        for (key, slot) in resident {
            run(pool, key, slot, false)?;
        }
        for (from_ram, keys) in [(true, ram.as_slice()), (false, disk.as_slice())] {
            for (wave, keys) in keys.chunks(PF_WAVE_SLOTS).enumerate() {
                let buf = wave % PF_RING_BUFS;
                if !from_ram {
                    pool.pf_reap_nvme_wave()?;
                }
                pool.pf_stage_htod_wave_raw(s, buf, keys, from_ram)?;
                if !from_ram && let Some((next, keys)) = reads.next() {
                    pool.pf_submit_nvme_wave(next % PF_RING_BUFS, keys)?;
                }
                for (i, &key) in keys.iter().enumerate() {
                    run(pool, key, buf * PF_WAVE_SLOTS + i, true)?;
                }
                pool.pf_mark_wave_compute_done(s, buf)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_cap_preserves_tile_boundaries_and_reserve() {
        let row = 128 * 1024;
        let cap = |tokens, requested, fit: usize| {
            batch_rows(tokens, requested, 256, RESERVE + row * fit, row)
        };
        assert_eq!(cap(777, 800, 777), 777);
        assert_eq!(cap(8192, 2048, 8192), 2048);
        assert_eq!(cap(8192, 2047, 8192), 1792);
        assert_eq!(cap(8192, 8192, 777), 768);
        assert_eq!(cap(8192, 8192, 511), 256);
        assert_eq!(batch_rows(8192, 8192, 256, RESERVE - 1, row), 0);
        for tokens in [257, 768, 1025, 8191, 8192] {
            for fit in [512, 513, 777, 2048, 8192] {
                let n = cap(tokens, 8192, fit);
                let rows = (0..tokens).collect::<Vec<_>>();
                let tiles = rows.chunks(n).flat_map(|b| b.chunks(256));
                assert!(tiles.eq(rows.chunks(256)));
            }
        }
    }

    #[test]
    fn grouped_routes_keep_pick_order_and_bound_concentrated_experts() {
        let ids: Vec<_> = (0..8192)
            .flat_map(|i| if i % 2 == 0 { [2, 0] } else { [1, 2] })
            .collect();
        let weights: Vec<_> = (0..ids.len()).map(|r| r as f32).collect();
        let plan = Routes::group(4, 2, &ids, &weights);
        assert_eq!(
            plan.ranges,
            [0..4096, 4096..8192, 8192..16384, 16384..16384]
        );
        assert_eq!(plan.micro_waves(2, 256).count(), 32);
        assert_eq!(plan.micro_waves(3, 256).count(), 0);
        for (expert, range) in plan.ranges.iter().enumerate() {
            let mut covered = Vec::new();
            for wave in plan.micro_waves(expert, 251) {
                assert!((1..=251).contains(&wave.len()));
                covered.extend(wave);
            }
            assert!(covered.into_iter().eq(range.clone()));
            assert!(plan.tokens[range.clone()].windows(2).all(|w| w[0] < w[1]));
        }
        for (route, &sorted) in plan.inverse.iter().enumerate() {
            let i = sorted as usize;
            assert!(plan.ranges[ids[route] as usize].contains(&i));
            assert_eq!(plan.tokens[i] as usize, route / 2);
            assert_eq!(plan.weights[i], weights[route]);
        }
    }
}
