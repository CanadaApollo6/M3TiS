use super::*;
use m3tis_cuda::{Event, PinnedHostBuf};

pub(super) const EXPERT_ROWS: usize = 512;
const SLOTS: usize = 10;
const TILE: usize = 16;

struct HostGroups {
    buf: PinnedHostBuf,
    copied: Event,
    armed: bool,
}

/// Bounded staging for the original sixteen-row EXL3 tensor-core operator. Each work item
/// names one expert and at most sixteen (row, top-k slot) pairs, all in router order.
pub(super) struct CompactMoe {
    rows: usize,
    max_tiles: usize,
    input: DeviceBuf,
    weights: DeviceBuf,
    mapped: DeviceBuf,
    pub(super) output: DeviceBuf,
    host: [HostGroups; 2],
    bank: usize,
    groups: Vec<Vec<i32>>,
}

impl CompactMoe {
    pub(super) fn new(ctx: &Arc<CudaContext>, rows: usize) -> Result<Self> {
        let pairs = rows * SLOTS;
        let max_tiles = 512 + pairs.div_ceil(TILE);
        let metadata = (1 + max_tiles * (TILE + 1)) * 4;
        let host = || -> Result<HostGroups> {
            Ok(HostGroups { buf: ctx.alloc_pinned(metadata)?, copied: ctx.event()?, armed: false })
        };
        Ok(Self {
            rows, max_tiles,
            input: ctx.alloc_device(rows * D * 4)?,
            weights: ctx.alloc_device(pairs * 4)?,
            mapped: ctx.alloc_device(pairs * 4)?,
            output: ctx.alloc_device(rows * D * 4)?,
            host: [host()?, host()?], bank: 0,
            groups: vec![Vec::new(); 512],
        })
    }

    pub(super) fn rows(&self) -> usize { self.rows }

    pub(super) fn run(&mut self, d: &Device, runtime: &MoeRuntime, layer: usize, tiles: &[PrefillTile],
                      ids: &[i32], all_picks: CuDevicePtr) -> Result<()> {
        let begin = tiles[0].start;
        let rows = tiles.iter().map(|tile| tile.rows).sum::<usize>();
        debug_assert_eq!(ids.len(), rows * SLOTS);
        for tile in tiles {
            let offset = tile.start - begin;
            d.s.dtod_async(self.input.at(offset * D * 4), tile.mixed.ptr(), tile.mixed.len())?;
            d.s.dtod_async(self.weights.at(offset * SLOTS * 4), tile.weights.ptr(), tile.weights.len())?;
        }
        d.remap.remap_i32(&d.s, all_picks, self.mapped.ptr(), runtime.pool.dev_map_ptr() + (layer * 512 * 4) as u64,
                          ids.len() as i32, 512, 512, runtime.pool.vram_slots() as i32)?;
        for group in &mut self.groups { group.clear(); }
        for (p, &e) in ids.iter().enumerate() {
            self.groups[e as usize].push((p / SLOTS * 32 + p % SLOTS) as i32);
        }
        let host = &mut self.host[self.bank];
        self.bank ^= 1;
        if host.armed { host.copied.synchronize()?; }
        let (count, rest) = host.buf.as_i32_mut().split_at_mut(1);
        let (uids, members) = rest.split_at_mut(self.max_tiles);
        let mut nt = 0;
        for (e, group) in self.groups.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
            let slot = runtime.pool.vram_cache.peek(layer * 512 + e).ok_or("prefill expert lease lost")?;
            for pairs in group.chunks(TILE) {
                uids[nt] = slot as i32;
                let dst = &mut members[nt * TILE..(nt + 1) * TILE];
                dst[..pairs.len()].copy_from_slice(pairs);
                dst[pairs.len()..].fill(-1);
                nt += 1;
            }
        }
        count[0] = nt as i32;
        unsafe {
            d.s.htod_async(d.es.ucount.ptr(), count.as_ptr().cast(), 4)?;
            d.s.htod_async(d.es.uids.ptr(), uids.as_ptr().cast(), nt * 4)?;
            d.s.htod_async(d.es.members.ptr(), members.as_ptr().cast(), nt * TILE * 4)?;
        }
        host.copied.record(&d.s)?;
        host.armed = true;
        d.experts.run_moe_compact(&d.s, &runtime.view(D, 640, Codebook::Mul1), &d.es,
            self.input.ptr(), self.mapped.ptr(), self.weights.ptr(), self.output.ptr(), rows, SLOTS, nt)?;
        Ok(())
    }
}
