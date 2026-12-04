use super::*;

pub(super) const EXPERT_ROWS: usize = 512;
const SLOTS: usize = 10;
const TILE: usize = 16;

/// Bounded staging for the original sixteen-row EXL3 tensor-core operator. Each work item
/// names one expert and at most sixteen (row, top-k slot) pairs, all in router order.
pub(super) struct CompactMoe {
    rows: usize,
    offsets: DeviceBuf,
    input: DeviceBuf,
    weights: DeviceBuf,
    mapped: DeviceBuf,
    pub(super) output: DeviceBuf,

}

impl CompactMoe {
    pub(super) fn new(ctx: &Arc<CudaContext>, rows: usize) -> Result<Self> {
        let pairs = rows * SLOTS;
        Ok(Self {
            rows,
            offsets: ctx.alloc_device(513 * 4)?,
            input: ctx.alloc_device(rows * D * 4)?,
            weights: ctx.alloc_device(pairs * 4)?,
            mapped: ctx.alloc_device(pairs * 4)?,
            output: ctx.alloc_device(rows * D * 4)?,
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
        let mut counts = [0usize; 512];
        for &id in ids { counts[id as usize] += 1; }
        let nt = counts.iter().map(|n| n.div_ceil(TILE)).sum();
        d.op.compact_groups(&d.s, all_picks, runtime.pool.dev_map_ptr() + (layer * 512 * 4) as u64,
            self.mapped.ptr(), self.offsets.ptr(), d.es.ucount.ptr(), d.es.uids.ptr(),
            d.es.members.ptr(), ids.len())?;
        d.experts.run_moe_compact(&d.s, &runtime.view(D, 640, Codebook::Mul1), &d.es,
            self.input.ptr(), self.mapped.ptr(), self.weights.ptr(), self.output.ptr(), rows, SLOTS, nt)?;
        Ok(())
    }
}
