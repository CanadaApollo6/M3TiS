use super::*;
use m3tis_cuda::exl3::Exl3PackedMoe;

/// Rows per routed-expert run. Larger runs read each expert's weights once for more pairs.
pub(super) const EXPERT_ROWS: usize = 2048;
const SLOTS: usize = 10;
/// Pairs per work item: two 16-row MMA tiles that share each decoded weight tile.
const ITEM: usize = 32;

/// Bounded staging for layer-major routed experts. Each work item names one expert and at
/// most 32 (row, top-k slot) pairs, all in router order. X operands are written in MMA
/// fragment order at each pair's item position (see `Exl3MoeKernels::run_moe_packed`).
pub(super) struct CompactMoe {
    rows: usize,
    offsets: DeviceBuf,
    count: DeviceBuf,
    uids: DeviceBuf,
    members: DeviceBuf,
    pos: DeviceBuf,
    input: DeviceBuf,
    weights: DeviceBuf,
    mapped: DeviceBuf,
    /// Packed gate and up inputs back to back; the down outputs reuse it.
    x_gu: DeviceBuf,
    xd: DeviceBuf,
    z_gu: DeviceBuf,
    pub(super) output: DeviceBuf,
}

impl CompactMoe {
    pub(super) fn new(ctx: &Arc<CudaContext>, rows: usize) -> Result<Self> {
        let pairs = rows * SLOTS;
        // Each expert pads at most one partial item.
        let items = pairs / ITEM + 512;
        let packed_rows = items * ITEM;
        assert!(2 * packed_rows * D * 2 >= pairs * D * 4, "down outputs must fit in the packed gate/up block");
        Ok(Self {
            rows,
            offsets: ctx.alloc_device(513 * 4)?,
            count: ctx.alloc_device(4)?,
            uids: ctx.alloc_device(items * 4)?,
            members: ctx.alloc_device(items * ITEM * 4)?,
            pos: ctx.alloc_device(pairs * 4)?,
            input: ctx.alloc_device(rows * D * 4)?,
            weights: ctx.alloc_device(pairs * 4)?,
            mapped: ctx.alloc_device(pairs * 4)?,
            x_gu: ctx.alloc_device(2 * packed_rows * D * 2)?,
            xd: ctx.alloc_device(packed_rows * 640 * 2)?,
            z_gu: ctx.alloc_device(2 * pairs * 640 * 4)?,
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
        let items = counts.iter().map(|n| n.div_ceil(ITEM)).sum();
        d.op.compact_groups(&d.s, all_picks, runtime.pool.dev_map_ptr() + (layer * 512 * 4) as u64,
            self.mapped.ptr(), self.offsets.ptr(), self.count.ptr(), self.uids.ptr(),
            self.members.ptr(), ids.len(), ITEM, self.pos.ptr())?;
        let packed_rows = (self.uids.len() / 4) * ITEM;
        let buffers = Exl3PackedMoe {
            uids: self.uids.ptr(),
            ucount: self.count.ptr(),
            members: self.members.ptr(),
            pos: self.pos.ptr(),
            xg: self.x_gu.ptr(),
            xu: self.x_gu.at(packed_rows * D * 2),
            xd: self.xd.ptr(),
            z_gu: self.z_gu.ptr(),
            z_d: self.x_gu.ptr(),
        };
        d.experts.run_moe_packed(&d.s, &runtime.view(D, 640, Codebook::Mul1), &buffers,
            self.input.ptr(), self.mapped.ptr(), self.weights.ptr(), self.output.ptr(), rows, SLOTS, items)?;
        Ok(())
    }
}
