use super::*;
use m3tis_cuda::exl3::Exl3PackedMoe;

/// Rows per routed-expert run. Larger runs read each expert's weights once for more pairs
/// and leave fewer partial items: one 6144-row run takes ~16% less GEMM time than three
/// 2048-row runs (target/unit5c/mb/compact_mt4.cu).
pub(super) const EXPERT_ROWS: usize = 6144;
/// Pairs per work item: two 16-row MMA tiles that share each decoded weight tile.
const ITEM: usize = 32;
/// Items per gate/up pass. Bounds the packed gate/up inputs and their outputs.
const BATCH_ITEMS: usize = 256;

/// Bounded staging for layer-major routed experts. Each work item names one expert and at
/// most 32 (row, top-k slot) pairs, all in router order. X operands are written in MMA
/// fragment order at each pair's item position (see `Exl3MoeKernels::run_moe_packed`).
/// One arena holds the input rows and a gate/up pass's buffers, then one chunk of down outputs.
pub(super) struct CompactMoe {
    rows: usize,
    dims: Qwen4Dims,
    offsets: DeviceBuf,
    count: DeviceBuf,
    uids: DeviceBuf,
    members: DeviceBuf,
    weights: DeviceBuf,
    mapped: DeviceBuf,
    /// `[rows, D]` f32 input | packed gate and up inputs of one pass | their f32 outputs.
    /// The down outputs of one column chunk reuse it once all gate/up passes are queued.
    arena: DeviceBuf,
    xd: DeviceBuf,
    pub(super) output: DeviceBuf,
}

impl CompactMoe {
    pub(super) fn new(ctx: &Arc<CudaContext>, dims: Qwen4Dims, rows: usize) -> Result<Self> {
        let pairs = rows * dims.top_k;
        // Each expert pads at most one partial item.
        let items = pairs / ITEM + dims.num_experts;
        let packed_rows = items * ITEM;
        let batch_rows = BATCH_ITEMS * ITEM;
        let gate_up = rows * dims.d * 4 + 2 * batch_rows * dims.d * 2 + 2 * batch_rows * dims.moe_inter * 4;
        Ok(Self {
            rows,
            dims,
            offsets: ctx.alloc_device((dims.num_experts + 1) * 4)?,
            count: ctx.alloc_device(4)?,
            uids: ctx.alloc_device(items * 4)?,
            members: ctx.alloc_device(items * ITEM * 4)?,
            weights: ctx.alloc_device(pairs * 4)?,
            mapped: ctx.alloc_device(pairs * 4)?,
            arena: ctx.alloc_device(gate_up.max(pairs * dims.compact_down_cols * 4))?,
            xd: ctx.alloc_device(packed_rows * dims.moe_inter * 2)?,
            output: ctx.alloc_device(rows * dims.d * 4)?,
        })
    }

    pub(super) fn rows(&self) -> usize { self.rows }

    pub(super) fn run(&mut self, d: &Device, runtime: &MoeRuntime, layer: usize, tiles: &[PrefillTile],
                      ids: &[i32], all_picks: CuDevicePtr) -> Result<()> {
        let dims = self.dims;
        let begin = tiles[0].start;
        let rows = tiles.iter().map(|tile| tile.rows).sum::<usize>();
        debug_assert_eq!(ids.len(), rows * dims.top_k);
        for tile in tiles {
            let offset = tile.start - begin;
            d.s.dtod_async(self.arena.at(offset * dims.d * 4), tile.mixed.ptr(), tile.mixed.len())?;
            d.s.dtod_async(self.weights.at(offset * dims.top_k * 4), tile.weights.ptr(), tile.weights.len())?;
        }
        let mut counts = vec![0usize; dims.num_experts];
        for &id in ids { counts[id as usize] += 1; }
        let items = counts.iter().map(|n| n.div_ceil(ITEM)).sum();
        d.op.compact_groups(&d.s, all_picks, runtime.pool.dev_map_ptr() + (layer * dims.num_experts * 4) as u64,
            self.mapped.ptr(), self.offsets.ptr(), self.count.ptr(), self.uids.ptr(),
            self.members.ptr(), ids.len(), ITEM, 0)?;
        let (input, batch) = (self.rows * dims.d * 4, BATCH_ITEMS * ITEM);
        let buffers = Exl3PackedMoe {
            uids: self.uids.ptr(),
            ucount: self.count.ptr(),
            members: self.members.ptr(),
            batch_items: BATCH_ITEMS,
            xg: self.arena.at(input),
            xu: self.arena.at(input + batch * dims.d * 2),
            xd: self.xd.ptr(),
            z_gu: self.arena.at(input + 2 * batch * dims.d * 2),
            down_cols: dims.compact_down_cols,
            z_d: self.arena.ptr(),
        };
        d.experts.run_moe_packed(&d.s, &runtime.view(dims.d, dims.moe_inter, Codebook::Mul1), &buffers,
            self.arena.ptr(), self.mapped.ptr(), self.weights.ptr(), self.output.ptr(), rows, dims.top_k, items)?;
        Ok(())
    }
}
