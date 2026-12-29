//! CUDA Driver Graph cache for Mistral 5 decode & MTP verify steps.

use super::state::MTP_MAX_VERIFY;
use m3tis_cuda::{CudaGraphExec, Stream};
use std::error::Error;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Default)]
pub(super) struct BlockGraphs {
    /// Router (+ shortcut down_proj) captured alone. Used only by a split MoE block.
    pub(super) router: Option<CudaGraphExec>,
    /// Mixer, preceded by the router in an unsplit MoE block and followed by the shared experts in
    /// a split one.
    pub(super) mixer: Option<CudaGraphExec>,
    /// Shared expert FFN + routed experts + up_proj + wide_write captured together (when experts staged).
    pub(super) moe_tail: Option<CudaGraphExec>,
    /// Dense FFN + wide_write (for dense `-` blocks).
    pub(super) dense_ffn: Option<CudaGraphExec>,
    /// Track DSA sparse indexer scoring capacity (`0` when dense `<= topk`, else rounded up to 1024).
    pub(super) dsa_cap: usize,
    /// Whether GDP snapshot pointer was enabled during capture (`rows > 1`).
    pub(super) snap_mode: bool,
    /// `(split router, fast kernels)` of the captured `router` and `mixer`.
    pub(super) moe_mode: (bool, bool),
}

impl BlockGraphs {
    pub(super) fn sync_dsa_cap(&mut self, end: usize, topk: usize, max_ctx: usize) -> usize {
        let cap = if end > topk {
            end.next_multiple_of(1024).min(max_ctx)
        } else {
            0
        };
        if self.dsa_cap != cap {
            self.mixer = None;
            self.dsa_cap = cap;
        }
        cap
    }

    pub(super) fn sync_snap_mode(&mut self, snap: bool) {
        if self.snap_mode != snap {
            self.mixer = None;
            self.snap_mode = snap;
        }
    }

    /// Both switches change which kernels the router and mixer graphs hold.
    pub(super) fn sync_moe_mode(&mut self, split_router: bool, fast_kernels: bool) {
        let mode = (split_router, fast_kernels);
        if self.moe_mode != mode {
            self.router = None;
            self.mixer = None;
            self.moe_mode = mode;
        }
    }
}

pub(super) struct DecodeGraphs {
    blocks: Option<[Vec<BlockGraphs>; MTP_MAX_VERIFY]>,
}

impl DecodeGraphs {
    pub(super) fn new(num_blocks: usize) -> Self {
        let enabled = std::env::var("M3TIS_MISTRAL5_CUDA_GRAPHS").as_deref() != Ok("0");
        Self {
            blocks: enabled.then(|| {
                std::array::from_fn(|_| {
                    std::iter::repeat_with(BlockGraphs::default)
                        .take(num_blocks)
                        .collect()
                })
            }),
        }
    }

    /// What `M3TIS_MISTRAL5_CUDA_GRAPHS=0` gives, without touching the process environment.
    #[cfg(test)]
    pub(super) fn disabled() -> Self {
        Self { blocks: None }
    }

    /// Captured graphs, over every row count and block.
    #[cfg(test)]
    pub(super) fn captured(&self) -> usize {
        self.blocks.iter().flatten().flatten().map(|b| {
            [&b.router, &b.mixer, &b.moe_tail, &b.dense_ffn].into_iter().filter(|g| g.is_some()).count()
        }).sum()
    }

    pub(super) fn block(&mut self, rows: usize, block_idx: usize) -> Option<&mut BlockGraphs> {
        if rows == 0 || rows > MTP_MAX_VERIFY {
            return None;
        }
        self.blocks
            .as_mut()
            .map(|shapes| &mut shapes[rows - 1][block_idx])
    }

    pub(super) fn clear(&mut self) {
        if let Some(shapes) = &mut self.blocks {
            for shape in shapes.iter_mut() {
                for b in shape.iter_mut() {
                    *b = BlockGraphs::default();
                }
            }
        }
    }
}

pub(super) fn launch(
    graph: Option<&mut Option<CudaGraphExec>>,
    stream: &Stream,
    enqueue: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let Some(graph) = graph else {
        return enqueue();
    };
    if graph.is_none() {
        stream.begin_capture()?;
        if let Err(err) = enqueue() {
            stream.abort_capture();
            return Err(err);
        }
        *graph = Some(stream.end_capture_instantiate()?);
    }
    graph.as_ref().unwrap().launch(stream)?;
    Ok(())
}
