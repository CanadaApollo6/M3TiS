use super::{Result, config::*};
use m3tis_cuda::{CudaGraphExec, Stream};

#[derive(Default)]
pub(super) struct LayerGraphs {
    pub(super) attention: Option<CudaGraphExec>,
    pub(super) shared: Option<CudaGraphExec>,
    pub(super) experts: Option<CudaGraphExec>,
    pub(super) finish: Option<CudaGraphExec>,
    pub(super) resident: Option<CudaGraphExec>,
    selection_capacity: usize,
}

impl LayerGraphs {
    /// Short attention derives its length from device positions. The sparse
    /// indexer additionally needs a launch grid and score stride large enough
    /// for the current history.
    pub(super) fn selection_capacity(&mut self, end: usize, max_ctx: usize) -> usize {
        let capacity = if end > IDX_TOPK + SWA {
            end.next_multiple_of(1024).min(max_ctx)
        } else {
            0
        };
        if self.selection_capacity != capacity {
            self.attention = None;
            self.resident = None;
            self.selection_capacity = capacity;
        }
        capacity
    }
}

pub(super) struct DecodeGraphs {
    layers: Option<[Vec<LayerGraphs>; DECODE_ROWS]>,
}

impl DecodeGraphs {
    pub(super) fn new() -> Self {
        Self::with_enabled(std::env::var("M3TIS_ERNIE55_CUDA_GRAPHS").as_deref() != Ok("0"))
    }

    pub(super) fn with_enabled(enabled: bool) -> Self {
        Self {
            layers: enabled.then(|| {
                std::array::from_fn(|_| {
                    std::iter::repeat_with(LayerGraphs::default)
                        .take(LAYERS)
                        .collect()
                })
            }),
        }
    }

    // Each table belongs to one engine, whose context capacity and buffer
    // addresses stay fixed for the lifetime of the executable graphs.
    pub(super) fn layer(&mut self, rows: usize, layer: usize) -> Option<&mut LayerGraphs> {
        self.layers
            .as_mut()
            .map(|shapes| &mut shapes[rows - 1][layer])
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
