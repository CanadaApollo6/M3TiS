use super::Result;
use m3tis_cuda::{CudaGraphExec, Stream};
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
