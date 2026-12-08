use super::{Result, weights::DenseMode};
use crate::weight_cache::{
    WeightCacheReader, WeightCacheStore, WeightCacheWriter, compute_weight_fingerprint,
};
use m3tis_cuda::linear::Q4Weight;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::safetensors::SafetensorsIndex;
use std::path::Path;
use std::sync::Arc;

pub(super) fn open(
    dir: Option<&Path>,
    max_gib: f64,
    config: &[u8],
    checkpoint: &SafetensorsIndex,
    flash: Option<&SafetensorsIndex>,
    dense_mode: DenseMode,
    bf16_head: bool,
    dspark: bool,
) -> Result<Option<WeightCacheStore>> {
    let Some(dir) =
        dir.filter(|_| std::env::var("M3TIS_ERNIE55_WEIGHT_CACHE").as_deref() != Ok("0"))
    else {
        return Ok(None);
    };
    let fingerprint = compute_weight_fingerprint(&[
        b"ernie55_dense_v5",
        config,
        &checkpoint.shards_meta_digest()?.to_le_bytes(),
        &flash
            .map(SafetensorsIndex::shards_meta_digest)
            .transpose()?
            .unwrap_or(0)
            .to_le_bytes(),
        &[
            dense_mode as u8,
            u8::from(bf16_head),
            u8::from(flash.is_some()),
            u8::from(dspark),
        ],
    ]);
    Ok(WeightCacheStore::open(
        dir,
        "ernie55",
        fingerprint,
        max_gib,
    )?)
}

/// Walk a single weight schema for a cold load, optional cache write, and warm load.
pub(super) enum Source<'a, 'store> {
    Checkpoint(Option<WeightCacheWriter<'store>>),
    Cache(&'a mut WeightCacheReader),
}

impl Source<'_, '_> {
    pub(super) fn raw(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        key: &str,
        bytes: usize,
        load: impl FnOnce() -> Result<DeviceBuf>,
    ) -> Result<DeviceBuf> {
        match self {
            Self::Cache(reader) => reader.read_raw_buf(ctx, stream, key, Some(bytes)),
            Self::Checkpoint(writer) => {
                let buf = load()?;
                if let Some(err) = writer
                    .as_mut()
                    .and_then(|w| w.write_raw_buf(stream, key, &buf).err())
                {
                    eprintln!("[weight-cache] ERNIE-5.5 stopped writing: {err}");
                    *writer = None;
                }
                Ok(buf)
            }
        }
    }

    pub(super) fn q4(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        key: &str,
        (n, k): (usize, usize),
        load: impl FnOnce() -> Result<Q4Weight>,
    ) -> Result<Q4Weight> {
        match self {
            Self::Cache(reader) => reader.read_q4(ctx, stream, key, n, k),
            Self::Checkpoint(writer) => {
                let weight = load()?;
                if let Some(err) = writer
                    .as_mut()
                    .and_then(|w| w.write_q4(stream, key, &weight).err())
                {
                    eprintln!("[weight-cache] ERNIE-5.5 stopped writing: {err}");
                    *writer = None;
                }
                Ok(weight)
            }
        }
    }
}
