//! `M3TISWGT` v1 quantized/BF16 dense weight cache adapter for Mistral 5.

use super::weights::DenseMode;
use crate::weight_cache::{
    WeightCacheReader, WeightCacheStore, WeightCacheWriter, compute_weight_fingerprint,
    weight_cache_data_err,
};
use m3tis_cuda::linear::Q4Weight;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[allow(clippy::too_many_arguments)]
pub(super) fn open(
    dir: Option<&Path>,
    max_gib: f64,
    params_raw: &[u8],
    checkpoint: &SafetensorsIndex,
    dense_mode: DenseMode,
    head_q4: bool,
    load_mtp: bool,
    prune_dense_exp: u8,
) -> Result<Option<WeightCacheStore>> {
    let Some(dir) =
        dir.filter(|_| std::env::var("M3TIS_MISTRAL5_WEIGHT_CACHE").as_deref() != Ok("0"))
    else {
        return Ok(None);
    };
    let fingerprint = compute_weight_fingerprint(&[
        b"mistral5_dense_v1",
        params_raw,
        &checkpoint.shards_meta_digest()?.to_le_bytes(),
        &[
            dense_mode as u8,
            u8::from(head_q4),
            u8::from(load_mtp),
            prune_dense_exp,
        ],
    ]);
    Ok(WeightCacheStore::open(
        dir,
        "mistral5",
        fingerprint,
        max_gib,
    )?)
}

pub(super) enum Source<'a, 'store> {
    Checkpoint(Option<WeightCacheWriter<'store>>),
    Cache(&'a mut WeightCacheReader),
}

impl Source<'_, '_> {
    pub(super) fn read_host_u32(&mut self, key: &str) -> Result<Option<u32>> {
        match self {
            Self::Checkpoint(_) => Ok(None),
            Self::Cache(reader) => {
                let bytes = reader.read_host_bytes(key, 4)?;
                let arr: [u8; 4] = bytes.try_into().map_err(|_| {
                    weight_cache_data_err(format!(
                        "M3TISWGT host blob '{key}' expected 4 bytes"
                    ))
                })?;
                Ok(Some(u32::from_le_bytes(arr)))
            }
        }
    }

    pub(super) fn write_host_u32(&mut self, key: &str, val: u32) {
        if let Self::Checkpoint(writer) = self
            && let Some(err) = writer
                .as_mut()
                .and_then(|w| w.write_host_bytes(key, &val.to_le_bytes()).err())
        {
            eprintln!("[weight-cache] Mistral 5 stopped writing: {err}");
            *writer = None;
        }
    }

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
                    eprintln!("[weight-cache] Mistral 5 stopped writing: {err}");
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
                    eprintln!("[weight-cache] Mistral 5 stopped writing: {err}");
                    *writer = None;
                }
                Ok(weight)
            }
        }
    }
}
