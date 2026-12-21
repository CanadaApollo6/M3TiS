//! Load-time patching. Intermediate F32 values never round through the storage format.
use m3tis_cuda::linear::{LinearKernels, Q3Weight, Q4Weight};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Stream};
use m3tis_format::exl3_ref::f32_slice_to_bf16;
use m3tis_format::weight_patch::{PatchOp, RowBandPlan, WeightPatch};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const CHUNK_ROWS: usize = 4096;

pub(crate) fn load(path: Option<&Path>, arch: &str) -> Result<Option<WeightPatch>> {
    let Some(path) = path else { return Ok(None) };
    let patch = WeightPatch::load(path)?;
    patch.validate_arch(arch)?;
    Ok(Some(patch))
}

fn layout(shape: &[usize], bytes: usize, size: usize) -> Result<(usize, usize)> {
    let Some((&rows, rest)) = shape.split_first() else {
        return Err("empty weight shape".into());
    };
    if bytes == 0 || shape.iter().try_fold(size, |n, &d| n.checked_mul(d)) != Some(bytes) {
        return Err(format!("patch shape {shape:?} does not match {bytes} bytes").into());
    }
    Ok((rows, rest.iter().product()))
}

fn expand(data: &[u16]) -> Vec<f32> {
    data.iter()
        .map(|&b| f32::from_bits((b as u32) << 16))
        .collect()
}

fn narrow(data: &[f32]) -> Result<Vec<u16>> {
    let mut bits = vec![0u16; data.len()];
    f32_slice_to_bf16(data, &mut bits);
    if bits.iter().any(|&b| b & 0x7f80 == 0x7f80) {
        return Err("patch overflows BF16".into());
    }
    Ok(bits)
}

pub(crate) fn read_bf16(stream: &Stream, ptr: CuDevicePtr, n: usize) -> Result<Vec<f32>> {
    let mut bits = vec![0u16; n];
    unsafe {
        stream.dtoh_async(bits.as_mut_ptr().cast(), ptr, n * 2)?;
    }
    stream.synchronize()?;
    Ok(expand(&bits))
}

pub(crate) fn read_f32(stream: &Stream, ptr: CuDevicePtr, n: usize) -> Result<Vec<f32>> {
    let mut values = vec![0f32; n];
    unsafe {
        stream.dtoh_async(values.as_mut_ptr().cast(), ptr, n * 4)?;
    }
    stream.synchronize()?;
    Ok(values)
}

fn write_bf16(stream: &Stream, ptr: CuDevicePtr, data: &[f32]) -> Result<()> {
    let bits = narrow(data)?;
    unsafe {
        stream.htod_async(ptr, bits.as_ptr().cast(), bits.len() * 2)?;
    }
    stream.synchronize()?;
    Ok(())
}

pub fn patch_host_bf16(data: &mut [u16], shape: &[usize], ops: &[&PatchOp]) -> Result<()> {
    if ops.is_empty() {
        return Ok(());
    }
    let (rows, k) = layout(shape, std::mem::size_of_val(data), 2)?;
    let plan = RowBandPlan::new(ops, shape, CHUNK_ROWS, |r, n| -> Result<_> {
        Ok(expand(&data[r * k..(r + n) * k]))
    })?;
    for start in (0..rows).step_by(CHUNK_ROWS) {
        let n = CHUNK_ROWS.min(rows - start);
        if !plan.touches(start, n) {
            continue;
        }
        let dst = &mut data[start * k..(start + n) * k];
        let mut band = expand(dst);
        if plan.apply(&mut band, start)? {
            dst.copy_from_slice(&narrow(&band)?);
        }
    }
    Ok(())
}

pub fn patch_device_bf16(
    stream: &Stream,
    buf: &mut DeviceBuf,
    shape: &[usize],
    ops: &[&PatchOp],
) -> Result<()> {
    patch_device(stream, buf, shape, ops, true)
}
pub fn patch_device_f32(
    stream: &Stream,
    buf: &mut DeviceBuf,
    shape: &[usize],
    ops: &[&PatchOp],
) -> Result<()> {
    patch_device(stream, buf, shape, ops, false)
}

fn patch_device(
    stream: &Stream,
    buf: &mut DeviceBuf,
    shape: &[usize],
    ops: &[&PatchOp],
    bf16: bool,
) -> Result<()> {
    if ops.is_empty() {
        return Ok(());
    }
    let size = if bf16 { 2 } else { 4 };
    let (rows, k) = layout(shape, buf.len(), size)?;
    let read = |r, n| {
        let ptr = buf.at(r * k * size);
        if bf16 {
            read_bf16(stream, ptr, n * k)
        } else {
            read_f32(stream, ptr, n * k)
        }
    };
    let plan = RowBandPlan::new(ops, shape, CHUNK_ROWS, read)?;
    for start in (0..rows).step_by(CHUNK_ROWS) {
        let n = CHUNK_ROWS.min(rows - start);
        if !plan.touches(start, n) {
            continue;
        }
        let mut band = read(start, n)?;
        if plan.apply(&mut band, start)? {
            let dst = buf.at(start * k * size);
            if bf16 {
                write_bf16(stream, dst, &band)?;
            } else {
                unsafe {
                    stream.htod_async(dst, band.as_ptr().cast(), band.len() * 4)?;
                }
                stream.synchronize()?;
            }
        }
    }
    Ok(())
}

pub fn patch_q4_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    w: &mut Q4Weight,
    ops: &[&PatchOp],
) -> Result<Option<DeviceBuf>> {
    patch_quantized(
        ctx,
        stream,
        [w.n, w.k],
        ops,
        |r, n, dst| lin.dequant_q4_rows_to_bf16(stream, w, r, n, dst),
        |r, n, src| {
            lin.pack_bf16_to_q4_into(
                stream,
                src,
                w.qdata.at(r * (w.k / 64) * 32),
                w.scales.at(r * (w.k / 64) * 4),
                n,
                w.k,
            )
        },
    )
}
pub fn patch_q3_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    w: &mut Q3Weight,
    ops: &[&PatchOp],
) -> Result<Option<DeviceBuf>> {
    patch_quantized(
        ctx,
        stream,
        [w.n, w.k],
        ops,
        |r, n, dst| lin.dequant_q3_rows_to_bf16(stream, w, r, n, dst),
        |r, n, src| {
            lin.pack_bf16_to_q3_into(
                stream,
                src,
                w.qdata.at(r * (w.k / 64) * 24),
                w.scales.at(r * (w.k / 64) * 4),
                n,
                w.k,
            )
        },
    )
}

fn patch_quantized(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    shape: [usize; 2],
    ops: &[&PatchOp],
    unpack: impl Fn(usize, usize, CuDevicePtr) -> m3tis_cuda::Result<()>,
    pack: impl Fn(usize, usize, CuDevicePtr) -> m3tis_cuda::Result<()>,
) -> Result<Option<DeviceBuf>> {
    if ops.is_empty() {
        return Ok(None);
    }
    let [rows, k] = shape;
    let promote = ops.iter().any(|op| op.keep_bf16);
    let buf = ctx.alloc_device((if promote { rows } else { rows.min(CHUNK_ROWS) }) * k * 2)?;
    let plan = RowBandPlan::new(ops, &shape, CHUNK_ROWS, |r, n| {
        unpack(r, n, buf.ptr())?;
        read_bf16(stream, buf.ptr(), n * k)
    })?;
    for start in (0..rows).step_by(CHUNK_ROWS) {
        let n = CHUNK_ROWS.min(rows - start);
        let touched = plan.touches(start, n);
        if !touched && !promote {
            continue;
        }
        let ptr = if promote {
            buf.at(start * k * 2)
        } else {
            buf.ptr()
        };
        unpack(start, n, ptr)?;
        if !touched {
            continue;
        }
        let mut band = read_bf16(stream, ptr, n * k)?;
        if plan.apply(&mut band, start)? {
            write_bf16(stream, ptr, &band)?;
            if !promote {
                pack(start, n, ptr)?;
            }
        }
    }
    stream.synchronize()?;
    Ok(promote.then_some(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsp_probe::tests::TempDir;
    use m3tis_format::exl3_ref::bf16_round;
    use m3tis_format::weight_patch::write_f32_safetensors;

    #[test]
    fn gpu_wsp_banded_q4_q3_repack_and_promotion_match_full_f32() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        let dir = TempDir::new("bands");
        let path = dir.0.join("edits.safetensors");
        let (n, k) = (CHUNK_ROWS + 3, 64);
        let original: Vec<_> = (0..n * k)
            .map(|i| ((i * 11 % 91) as f32 - 44.) / 128.)
            .collect();
        let u: Vec<_> = (0..n).map(|i| (i % 13) as f32 / 32.).collect();
        let v: Vec<_> = (0..k).map(|i| (i % 7) as f32 / 16.).collect();
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let id = (n - 1) as u32;
        let ops = r#"[
          {"op":"add_rows","tensor":"w","rows":"r","values":"row"},
          {"op":"add_indices","tensor":"w","indices":"i","values":"one"},
          {"op":"add_low_rank","tensor":"w","u":"u","v":"v"},
          {"op":"ablate_out_dir","tensor":"w","u":"dir"},
          {"op":"scale","tensor":"w","factor":0.75},
          {"op":"ablate_out_dir","tensor":"w","u":"dir","alpha":0.5}
        ]"#;
        WeightPatch::write_safetensors(
            &path,
            ops,
            None,
            None,
            &[
                ("r", "U32", &[1], &id.to_le_bytes()),
                ("row", "F32", &[1, k], &bytes(&v)),
                ("i", "U32", &[1], &(id * k as u32 + 5).to_le_bytes()),
                ("one", "F32", &[1], &1f32.to_le_bytes()),
                ("u", "F32", &[n, 1], &bytes(&u)),
                ("v", "F32", &[k, 1], &bytes(&v)),
                ("dir", "F32", &[n], &bytes(&u)),
            ],
        )
        .unwrap();
        let mut patch = WeightPatch::load(&path).unwrap();
        let src = ctx.alloc_device(n * k * 2).unwrap();
        write_bf16(&stream, src.ptr(), &original).unwrap();
        let tmp = ctx.alloc_device(src.len()).unwrap();
        let download = |buf: &DeviceBuf| {
            let mut bytes = vec![0u8; buf.len()];
            unsafe {
                stream
                    .dtoh_async(bytes.as_mut_ptr(), buf.ptr(), buf.len())
                    .unwrap();
            }
            stream.synchronize().unwrap();
            bytes
        };
        macro_rules! check {
            ($pack:ident,$dequant:ident,$patch:ident) => {{
                for count in [2, patch.ops.len()] {
                    for keep in [false, true] {
                        patch.ops[1].keep_bf16 = keep;
                        let ops: Vec<_> = patch.ops[..count].iter().collect();
                        let mut w = lin.$pack(&ctx, &stream, src.ptr(), n, k).unwrap();
                        let raw = download(&w.qdata);
                        let scales = download(&w.scales);
                        lin.$dequant(&stream, &w, 0, n, tmp.ptr()).unwrap();
                        let mut reference = read_bf16(&stream, tmp.ptr(), n * k).unwrap();
                        for op in &ops {
                            op.apply_f32(&mut reference, &[n, k]).unwrap();
                        }
                        let result = $patch(&ctx, &stream, &lin, &mut w, &ops).unwrap();
                        if keep {
                            let got = read_bf16(&stream, result.unwrap().ptr(), n * k).unwrap();
                            assert!(
                                got.iter()
                                    .zip(&reference)
                                    .all(|(&x, &y)| x == bf16_round(y))
                            );
                            assert_eq!(raw, download(&w.qdata));
                        } else {
                            assert!(result.is_none());
                            write_bf16(&stream, tmp.ptr(), &reference).unwrap();
                            let expected = lin.$pack(&ctx, &stream, tmp.ptr(), n, k).unwrap();
                            let skip = if count == 2 { CHUNK_ROWS } else { 0 };
                            for (original, actual, expected) in [
                                (&raw, &w.qdata, &expected.qdata),
                                (&scales, &w.scales, &expected.scales),
                            ] {
                                let off = skip * (original.len() / n);
                                let got = download(actual);
                                assert!(&got[..off] == &original[..off]);
                                assert!(got[off..] == download(expected)[off..]);
                            }
                        }
                    }
                }
            }};
        }
        check!(pack_bf16_to_q4, dequant_q4_rows_to_bf16, patch_q4_weight);
        check!(pack_bf16_to_q3, dequant_q3_rows_to_bf16, patch_q3_weight);
        write_f32_safetensors(
            &path,
            &[
                ("m3tis_patch_format", "M3TISPAT-v1"),
                ("ops", r#"[{"op":"scale","tensor":"w","per_row":"bad"}]"#),
            ],
            &[("bad", &[1], &[1.])],
        )
        .unwrap();
        let bad = WeightPatch::load(&path).unwrap();
        let mut w = lin.pack_bf16_to_q4(&ctx, &stream, src.ptr(), n, k).unwrap();
        assert!(patch_q4_weight(&ctx, &stream, &lin, &mut w, &[&bad.ops[0]]).is_err());
    }
}
