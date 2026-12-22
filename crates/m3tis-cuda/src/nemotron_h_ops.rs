//! Cascade 3 Nemotron-H operators. Strides count elements. All device storage
//! belongs to the caller and must remain live through stream completion/replay.
//! Mamba projections are FP32 [z (4096), xBC (6144), dt (64), padding...].

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, DeviceBuf, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

pub const INNER: usize = 4096;
pub const CONV_DIM: usize = 6144;
pub const PROJ_DIM: usize = INNER + CONV_DIM + 64;
pub const STATE_SIZE: usize = INNER * 128;
const Q_HEADS: usize = 32;
const MAX_SPLITS: usize = 128;

/// Three FP32 vectors of length 64 and the post-softplus time-step limits.
#[derive(Clone, Copy)]
pub struct SsdParams {
    pub a_log: CuDevicePtr,
    pub d: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
    pub dt_min: f32,
    pub dt_max: f32,
}

impl SsdParams {
    pub fn new(a_log: CuDevicePtr, d: CuDevicePtr, dt_bias: CuDevicePtr) -> Self {
        Self {
            a_log,
            d,
            dt_bias,
            dt_min: 0.0,
            dt_max: f32::INFINITY,
        }
    }
}

/// Separate, contiguous BF16 K and V arrays, each [capacity, 2, 128].
#[derive(Clone, Copy)]
pub struct NemotronHKv {
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub capacity: usize,
}

impl NemotronHKv {
    fn check(self, rows: usize, pos0: usize, ctrl: CuDevicePtr) {
        assert!((1..=i32::MAX as usize).contains(&self.capacity));
        assert!((1..=self.capacity).contains(&rows));
        assert!(ctrl != 0 || pos0 <= self.capacity - rows);
    }
}

macro_rules! kernels {
    ($($field:ident),+ $(,)?) => {
        pub struct NemotronHOps {
            $($field: CudaFunction,)+
            _module: CudaModule,
        }
        impl NemotronHOps {
            pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
                let module = ctx.load_module(include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_h_ops.cubin")))?;
                Ok(Self {
                    $($field: module.function(concat!("m3tis_nh_", stringify!($field)))?,)+
                    _module: module,
                })
            }
        }
    };
}
kernels!(
    conv1d_silu_step,
    conv1d_silu_prefill,
    ssd_step,
    ssd_prefill,
    rmsnorm_gated,
    relu2_bf16,
    sigmoid_router_topk,
    residual_add_bf16,
    kv_write,
    gqa_decode,
    gqa_merge,
    gqa_prefill,
);

// CUDA copies the argument values during cuLaunchKernel, including during capture.
macro_rules! launch {
    ($f:expr, $s:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {{
        unsafe {
            $f.launch($grid, ($threads, 1, 1), 0, $s,
                &mut [$(&($arg) as *const _ as *mut c_void),+])
        }
    }};
}

fn check_proj(stride: usize, rows: usize) {
    assert!((PROJ_DIM..=i32::MAX as usize).contains(&stride));
    assert!((1..=i32::MAX as usize / 8).contains(&rows));
}

#[allow(clippy::too_many_arguments)]
impl NemotronHOps {
    /// FP32 w[6144,4] (oldest first), bias[6144], state[3,6144], out[6144].
    /// w must be 16-byte aligned. State is read and updated in place.
    pub fn conv1d_silu_step(
        &self,
        s: &Stream,
        proj: CuDevicePtr,
        w: CuDevicePtr,
        bias: CuDevicePtr,
        state: CuDevicePtr,
        out: CuDevicePtr,
        stride: usize,
    ) -> Result<()> {
        check_proj(stride, 1);
        assert_eq!(w % 16, 0);
        launch!(
            self.conv1d_silu_step,
            s,
            (48, 1, 1),
            128,
            proj,
            w,
            bias,
            state,
            out,
            stride as i32
        )
    }

    /// As in conv1d_silu_step, for rows consecutive tokens. Output [rows,6144].
    pub fn conv1d_silu_prefill(
        &self,
        s: &Stream,
        proj: CuDevicePtr,
        w: CuDevicePtr,
        bias: CuDevicePtr,
        state: CuDevicePtr,
        out: CuDevicePtr,
        stride: usize,
        rows: usize,
    ) -> Result<()> {
        check_proj(stride, rows);
        assert_eq!(w % 16, 0);
        launch!(
            self.conv1d_silu_prefill,
            s,
            (48, 1, 1),
            128,
            proj,
            w,
            bias,
            state,
            out,
            stride as i32,
            rows as i32
        )
    }

    /// FP32 xbc[6144] and in-place state[64,64,128] must be 16-byte aligned.
    /// Writes FP32 y[4096] including the D skip, before gating.
    pub fn ssd_step(
        &self,
        s: &Stream,
        proj: CuDevicePtr,
        xbc: CuDevicePtr,
        p: SsdParams,
        state: CuDevicePtr,
        y: CuDevicePtr,
        stride: usize,
    ) -> Result<()> {
        check_proj(stride, 1);
        assert!((xbc | state) % 16 == 0 && p.dt_min <= p.dt_max);
        launch!(
            self.ssd_step,
            s,
            (1024, 1, 1),
            128,
            proj,
            xbc,
            p.a_log,
            p.d,
            p.dt_bias,
            state,
            y,
            stride as i32,
            p.dt_min,
            p.dt_max
        )
    }

    /// As in ssd_step, for xbc[rows,6144] and y[rows,4096].
    pub fn ssd_prefill(
        &self,
        s: &Stream,
        proj: CuDevicePtr,
        xbc: CuDevicePtr,
        p: SsdParams,
        state: CuDevicePtr,
        y: CuDevicePtr,
        stride: usize,
        rows: usize,
    ) -> Result<()> {
        check_proj(stride, rows);
        assert!((xbc | state) % 16 == 0 && p.dt_min <= p.dt_max);
        launch!(
            self.ssd_prefill,
            s,
            (1024, 1, 1),
            128,
            proj,
            xbc,
            p.a_log,
            p.d,
            p.dt_bias,
            state,
            y,
            stride as i32,
            p.dt_min,
            p.dt_max,
            rows as i32
        )
    }

    /// RMSNorm over groups of 512 after y * SiLU(z). FP32 weight[4096],
    /// BF16 out[rows,4096]. Cascade uses eps = 1e-5.
    pub fn rmsnorm_gated(
        &self,
        s: &Stream,
        y: CuDevicePtr,
        proj: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        stride: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        check_proj(stride, rows);
        assert!(eps > 0.0);
        launch!(
            self.rmsnorm_gated,
            s,
            ((rows * 8) as u32, 1, 1),
            128,
            y,
            proj,
            weight,
            out,
            stride as i32,
            eps
        )
    }

    /// FP32 logits[rows,experts] and bias[experts] -> i32 picks and FP32
    /// weights [rows,k]. Bias affects selection only. Cascade uses k=6, scale=2.5.
    pub fn sigmoid_router_topk(
        &self,
        s: &Stream,
        logits: CuDevicePtr,
        bias: CuDevicePtr,
        picks: CuDevicePtr,
        weights: CuDevicePtr,
        rows: usize,
        experts: usize,
        k: usize,
        scale: f32,
    ) -> Result<()> {
        assert!((1..=i32::MAX as usize).contains(&rows));
        assert!((1..=512).contains(&experts) && (1..=experts.min(16)).contains(&k));
        launch!(
            self.sigmoid_router_topk,
            s,
            (rows as u32, 1, 1),
            32,
            logits,
            bias,
            picks,
            weights,
            experts as i32,
            k as i32,
            scale
        )
    }

    /// Unclamped BF16 ReLU squared. Zero all padding, including in place.
    pub fn relu2_bf16(
        &self,
        s: &Stream,
        x: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        logical_cols: usize,
        stride_cols: usize,
    ) -> Result<()> {
        assert!(logical_cols <= stride_cols && rows > 0 && stride_cols > 0);
        let count = i32::try_from(rows.checked_mul(stride_cols).unwrap()).unwrap();
        launch!(
            self.relu2_bf16,
            s,
            ((count as u32).div_ceil(256), 1, 1),
            256,
            x,
            out,
            count,
            logical_cols as i32,
            stride_cols as i32
        )
    }

    /// In-place BF16 x += a + b with one final rounding. Pass zero to omit b.
    pub fn residual_add_bf16(
        &self,
        s: &Stream,
        x: CuDevicePtr,
        a: CuDevicePtr,
        b: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        assert!((1..=i32::MAX as usize).contains(&count));
        launch!(
            self.residual_add_bf16,
            s,
            ((count as u32).div_ceil(256), 1, 1),
            256,
            x,
            a,
            b,
            count as i32
        )
    }

    /// Write BF16 k,v[rows,2,128]. Nonzero ctrl points at a device i32
    /// overriding pos0. Invalid replay positions leave cache and output untouched.
    pub fn nope_gqa_kv_write(
        &self,
        s: &Stream,
        k: CuDevicePtr,
        v: CuDevicePtr,
        cache: NemotronHKv,
        rows: usize,
        pos0: usize,
        ctrl: CuDevicePtr,
    ) -> Result<()> {
        cache.check(rows, pos0, ctrl);
        launch!(
            self.kv_write,
            s,
            (rows as u32, 1, 1),
            256,
            k,
            v,
            cache.k,
            cache.v,
            rows as i32,
            pos0 as i32,
            cache.capacity as i32,
            ctrl
        )
    }

    /// Bytes of reusable FP32 split-KV scratch for at most eight queries.
    pub fn gqa_decode_scratch_bytes(rows: usize) -> usize {
        assert!((1..=8).contains(&rows));
        rows * Q_HEADS * MAX_SPLITS * (128 + 2) * 4
    }

    /// Causal split-KV. Write the new KV first. BF16 q and out[rows,32,128].
    /// As for nope_gqa_kv_write, ctrl[0] overrides pos0 during replay.
    pub fn nope_gqa_decode(
        &self,
        s: &Stream,
        q: CuDevicePtr,
        cache: NemotronHKv,
        out: CuDevicePtr,
        scratch: &DeviceBuf,
        rows: usize,
        pos0: usize,
        ctrl: CuDevicePtr,
    ) -> Result<()> {
        cache.check(rows, pos0, ctrl);
        assert!(scratch.len() >= Self::gqa_decode_scratch_bytes(rows));
        let splits = MAX_SPLITS.min(cache.capacity.div_ceil(16)) as i32;
        let queries = (rows * Q_HEADS) as u32;
        launch!(
            self.gqa_decode,
            s,
            ((splits as u32).div_ceil(4), queries, 1),
            128,
            q,
            cache.k,
            cache.v,
            scratch.ptr(),
            rows as i32,
            pos0 as i32,
            cache.capacity as i32,
            ctrl,
            splits
        )?;
        launch!(
            self.gqa_merge,
            s,
            (queries, 1, 1),
            128,
            scratch.ptr(),
            out,
            rows as i32,
            pos0 as i32,
            cache.capacity as i32,
            ctrl,
            splits
        )
    }

    /// Causal attention over cached prefix and new KV. BF16 q and out[rows,32,128].
    pub fn nope_gqa_prefill(
        &self,
        s: &Stream,
        q: CuDevicePtr,
        cache: NemotronHKv,
        out: CuDevicePtr,
        rows: usize,
        pos0: usize,
    ) -> Result<()> {
        cache.check(rows, pos0, 0);
        assert!(rows <= i32::MAX as usize / Q_HEADS);
        let queries = (rows * Q_HEADS) as u32;
        let (blocks, threads) = if pos0 + rows <= 128 {
            (queries / 4, 128)
        } else {
            (queries, 512)
        };
        launch!(
            self.gqa_prefill,
            s,
            (blocks, 1, 1),
            threads,
            q,
            cache.k,
            cache.v,
            out,
            pos0 as i32
        )
    }
}

#[cfg(test)]
pub(crate) mod test_device {
    use super::*;

    pub fn upload<T: Copy>(ctx: &Arc<CudaContext>, s: &Stream, data: &[T]) -> DeviceBuf {
        let buf = ctx.alloc_device(std::mem::size_of_val(data)).unwrap();
        unsafe {
            s.htod_async(buf.ptr(), data.as_ptr().cast(), buf.len())
                .unwrap()
        };
        s.synchronize().unwrap();
        buf
    }

    pub fn read<T: Default + Copy>(s: &Stream, buf: &DeviceBuf) -> Vec<T> {
        assert_eq!(buf.len() % size_of::<T>(), 0);
        let mut data = vec![T::default(); buf.len() / size_of::<T>()];
        unsafe {
            s.dtoh_async(data.as_mut_ptr().cast(), buf.ptr(), buf.len())
                .unwrap()
        };
        s.synchronize().unwrap();
        data
    }

    // Ordinary tests (including sanitizer runs) exercise each path once.
    // M3TIS_NH_BENCH=1 adds five batches of warmed CUDA-event measurements.
    pub fn timing(s: &Stream, name: &str, repeats: usize, run: impl Fn()) {
        run();
        s.synchronize().unwrap();
        if std::env::var_os("M3TIS_NH_BENCH").is_none() {
            return;
        }
        let api = &s.ctx.api;
        let event = || {
            let mut raw = std::ptr::null_mut();
            unsafe {
                api.check((api.cuEventCreate)(&mut raw, 0), "cuEventCreate")
                    .unwrap()
            };
            crate::Event {
                ctx: Arc::clone(&s.ctx),
                raw,
            }
        };
        let (start, stop) = (event(), event());
        let mut us = [0.; 5];
        for sample in &mut us {
            start.record(s).unwrap();
            for _ in 0..repeats {
                run();
            }
            stop.record(s).unwrap();
            stop.synchronize().unwrap();
            let mut ms = 0f32;
            unsafe {
                api.check(
                    (api.cuEventElapsedTime)(&mut ms, start.raw, stop.raw),
                    "cuEventElapsedTime",
                )
                .unwrap();
            }
            *sample = ms as f64 * 1000. / repeats as f64;
        }
        us.sort_by(f64::total_cmp);
        println!(
            "{name} us/call median {:.2} range {:.2}..{:.2} (5x{repeats})",
            us[2], us[0], us[4]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::test_device::*;
    use super::*;
    use m3tis_format::exl3_ref::f32_to_bf16;

    const STRIDE: usize = 10368;

    fn gpu() -> (Arc<CudaContext>, Stream, NemotronHOps) {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let ops = NemotronHOps::load(&ctx).unwrap();
        (ctx, stream, ops)
    }

    fn data(n: usize, mut seed: u32, amplitude: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32 / 2147483648.) * amplitude
            })
            .collect()
    }

    fn bf(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }

    fn check(name: &str, actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
        assert_eq!(actual.len(), expected.len());
        let (mut aa, mut bb, mut ab, mut max) = (0., 0., 0., 0.0_f64);
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            let a = a as f64;
            let diff = (a - b).abs();
            assert!(
                diff <= atol + rtol * b.abs(),
                "{name}[{i}] got {a}, expected {b}"
            );
            max = max.max(diff);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
        let cos = ab / (aa * bb).sqrt();
        println!("{name} max_abs={max:.8e} cos={cos:.10}");
        assert!(cos >= if rtol == 0. { 0.999999 } else { 0.99999 });
    }

    #[test]
    fn conv1d_silu_step_and_prefill_nonzero_history() {
        let (ctx, s, ops) = gpu();
        let w = data(CONV_DIM * 4, 1, 0.75);
        let bias = data(CONV_DIM, 2, 0.3);
        let history = data(CONV_DIM * 3, 3, 1.0);
        let dw = upload(&ctx, &s, &w);
        let db = upload(&ctx, &s, &bias);
        for (rows, stride) in [(1, STRIDE), (2, PROJ_DIM), (129, STRIDE)] {
            let proj = data(rows * stride, 4, 1.0);
            let input = upload(&ctx, &s, &proj);
            let state = upload(&ctx, &s, &history);
            let step_state = upload(&ctx, &s, &history);
            let out = ctx.alloc_device(rows * CONV_DIM * 4).unwrap();
            let step = ctx.alloc_device(out.len()).unwrap();
            ops.conv1d_silu_prefill(
                &s,
                input.ptr(),
                dw.ptr(),
                db.ptr(),
                state.ptr(),
                out.ptr(),
                stride,
                rows,
            )
            .unwrap();
            let mut raw = history.clone();
            let mut expected = Vec::with_capacity(rows * CONV_DIM);
            for t in 0..rows {
                ops.conv1d_silu_step(
                    &s,
                    input.at(t * stride * 4),
                    dw.ptr(),
                    db.ptr(),
                    step_state.ptr(),
                    step.at(t * CONV_DIM * 4),
                    stride,
                )
                .unwrap();
                let offset = t * stride + INNER;
                raw.extend_from_slice(&proj[offset..offset + CONV_DIM]);
                for c in 0..CONV_DIM {
                    let mut y = bias[c] as f64;
                    for k in 0..4 {
                        y += raw[(t + k) * CONV_DIM + c] as f64 * w[c * 4 + k] as f64;
                    }
                    expected.push(y / (1. + (-y).exp()));
                }
            }
            let actual = read::<f32>(&s, &out);
            assert_eq!(actual, read::<f32>(&s, &step));
            for st in [&state, &step_state] {
                assert_eq!(read::<f32>(&s, st), &raw[rows * CONV_DIM..]);
            }
            check(&format!("conv T={rows}"), &actual, &expected, 1e-5, 0.);
            if rows == 1 {
                timing(&s, "conv step", 32, || {
                    ops.conv1d_silu_step(
                        &s,
                        input.ptr(),
                        dw.ptr(),
                        db.ptr(),
                        state.ptr(),
                        out.ptr(),
                        stride,
                    )
                    .unwrap()
                });
            } else if rows == 129 {
                timing(&s, "conv prefill T=129", 16, || {
                    ops.conv1d_silu_prefill(
                        &s,
                        input.ptr(),
                        dw.ptr(),
                        db.ptr(),
                        state.ptr(),
                        out.ptr(),
                        stride,
                        rows,
                    )
                    .unwrap()
                });
            }
        }
    }

    #[test]
    fn ssd_step_graph_and_prefill_fp64() {
        let (ctx, s, ops) = gpu();
        let a = data(64, 7, 1.);
        let d = data(64, 8, 1.);
        let bias = data(64, 9, 1.);
        let da = upload(&ctx, &s, &a);
        let dd = upload(&ctx, &s, &d);
        let db = upload(&ctx, &s, &bias);
        let params = SsdParams::new(da.ptr(), dd.ptr(), db.ptr());
        let initial = data(STATE_SIZE, 10, 0.2);
        let xbc = data(260 * CONV_DIM, 11, 0.15);
        let mut proj = data(260 * STRIDE, 12, 2.);
        for row in proj.chunks_exact_mut(STRIDE) {
            row[PROJ_DIM - 64] = 24.;
            row[PROJ_DIM - 63] = -40.;
            row[PROJ_DIM..].fill(f32::NAN);
        }
        let dp = upload(&ctx, &s, &proj);
        let dx = upload(&ctx, &s, &xbc);
        let step_proj = ctx.alloc_device(STRIDE * 4).unwrap();
        let step_xbc = ctx.alloc_device(CONV_DIM * 4).unwrap();
        let step_y = ctx.alloc_device(INNER * 4).unwrap();
        for rows in [1, 127, 128, 129, 260] {
            let p = if rows == 129 {
                SsdParams {
                    dt_min: 0.2,
                    dt_max: 0.6,
                    ..params
                }
            } else {
                params
            };
            let state = upload(&ctx, &s, &initial);
            let step_state = upload(&ctx, &s, &initial);
            let out = ctx.alloc_device(rows * INNER * 4).unwrap();
            let step = ctx.alloc_device(out.len()).unwrap();
            ops.ssd_prefill(
                &s,
                dp.ptr(),
                dx.ptr(),
                p,
                state.ptr(),
                out.ptr(),
                STRIDE,
                rows,
            )
            .unwrap();
            s.begin_capture().unwrap();
            ops.ssd_step(
                &s,
                step_proj.ptr(),
                step_xbc.ptr(),
                p,
                step_state.ptr(),
                step_y.ptr(),
                STRIDE,
            )
            .unwrap();
            let graph = s.end_capture_instantiate().unwrap();
            for t in 0..rows {
                s.dtod_async(step_proj.ptr(), dp.at(t * STRIDE * 4), step_proj.len())
                    .unwrap();
                s.dtod_async(step_xbc.ptr(), dx.at(t * CONV_DIM * 4), step_xbc.len())
                    .unwrap();
                graph.launch(&s).unwrap();
                s.dtod_async(step.at(t * INNER * 4), step_y.ptr(), step_y.len())
                    .unwrap();
            }
            let mut reference: Vec<_> = initial.iter().map(|&x| x as f64).collect();
            let mut y = Vec::with_capacity(rows * INNER);
            for t in 0..rows {
                let row = &xbc[t * CONV_DIM..];
                for h in 0..64 {
                    let u = proj[t * STRIDE + 10240 + h] as f64 + bias[h] as f64;
                    let dt = (if u > 20. { u } else { u.exp().ln_1p() })
                        .clamp(p.dt_min as f64, p.dt_max as f64);
                    let decay = (-dt * (a[h] as f64).exp()).exp();
                    let bc = &row[INNER + (h / 8) * 128..];
                    for hp in h * 64..(h + 1) * 64 {
                        let x = row[hp] as f64;
                        let mut val = d[h] as f64 * x;
                        for n in 0..128 {
                            let cell = &mut reference[hp * 128 + n];
                            *cell = decay * *cell + dt * bc[n] as f64 * x;
                            val += *cell * bc[1024 + n] as f64;
                        }
                        y.push(val);
                    }
                }
            }
            let actual = read::<f32>(&s, &out);
            let final_state = read::<f32>(&s, &state);
            assert_eq!(
                actual,
                read::<f32>(&s, &step),
                "step vs prefill outputs T={rows}"
            );
            assert_eq!(
                final_state,
                read::<f32>(&s, &step_state),
                "step vs prefill state T={rows}"
            );
            check(&format!("ssd y T={rows}"), &actual, &y, 1e-4, 0.);
            check(
                &format!("ssd state T={rows}"),
                &final_state,
                &reference,
                1e-4,
                0.,
            );
        }
    }

    #[test]
    fn rmsnorm_gated_fp64() {
        let (ctx, s, ops) = gpu();
        let rows = 4;
        let y = data(rows * INNER, 16, 1.);
        let mut proj = data(rows * STRIDE, 17, 3.);
        for row in proj.chunks_mut(STRIDE) {
            row[INNER..].fill(f32::NAN);
        }
        let weight = data(INNER, 18, 1.5);
        let dy = upload(&ctx, &s, &y);
        let dp = upload(&ctx, &s, &proj);
        let dw = upload(&ctx, &s, &weight);
        let out = ctx.alloc_device(rows * INNER * 2).unwrap();
        ops.rmsnorm_gated(
            &s,
            dy.ptr(),
            dp.ptr(),
            dw.ptr(),
            out.ptr(),
            STRIDE,
            rows,
            1e-5,
        )
        .unwrap();
        let mut want = Vec::new();
        for t in 0..rows {
            for start in (0..INNER).step_by(512) {
                let u: Vec<_> = (start..start + 512)
                    .map(|j| {
                        let z = proj[t * STRIDE + j] as f64;
                        y[t * INNER + j] as f64 * z / (1. + (-z).exp())
                    })
                    .collect();
                let rms = (u.iter().map(|x| x * x).sum::<f64>() / 512. + 1e-5).sqrt();
                want.extend(
                    u.iter()
                        .enumerate()
                        .map(|(j, x)| x / rms * weight[start + j] as f64),
                );
            }
        }
        let got: Vec<_> = read::<u16>(&s, &out).into_iter().map(bf).collect();
        check("gated norm", &got, &want, 1e-7, 0.004);
    }

    #[test]
    fn relu2_mask_and_residual_bf16() {
        let (ctx, s, ops) = gpu();
        for (logical, stride) in [(1856, 1920), (3712, 3712)] {
            let x: Vec<_> = data(3 * stride, 22, 64.)
                .into_iter()
                .map(f32_to_bf16)
                .collect();
            let dx = upload(&ctx, &s, &x);
            let mut want: Vec<_> = x
                .iter()
                .enumerate()
                .map(|(i, &u)| {
                    let a = if i % stride < logical {
                        bf(u).max(0.)
                    } else {
                        0.
                    };
                    f32_to_bf16(a * a)
                })
                .collect();
            ops.relu2_bf16(&s, dx.ptr(), dx.ptr(), 3, logical, stride)
                .unwrap();
            assert_eq!(read::<u16>(&s, &dx), want);
            let a = upload(&ctx, &s, &x);
            for b in [0, a.ptr()] {
                ops.residual_add_bf16(&s, dx.ptr(), a.ptr(), b, x.len())
                    .unwrap();
                for (val, &u) in want.iter_mut().zip(&x) {
                    *val = f32_to_bf16(bf(*val) + bf(u) * if b == 0 { 1. } else { 2. });
                }
                assert_eq!(read::<u16>(&s, &dx), want);
            }
        }
    }

    #[test]
    fn sigmoid_router_topk_fp64() {
        let (ctx, s, ops) = gpu();
        for (experts, k) in [(1, 1), (128, 6), (511, 16), (512, 16)] {
            let rows = 3;
            let mut logits = vec![0f32; rows * experts];
            let mut bias = vec![0f32; experts];
            if experts > 1 {
                // Many tied scores including ties across lanes. The last expert
                // has a negative logit but is ranked first by correction alone.
                bias[experts - 1] = 1.1;
                for e in 0..experts {
                    logits[experts + e] = -(e as f32) * 0.01 - 0.25;
                    logits[2 * experts + e] = -55.;
                }
            }
            let dl = upload(&ctx, &s, &logits);
            let db = upload(&ctx, &s, &bias);
            let ids = ctx.alloc_device(rows * k * 4).unwrap();
            let weights = ctx.alloc_device(ids.len()).unwrap();
            ops.sigmoid_router_topk(
                &s,
                dl.ptr(),
                db.ptr(),
                ids.ptr(),
                weights.ptr(),
                rows,
                experts,
                k,
                2.5,
            )
            .unwrap();
            let got = read::<i32>(&s, &ids);
            let w = read::<f32>(&s, &weights);
            for r in 0..rows {
                let prob = |i: usize| 1. / (1. + (-(logits[r * experts + i] as f64)).exp());
                let mut order: Vec<_> = (0..experts).collect();
                let score = |i: usize| prob(i) + bias[i] as f64;
                order.sort_by(|&i, &j| score(j).total_cmp(&score(i)).then(i.cmp(&j)));
                let sum = order[..k].iter().map(|&i| prob(i)).sum::<f64>();
                for (j, &e) in order[..k].iter().enumerate() {
                    assert_eq!(got[r * k + j], e as i32);
                    assert!((w[r * k + j] as f64 - 2.5 * prob(e) / (sum + 1e-20)).abs() < 1e-6);
                }
            }
        }
    }

    fn attention_reference(q: &[u16], k: &[u16], v: &[u16], pos: usize) -> Vec<f64> {
        let mut out = vec![0.; q.len()];
        for (idx, query) in q.chunks_exact(128).enumerate() {
            let kv = idx % 32 / 16;
            let len = pos + idx / 32 + 1;
            let mut scores: Vec<_> = (0..len)
                .map(|t| {
                    let key = &k[(t * 2 + kv) * 128..];
                    query
                        .iter()
                        .zip(key)
                        .map(|(&x, &y)| bf(x) as f64 * bf(y) as f64)
                        .sum::<f64>()
                        / 128f64.sqrt()
                })
                .collect();
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for x in &mut scores {
                *x = (*x - mx).exp();
            }
            let sum = scores.iter().sum::<f64>();
            for (t, w) in scores.iter().enumerate() {
                let val = &v[(t * 2 + kv) * 128..];
                for j in 0..128 {
                    out[idx * 128 + j] += w / sum * bf(val[j]) as f64;
                }
            }
        }
        out
    }

    #[test]
    fn nope_gqa_kv_write_decode_graph_and_prefill_fp64() {
        let (ctx, s, ops) = gpu();
        let rows = 8;
        let scratch = ctx
            .alloc_device(NemotronHOps::gqa_decode_scratch_bytes(rows))
            .unwrap();
        for pos in [0, 15, 123, 2048] {
            let capacity = pos + rows;
            let vals = |n, seed| {
                data(n, seed, 1.5)
                    .into_iter()
                    .map(f32_to_bf16)
                    .collect::<Vec<_>>()
            };
            let q = vals(rows * 4096, 23);
            let k = vals(capacity * 256, 24);
            let v = vals(capacity * 256, 25);
            let expected = attention_reference(&q, &k, &v, pos);
            let dq = upload(&ctx, &s, &q);
            let dk = upload(&ctx, &s, &k);
            let dv = upload(&ctx, &s, &v);
            let kc = ctx.alloc_device(dk.len()).unwrap();
            let vc = ctx.alloc_device(dv.len()).unwrap();
            let cache = NemotronHKv {
                k: kc.ptr(),
                v: vc.ptr(),
                capacity,
            };
            let out = ctx.alloc_device(dq.len()).unwrap();
            let decode = ctx.alloc_device(dq.len()).unwrap();
            let step = ctx.alloc_device(dq.len()).unwrap();
            let ctrl = ctx.alloc_device(4).unwrap();
            // Install the prefix separately. Poison all new rows before each write.
            let reset = || {
                for (dst, src) in [(&kc, &dk), (&vc, &dv)] {
                    s.memset_d32_async(dst.ptr(), 0x7fc07fc0, dst.len() / 4)
                        .unwrap();
                    if pos > 0 {
                        s.dtod_async(dst.ptr(), src.ptr(), pos * 512).unwrap();
                    }
                }
            };
            reset();
            ops.nope_gqa_kv_write(&s, dk.at(pos * 512), dv.at(pos * 512), cache, rows, pos, 0)
                .unwrap();
            ops.nope_gqa_prefill(&s, dq.ptr(), cache, out.ptr(), rows, pos)
                .unwrap();
            ops.nope_gqa_decode(&s, dq.ptr(), cache, decode.ptr(), &scratch, rows, pos, 0)
                .unwrap();
            assert_eq!(read::<u16>(&s, &kc), k);
            assert_eq!(read::<u16>(&s, &vc), v);
            reset();
            let sq = ctx.alloc_device(8192).unwrap();
            let sk = ctx.alloc_device(512).unwrap();
            let sv = ctx.alloc_device(512).unwrap();
            let sy = ctx.alloc_device(8192).unwrap();
            s.begin_capture().unwrap();
            ops.nope_gqa_kv_write(&s, sk.ptr(), sv.ptr(), cache, 1, 0, ctrl.ptr())
                .unwrap();
            ops.nope_gqa_decode(&s, sq.ptr(), cache, sy.ptr(), &scratch, 1, 0, ctrl.ptr())
                .unwrap();
            let graph = s.end_capture_instantiate().unwrap();
            for t in 0..rows {
                s.memset_d32_async(ctrl.ptr(), (pos + t) as u32, 1).unwrap();
                s.dtod_async(sq.ptr(), dq.at(t * 8192), 8192).unwrap();
                s.dtod_async(sk.ptr(), dk.at((pos + t) * 512), 512).unwrap();
                s.dtod_async(sv.ptr(), dv.at((pos + t) * 512), 512).unwrap();
                graph.launch(&s).unwrap();
                s.dtod_async(step.at(t * 8192), sy.ptr(), 8192).unwrap();
            }
            assert_eq!(read::<u16>(&s, &kc), k);
            assert_eq!(read::<u16>(&s, &vc), v);
            assert_eq!(read::<u16>(&s, &step), read::<u16>(&s, &decode));
            for (label, buf) in [("prefill", &out), ("decode", &decode)] {
                let got: Vec<_> = read::<u16>(&s, buf).into_iter().map(bf).collect();
                check(
                    &format!("GQA {label} pos={pos}"),
                    &got,
                    &expected,
                    2e-6,
                    0.004,
                );
            }
            // Replaying out of bounds must not read the cache or overwrite output.
            s.memset_d32_async(ctrl.ptr(), capacity as u32, 1).unwrap();
            s.memset_d32_async(sy.ptr(), 0x12341234, sy.len() / 4)
                .unwrap();
            graph.launch(&s).unwrap();
            assert!(read::<u16>(&s, &sy).iter().all(|&v| v == 0x1234));
            assert_eq!(read::<u16>(&s, &kc), k);
            assert_eq!(read::<u16>(&s, &vc), v);
            timing(&s, &format!("gqa decode rows=1 pos={pos}"), 32, || {
                ops.nope_gqa_decode(&s, dq.ptr(), cache, sy.ptr(), &scratch, 1, pos, 0)
                    .unwrap()
            });
            timing(&s, &format!("gqa prefill rows=8 pos={pos}"), 8, || {
                ops.nope_gqa_prefill(&s, dq.ptr(), cache, out.ptr(), rows, pos)
                    .unwrap()
            });
        }
    }

    #[test]
    fn ssd_throughput() {
        let (ctx, s, ops) = gpu();
        let proj = upload(&ctx, &s, &data(2048 * STRIDE, 41, 1.));
        let xbc = upload(&ctx, &s, &data(2048 * CONV_DIM, 42, 0.15));
        let state = upload(&ctx, &s, &data(STATE_SIZE, 43, 0.2));
        let y = ctx.alloc_device(2048 * INNER * 4).unwrap();
        let params = upload(&ctx, &s, &data(192, 44, 1.));
        let p = SsdParams::new(params.ptr(), params.at(256), params.at(512));
        timing(&s, "ssd step", 64, || {
            ops.ssd_step(&s, proj.ptr(), xbc.ptr(), p, state.ptr(), y.ptr(), STRIDE)
                .unwrap()
        });
        for rows in [128, 512, 2048] {
            s.memset_d32_async(y.ptr(), 0x7fc00000, rows * INNER)
                .unwrap();
            timing(&s, &format!("ssd prefill T={rows}"), 4, || {
                ops.ssd_prefill(
                    &s,
                    proj.ptr(),
                    xbc.ptr(),
                    p,
                    state.ptr(),
                    y.ptr(),
                    STRIDE,
                    rows,
                )
                .unwrap()
            });
            let result = read::<f32>(&s, &y);
            assert!(
                result[..rows * INNER]
                    .chunks_exact(INNER)
                    .all(|row| row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != 0.))
            );
        }
    }

    #[test]
    fn sigmoid_router_topk_nan_safety() {
        let (ctx, s, ops) = gpu();
        for (experts, k) in [(8usize, 2usize), (128, 6)] {
            // Row 0: all NaN logits; Row 1: mixed NaN + valid logits.
            let mut logits = vec![f32::NAN; 2 * experts];
            logits[experts + 2] = 1.5;
            logits[experts + 5] = 0.5;
            let bias = vec![0.0f32; experts];
            let dl = upload(&ctx, &s, &logits);
            let db = upload(&ctx, &s, &bias);
            let picks = ctx.alloc_device(2 * k * 4).unwrap();
            let weights = ctx.alloc_device(2 * k * 4).unwrap();
            ops.sigmoid_router_topk(
                &s,
                dl.ptr(),
                db.ptr(),
                picks.ptr(),
                weights.ptr(),
                2,
                experts,
                k,
                2.5,
            )
            .unwrap();
            let got_picks = read::<i32>(&s, &picks);
            let got_wts = read::<f32>(&s, &weights);
            for row in 0..2 {
                let rp = &got_picks[row * k..(row + 1) * k];
                let rw = &got_wts[row * k..(row + 1) * k];
                let mut seen = std::collections::HashSet::new();
                for (&e, &w) in rp.iter().zip(rw.iter()) {
                    assert!(
                        e >= 0 && (e as usize) < experts,
                        "out-of-bounds expert {e} for experts={experts}"
                    );
                    assert!(seen.insert(e), "duplicate expert {e} in row {row}: {rp:?}");
                    assert!(w.is_finite(), "non-finite router weight {w} in row {row}");
                }
            }
            // Row 0 (all NaN) breaks ties deterministically by lowest ID: 0..k.
            assert_eq!(got_picks[..k], (0..k as i32).collect::<Vec<_>>());
            // Row 1 picks the two valid experts (2, 5) first.
            assert_eq!(got_picks[k], 2);
            assert_eq!(got_picks[k + 1], 5);
        }
    }
}
