//! Offline Mistral 5, ERNIE-5.5 and DeepSeek-V4 sub-expert pruning. Only ReapPpSolver::new loads the
//! numerical libraries. The inference kernels have no cuBLAS/cuSOLVER dependency.
mod linalg;
use crate::{CudaContext, CudaModule, DeviceBuf, Stream};
use linalg::{Factor, Linalg, Ops};
use std::{error::Error, ffi::c_void, sync::Arc};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Raw W1 [hidden, lat] and W2 [lat, hidden], plus the rows routed to this expert.
#[derive(Clone, Copy)]
pub struct ExpertInput<'a> {
    pub lat: usize,
    pub hidden: usize,
    pub w1_nib: &'a [u8],
    pub w1_sc: &'a [u8],
    pub w2_nib: &'a [u8],
    pub w2_sc: &'a [u8],
    pub x_bf16: &'a [u16],
    pub g_f32: &'a [f32],
    pub clamp_scale: f32,
}

/// Native ERNIE-5.5 gate/up [inter, lat], down [lat, inter] and token-major routes.
#[derive(Clone, Copy)]
pub struct ErnieExpertInput<'a> {
    pub lat: usize,
    pub inter: usize,
    pub w_gate_nib: &'a [u8],
    pub w_gate_sc: &'a [u8],
    pub w_up_nib: &'a [u8],
    pub w_up_sc: &'a [u8],
    pub w_down_nib: &'a [u8],
    pub w_down_sc: &'a [u8],
    pub x_bf16: &'a [u16],
    pub g_f32: &'a [f32],
    pub beta: f32,
    pub linear_beta: f32,
}

impl ErnieExpertInput<'_> {
    fn validate(self, widths: &[usize]) -> Result<()> {
        let (lat, h, m) = (self.lat, self.inter, self.g_f32.len());
        let n = check_size(h, lat)?;
        check_size(m, h)?;
        if lat == 0
            || lat % 32 != 0
            || h == 0
            || h % 32 != 0
            || self.x_bf16.len() != check_size(m, lat)?
            || widths.is_empty()
            || widths.iter().any(|&k| k == 0 || k % 32 != 0 || k > h)
        {
            return Err("invalid ERNIE REAP++ dimensions or widths".into());
        }
        for (nib, sc) in [
            (self.w_gate_nib, self.w_gate_sc),
            (self.w_up_nib, self.w_up_sc),
            (self.w_down_nib, self.w_down_sc),
        ] {
            if nib.len() != n / 2 || sc.len() != n / 32 || sc.contains(&255) {
                return Err("invalid ERNIE REAP++ MXFP4 component".into());
            }
        }
        if [self.beta, self.linear_beta]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || self.g_f32.iter().any(|v| !v.is_finite())
            || self.x_bf16.iter().any(|v| v & 0x7f80 == 0x7f80)
        {
            return Err("non-finite or invalid ERNIE REAP++ input".into());
        }
        Ok(())
    }
}

/// Native DeepSeek gate/up [inter, h], down [h, inter] and token-major routes.
#[derive(Clone, Copy)]
pub struct DeepseekExpertInput<'a> {
    pub h: usize,
    pub inter: usize,
    pub in_mxfp8: bool,
    pub w_gate_data: &'a [u8],
    pub w_gate_sc: &'a [u8],
    pub w_up_data: &'a [u8],
    pub w_up_sc: &'a [u8],
    pub w_down_data: &'a [u8],
    pub w_down_sc: &'a [u8],
    pub x_bf16: &'a [u16],
    pub g_f32: &'a [f32],
    pub limit: f32,
}

impl DeepseekExpertInput<'_> {
    fn validate(self, widths: &[usize]) -> Result<()> {
        let (lat, h, m) = (self.h, self.inter, self.g_f32.len());
        let n = check_size(h, lat)?;
        check_size(m, h)?;
        if lat == 0
            || lat % 32 != 0
            || h == 0
            || h % 32 != 0
            || self.x_bf16.len() != check_size(m, lat)?
            || widths.is_empty()
            || widths.iter().any(|&k| k == 0 || k % 32 != 0 || k > h)
        {
            return Err("invalid DeepSeek REAP++ dimensions or widths".into());
        }
        let bytes = if self.in_mxfp8 { n } else { n / 2 };
        for (data, sc) in [
            (self.w_gate_data, self.w_gate_sc),
            (self.w_up_data, self.w_up_sc),
            (self.w_down_data, self.w_down_sc),
        ] {
            if data.len() != bytes || sc.len() != n / 32 || sc.contains(&255) {
                return Err("invalid DeepSeek REAP++ MX component".into());
            }
        }
        if !self.limit.is_finite()
            || self.g_f32.iter().any(|v| !v.is_finite())
            || self.x_bf16.iter().any(|v| v & 0x7f80 == 0x7f80)
        {
            return Err("non-finite or invalid DeepSeek REAP++ input".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ExpertCurveResult {
    pub y_sq: f64,
    pub reap_score: f64,
    pub err_del: Vec<f64>,
}

#[derive(Debug, Default)]
pub struct ExpertHoldoutResult {
    pub err_sq: f64,
    pub y_sq: f64,
    pub refit: bool,
    pub eval_rows: usize,
}

struct Samples {
    x: Vec<u16>,
    g: Vec<f32>,
}

// Rows are in expert route order, independent of token indices and top-k slots.
fn split_alternating_samples(x_bf16: &[u16], g_f32: &[f32], lat: usize) -> [Samples; 2] {
    let mut halves = [g_f32.len().div_ceil(2), g_f32.len() / 2].map(|n| Samples {
        x: Vec::with_capacity(n * lat),
        g: Vec::with_capacity(n),
    });
    for (i, (row, &g)) in x_bf16.chunks_exact(lat).zip(g_f32).enumerate() {
        let half = &mut halves[i % 2];
        half.x.extend_from_slice(row);
        half.g.push(g);
    }
    halves
}

#[test]
fn split_alternating_samples_keeps_rows_and_weights_paired() {
    let x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let g = [-1., 0., 2., 3., 0.5];
    for m in 0..=5 {
        let [a, b] = split_alternating_samples(&x[..m * 2], &g[..m], 2);
        assert_eq!(a.x, [1, 2, 5, 6, 9, 10][..m.div_ceil(2) * 2]);
        assert_eq!(a.g, [-1., 2., 0.5][..m.div_ceil(2)]);
        assert_eq!(b.x, [3, 4, 7, 8][..(m / 2) * 2]);
        assert_eq!(b.g, [0., 3.][..m / 2]);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RefitOptions {
    pub alpha: f64,
    pub gptq_damp: f64,
    pub min_cal_toks: usize,
    pub max_refit_width: usize,
    pub do_chol: bool,
    pub do_gptq: bool,
}
impl Default for RefitOptions {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            gptq_damp: 0.5,
            min_cal_toks: 32,
            max_refit_width: 2048,
            do_chol: true,
            do_gptq: true,
        }
    }
}

impl RefitOptions {
    fn validate(&self) -> Result<()> {
        if [self.alpha, self.gptq_damp]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid REAP++ ridge".into());
        }
        Ok(())
    }
}

pub struct ReapPpSolver {
    linalg: Linalg,
    stream: Stream,
    module: CudaModule,
    ctx: Arc<CudaContext>,
}

struct Ranked {
    perm: Vec<usize>,
    w2: DeviceBuf,
    z: DeviceBuf,
}

macro_rules! launch {
    ($s:expr,$kernel:literal,$n:expr,$($arg:expr),+ $(,)?) => {{
        launch!(@named $s, concat!("reap_",$kernel), $n, $($arg),+);
    }};
    (@named $s:expr,$kernel:expr,$n:expr,$($arg:expr),+ $(,)?) => {{
        let f=$s.module.function($kernel)?;
        let grid=($n).div_ceil(256) as u32;
        unsafe {
            f.launch((grid,1,1),(256,1,1),0,&$s.stream,
                &mut [$(&mut {$arg} as *mut _ as *mut c_void),+])?;
        }
    }}
}

fn check_size(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| "REAP++ matrix too large for CUDA indexing".into())
}

impl ExpertInput<'_> {
    fn validate(self, widths: &[usize]) -> Result<()> {
        let (lat, h, m) = (self.lat, self.hidden, self.g_f32.len());
        let n = check_size(h, lat)?;
        check_size(m, h)?;
        if lat == 0
            || h == 0
            || lat % 32 != 0
            || h % 32 != 0
            || self.x_bf16.len() != check_size(m, lat)?
            || self.w1_nib.len() != n / 2
            || self.w2_nib.len() != n / 2
            || self.w1_sc.len() != n / 32
            || self.w2_sc.len() != n / 32
            || widths.is_empty()
            || widths.iter().any(|&k| k == 0 || k % 32 != 0 || k > h)
        {
            return Err("invalid REAP++ matrix dimensions or widths".into());
        }
        if !self.clamp_scale.is_finite()
            || self.clamp_scale <= 0.
            || self.g_f32.iter().any(|v| !v.is_finite())
            || self.x_bf16.iter().any(|v| v & 0x7f80 == 0x7f80)
            || self.w1_sc.contains(&255)
            || self.w2_sc.contains(&255)
        {
            return Err("non-finite or invalid REAP++ input".into());
        }
        Ok(())
    }
}

impl ReapPpSolver {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.bind_current()?;
        let stream = ctx.stream()?;
        let module = ctx.load_module(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/reap_pp_ops.cubin"
        )))?;
        Ok(Self {
            linalg: Linalg::new(&stream)?,
            stream,
            module,
            ctx: ctx.clone(),
        })
    }
    fn floats(&self, n: usize) -> Result<DeviceBuf> {
        Ok(self.ctx.alloc_device(4 * n.max(1))?)
    }
    fn upload<T: Copy>(&self, values: &[T]) -> Result<DeviceBuf> {
        let bytes = size_of_val(values);
        let buf = self.ctx.alloc_device(bytes)?;
        unsafe {
            self.stream
                .htod_async(buf.ptr(), values.as_ptr().cast(), bytes)?;
        }
        self.stream.synchronize()?;
        Ok(buf)
    }
    fn download<T: Copy + Default>(&self, buf: &DeviceBuf, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        let bytes = size_of_val(v.as_slice());
        assert!(bytes <= buf.len());
        unsafe {
            self.stream
                .dtoh_async(v.as_mut_ptr().cast(), buf.ptr(), bytes)?;
        }
        self.stream.synchronize()?;
        Ok(v)
    }
    fn dequant(&self, nib: &[u8], scale: &[u8]) -> Result<DeviceBuf> {
        self.dequant_mx(nib, scale, false)
    }
    fn dequant_mx(&self, data: &[u8], scale: &[u8], mxfp8: bool) -> Result<DeviceBuf> {
        let n = if mxfp8 { data.len() } else { data.len() * 2 };
        let x = self.floats(n)?;
        let codes = self.upload(data)?;
        let sc = self.upload(scale)?;
        launch!(
            @named self,
            if mxfp8 { "reap_mxfp8_dequant_f32" } else { "reap_mxfp4_dequant_f32" },
            n,
            codes.ptr(),
            sc.ptr(),
            x.ptr(),
            n as i32
        );
        Ok(x)
    }
    fn quant(
        &self,
        w: &DeviceBuf,
        lat: usize,
        k: usize,
        u: Option<&DeviceBuf>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.quant_mx(w, lat, k, u, false)
    }
    fn quant_mx(
        &self,
        w: &DeviceBuf,
        lat: usize,
        k: usize,
        u: Option<&DeviceBuf>,
        mxfp8: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let bytes = if mxfp8 { lat * k } else { lat * k / 2 };
        let data = self.ctx.alloc_device(bytes)?;
        let sc = self.ctx.alloc_device(lat * k / 32)?;
        let bad = self.upload(&[0i32])?;
        let step = if u.is_some() { 128 } else { k };
        let err = self.floats(if k > step { lat * step } else { 1 })?;
        for i in (0..k).step_by(step) {
            let width = (k - i).min(step);
            let more = i + width < k;
            let err_ptr = if more { err.ptr() } else { 0 };
            launch!(
                @named self,
                if mxfp8 { "reap_mxfp8_quant_f32" } else { "reap_mxfp4_quant_f32" },
                lat * width,
                w.ptr(),
                data.ptr(),
                sc.ptr(),
                err_ptr,
                bad.ptr(),
                (lat * width) as i32,
                k as i32,
                i as i32,
                width as i32
            );
            if let Some(u) = u.filter(|_| more) {
                self.linalg.update(u.ptr(), w.ptr(), err.ptr(), lat, k, i)?;
            }
        }
        if self.download::<i32>(&bad, 1)?[0] != 0 {
            return Err("non-finite REAP++ weight, aborting repack".into());
        }
        Ok((
            self.download(&data, bytes)?,
            self.download(&sc, lat * k / 32)?,
        ))
    }
    fn row_sq(
        &self,
        x: &DeviceBuf,
        y: Option<&DeviceBuf>,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let out = self.floats(rows)?;
        let other = y.map_or(0, DeviceBuf::ptr);
        launch!(
            self,
            "row_sq_f32",
            rows * 32,
            x.ptr(),
            other,
            out.ptr(),
            rows as i32,
            cols as i32
        );
        let sq = self.download::<f32>(&out, rows)?;
        if sq.iter().any(|v| !v.is_finite()) {
            return Err("non-finite row energy".into());
        }
        Ok(sq)
    }
    fn col_norms(&self, x: &DeviceBuf, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let out = self.floats(cols)?;
        launch!(
            self,
            "col_l2_norms_f32",
            cols,
            x.ptr(),
            out.ptr(),
            rows as i32,
            cols as i32
        );
        self.download(&out, cols)
    }
    // Row-major X[m,d] @ W[n,d]^T, i.e. column-major W^T @ X.
    fn project(
        &self,
        x: &DeviceBuf,
        w: &DeviceBuf,
        m: usize,
        n: usize,
        d: usize,
    ) -> Result<DeviceBuf> {
        let out = self.floats(m * n)?;
        self.linalg.gemm(
            &self.linalg.single,
            true,
            n,
            m,
            d,
            w.ptr(),
            d,
            x.ptr(),
            out.ptr(),
            n,
            false,
        )?;
        Ok(out)
    }
    fn activate(&self, z: &DeviceBuf, g: &[f32], h: usize, clamp: f32) -> Result<()> {
        let n = g.len() * h;
        let weights = self.upload(g)?;
        launch!(
            self,
            "clamped_relu2_weighted_f32",
            n,
            z.ptr(),
            weights.ptr(),
            n as i32,
            h as i32,
            clamp
        );
        Ok(())
    }
    fn activations(&self, input: ExpertInput<'_>, w1: &DeviceBuf) -> Result<DeviceBuf> {
        let (lat, h, m) = (input.lat, input.hidden, input.g_f32.len());
        let z = if m > 0 {
            let x: Vec<f32> = input
                .x_bf16
                .iter()
                .map(|&v| f32::from_bits((v as u32) << 16))
                .collect();
            let z = self.project(&self.upload(&x)?, w1, m, h, lat)?;
            self.activate(&z, input.g_f32, h, input.clamp_scale)?;
            z
        } else {
            self.floats(1)?
        };
        Ok(z)
    }

    fn rank(&self, input: ExpertInput<'_>) -> Result<Ranked> {
        let (lat, h, m) = (input.lat, input.hidden, input.g_f32.len());
        let w1 = self.dequant(input.w1_nib, input.w1_sc)?;
        let w2 = self.dequant(input.w2_nib, input.w2_sc)?;
        let z = self.activations(input, &w1)?;
        let w1_sq = self.row_sq(&w1, None, h, lat)?;
        let w2_norm = self.col_norms(&w2, lat, h)?;
        let z_norm = self.col_norms(&z, m, h)?;
        let scores: Vec<_> = (0..h)
            .map(|j| {
                let prior = w1_sq[j].sqrt() * w2_norm[j];
                if m == 0 {
                    prior
                } else {
                    z_norm[j] * w2_norm[j] + 1e-9 * prior
                }
            })
            .collect();
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("non-finite neuron score".into());
        }
        let mut perm: Vec<_> = (0..h).collect();
        perm.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        Ok(Ranked { perm, w2, z })
    }
    fn gather(
        &self,
        x: &DeviceBuf,
        indices: &DeviceBuf,
        rows: usize,
        h: usize,
        k: usize,
    ) -> Result<DeviceBuf> {
        let n = rows * k;
        let out = self.floats(n)?;
        launch!(
            self,
            "gather_cols_f32",
            n,
            x.ptr(),
            indices.ptr(),
            out.ptr(),
            n as i32,
            h as i32,
            k as i32
        );
        Ok(out)
    }
    pub fn score_expert_curves(
        &self,
        input: ExpertInput<'_>,
        widths: &[usize],
    ) -> Result<ExpertCurveResult> {
        input.validate(widths)?;
        let (lat, h, m) = (input.lat, input.hidden, input.g_f32.len());
        let mut result = ExpertCurveResult {
            y_sq: 0.,
            reap_score: 0.,
            err_del: vec![0.; widths.len()],
        };
        if m == 0 {
            return Ok(result);
        }
        let Ranked { perm, w2, z } = self.rank(input)?;
        let y = self.project(&z, &w2, m, lat, h)?;
        let sq = self.row_sq(&y, None, m, lat)?;
        result.y_sq = sq.iter().map(|&v| v as f64).sum();
        result.reap_score = sq.iter().map(|v| v.sqrt() as f64).sum();
        let indices = self.upload(&perm.iter().map(|&j| j as i32).collect::<Vec<_>>())?;
        for (&k, err) in widths.iter().zip(&mut result.err_del) {
            if k == h {
                continue;
            }
            let zs = self.gather(&z, &indices, m, h, k)?;
            let ws = self.gather(&w2, &indices, lat, h, k)?;
            let kept = self.project(&zs, &ws, m, lat, k)?;
            *err = self
                .row_sq(&y, Some(&kept), m, lat)?
                .into_iter()
                .map(f64::from)
                .sum();
        }
        Ok(result)
    }

    /// Returns W1 row indices in output order, packed W2 nibbles, W2 scales and refit status.
    #[allow(clippy::type_complexity)]
    pub fn prune_and_refit_expert(
        &self,
        input: ExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, bool)> {
        input.validate(&[k])?;
        opts.validate()?;
        let (lat, h, m) = (input.lat, input.hidden, input.g_f32.len());
        if k == h {
            return Ok((
                (0..h).collect(),
                input.w2_nib.to_vec(),
                input.w2_sc.to_vec(),
                false,
            ));
        }
        let apply = opts.do_chol
            && m > 0
            && m >= opts.min_cal_toks
            && (opts.max_refit_width == 0 || k <= opts.max_refit_width);
        let Ranked { mut perm, w2, z } = self.rank(input)?;
        perm.truncate(k);
        if !(apply && opts.do_gptq) {
            perm.sort_unstable();
        }
        let ids = self.upload(&perm.iter().map(|&j| j as i32).collect::<Vec<_>>())?;
        let ws = self.gather(&w2, &ids, lat, h, k)?;
        let (nib, sc) = if apply {
            check_size(k, k)?;
            let zs = self.gather(&z, &ids, m, h, k)?;
            let residual = self.project(&z, &w2, m, lat, h)?;
            let pred = self.project(&zs, &ws, m, lat, k)?;
            launch!(
                self,
                "axpy_f32",
                m * lat,
                residual.ptr(),
                pred.ptr(),
                (m * lat) as i32,
                -1f32
            );
            let problem = Problem {
                z: &zs,
                r: &residual,
                w: &ws,
                m,
                k,
                lat,
                opts,
            };
            match self.refit(&problem, &self.linalg.single) {
                Ok(packed) => packed,
                Err(first) => self.refit(&problem, &self.linalg.double).map_err(|e| {
                    format!("REAP++ FP32 failed ({first}), FP64 retry failed ({e})")
                })?,
            }
        } else {
            self.quant(&ws, lat, k, None)?
        };
        Ok((perm, nib, sc, apply))
    }

    fn activations_ernie(
        &self,
        input: ErnieExpertInput<'_>,
        gate: &DeviceBuf,
        up: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        let (lat, h, m) = (input.lat, input.inter, input.g_f32.len());
        let z = self.floats(m * h)?;
        if m > 0 {
            let x: Vec<_> = input
                .x_bf16
                .iter()
                .map(|&v| f32::from_bits((v as u32) << 16))
                .collect();
            let x = self.upload(&x)?;
            let g = self.project(&x, gate, m, h, lat)?;
            let u = self.project(&x, up, m, h, lat)?;
            let weights = self.upload(input.g_f32)?;
            launch!(
                self,
                "situ_weighted_f32",
                m * h,
                g.ptr(),
                u.ptr(),
                weights.ptr(),
                z.ptr(),
                (m * h) as i32,
                h as i32,
                input.beta,
                input.linear_beta
            );
        }
        Ok(z)
    }

    fn rank_ernie(&self, input: ErnieExpertInput<'_>) -> Result<Ranked> {
        let (lat, h, m) = (input.lat, input.inter, input.g_f32.len());
        let gate = self.dequant(input.w_gate_nib, input.w_gate_sc)?;
        let up = self.dequant(input.w_up_nib, input.w_up_sc)?;
        let w2 = self.dequant(input.w_down_nib, input.w_down_sc)?;
        let z = self.activations_ernie(input, &gate, &up)?;
        let gate_sq = self.row_sq(&gate, None, h, lat)?;
        let up_sq = self.row_sq(&up, None, h, lat)?;
        let down_norm = self.col_norms(&w2, lat, h)?;
        let z_norm = self.col_norms(&z, m, h)?;
        let scores: Vec<_> = (0..h)
            .map(|j| {
                let prior = (gate_sq[j] + up_sq[j]).sqrt() * down_norm[j];
                if m == 0 {
                    prior
                } else {
                    z_norm[j] * down_norm[j] + 1e-9 * prior
                }
            })
            .collect();
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("non-finite ERNIE neuron score".into());
        }
        let mut perm: Vec<_> = (0..h).collect();
        perm.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        Ok(Ranked { perm, w2, z })
    }

    pub fn score_ernie_expert_curves(
        &self,
        input: ErnieExpertInput<'_>,
        widths: &[usize],
    ) -> Result<ExpertCurveResult> {
        input.validate(widths)?;
        let (lat, h, m) = (input.lat, input.inter, input.g_f32.len());
        let mut result = ExpertCurveResult {
            y_sq: 0.,
            reap_score: 0.,
            err_del: vec![0.; widths.len()],
        };
        if m == 0 {
            return Ok(result);
        }
        let Ranked { perm, w2, z } = self.rank_ernie(input)?;
        let y = self.project(&z, &w2, m, lat, h)?;
        let sq = self.row_sq(&y, None, m, lat)?;
        result.y_sq = sq.iter().map(|&v| v as f64).sum();
        result.reap_score = sq.iter().map(|v| v.sqrt() as f64).sum();
        let indices = self.upload(&perm.iter().map(|&j| j as i32).collect::<Vec<_>>())?;
        for (&k, err) in widths.iter().zip(&mut result.err_del) {
            if k == h {
                continue;
            }
            let zs = self.gather(&z, &indices, m, h, k)?;
            let ws = self.gather(&w2, &indices, lat, h, k)?;
            let kept = self.project(&zs, &ws, m, lat, k)?;
            *err = self
                .row_sq(&y, Some(&kept), m, lat)?
                .into_iter()
                .map(f64::from)
                .sum();
        }
        Ok(result)
    }

    /// Returns shared gate/up row indices, packed down nibbles, down scales and refit status.
    #[allow(clippy::type_complexity)]
    pub fn prune_and_refit_ernie_expert(
        &self,
        input: ErnieExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, bool)> {
        input.validate(&[k])?;
        opts.validate()?;
        let (lat, h, m) = (input.lat, input.inter, input.g_f32.len());
        if k == h {
            return Ok((
                (0..h).collect(),
                input.w_down_nib.to_vec(),
                input.w_down_sc.to_vec(),
                false,
            ));
        }
        let apply = opts.do_chol
            && m > 0
            && m >= opts.min_cal_toks
            && (opts.max_refit_width == 0 || k <= opts.max_refit_width);
        let Ranked { mut perm, w2, z } = self.rank_ernie(input)?;
        perm.truncate(k);
        if !(apply && opts.do_gptq) {
            perm.sort_unstable();
        }
        let ids = self.upload(&perm.iter().map(|&j| j as i32).collect::<Vec<_>>())?;
        let ws = self.gather(&w2, &ids, lat, h, k)?;
        let (nib, sc) = if apply {
            check_size(k, k)?;
            let zs = self.gather(&z, &ids, m, h, k)?;
            let residual = self.project(&z, &w2, m, lat, h)?;
            let pred = self.project(&zs, &ws, m, lat, k)?;
            launch!(
                self,
                "axpy_f32",
                m * lat,
                residual.ptr(),
                pred.ptr(),
                (m * lat) as i32,
                -1f32
            );
            let problem = Problem {
                z: &zs,
                r: &residual,
                w: &ws,
                m,
                k,
                lat,
                opts,
            };
            match self.refit(&problem, &self.linalg.single) {
                Ok(packed) => packed,
                Err(first) => self.refit(&problem, &self.linalg.double).map_err(|e| {
                    format!("REAP++ FP32 failed ({first}), FP64 retry failed ({e})")
                })?,
            }
        } else {
            self.quant(&ws, lat, k, None)?
        };
        Ok((perm, nib, sc, apply))
    }

    fn activations_deepseek(
        &self,
        input: DeepseekExpertInput<'_>,
        gate: &DeviceBuf,
        up: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        let (lat, h, m) = (input.h, input.inter, input.g_f32.len());
        let z = self.floats(m * h)?;
        if m > 0 {
            let x: Vec<_> = input
                .x_bf16
                .iter()
                .map(|&v| f32::from_bits((v as u32) << 16))
                .collect();
            let x = self.upload(&x)?;
            let g = self.project(&x, gate, m, h, lat)?;
            let u = self.project(&x, up, m, h, lat)?;
            let weights = self.upload(input.g_f32)?;
            launch!(
                self,
                "swiglu_weighted_f32",
                m * h,
                g.ptr(),
                u.ptr(),
                weights.ptr(),
                z.ptr(),
                (m * h) as i32,
                h as i32,
                input.limit
            );
        }
        Ok(z)
    }

    fn rank_deepseek(&self, input: DeepseekExpertInput<'_>) -> Result<Ranked> {
        let (lat, h, m) = (input.h, input.inter, input.g_f32.len());
        let gate = self.dequant_mx(input.w_gate_data, input.w_gate_sc, input.in_mxfp8)?;
        let up = self.dequant_mx(input.w_up_data, input.w_up_sc, input.in_mxfp8)?;
        let w2 = self.dequant_mx(input.w_down_data, input.w_down_sc, input.in_mxfp8)?;
        let z = self.activations_deepseek(input, &gate, &up)?;
        let gate_sq = self.row_sq(&gate, None, h, lat)?;
        let up_sq = self.row_sq(&up, None, h, lat)?;
        let down_norm = self.col_norms(&w2, lat, h)?;
        let z_norm = self.col_norms(&z, m, h)?;
        let scores: Vec<_> = (0..h)
            .map(|j| {
                let prior = (gate_sq[j] + up_sq[j]).sqrt() * down_norm[j];
                if m == 0 {
                    prior
                } else {
                    z_norm[j] * down_norm[j] + 1e-9 * prior
                }
            })
            .collect();
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("non-finite DeepSeek neuron score".into());
        }
        let mut perm: Vec<_> = (0..h).collect();
        perm.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        Ok(Ranked { perm, w2, z })
    }

    pub fn score_deepseek_expert_curves(
        &self,
        input: DeepseekExpertInput<'_>,
        widths: &[usize],
    ) -> Result<ExpertCurveResult> {
        input.validate(widths)?;
        let (lat, h, m) = (input.h, input.inter, input.g_f32.len());
        let mut result = ExpertCurveResult {
            y_sq: 0.,
            reap_score: 0.,
            err_del: vec![0.; widths.len()],
        };
        if m == 0 {
            return Ok(result);
        }
        let Ranked { perm, w2, z } = self.rank_deepseek(input)?;
        let y = self.project(&z, &w2, m, lat, h)?;
        let sq = self.row_sq(&y, None, m, lat)?;
        result.y_sq = sq.iter().map(|&v| v as f64).sum();
        result.reap_score = sq.iter().map(|v| v.sqrt() as f64).sum();
        let indices = self.upload(&perm.iter().map(|&j| j as i32).collect::<Vec<_>>())?;
        for (&k, err) in widths.iter().zip(&mut result.err_del) {
            if k == h {
                continue;
            }
            let zs = self.gather(&z, &indices, m, h, k)?;
            let ws = self.gather(&w2, &indices, lat, h, k)?;
            let kept = self.project(&zs, &ws, m, lat, k)?;
            *err = self
                .row_sq(&y, Some(&kept), m, lat)?
                .into_iter()
                .map(f64::from)
                .sum();
        }
        Ok(result)
    }

    /// Returns shared gate/up row indices, packed down codes, down scales and refit status.
    #[allow(clippy::type_complexity)]
    pub fn prune_and_refit_deepseek_expert(
        &self,
        input: DeepseekExpertInput<'_>,
        k: usize,
        out_mxfp8: bool,
        opts: &RefitOptions,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, bool)> {
        input.validate(&[k])?;
        opts.validate()?;
        let (lat, h, m) = (input.h, input.inter, input.g_f32.len());
        if out_mxfp8 && !input.in_mxfp8 {
            return Err("cannot upcast MXFP4 experts to MXFP8".into());
        }
        if k == h {
            let (data, sc) = if input.in_mxfp8 == out_mxfp8 {
                (input.w_down_data.to_vec(), input.w_down_sc.to_vec())
            } else {
                let down = self.dequant_mx(input.w_down_data, input.w_down_sc, true)?;
                self.quant(&down, lat, h, None)?
            };
            return Ok(((0..h).collect(), data, sc, false));
        }
        let apply = opts.do_chol
            && m > 0
            && m >= opts.min_cal_toks
            && (opts.max_refit_width == 0 || k <= opts.max_refit_width);
        let Ranked { mut perm, w2, z } = self.rank_deepseek(input)?;
        perm.truncate(k);
        if !(apply && opts.do_gptq) {
            perm.sort_unstable();
        }
        let ids = self.upload(&perm.iter().map(|&j| j as i32).collect::<Vec<_>>())?;
        let ws = self.gather(&w2, &ids, lat, h, k)?;
        let (data, sc) = if apply {
            check_size(k, k)?;
            let zs = self.gather(&z, &ids, m, h, k)?;
            let residual = self.project(&z, &w2, m, lat, h)?;
            let pred = self.project(&zs, &ws, m, lat, k)?;
            launch!(
                self,
                "axpy_f32",
                m * lat,
                residual.ptr(),
                pred.ptr(),
                (m * lat) as i32,
                -1f32
            );
            let problem = Problem {
                z: &zs,
                r: &residual,
                w: &ws,
                m,
                k,
                lat,
                opts,
            };
            match self.refit_mx(&problem, &self.linalg.single, out_mxfp8) {
                Ok(packed) => packed,
                Err(first) => self
                    .refit_mx(&problem, &self.linalg.double, out_mxfp8)
                    .map_err(|e| {
                        format!("REAP++ FP32 failed ({first}), FP64 retry failed ({e})")
                    })?,
            }
        } else {
            self.quant_mx(&ws, lat, k, None, out_mxfp8)?
        };
        Ok((perm, data, sc, apply))
    }

    /// The production solver sees only even routes. Odd routes are projected after packing.
    pub fn eval_holdout_expert(
        &self,
        input: ExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        input.validate(&[k])?;
        opts.validate()?;
        if input.g_f32.len() < 2 {
            return Ok(ExpertHoldoutResult::default());
        }
        let [a, b] = split_alternating_samples(input.x_bf16, input.g_f32, input.lat);
        let packed = self.prune_and_refit_expert(
            ExpertInput {
                x_bf16: &a.x,
                g_f32: &a.g,
                ..input
            },
            k,
            opts,
        )?;
        let eval = ExpertInput {
            x_bf16: &b.x,
            g_f32: &b.g,
            ..input
        };
        let z = self.activations(eval, &self.dequant(input.w1_nib, input.w1_sc)?)?;
        let w2 = self.dequant(input.w2_nib, input.w2_sc)?;
        self.holdout_error(
            b.g.len(),
            input.lat,
            input.hidden,
            z,
            w2,
            packed,
            false,
            None,
        )
    }

    pub fn eval_holdout_ernie_expert(
        &self,
        input: ErnieExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        input.validate(&[k])?;
        opts.validate()?;
        if input.g_f32.len() < 2 {
            return Ok(ExpertHoldoutResult::default());
        }
        let [a, b] = split_alternating_samples(input.x_bf16, input.g_f32, input.lat);
        let packed = self.prune_and_refit_ernie_expert(
            ErnieExpertInput {
                x_bf16: &a.x,
                g_f32: &a.g,
                ..input
            },
            k,
            opts,
        )?;
        let eval = ErnieExpertInput {
            x_bf16: &b.x,
            g_f32: &b.g,
            ..input
        };
        let z = self.activations_ernie(
            eval,
            &self.dequant(input.w_gate_nib, input.w_gate_sc)?,
            &self.dequant(input.w_up_nib, input.w_up_sc)?,
        )?;
        let w2 = self.dequant(input.w_down_nib, input.w_down_sc)?;
        self.holdout_error(
            b.g.len(),
            input.lat,
            input.inter,
            z,
            w2,
            packed,
            false,
            None,
        )
    }

    pub fn eval_holdout_deepseek_expert(
        &self,
        input: DeepseekExpertInput<'_>,
        k: usize,
        out_mxfp8: bool,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        input.validate(&[k])?;
        opts.validate()?;
        if out_mxfp8 && !input.in_mxfp8 {
            return Err("cannot upcast MXFP4 experts to MXFP8".into());
        }
        if input.g_f32.len() < 2 {
            return Ok(ExpertHoldoutResult::default());
        }
        let [a, b] = split_alternating_samples(input.x_bf16, input.g_f32, input.h);
        let packed = self.prune_and_refit_deepseek_expert(
            DeepseekExpertInput {
                x_bf16: &a.x,
                g_f32: &a.g,
                ..input
            },
            k,
            out_mxfp8,
            opts,
        )?;
        let eval = DeepseekExpertInput {
            x_bf16: &b.x,
            g_f32: &b.g,
            ..input
        };
        let full = |data, sc| self.dequant_mx(data, sc, input.in_mxfp8);
        let z = self.activations_deepseek(
            eval,
            &full(input.w_gate_data, input.w_gate_sc)?,
            &full(input.w_up_data, input.w_up_sc)?,
        )?;
        // Conversion changes the activation as well as down, even at full width.
        let converted = if input.in_mxfp8 && !out_mxfp8 {
            let requant = |data, sc| {
                let blob = self.requant_mxfp8_rows_to_mxfp4(data, sc, &packed.0, input.h)?;
                let (nib, scales) = blob.split_at(k * input.h / 2);
                self.dequant(nib, scales)
            };
            Some(self.activations_deepseek(
                DeepseekExpertInput { inter: k, ..eval },
                &requant(input.w_gate_data, input.w_gate_sc)?,
                &requant(input.w_up_data, input.w_up_sc)?,
            )?)
        } else {
            None
        };
        let w2 = full(input.w_down_data, input.w_down_sc)?;
        self.holdout_error(
            b.g.len(),
            input.h,
            input.inter,
            z,
            w2,
            packed,
            out_mxfp8,
            converted,
        )
    }

    fn holdout_error(
        &self,
        m: usize,
        lat: usize,
        h: usize,
        z: DeviceBuf,
        w2: DeviceBuf,
        (keep, data, sc, refit): (Vec<usize>, Vec<u8>, Vec<u8>, bool),
        out_mxfp8: bool,
        converted: Option<DeviceBuf>,
    ) -> Result<ExpertHoldoutResult> {
        let k = keep.len();
        let y = self.project(&z, &w2, m, lat, h)?;
        drop(w2);
        let energy = |other| -> Result<f64> {
            Ok(self
                .row_sq(&y, other, m, lat)?
                .into_iter()
                .map(f64::from)
                .sum())
        };
        let y_sq = energy(None)?;
        let err_sq = if k == h && converted.is_none() {
            0.
        } else {
            let kept = if let Some(kept) = converted {
                kept
            } else {
                let ids = self.upload(&keep.iter().map(|&i| i as i32).collect::<Vec<_>>())?;
                self.gather(&z, &ids, m, h, k)?
            };
            let down = self.dequant_mx(&data, &sc, out_mxfp8)?;
            let pred = self.project(&kept, &down, m, lat, k)?;
            energy(Some(&pred))?
        };
        Ok(ExpertHoldoutResult {
            err_sq,
            y_sq,
            refit,
            eval_rows: m,
        })
    }

    /// Gather complete MXFP8 rows in ActOrder, returning MXFP4 [nibbles || scales].
    pub fn requant_mxfp8_rows_to_mxfp4(
        &self,
        data: &[u8],
        sc: &[u8],
        rows: &[usize],
        cols: usize,
    ) -> Result<Vec<u8>> {
        let n = check_size(rows.len(), cols)?;
        if n == 0
            || cols % 32 != 0
            || data.len() % cols != 0
            || sc.len() != data.len() / 32
            || sc.contains(&255)
            || rows.iter().any(|&r| r >= data.len() / cols)
        {
            return Err("invalid REAP++ MXFP8 row selection".into());
        }
        let gather_rows = |src: &[u8], stride: usize| {
            let mut out = Vec::with_capacity(stride * rows.len());
            for &r in rows {
                out.extend_from_slice(&src[r * stride..(r + 1) * stride]);
            }
            out
        };
        let w = self.dequant_mx(&gather_rows(data, cols), &gather_rows(sc, cols / 32), true)?;
        let (mut codes, scales) = self.quant(&w, rows.len(), cols, None)?;
        codes.extend(scales);
        Ok(codes)
    }

    fn widen(&self, x: &DeviceBuf, n: usize) -> Result<DeviceBuf> {
        let out = self.ctx.alloc_device(8 * n)?;
        launch!(self, "widen", n, x.ptr(), out.ptr(), n as i32);
        Ok(out)
    }
    fn narrow(&self, x: DeviceBuf, n: usize) -> Result<DeviceBuf> {
        if x.len() == 4 * n {
            return Ok(x);
        }
        let out = self.floats(n)?;
        launch!(self, "narrow", n, x.ptr(), out.ptr(), n as i32);
        Ok(out)
    }

    // Rebuild the Gram and RHS from Z and R on a double-precision retry.
    fn refit<T: From<f32>>(&self, p: &Problem<'_>, ops: &Ops<T>) -> Result<(Vec<u8>, Vec<u8>)> {
        self.refit_mx(p, ops, false)
    }

    fn refit_mx<T: From<f32>>(
        &self,
        p: &Problem<'_>,
        ops: &Ops<T>,
        mxfp8: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let double = size_of::<T>() == size_of::<f64>();
        let (k, m, lat) = (p.k, p.m, p.lat);
        let z64 = double.then(|| self.widen(p.z, m * k)).transpose()?;
        let r64 = double.then(|| self.widen(p.r, m * lat)).transpose()?;
        let z = z64.as_ref().unwrap_or(p.z);
        let r = r64.as_ref().unwrap_or(p.r);
        let gram = self.ctx.alloc_device(k * k * size_of::<T>())?;
        let rhs = self.ctx.alloc_device(k * lat * size_of::<T>())?;
        // Column-major Z[k,m] and R[lat,m]: K=Z Z^T, RHS=Z R^T.
        self.linalg.gemm(
            ops,
            false,
            k,
            k,
            m,
            z.ptr(),
            k,
            z.ptr(),
            gram.ptr(),
            k,
            false,
        )?;
        let diag = self.ctx.alloc_device(k * size_of::<T>())?;
        let tr: f64 = if double {
            launch!(self, "diag_f64", k, gram.ptr(), diag.ptr(), k as i32);
            self.download::<f64>(&diag, k)?.into_iter().sum()
        } else {
            launch!(self, "diag_f32", k, gram.ptr(), diag.ptr(), k as i32);
            self.download::<f32>(&diag, k)?
                .into_iter()
                .map(f64::from)
                .sum()
        };
        if !tr.is_finite() || (!double && tr <= 1e-18) {
            return Err("degenerate Gram trace".into());
        }
        self.linalg.gemm(
            ops,
            false,
            k,
            lat,
            m,
            z.ptr(),
            k,
            r.ptr(),
            rhs.ptr(),
            k,
            false,
        )?;
        let factor = |damp: f64| -> Result<DeviceBuf> {
            let a = self.ctx.alloc_device(gram.len())?;
            self.stream.dtod_async(a.ptr(), gram.ptr(), gram.len())?;
            let ridge = (damp * (tr / k as f64)).max(1e-8);
            if double {
                let ridge = ridge * 10.;
                if !ridge.is_finite() {
                    return Err("overflow in ridge".into());
                }
                launch!(self, "add_diag_f64", k, a.ptr(), k as i32, ridge);
            } else {
                let ridge = ridge as f32;
                if !ridge.is_finite() {
                    return Err("overflow in FP32 ridge".into());
                }
                launch!(self, "add_diag_f32", k, a.ptr(), k as i32, ridge);
            }
            self.factor(ops, a.ptr(), k, Factor::Lower)?;
            Ok(a)
        };
        let a = factor(p.opts.alpha)?;
        self.solve(ops, a.ptr(), rhs.ptr(), k, lat)?;
        let work = self.narrow(rhs, k * lat)?;
        launch!(
            self,
            "axpy_f32",
            k * lat,
            work.ptr(),
            p.w.ptr(),
            (k * lat) as i32,
            1f32
        );
        let u = if p.opts.do_gptq && k > 128 {
            let q = if p.opts.gptq_damp == p.opts.alpha {
                a
            } else {
                factor(p.opts.gptq_damp)?
            };
            // potri writes the lower triangle. Mirror it for upper Cholesky.
            self.factor(ops, q.ptr(), k, Factor::InvertLower)?;
            launch!(
                self,
                "mirror_lower",
                k * k,
                q.ptr(),
                k as i32,
                double as i32
            );
            self.factor(ops, q.ptr(), k, Factor::Upper)?;
            Some(self.narrow(q, k * k)?)
        } else {
            None
        };
        self.quant_mx(&work, lat, k, u.as_ref(), mxfp8)
    }
}

struct Problem<'a> {
    z: &'a DeviceBuf,
    r: &'a DeviceBuf,
    w: &'a DeviceBuf,
    k: usize,
    m: usize,
    lat: usize,
    opts: &'a RefitOptions,
}

#[cfg(test)]
mod tests;
