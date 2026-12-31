//! Offline Mistral 5, ERNIE-5.5 and DeepSeek-V4 sub-expert pruning. Only ReapPpSolver::new loads the
//! numerical libraries. The inference kernels have no cuBLAS/cuSOLVER dependency.
mod linalg;
mod scratch;
use crate::{CudaContext, CudaModule, Stream};
use linalg::{Factor, Linalg, Ops};
use scratch::Buffer;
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
        check_tiles(m, h, lat)?;
        if lat == 0
            || lat % 32 != 0
            || h == 0
            || h % 32 != 0
            || Some(self.x_bf16.len()) != m.checked_mul(lat)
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
        check_tiles(m, h, lat)?;
        if lat == 0
            || lat % 32 != 0
            || h == 0
            || h % 32 != 0
            || Some(self.x_bf16.len()) != m.checked_mul(lat)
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
    pub fp64_retries: usize,
}

#[derive(Debug, Default)]
pub struct ExpertHoldoutResult {
    pub err_sq: f64,
    pub slice_err_sq: f64,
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
    pub alpha: Option<f64>,
    pub gptq_damp: f64,
    pub min_cal_toks: f64,
    pub max_refit_width: usize,
    pub do_chol: bool,
    pub do_gptq: bool,
}
impl Default for RefitOptions {
    fn default() -> Self {
        Self {
            alpha: None,
            gptq_damp: 0.03,
            min_cal_toks: 32.,
            max_refit_width: 0,
            do_chol: true,
            do_gptq: true,
        }
    }
}

/// Effective sample size of the quadratic objective (g enters both Z and Y).
pub fn effective_samples(gates: &[f32]) -> f64 {
    let (mut sum, mut squares) = (0., 0.);
    for &g in gates {
        let a = f64::from(g).powi(2);
        sum += a;
        squares += a * a;
    }
    if squares == 0. {
        0.
    } else {
        sum * sum / squares
    }
}

impl RefitOptions {
    fn eligible(&self, neff: f64, k: usize) -> bool {
        self.do_chol
            && neff > 0.
            && neff >= self.min_cal_toks
            && (self.max_refit_width == 0 || k <= self.max_refit_width)
    }

    fn ridge(&self, k: usize, neff: f64) -> f64 {
        self.alpha
            .unwrap_or_else(|| 0.08 * (k as f64 / neff).clamp(0.05, 4.))
    }

    fn validate(&self) -> Result<()> {
        if [
            self.alpha.unwrap_or_default(),
            self.gptq_damp,
            self.min_cal_toks,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid REAP++ ridge or sample threshold".into());
        }
        Ok(())
    }
}

pub struct ReapPpSolver {
    pool: std::rc::Rc<std::cell::RefCell<scratch::Pool>>,
    linalg: Linalg,
    stream: Stream,
    module: CudaModule,
    ctx: Arc<CudaContext>,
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

mod fit;
mod stream;
use fit::Prepared;
pub use fit::{Decision, PackedExpert};
pub use stream::{ExpertBatch, Rows};

fn check_tiles(m: usize, h: usize, lat: usize) -> Result<()> {
    check_size(m.min(stream::TILE), h)?;
    check_size(m.min(stream::TILE), lat)?;
    check_size(h, h)?;
    Ok(())
}

#[test]
fn flash_index_bounds_cpu() {
    assert!(check_size(1_000_000, 7168).is_err());
    assert!(check_tiles(1_000_000, 7168, 1536).is_ok());
    assert!(check_tiles(1, 65536, 1536).is_err());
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
        check_tiles(m, h, lat)?;
        if lat == 0
            || h == 0
            || lat % 32 != 0
            || h % 32 != 0
            || Some(self.x_bf16.len()) != m.checked_mul(lat)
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
            pool: Default::default(),
            linalg: Linalg::new(&stream)?,
            stream,
            module,
            ctx: ctx.clone(),
        })
    }
    fn floats(&self, n: usize) -> Result<Buffer> {
        Ok(self.scratch(4 * n.max(1))?)
    }
    fn upload<T: Copy>(&self, values: &[T]) -> Result<Buffer> {
        let bytes = size_of_val(values);
        let buf = self.scratch(bytes)?;
        unsafe {
            self.stream
                .htod_async(buf.ptr(), values.as_ptr().cast(), bytes)?;
        }
        self.stream.synchronize()?;
        Ok(buf)
    }
    fn download<T: Copy + Default>(&self, buf: &Buffer, n: usize) -> Result<Vec<T>> {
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
    fn dequant(&self, nib: &[u8], scale: &[u8]) -> Result<Buffer> {
        self.dequant_mx(nib, scale, false)
    }
    fn dequant_mx(&self, data: &[u8], scale: &[u8], mxfp8: bool) -> Result<Buffer> {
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
        w: &Buffer,
        lat: usize,
        k: usize,
        u: Option<&Buffer>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.quant_mx(w, lat, k, u, false)
    }
    fn quant_mx(
        &self,
        w: &Buffer,
        lat: usize,
        k: usize,
        u: Option<&Buffer>,
        mxfp8: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.quantize(w, lat, k, u, mxfp8, None, false)
    }
    fn quantize(
        &self,
        w: &Buffer,
        lat: usize,
        k: usize,
        u: Option<&Buffer>,
        mxfp8: bool,
        diag: Option<&Buffer>,
        search: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let bytes = if mxfp8 { lat * k } else { lat * k / 2 };
        let data = self.scratch(bytes)?;
        let sc = self.scratch(lat * k / 32)?;
        let bad = self.upload(&[0i32])?;
        let step = if u.is_some() { 32 } else { k };
        let err = self.floats(if k > step { lat * step } else { 1 })?;
        for i in (0..k).step_by(step) {
            let width = (k - i).min(step);
            let more = i + width < k;
            let err_ptr = if more { err.ptr() } else { 0 };
            if mxfp8 {
                launch!(
                    self,
                    "mxfp8_quant_f32",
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
            } else {
                launch!(
                    self,
                    "mxfp4_quant_f32",
                    lat * width,
                    w.ptr(),
                    data.ptr(),
                    sc.ptr(),
                    err_ptr,
                    bad.ptr(),
                    (lat * width) as i32,
                    k as i32,
                    i as i32,
                    width as i32,
                    diag.map_or(0, |d| d.ptr()),
                    search as i32
                );
            }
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
    fn row_sq(&self, x: &Buffer, y: Option<&Buffer>, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let out = self.floats(rows)?;
        let other = y.map_or(0, |b| b.ptr());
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
    fn col_norms(&self, x: &Buffer, rows: usize, cols: usize) -> Result<Vec<f32>> {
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
    fn project(&self, x: &Buffer, w: &Buffer, m: usize, n: usize, d: usize) -> Result<Buffer> {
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
    fn activate(&self, z: &Buffer, g: &[f32], h: usize, clamp: f32) -> Result<()> {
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
    fn activations(&self, input: ExpertInput<'_>, w1: &Buffer) -> Result<Buffer> {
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

    fn gather(
        &self,
        x: &Buffer,
        indices: &Buffer,
        rows: usize,
        h: usize,
        k: usize,
    ) -> Result<Buffer> {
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
    fn activations_ernie(
        &self,
        input: ErnieExpertInput<'_>,
        gate: &Buffer,
        up: &Buffer,
    ) -> Result<Buffer> {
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

    fn activations_deepseek(
        &self,
        input: DeepseekExpertInput<'_>,
        gate: &Buffer,
        up: &Buffer,
    ) -> Result<Buffer> {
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

    fn widen(&self, x: &Buffer, n: usize) -> Result<Buffer> {
        let out = self.scratch(8 * n)?;
        launch!(self, "widen", n, x.ptr(), out.ptr(), n as i32);
        Ok(out)
    }
    fn narrow(&self, x: Buffer, n: usize) -> Result<Buffer> {
        if x.len() == 4 * n {
            return Ok(x);
        }
        let out = self.floats(n)?;
        launch!(self, "narrow", n, x.ptr(), out.ptr(), n as i32);
        Ok(out)
    }

    fn alternating(
        &self,
        input: ExpertBatch<'_>,
        k: usize,
        mx8: bool,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        input.validate(&[k])?;
        let rows = input.rows();
        let [a, b] = split_alternating_samples(rows.x, rows.g, input.shape().0);
        let train = input.with_rows(Rows { x: &a.x, g: &a.g });
        Ok(self
            .pack_expert(train, k, mx8, opts, Rows { x: &b.x, g: &b.g }, true)?
            .holdout)
    }

    pub fn score_expert_curves(
        &self,
        input: ExpertInput<'_>,
        widths: &[usize],
    ) -> Result<ExpertCurveResult> {
        self.score_curves(
            ExpertBatch::Mistral(input),
            widths,
            &RefitOptions::default(),
        )
    }

    pub fn prune_and_refit_expert(
        &self,
        input: ExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, bool)> {
        let pack = self.pack_expert(
            ExpertBatch::Mistral(input),
            k,
            false,
            opts,
            Rows::default(),
            false,
        )?;
        Ok((
            pack.keep,
            pack.data,
            pack.scales,
            pack.decision == Decision::Accepted,
        ))
    }

    pub fn eval_holdout_expert(
        &self,
        input: ExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        self.alternating(ExpertBatch::Mistral(input), k, false, opts)
    }

    pub fn score_ernie_expert_curves(
        &self,
        input: ErnieExpertInput<'_>,
        widths: &[usize],
    ) -> Result<ExpertCurveResult> {
        self.score_curves(
            ExpertBatch::Ernie(input),
            widths,
            &RefitOptions::default(),
        )
    }

    pub fn prune_and_refit_ernie_expert(
        &self,
        input: ErnieExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, bool)> {
        let pack = self.pack_expert(
            ExpertBatch::Ernie(input),
            k,
            false,
            opts,
            Rows::default(),
            false,
        )?;
        Ok((
            pack.keep,
            pack.data,
            pack.scales,
            pack.decision == Decision::Accepted,
        ))
    }

    pub fn eval_holdout_ernie_expert(
        &self,
        input: ErnieExpertInput<'_>,
        k: usize,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        self.alternating(ExpertBatch::Ernie(input), k, false, opts)
    }

    pub fn score_deepseek_expert_curves(
        &self,
        input: DeepseekExpertInput<'_>,
        widths: &[usize],
    ) -> Result<ExpertCurveResult> {
        self.score_curves(
            ExpertBatch::Deepseek(input),
            widths,
            &RefitOptions::default(),
        )
    }

    pub fn prune_and_refit_deepseek_expert(
        &self,
        input: DeepseekExpertInput<'_>,
        k: usize,
        out_mxfp8: bool,
        opts: &RefitOptions,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, bool)> {
        let pack = self.pack_expert(
            ExpertBatch::Deepseek(input),
            k,
            out_mxfp8,
            opts,
            Rows::default(),
            false,
        )?;
        Ok((
            pack.keep,
            pack.data,
            pack.scales,
            pack.decision == Decision::Accepted,
        ))
    }

    pub fn eval_holdout_deepseek_expert(
        &self,
        input: DeepseekExpertInput<'_>,
        k: usize,
        out_mxfp8: bool,
        opts: &RefitOptions,
    ) -> Result<ExpertHoldoutResult> {
        self.alternating(ExpertBatch::Deepseek(input), k, out_mxfp8, opts)
    }
}

#[cfg(test)]
mod tests;
