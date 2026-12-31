//! Stream activation tiles into a single Gram shared by all candidate widths.
use super::*;

pub(super) const TILE: usize = 2048;

#[derive(Clone, Copy)]
pub enum ExpertBatch<'a> {
    Mistral(ExpertInput<'a>),
    Ernie(ErnieExpertInput<'a>),
    Deepseek(DeepseekExpertInput<'a>),
}

#[derive(Clone, Copy, Default)]
pub struct Rows<'a> {
    pub x: &'a [u16],
    pub g: &'a [f32],
}

impl<'a> ExpertBatch<'a> {
    pub(super) fn shape(self) -> (usize, usize) {
        match self {
            Self::Mistral(x) => (x.lat, x.hidden),
            Self::Ernie(x) => (x.lat, x.inter),
            Self::Deepseek(x) => (x.h, x.inter),
        }
    }

    pub(super) fn down(self) -> (&'a [u8], &'a [u8], bool) {
        match self {
            Self::Mistral(x) => (x.w2_nib, x.w2_sc, false),
            Self::Ernie(x) => (x.w_down_nib, x.w_down_sc, false),
            Self::Deepseek(x) => (x.w_down_data, x.w_down_sc, x.in_mxfp8),
        }
    }

    pub(super) fn rows(self) -> Rows<'a> {
        match self {
            Self::Mistral(x) => Rows {
                x: x.x_bf16,
                g: x.g_f32,
            },
            Self::Ernie(x) => Rows {
                x: x.x_bf16,
                g: x.g_f32,
            },
            Self::Deepseek(x) => Rows {
                x: x.x_bf16,
                g: x.g_f32,
            },
        }
    }

    pub(super) fn with_rows(self, rows: Rows<'a>) -> Self {
        match self {
            Self::Mistral(x) => Self::Mistral(ExpertInput {
                x_bf16: rows.x,
                g_f32: rows.g,
                ..x
            }),
            Self::Ernie(x) => Self::Ernie(ErnieExpertInput {
                x_bf16: rows.x,
                g_f32: rows.g,
                ..x
            }),
            Self::Deepseek(x) => Self::Deepseek(DeepseekExpertInput {
                x_bf16: rows.x,
                g_f32: rows.g,
                ..x
            }),
        }
    }

    pub(super) fn validate(self, widths: &[usize]) -> Result<()> {
        match self {
            Self::Mistral(x) => x.validate(widths),
            Self::Ernie(x) => x.validate(widths),
            Self::Deepseek(x) => x.validate(widths),
        }
    }
}

pub(super) struct Statistics {
    pub gram: Buffer,
    pub diag: Vec<f32>,
    pub y_sq: f64,
    pub reap: f64,
    // Only when the dual can be smaller than the primal. Stored on the host,
    // column-major, bounded by H^2. The device sees only column tiles.
    pub dual: Vec<f32>,
}

struct Weights {
    gate: Buffer,
    up: Option<Buffer>,
}

impl ReapPpSolver {
    fn weights(&self, input: ExpertBatch<'_>) -> Result<Weights> {
        let (gate, up) = match input {
            ExpertBatch::Mistral(x) => (self.dequant(x.w1_nib, x.w1_sc)?, None),
            ExpertBatch::Ernie(x) => (
                self.dequant(x.w_gate_nib, x.w_gate_sc)?,
                Some(self.dequant(x.w_up_nib, x.w_up_sc)?),
            ),
            ExpertBatch::Deepseek(x) => (
                self.dequant_mx(x.w_gate_data, x.w_gate_sc, x.in_mxfp8)?,
                Some(self.dequant_mx(x.w_up_data, x.w_up_sc, x.in_mxfp8)?),
            ),
        };
        Ok(Weights { gate, up })
    }

    fn tiles(
        &self,
        input: ExpertBatch<'_>,
        w: &Weights,
        mut visit: impl FnMut(usize, usize, &Buffer) -> Result<()>,
    ) -> Result<()> {
        let (lat, h) = input.shape();
        let rows = input.rows();
        for (i, gates) in rows.g.chunks(TILE).enumerate() {
            let start = i * TILE;
            let m = gates.len();
            let tile = input.with_rows(Rows {
                x: &rows.x[start * lat..(start + m) * lat],
                g: gates,
            });
            let z = match tile {
                ExpertBatch::Mistral(x) => self.activations(x, &w.gate)?,
                ExpertBatch::Ernie(x) => {
                    self.activations_ernie(x, &w.gate, w.up.as_ref().unwrap())?
                }
                ExpertBatch::Deepseek(x) => {
                    self.activations_deepseek(x, &w.gate, w.up.as_ref().unwrap())?
                }
            };
            debug_assert_eq!(z.len(), m * h * 4);
            visit(start, m, &z)?;
        }
        Ok(())
    }

    /// Emit routed output rows in the same order as the expert's input rows.
    pub fn routed_outputs(
        &self,
        input: ExpertInput<'_>,
        mut visit: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let (lat, h) = (input.lat, input.hidden);
        input.validate(&[h])?;
        let w = self.weights(ExpertBatch::Mistral(input))?;
        let down = self.dequant(input.w2_nib, input.w2_sc)?;
        // The router scales the output of W2, after the expert nonlinearity.
        let ones = vec![1.; input.g_f32.len()];
        self.tiles(
            ExpertBatch::Mistral(ExpertInput {
                g_f32: &ones,
                ..input
            }),
            &w,
            |start, m, z| {
                let y = self.project(z, &down, m, lat, h)?;
                let mut values = self.download::<f32>(&y, m * lat)?;
                for (row, &gate) in values.chunks_exact_mut(lat).zip(&input.g_f32[start..]) {
                    for v in row {
                        *v *= gate;
                    }
                }
                visit(start, &values);
                Ok(())
            },
        )
    }

    fn accumulate(
        &self,
        input: ExpertBatch<'_>,
        w: &Weights,
        down: &Buffer,
        dual: bool,
    ) -> Result<Statistics> {
        let (lat, h) = input.shape();
        let rows = input.rows().g.len();
        let gram = self.floats(h * h)?;
        let mut y_sq = 0.;
        let mut reap = 0.;
        let mut host = if dual { vec![0.; rows * h] } else { Vec::new() };
        if rows == 0 {
            self.stream.memset_d32_async(gram.ptr(), 0, h * h)?;
        }
        self.tiles(input, w, |start, m, z| {
            self.linalg.gemm(
                &self.linalg.single,
                false,
                h,
                h,
                m,
                z.ptr(),
                h,
                z.ptr(),
                gram.ptr(),
                h,
                start != 0,
            )?;
            if dual {
                let values = self.download::<f32>(z, m * h)?;
                for (i, row) in values.chunks_exact(h).enumerate() {
                    for (j, &v) in row.iter().enumerate() {
                        host[j * rows + start + i] = v;
                    }
                }
            }
            let y = self.project(z, down, m, lat, h)?;
            for sq in self.row_sq(&y, None, m, lat)? {
                y_sq += f64::from(sq);
                reap += f64::from(sq.sqrt());
            }
            Ok(())
        })?;
        let diag = self.floats(h)?;
        launch!(self, "diag_f32", h, gram.ptr(), diag.ptr(), h as i32);
        let diag = self.download::<f32>(&diag, h)?;
        if diag.iter().any(|x| !x.is_finite()) {
            return Err("non-finite REAP++ Gram".into());
        }
        Ok(Statistics {
            gram,
            diag,
            y_sq,
            reap,
            dual: host,
        })
    }

    pub(super) fn prepare(
        &self,
        input: ExpertBatch<'_>,
        widths: &[usize],
        validation: Rows<'_>,
        opts: &RefitOptions,
    ) -> Result<Prepared> {
        opts.validate()?;
        input.validate(widths)?;
        let (lat, h) = input.shape();
        let rows = input.rows().g;
        let m = rows.len();
        let neff = effective_samples(rows);
        let dual = widths
            .iter()
            .any(|&k| m < k && k < h && opts.eligible(neff, k));
        let w = self.weights(input)?;
        let (data, sc, mx8) = input.down();
        let down = self.dequant_mx(data, sc, mx8)?;
        let train = self.accumulate(input, &w, &down, dual)?;
        let mut prior = self.row_sq(&w.gate, None, h, lat)?;
        if let Some(up) = &w.up {
            for (v, u) in prior.iter_mut().zip(self.row_sq(up, None, h, lat)?) {
                *v += u;
            }
        }
        let norms = self.col_norms(&down, lat, h)?;
        let mut scores = Vec::with_capacity(h);
        for j in 0..h {
            let base = prior[j].sqrt() * norms[j];
            let score = if neff == 0. {
                base
            } else {
                train.diag[j].sqrt() * norms[j] + 1e-9 * base
            };
            if !score.is_finite() {
                return Err("non-finite REAP++ neuron score".into());
            }
            scores.push(score);
        }
        let mut perm: Vec<_> = (0..h).collect();
        perm.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let val = if validation.g.is_empty()
            || effective_samples(validation.g) < opts.min_cal_toks
        {
            None
        } else {
            let val = input.with_rows(validation);
            val.validate(widths)?;
            Some(self.accumulate(val, &w, &down, false)?)
        };
        Ok(Prepared {
            train,
            val,
            perm,
            down,
            lat,
            h,
            m,
            neff,
        })
    }
}

impl ReapPpSolver {
    // Score the two actual packed candidates. A DeepSeek downcast changes the
    // gate/up projections as well, even when k == h.
    pub(super) fn evaluate_packed(
        &self,
        input: ExpertBatch<'_>,
        result: &PackedExpert,
        slice: Option<&PackedExpert>,
        mx8: bool,
    ) -> Result<ExpertHoldoutResult> {
        let (lat, h) = input.shape();
        let (data, sc, src8) = input.down();
        let full = self.dequant_mx(data, sc, src8)?;
        let w = self.weights(input)?;
        let mut metric = ExpertHoldoutResult {
            eval_rows: input.rows().g.len(),
            refit: result.decision == Decision::Accepted,
            ..Default::default()
        };
        let k = result.keep.len();
        let candidates = [Some(result), slice]
            .into_iter()
            .flatten()
            .map(|packed| -> Result<_> {
                let ids = self.indices(&packed.keep)?;
                let down = self.dequant_mx(&packed.data, &packed.scales, mx8)?;
                let converted = if let ExpertBatch::Deepseek(x) = input
                    && src8
                    && !mx8
                {
                    let convert = |data, sc| {
                        let blob = self.requant_mxfp8_rows_to_mxfp4(data, sc, &packed.keep, lat)?;
                        let (n, s) = blob.split_at(k * lat / 2);
                        self.dequant(n, s)
                    };
                    Some((
                        convert(x.w_gate_data, x.w_gate_sc)?,
                        convert(x.w_up_data, x.w_up_sc)?,
                    ))
                } else {
                    None
                };
                Ok((ids, down, converted))
            })
            .collect::<Result<Vec<_>>>()?;
        self.tiles(input, &w, |start, m, z| {
            let y = self.project(z, &full, m, lat, h)?;
            let energy = |other: Option<&Buffer>| -> Result<f64> {
                Ok(self
                    .row_sq(&y, other, m, lat)?
                    .into_iter()
                    .map(f64::from)
                    .sum())
            };
            metric.y_sq += energy(None)?;
            for (i, (ids, down, converted)) in candidates.iter().enumerate() {
                if k == h && converted.is_none() {
                    continue;
                }
                let kept = match (input, converted) {
                    (ExpertBatch::Deepseek(x), Some((gate, up))) => self.activations_deepseek(
                        DeepseekExpertInput {
                            inter: k,
                            x_bf16: &x.x_bf16[start * lat..(start + m) * lat],
                            g_f32: &x.g_f32[start..start + m],
                            ..x
                        },
                        gate,
                        up,
                    )?,
                    _ => self.gather(z, ids, m, h, k)?,
                };
                let pred = self.project(&kept, down, m, lat, k)?;
                let error = energy(Some(&pred))?;
                if i == 0 {
                    metric.err_sq += error;
                } else {
                    metric.slice_err_sq += error;
                }
            }
            Ok(())
        })?;
        if slice.is_none() {
            metric.slice_err_sq = metric.err_sq;
        }
        Ok(metric)
    }
}
