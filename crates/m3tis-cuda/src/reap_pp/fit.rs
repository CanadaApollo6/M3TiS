//! Ridge in kept-column or route space, followed by a comparison on packed weights.
use super::{stream::Statistics, *};

pub(super) struct Prepared {
    pub train: Statistics,
    pub val: Option<Statistics>,
    pub perm: Vec<usize>,
    pub down: Buffer,
    pub lat: usize,
    pub h: usize,
    pub m: usize,
    pub neff: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Unchanged,
    Disabled,
    WidthCap,
    LowNeff,
    SliceBetter,
    NormGuard,
    Accepted,
}

pub struct PackedExpert {
    pub keep: Vec<usize>,
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
    pub decision: Decision,
    pub fp64_retries: usize,
    pub holdout: ExpertHoldoutResult,
}

struct System {
    matrix: Buffer,
    rhs: Buffer,
    n: usize,
}

struct Fit {
    weights: Buffer,
    error: f64,
}

// Put intact scale groups first. Compact only the fragments around them.
fn grouped_slice(sorted: &[usize]) -> Vec<usize> {
    let mut whole = Vec::new();
    let mut fragments = Vec::new();
    for group in sorted.chunk_by(|a, b| a / 32 == b / 32) {
        if group.len() == 32 {
            whole.extend_from_slice(group);
        } else {
            fragments.extend_from_slice(group);
        }
    }
    whole.extend(fragments);
    whole
}

fn decide(slice: f64, candidate: f64, slice_sq: f64, candidate_sq: f64) -> Decision {
    if candidate_sq > 1.35_f64.powi(2) * slice_sq {
        Decision::NormGuard
    } else if candidate < slice {
        Decision::Accepted
    } else {
        Decision::SliceBetter
    }
}

impl Prepared {
    fn mean_diag(&self, keep: &[usize]) -> f64 {
        keep.iter()
            .map(|&j| f64::from(self.train.diag[j]))
            .sum::<f64>()
            / keep.len() as f64
    }

    fn metric(&self) -> &Statistics {
        self.val.as_ref().unwrap_or(&self.train)
    }

    fn status(&self, opts: &RefitOptions, k: usize) -> Option<Decision> {
        if !opts.do_chol {
            Some(Decision::Disabled)
        } else if opts.max_refit_width != 0 && k > opts.max_refit_width {
            Some(Decision::WidthCap)
        } else if !opts.eligible(self.neff, k) {
            Some(Decision::LowNeff)
        } else {
            None
        }
    }
}

impl ReapPpSolver {
    pub(super) fn indices(&self, cols: &[usize]) -> Result<Buffer> {
        self.upload(&cols.iter().map(|&j| j as i32).collect::<Vec<_>>())
    }

    fn subgram(&self, p: &Prepared, rows: &[usize], cols: &[usize]) -> Result<Buffer> {
        let n = rows.len() * cols.len();
        let out = self.floats(n)?;
        let (r, c) = (self.indices(rows)?, self.indices(cols)?);
        launch!(
            self,
            "subgram",
            n,
            p.train.gram.ptr(),
            r.ptr(),
            c.ptr(),
            out.ptr(),
            p.h as i32,
            rows.len() as i32,
            n as i32
        );
        Ok(out)
    }

    fn dot(&self, a: &Buffer, b: &Buffer, rows: usize, cols: usize) -> Result<f64> {
        let out = self.scratch(8 * rows)?;
        launch!(
            self,
            "row_dot",
            rows * 32,
            a.ptr(),
            b.ptr(),
            out.ptr(),
            rows as i32,
            cols as i32
        );
        let v = self.download::<f64>(&out, rows)?.into_iter().sum::<f64>();
        if !v.is_finite() {
            return Err("non-finite REAP++ quadratic form".into());
        }
        Ok(v)
    }

    // Compute tr(D G D^T) directly, including changes in retained columns due to packing.
    fn error(&self, p: &Prepared, keep: &[usize], weights: &Buffer) -> Result<f64> {
        let (h, lat) = (p.h, p.lat);
        let mut inverse = vec![-1i32; h];
        for (i, &j) in keep.iter().enumerate() {
            inverse[j] = i as i32;
        }
        let ids = self.upload(&inverse)?;
        let d = self.floats(h * lat)?;
        launch!(
            self,
            "difference",
            h * lat,
            p.down.ptr(),
            weights.ptr(),
            ids.ptr(),
            d.ptr(),
            h as i32,
            keep.len() as i32,
            (h * lat) as i32
        );
        let gd = self.floats(h * lat)?;
        self.linalg
            .product(h, lat, h, p.metric().gram.ptr(), d.ptr(), gd.ptr(), false)?;
        Ok(self.dot(&d, &gd, lat, h)?.max(0.))
    }

    fn dual_columns(&self, p: &Prepared, ids: &[usize]) -> Result<Buffer> {
        let mut tile = Vec::with_capacity(p.m * ids.len());
        for &j in ids {
            tile.extend_from_slice(&p.train.dual[j * p.m..(j + 1) * p.m]);
        }
        self.upload(&tile)
    }

    fn system(&self, p: &Prepared, keep: &[usize]) -> Result<System> {
        let (k, m, lat) = (keep.len(), p.m, p.lat);
        let removed = &p.perm[k..];
        let n = m.min(k);
        let rhs = self.floats(n * lat)?;
        let matrix = if m < k {
            // (Z_S Z_S^T + lambda I) A = Z_U W_U^T. Never form Z_S on device.
            let a = self.floats(m * m)?;
            for (i, cols) in keep.chunks(512).enumerate() {
                let z = self.dual_columns(p, cols)?;
                self.linalg.gemm(
                    &self.linalg.single,
                    false,
                    m,
                    m,
                    cols.len(),
                    z.ptr(),
                    m,
                    z.ptr(),
                    a.ptr(),
                    m,
                    i != 0,
                )?;
            }
            for (i, cols) in removed.chunks(512).enumerate() {
                let z = self.dual_columns(p, cols)?;
                let wu = self.gather(&p.down, &self.indices(cols)?, lat, p.h, cols.len())?;
                self.linalg
                    .product(m, lat, cols.len(), z.ptr(), wu.ptr(), rhs.ptr(), i != 0)?;
            }
            a
        } else {
            // No subtraction of two nearly equal full-output projections.
            let cross = self.subgram(p, keep, removed)?;
            let wu = self.gather(&p.down, &self.indices(removed)?, lat, p.h, removed.len())?;
            self.linalg.product(
                k,
                lat,
                removed.len(),
                cross.ptr(),
                wu.ptr(),
                rhs.ptr(),
                false,
            )?;
            drop((cross, wu));
            self.subgram(p, keep, keep)?
        };
        Ok(System { matrix, rhs, n })
    }

    fn copy_as<T>(&self, src: &Buffer) -> Result<Buffer> {
        if size_of::<T>() == 8 {
            return self.widen(src, src.len() / 4);
        }
        let buf = self.scratch(src.len())?;
        self.stream.dtod_async(buf.ptr(), src.ptr(), src.len())?;
        Ok(buf)
    }

    fn damped<T>(&self, ops: &Ops<T>, a: Buffer, n: usize, ridge: f64) -> Result<Buffer> {
        if !ridge.is_finite() {
            return Err("non-finite ridge".into());
        }
        if size_of::<T>() == 8 {
            launch!(self, "add_diag_f64", n, a.ptr(), n as i32, ridge);
        } else {
            if !(ridge as f32).is_finite() {
                return Err("ridge exceeds FP32".into());
            }
            launch!(self, "add_diag_f32", n, a.ptr(), n as i32, ridge as f32);
        }
        self.factor(ops, a.ptr(), n, Factor::Lower)?;
        Ok(a)
    }

    fn solve_system<T>(&self, ops: &Ops<T>, s: &System, lat: usize, ridge: f64) -> Result<Buffer> {
        let a = self.damped(ops, self.copy_as::<T>(&s.matrix)?, s.n, ridge)?;
        let x = self.copy_as::<T>(&s.rhs)?;
        self.solve(ops, a.ptr(), x.ptr(), s.n, lat)?;
        drop(a);
        self.narrow(x, s.n * lat)
    }

    // A wide factor and its cuSOLVER workspace can coexist with two H x H
    // Grams. On a numerical retry only, move those idle Grams to host memory.
    // The retry closure cannot access p until the exact FP32 values are back.
    fn wide_retry(
        &self,
        p: &mut Prepared,
        width: usize,
        retry: impl FnOnce() -> Result<Buffer>,
    ) -> Result<Buffer> {
        if width < 4096 {
            return retry();
        }
        let offload = |stats: &mut Statistics| -> Result<Vec<f32>> {
            let data = self.download(&stats.gram, stats.gram.len() / 4)?;
            stats.gram = self.floats(1)?;
            Ok(data)
        };
        let train = offload(&mut p.train)?;
        let val = p.val.as_mut().map(offload).transpose()?;
        self.evict_free();
        let result = retry()?;
        p.train.gram = self.upload(&train)?;
        if let (Some(stats), Some(data)) = (&mut p.val, val) {
            stats.gram = self.upload(&data)?;
        }
        Ok(result)
    }

    fn delta(
        &self,
        p: &mut Prepared,
        s: &System,
        keep: &[usize],
        ridge: f64,
        retries: &mut usize,
    ) -> Result<Buffer> {
        let lat = p.lat;
        let x = self
            .solve_system(&self.linalg.single, s, lat, ridge)
            .or_else(|first| {
                *retries += 1;
                self.wide_retry(p, s.n, || {
                    self.solve_system(&self.linalg.double, s, lat, ridge)
                })
                .map_err(|e| format!("REAP++ solve failed in FP32 ({first}) and FP64 ({e})"))
            })?;
        let k = keep.len();
        if s.n == k {
            return Ok(x);
        }
        // Woodbury back-projection delta = Z_S^T A, writing directly at W2 stride.
        let delta = self.floats(k * p.lat)?;
        for (i, cols) in keep.chunks(512).enumerate() {
            let z = self.dual_columns(p, cols)?;
            self.linalg.gemm(
                &self.linalg.single,
                true,
                cols.len(),
                p.lat,
                p.m,
                z.ptr(),
                p.m,
                x.ptr(),
                delta.at(i * 512 * 4),
                k,
                false,
            )?;
        }
        Ok(delta)
    }

    fn fit(
        &self,
        p: &mut Prepared,
        keep: &[usize],
        ws: &Buffer,
        opts: &RefitOptions,
        retries: &mut usize,
    ) -> Result<Fit> {
        let k = keep.len();
        let s = self.system(p, keep)?;
        let mean = p.mean_diag(keep);
        let single = [opts.ridge(k, p.neff)];
        let grid: &[f64] = if p.val.is_some() && opts.alpha.is_none() {
            &[0.005, 0.02, 0.08, 0.25, 0.5]
        } else {
            &single
        };
        let mut best: Option<Fit> = None;
        for &alpha in grid {
            let ridge = (alpha * mean).max(1e-8);
            let weights = self.delta(p, &s, keep, ridge, retries)?;
            // In-sample pricing includes lambda ||delta||^2, even for an
            // interpolating dual solution. Validation always uses raw loss.
            let penalty = if p.val.is_none() {
                ridge * self.dot(&weights, &weights, p.lat, k)?
            } else {
                0.
            };
            launch!(
                self,
                "axpy_f32",
                k * p.lat,
                weights.ptr(),
                ws.ptr(),
                (k * p.lat) as i32,
                1f32
            );
            let error = self.error(p, keep, &weights)? + penalty;
            if best.as_ref().is_none_or(|b| error < b.error) {
                best = Some(Fit { weights, error });
            }
        }
        Ok(best.unwrap())
    }

    fn gptq_factor<T>(&self, ops: &Ops<T>, gram: Buffer, k: usize, ridge: f64) -> Result<Buffer> {
        let q = self.damped(ops, gram, k, ridge)?;
        self.factor(ops, q.ptr(), k, Factor::InvertLower)?;
        launch!(
            self,
            "mirror_lower",
            k * k,
            q.ptr(),
            k as i32,
            (size_of::<T>() == 8) as i32
        );
        self.factor(ops, q.ptr(), k, Factor::Upper)?;
        self.narrow(q, k * k)
    }

    fn candidate(
        &self,
        p: &mut Prepared,
        keep: &[usize],
        ws: &Buffer,
        opts: &RefitOptions,
        mx8: bool,
        retries: &mut usize,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let k = keep.len();
        let fit = self.fit(p, keep, ws, opts, retries)?;
        let u = if opts.do_gptq && k > 32 {
            let gram = self.subgram(p, keep, keep)?;
            let ridge = (opts.gptq_damp * p.mean_diag(keep)).max(1e-8);
            Some(
                self.gptq_factor(&self.linalg.single, gram, k, ridge)
                    .or_else(|first| {
                        *retries += 1;
                        let original = self.subgram(p, keep, keep).map_err(|e| e.to_string())?;
                        self.wide_retry(p, k, || {
                            let wide = self.widen(&original, k * k)?;
                            drop(original);
                            self.gptq_factor(&self.linalg.double, wide, k, ridge)
                        })
                        .map_err(|e| format!("REAP++ GPTQ failed in FP32 ({first}) and FP64 ({e})"))
                    })?,
            )
        } else {
            None
        };
        let diag = self.upload(&keep.iter().map(|&j| p.train.diag[j]).collect::<Vec<_>>())?;
        self.quantize(&fit.weights, p.lat, k, u.as_ref(), mx8, Some(&diag), true)
    }

    pub fn score_curves(
        &self,
        input: ExpertBatch<'_>,
        widths: &[usize],
        opts: &RefitOptions,
    ) -> Result<ExpertCurveResult> {
        let mut p = self.prepare(input, widths, Rows::default(), opts)?;
        let mut result = ExpertCurveResult {
            y_sq: p.metric().y_sq,
            reap_score: p.metric().reap,
            err_del: vec![0.; widths.len()],
            fp64_retries: 0,
        };
        if result.y_sq == 0. {
            return Ok(result);
        }
        for (&k, error) in widths.iter().zip(&mut result.err_del) {
            if k == p.h {
                continue;
            }
            let keep = p.perm[..k].to_vec();
            let ws = self.gather(&p.down, &self.indices(&keep)?, p.lat, p.h, k)?;
            *error = self.error(&p, &keep, &ws)?;
            if p.status(opts, k).is_none() {
                let fit = self.fit(&mut p, &keep, &ws, opts, &mut result.fp64_retries)?;
                *error = error.min(fit.error);
            }
        }
        Ok(result)
    }

    fn packed_slice(&self, p: &Prepared, k: usize, mx8: bool) -> Result<PackedExpert> {
        let pack = |keep: Vec<usize>| -> Result<PackedExpert> {
            let ws = self.gather(&p.down, &self.indices(&keep)?, p.lat, p.h, k)?;
            let (data, scales) = self.quant_mx(&ws, p.lat, k, None, mx8)?;
            Ok(PackedExpert {
                keep,
                data,
                scales,
                decision: Decision::SliceBetter,
                fp64_retries: 0,
                holdout: Default::default(),
            })
        };
        let mut sorted = p.perm[..k].to_vec();
        sorted.sort_unstable();
        let grouped = grouped_slice(&sorted);
        let slice = pack(sorted)?;
        if grouped != slice.keep && !mx8 {
            let alt = pack(grouped)?;
            let loss =
                |s: &PackedExpert| self.error(p, &s.keep, &self.dequant(&s.data, &s.scales)?);
            if loss(&alt)? < loss(&slice)? {
                return Ok(alt);
            }
        }
        Ok(slice)
    }

    /// In holdout mode the second sample set is used only *after* packing.
    /// In production it can serve as validation for ridge and packed selection.
    pub fn pack_expert(
        &self,
        input: ExpertBatch<'_>,
        k: usize,
        mx8: bool,
        opts: &RefitOptions,
        other: Rows<'_>,
        holdout: bool,
    ) -> Result<PackedExpert> {
        input.validate(&[k])?;
        opts.validate()?;
        let (lat, h) = input.shape();
        let (data, scales, src8) = input.down();
        if mx8 && !src8 {
            return Err("cannot upcast MXFP4 experts to MXFP8".into());
        }
        let (mut packed, baseline) = if k == h {
            let (data, scales) = if src8 == mx8 {
                (data.to_vec(), scales.to_vec())
            } else {
                self.quant(&self.dequant_mx(data, scales, true)?, lat, h, None)?
            };
            (
                PackedExpert {
                    keep: (0..h).collect(),
                    data,
                    scales,
                    decision: Decision::Unchanged,
                    fp64_retries: 0,
                    holdout: Default::default(),
                },
                None,
            )
        } else {
            let mut p = self.prepare(
                input,
                &[k],
                if holdout { Rows::default() } else { other },
                opts,
            )?;
            let mut slice = self.packed_slice(&p, k, mx8)?;
            if let Some(reason) = p.status(opts, k) {
                slice.decision = reason;
                (slice, None)
            } else {
                let order = if opts.do_gptq {
                    p.perm[..k].to_vec()
                } else {
                    slice.keep.clone()
                };
                let ordered = self.gather(&p.down, &self.indices(&order)?, lat, h, k)?;
                let (data, scales) =
                    self.candidate(&mut p, &order, &ordered, opts, mx8, &mut slice.fp64_retries)?;
                drop(ordered);
                let actual = self.dequant_mx(&data, &scales, mx8)?;
                let base = self.dequant_mx(&slice.data, &slice.scales, mx8)?;
                let decision = decide(
                    self.error(&p, &slice.keep, &base)?,
                    self.error(&p, &order, &actual)?,
                    self.dot(&base, &base, lat, k)?,
                    self.dot(&actual, &actual, lat, k)?,
                );
                if decision == Decision::Accepted {
                    let winner = PackedExpert {
                        keep: order,
                        data,
                        scales,
                        decision,
                        fp64_retries: slice.fp64_retries,
                        holdout: Default::default(),
                    };
                    (winner, Some(slice))
                } else {
                    slice.decision = decision;
                    (slice, None)
                }
            }
        };
        if holdout && !other.g.is_empty() {
            let eval = input.with_rows(other);
            eval.validate(&[k])?;
            packed.holdout = self.evaluate_packed(eval, &packed, baseline.as_ref(), mx8)?;
        }
        Ok(packed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intact_scale_groups_cpu() {
        let selected = (0..16).chain(32..64).chain(80..96).collect::<Vec<_>>();
        assert_eq!(
            grouped_slice(&selected),
            (32..64).chain(0..16).chain(80..96).collect::<Vec<_>>()
        );
    }

    #[test]
    fn kish_and_acceptance_cpu() {
        assert_eq!(effective_samples(&[]), 0.);
        assert_eq!(effective_samples(&[0.; 8]), 0.);
        assert_eq!(effective_samples(&[0.5; 32]), 32.);
        assert!((effective_samples(&[1., -2.]) - 25. / 17.).abs() < 1e-12);
        let opts = RefitOptions::default();
        assert!(opts.eligible(32., 6144));
        assert!(!opts.eligible(31.999, 256));
        assert!(opts.ridge(512, 256.) > opts.ridge(512, 4096.));
        assert_eq!(
            RefitOptions {
                alpha: Some(0.1),
                ..opts
            }
            .ridge(3072, 32.),
            0.1
        );
        assert_eq!(decide(1., 1., 1., 1.), Decision::SliceBetter);
        assert_eq!(decide(1., 0.9, 1., 2.), Decision::NormGuard);
        assert_eq!(decide(1., 0.9, 1., 1.), Decision::Accepted);
    }
}
