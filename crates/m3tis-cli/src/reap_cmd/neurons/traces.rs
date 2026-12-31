use super::*;

pub(super) fn active_layers(
    dir: &Path,
    dst: Option<&Path>,
    layers: usize,
    trunk: usize,
    skip: &[usize],
) -> Result<Vec<usize>> {
    let mut active = Vec::new();
    for l in 0..layers {
        let path = dir.join(format!("layer_{l:02}.bin"));
        if dst.is_some_and(|dst| paths_refer_to_same_file(&path, dst)) {
            return Err("output aliases a trace".into());
        }
        if skip.contains(&l) {
            continue;
        }
        if !path.try_exists()? || path.metadata()?.len() == 0 {
            if l < trunk {
                return Err(format!("missing or empty trunk trace {}. Rerun calibration or explicitly pass --skip-layers {l}", path.display()).into());
            }
        } else {
            active.push(l);
        }
    }
    if active.is_empty() {
        return Err("no unskipped layers with traces".into());
    }
    Ok(active)
}

pub(super) fn words(path: &Path) -> Result<Option<Vec<u32>>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("partial 32-bit word in {}", path.display()).into());
    }
    Ok(Some(
        bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    ))
}

#[derive(Default)]
pub(super) struct Metadata {
    pub scales: Option<Vec<f32>>,
    pub splits: Option<Vec<u8>>,
    pub alternate: bool,
}

impl Metadata {
    pub fn load(a: &Args, ckpt: &Path, arch: ModelArch, rows: usize) -> Result<Self> {
        let dir = &a.paths[1];
        let episodes = words(&dir.join("episodes.u32"))?;
        let split_file = dir.join("splits.u8");
        let splits = split_file
            .try_exists()?
            .then(|| fs::read(split_file))
            .transpose()?;
        let manifest = dir.join("trace_manifest.json");
        if manifest.try_exists()? {
            let v: serde_json::Value = serde_json::from_slice(&fs::read(manifest)?)?;
            if v["format_version"] != 2
                || v["total_tokens"].as_u64() != Some(rows as u64)
                || episodes.is_none()
                || splits.is_none()
                || !dir.join("token_weights.f32").try_exists()?
            {
                return Err("incomplete or mismatched v2 trace metadata".into());
            }
        }
        if episodes.as_ref().is_some_and(|v| v.len() != rows)
            || splits
                .as_ref()
                .is_some_and(|v| v.len() != rows || v.iter().any(|&s| s > 1))
        {
            return Err("invalid episode or split sidecar for trace row count".into());
        }
        if let Some(ids) = &episodes {
            for i in 1..ids.len() {
                if ids[i] < ids[i - 1]
                    || (ids[i] == ids[i - 1] && splits.as_ref().is_some_and(|s| s[i] != s[i - 1]))
                {
                    return Err(format!("noncontiguous or mixed-split episode at row {i}").into());
                }
            }
        }
        let holdout = a.holdout != Holdout::Off;
        let weights_path = dir.join("token_weights.f32");
        if let Some(split) = &splits {
            if !split.contains(&0) || (holdout && !split.contains(&1)) {
                return Err("traces require training rows and holdout evaluation requires validation episodes".into());
            }
        } else if holdout {
            if episodes.is_some() || weights_path.try_exists()? {
                return Err("missing splits.u8 on episode traces".into());
            }
            eprintln!(
                "REAP warning: legacy traces lack splits.u8. Alternating expert routes can leak adjacent context into holdout."
            );
        }
        let mut scales = a.gate_scales(ckpt, arch)?;
        if scales.as_ref().is_some_and(|v| v.len() != rows) {
            return Err("control token count does not match trace rows".into());
        }
        if a.token_weights != Some(false) {
            if let Some(weights) = words(&weights_path)? {
                if weights.len() != rows {
                    return Err("token_weights.f32 does not match trace rows".into());
                }
                let scale = scales.get_or_insert_with(|| vec![1.; rows]);
                for (gate, bits) in scale.iter_mut().zip(weights) {
                    *gate *= f32::from_bits(bits).sqrt();
                    if !gate.is_finite() {
                        return Err("invalid token weight or gate scale".into());
                    }
                }
            } else if a.token_weights == Some(true) {
                return Err("--token-weights requires token_weights.f32".into());
            }
        }
        Ok(Self {
            scales,
            alternate: splits.is_none() && holdout,
            splits,
        })
    }

    pub(super) fn validation(&self, route: usize, row: usize) -> bool {
        self.splits
            .as_ref()
            .map_or(self.alternate && route % 2 == 1, |s| s[row] == 1)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Sample {
    Raw,
    Train,
    Eval,
}

impl Layer<'_> {
    pub(super) fn samples(&self, e: usize, mode: Sample) -> (Vec<u16>, Vec<f32>) {
        let t = &self.trace;
        let mut x = Vec::new();
        let mut g = Vec::new();
        for (route, &i) in self.routes[e].iter().enumerate() {
            let row = i / t.topk;
            let val = self.metadata.is_some_and(|m| m.validation(route, row));
            let gate = t.weights[i];
            let norm = self.inv_norm.map_or(1., |v| v[row]);
            g.push(match mode {
                Sample::Raw => gate,
                Sample::Train if !val => {
                    let scale = self.g_scale.map_or(1., |v| v[row]);
                    gate * scale * if self.train_post_norm { norm } else { 1. }
                }
                Sample::Eval if val => gate * norm,
                _ => continue,
            });
            x.extend_from_slice(&t.latent_in[row * t.lat..(row + 1) * t.lat]);
        }
        (x, g)
    }

    // Exact routed sum in latent coordinates, before RMSNorm. This scalar
    // approximation deliberately omits learned per-coordinate gamma and the
    // directional Jacobian. Neither is present in the packed expert weights.
    pub(super) fn inverse_norms(
        &self,
        solver: &ReapPpSolver,
        file: &File,
        entries: &[ExpertEntry],
        widths: &[i32],
        clamp: f32,
        layer: usize,
    ) -> Result<Vec<f32>> {
        let t = &self.trace;
        let mut sum = vec![0f32; t.latent_in.len()];
        for (e, routes) in self.routes.iter().enumerate() {
            if routes.is_empty() {
                continue;
            }
            let expert = Expert::new(components(file, &entries[e])?, self.samples(e, Sample::Raw));
            let input = expert.input(t.lat, widths[e] as usize, clamp);
            solver.routed_outputs(input, |start, values| {
                for (&route, y) in routes[start..].iter().zip(values.chunks_exact(t.lat)) {
                    let row = route / t.topk;
                    for (v, &delta) in sum[row * t.lat..(row + 1) * t.lat].iter_mut().zip(y) {
                        *v += delta;
                    }
                }
            })?;
        }
        inverse_rms(&sum, t.lat, layer)
    }
}

fn inverse_rms(sum: &[f32], lat: usize, layer: usize) -> Result<Vec<f32>> {
    let mut norms = sum
        .chunks_exact(lat)
        .map(|v| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt())
        .collect::<Vec<_>>();
    if norms.iter().any(|n| !n.is_finite()) {
        return Err("non-finite routed sum".into());
    }
    let inverse = norms
        .iter()
        .map(|&n| (1. / (n / (lat as f64).sqrt()).max(1e-6)) as f32)
        .collect();
    norms.sort_unstable_by(f64::total_cmp);
    let [p10, p50, p90, p99] = [10, 50, 90, 99].map(|q| norms[(norms.len() - 1) * q / 100]);
    println!("layer {layer}: ||S_t|| p10={p10:.4e} p50={p50:.4e} p90={p90:.4e} p99={p99:.4e}");
    Ok(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_rms_and_cancellation_cpu() -> Result<()> {
        let inverse = inverse_rms(&[3., 4., 0., 0., 0., 0., 0., 0., 2., 2., 2., 2.], 4, 0)?;
        assert_eq!(inverse, [0.4, 1e6, 0.5]);
        assert!(inverse_rms(&[f32::NAN], 1, 0).is_err());
        Ok(())
    }

    #[test]
    fn episode_boundaries_and_canonical_holdout_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let mut args = Args::parse(&[
            "src".into(),
            dir.display().to_string(),
            "--ratio".into(),
            "0.5".into(),
            "--control-ids".into(),
            "42".into(),
            "--control-weight".into(),
            "9".into(),
            "--control-window".into(),
            "3".into(),
            "--eval-holdout-only".into(),
            "--alpha".into(),
            "auto".into(),
            "--min-unobserved-width".into(),
            "1024".into(),
        ])?;
        super::super::super::write_trace_tokens(dir, &[42, 1, 42, 1])?;
        let mut file = File::create(dir.join("layer_00.bin"))?;
        m3tis_format::reap::write_trace_frame(
            &mut file,
            0,
            1,
            1,
            &[1, 2, 3, 4],
            &[0; 4],
            &[0.5; 4],
        )?;
        fs::write(
            dir.join("episodes.u32"),
            [0u32, 0, 1, 1].map(u32::to_le_bytes).concat(),
        )?;
        fs::write(dir.join("splits.u8"), [0, 0, 1, 1])?;
        fs::write(
            dir.join("token_weights.f32"),
            [4f32, 1., 100., 0.].map(f32::to_le_bytes).concat(),
        )?;
        let sample = |a: &Args| -> Result<_> {
            let metadata = Metadata::load(a, dir, ModelArch::Mistral5, 4)?;
            let mut layer = Layer::read(dir, 0, 1, (1, 1), metadata.scales.as_deref())?;
            layer.metadata = Some(&metadata);
            layer.inv_norm = Some(&[2., 2., 4., 4.]);
            layer.train_post_norm = !a.no_post_norm_weight;
            let mut counts = [0];
            layer.count_hits(&mut counts);
            assert_eq!(counts, [2]);
            Ok((
                layer.samples(0, Sample::Train),
                layer.samples(0, Sample::Eval),
            ))
        };
        let (train, eval) = sample(&args)?;
        assert_eq!(train, (vec![1, 2], vec![6., 1.]));
        assert_eq!(eval, (vec![3, 4], vec![2., 2.]));
        args.token_weights = Some(false);
        args.no_post_norm_weight = true;
        let (train, unweighted) = sample(&args)?;
        assert_eq!(train.1, [1.5, 0.5]);
        assert_eq!(eval, unweighted);
        fs::write(dir.join("splits.u8"), [0, 1, 1, 1])?;
        assert!(sample(&args).is_err());
        fs::write(dir.join("splits.u8"), [0; 4])?;
        assert!(sample(&args).is_err());
        fs::remove_file(dir.join("splits.u8"))?;
        assert!(sample(&args).is_err());
        Ok(())
    }

    #[test]
    fn trunk_trace_completeness_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        fs::write(dir.join("layer_00.bin"), [1])?;
        assert!(active_layers(dir, None, 3, 2, &[]).is_err());
        fs::write(dir.join("layer_01.bin"), [])?;
        assert!(active_layers(dir, None, 3, 2, &[]).is_err());
        assert_eq!(active_layers(dir, None, 3, 2, &[1])?, [0]);
        fs::write(dir.join("layer_01.bin"), [1])?;
        assert_eq!(active_layers(dir, None, 3, 2, &[])?, [0, 1]);
        Ok(())
    }

    #[test]
    fn auxiliary_ranks_are_reserved_cpu() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("out");
        let mut writer = PackWriter::new(File::create(&path)?, PackVersion::V4Mxfp4)?;
        for rank in [1, 3, 0, 2] {
            writer.push(rank, std::array::from_fn(|_| vec![0; 4096]))?;
        }
        writer.rank_by_hits(&[1, 100, 0, 0], 2)?;
        writer.finish(2, 2)?;
        let cat = PackCatalog::open(&path)?;
        assert_eq!(
            cat.entries.iter().map(|e| e.zipf_rank).collect::<Vec<_>>(),
            [3, 1, 0, 2]
        );
        Ok(())
    }
}
