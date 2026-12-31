//! Calibration-based REAP (*Router-weighted Expert Activation Pruning*, Lasby et al.,
//! Cerebras, `arXiv:2510.13999`) saliency profiles and structural pruning plans for M3TiS MoE packs.
//!
//! Computes exact per-expert calibration statistics during M3TiS prefill:
//! - `count[l, e]` (`|X_e|`): routed calibration token count.
//! - `ean_sum[l, e]`: `sum_{x in X_e} ||f_e(x)||_2`.
//! - `weighted_ean_sum[l, e]`: `sum_{x in X_e} g_e(x) * ||f_e(x)||_2`.
//! - `weighted_freq_sum[l, e]`: `sum_{x in X_e} g_e(x)`.
//! - `max_activation[l, e]`: `max_{x in X_e} max_d f_e(x)_d` (for Cerebras super-expert /
//!   outlier preservation).
//!
//! REAP saliency (Eq. 1 of `arXiv:2510.13999`) is:
//! `S_e = weighted_ean_sum[e] / count[e]` (or `0.0` when `count[e] == 0`).

use crate::moe_guardrail::MoEAddressGuardrail;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const REAP_MAGIC: &[u8; 8] = b"M3TISRP1";
const HEADER_BYTES: usize = 32;
const RECORD_BYTES: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReapMetric {
    /// Exact Cerebras REAP Eq. 1: mean over active tokens of `g_e(x) * ||f_e(x)||_2`.
    Reap,
    /// Sum over active tokens of `g_e(x) * ||f_e(x)||_2` (frequency-weighted REAP).
    WeightedEanSum,
    /// Mean over active tokens of `||f_e(x)||_2` (router-unweighted EAN mean).
    EanMean,
    /// Pure activation frequency `|X_e|`.
    Frequency,
}

impl ReapMetric {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "reap" => Ok(Self::Reap),
            "weighted_ean" | "weighted_ean_sum" | "reap_sum" => Ok(Self::WeightedEanSum),
            "ean" | "ean_mean" => Ok(Self::EanMean),
            "freq" | "frequency" => Ok(Self::Frequency),
            _ => Err(format!(
                "unknown REAP metric '{s}': expected reap, weighted_ean, ean_mean, or frequency"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Reap => "reap",
            Self::WeightedEanSum => "weighted_ean",
            Self::EanMean => "ean_mean",
            Self::Frequency => "frequency",
        }
    }
}

/// Per-expert accumulated calibration statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExpertStats {
    pub count: u64,
    pub ean_sum: f64,
    pub weighted_ean_sum: f64,
    pub weighted_freq_sum: f64,
    pub max_activation: f32,
}

impl ExpertStats {
    #[inline]
    pub fn observe(&mut self, gate_weight: f32, out_l2_norm: f32, out_max_act: f32) {
        if !gate_weight.is_finite() || !out_l2_norm.is_finite() {
            return;
        }
        let first = self.count == 0;
        let g = gate_weight as f64;
        let n = out_l2_norm as f64;
        self.count = self.count.saturating_add(1);
        self.ean_sum += n;
        self.weighted_ean_sum += g * n;
        self.weighted_freq_sum += g;
        if out_max_act.is_finite() && (first || out_max_act > self.max_activation) {
            self.max_activation = out_max_act;
        }
    }

    #[inline]
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        let self_empty = self.count == 0;
        self.count = self.count.saturating_add(other.count);
        self.ean_sum += other.ean_sum;
        self.weighted_ean_sum += other.weighted_ean_sum;
        self.weighted_freq_sum += other.weighted_freq_sum;
        if other.max_activation.is_finite()
            && (self_empty || other.max_activation > self.max_activation)
        {
            self.max_activation = other.max_activation;
        }
    }

    #[inline]
    pub fn score(&self, metric: ReapMetric) -> f64 {
        match metric {
            ReapMetric::Reap => {
                if self.count == 0 {
                    0.0
                } else {
                    self.weighted_ean_sum / (self.count as f64)
                }
            }
            ReapMetric::WeightedEanSum => self.weighted_ean_sum,
            ReapMetric::EanMean => {
                if self.count == 0 {
                    0.0
                } else {
                    self.ean_sum / (self.count as f64)
                }
            }
            ReapMetric::Frequency => self.count as f64,
        }
    }
}

/// Complete per-layer, per-expert REAP calibration profile (`M3TISRP1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReapProfile {
    pub layers: usize,
    pub experts_per_layer: usize,
    pub total_tokens: u64,
    /// Active per-token routing width (`top_k`) recorded during calibration (`0` = unspecified).
    pub top_k: u32,
    pub stats: Vec<ExpertStats>,
}

impl ReapProfile {
    pub fn new(layers: usize, experts_per_layer: usize) -> Self {
        let total = layers
            .checked_mul(experts_per_layer)
            .expect("REAP profile expert count overflow");
        Self {
            layers,
            experts_per_layer,
            total_tokens: 0,
            top_k: 0,
            stats: vec![ExpertStats::default(); total],
        }
    }

    #[inline]
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k.min(u32::MAX as usize) as u32;
        self
    }

    #[inline]
    pub fn total_experts(&self) -> usize {
        self.stats.len()
    }

    #[inline]
    pub fn observe(&mut self, key: usize, gate_weight: f32, out_l2_norm: f32, out_max_act: f32) {
        if let Some(slot) = self.stats.get_mut(key) {
            slot.observe(gate_weight, out_l2_norm, out_max_act);
        }
    }

    #[inline]
    pub fn add_tokens(&mut self, n: u64) {
        self.total_tokens = self.total_tokens.saturating_add(n);
    }

    pub fn merge(&mut self, other: &Self) -> io::Result<()> {
        if (self.layers, self.experts_per_layer) != (other.layers, other.experts_per_layer) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cannot merge REAP profiles of shapes {}x{} and {}x{}",
                    self.layers, self.experts_per_layer, other.layers, other.experts_per_layer
                ),
            ));
        }
        if self.top_k != 0 && other.top_k != 0 && self.top_k != other.top_k {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cannot merge REAP profiles with different top_k ({} vs {})",
                    self.top_k, other.top_k
                ),
            ));
        }
        self.top_k = self.top_k.max(other.top_k);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
        for (dst, src) in self.stats.iter_mut().zip(&other.stats) {
            dst.merge(src);
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut w = BufWriter::new(File::create(path)?);
        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(REAP_MAGIC);
        hdr[8..12].copy_from_slice(&(self.layers as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(self.experts_per_layer as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&self.total_tokens.to_le_bytes());
        hdr[28..32].copy_from_slice(&self.top_k.to_le_bytes());
        w.write_all(&hdr)?;
        let mut rec = [0u8; RECORD_BYTES];
        for s in &self.stats {
            rec[0..8].copy_from_slice(&s.count.to_le_bytes());
            rec[8..16].copy_from_slice(&s.ean_sum.to_le_bytes());
            rec[16..24].copy_from_slice(&s.weighted_ean_sum.to_le_bytes());
            rec[24..32].copy_from_slice(&s.weighted_freq_sum.to_le_bytes());
            rec[32..36].copy_from_slice(&s.max_activation.to_le_bytes());
            rec[36..40].copy_from_slice(&0u32.to_le_bytes());
            w.write_all(&rec)?;
        }
        w.flush()
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let file_bytes = f.metadata()?.len();
        if file_bytes < HEADER_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "REAP profile shorter than 32-byte header",
            ));
        }
        let mut r = BufReader::new(f);
        let mut hdr = [0u8; HEADER_BYTES];
        r.read_exact(&mut hdr)?;
        if &hdr[0..8] != REAP_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unrecognized REAP profile magic (expected M3TISRP1)",
            ));
        }
        let layers = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let experts_per_layer = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let total_tokens = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let flags = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
        let top_k = u32::from_le_bytes(hdr[28..32].try_into().unwrap());
        if flags != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported REAP profile flags {flags:#x}"),
            ));
        }
        if (top_k as usize) > experts_per_layer {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("REAP profile top_k ({top_k}) exceeds experts_per_layer ({experts_per_layer})"),
            ));
        }
        let total = layers
            .checked_mul(experts_per_layer)
            .filter(|&n| n > 0)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid REAP profile geometry"))?;
        let expected_bytes = (HEADER_BYTES as u64)
            .checked_add((total as u64).saturating_mul(RECORD_BYTES as u64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "REAP profile size overflow"))?;
        if file_bytes != expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("REAP profile size mismatch: got {file_bytes} B, expected {expected_bytes} B"),
            ));
        }
        let mut stats = Vec::with_capacity(total);
        let mut rec = [0u8; RECORD_BYTES];
        for key in 0..total {
            r.read_exact(&mut rec)?;
            let s = ExpertStats {
                count: u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                ean_sum: f64::from_le_bytes(rec[8..16].try_into().unwrap()),
                weighted_ean_sum: f64::from_le_bytes(rec[16..24].try_into().unwrap()),
                weighted_freq_sum: f64::from_le_bytes(rec[24..32].try_into().unwrap()),
                max_activation: f32::from_le_bytes(rec[32..36].try_into().unwrap()),
            };
            if !s.ean_sum.is_finite()
                || !s.weighted_ean_sum.is_finite()
                || !s.weighted_freq_sum.is_finite()
                || !s.max_activation.is_finite()
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("non-finite REAP statistic for expert {key}"),
                ));
            }
            stats.push(s);
        }
        Ok(Self {
            layers,
            experts_per_layer,
            total_tokens,
            top_k,
            stats,
        })
    }

    /// Exact Cerebras super-expert / outlier mask (`get_super_expert_indices` in
    /// `CerebrasResearch/reap/src/reap/model_util.py`):
    /// marks experts whose `max_activation > max(P99.5, global_max / 10.0)`.
    /// When `include_last_layers` is `false` (`preserve_super_experts`), only the first
    /// `floor(0.75 * layers)` layers are eligible; when `true` (`preserve_outliers`), all
    /// layers are eligible.
    pub fn super_expert_mask(&self, include_last_layers: bool) -> (Vec<bool>, f64) {
        let total = self.stats.len();
        let mut mask = vec![false; total];
        if total == 0 {
            return (mask, 0.0);
        }
        let mut vals: Vec<f64> = self.stats.iter().map(|s| s.max_activation as f64).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        let global_max = *vals.last().unwrap_or(&0.0);
        if global_max <= 0.0 {
            return (mask, 0.0);
        }
        // Linear interpolation quantile matching `torch.quantile(..., 0.995)`.
        let pos = 0.995 * ((total - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        let p995 = vals[lo] * (1.0 - frac) + vals[hi] * frac;
        let threshold = p995.max(global_max / 10.0);

        let eligible_layers = if include_last_layers {
            self.layers
        } else {
            (self.layers * 3) / 4
        };
        for l in 0..eligible_layers {
            let base = l * self.experts_per_layer;
            for e in 0..self.experts_per_layer {
                let key = base + e;
                if (self.stats[key].max_activation as f64) > threshold {
                    mask[key] = true;
                }
            }
        }
        (mask, threshold)
    }

    /// Build a Zipf-like popularity rank vector (`0` = highest score/frequency) for TOC ordering.
    pub fn zipf_ranks(&self, metric: ReapMetric) -> Vec<u32> {
        let total = self.stats.len();
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_unstable_by(|&a, &b| {
            self.stats[b]
                .score(metric)
                .total_cmp(&self.stats[a].score(metric))
                .then_with(|| self.stats[b].count.cmp(&self.stats[a].count))
                .then_with(|| a.cmp(&b))
        });
        let mut ranks = vec![0u32; total];
        for (rank, &key) in order.iter().enumerate() {
            ranks[key] = rank as u32;
        }
        ranks
    }

    /// Compute a structural REAP pruning plan selecting which experts remain live.
    pub fn build_plan(&self, opts: &ReapPlanOpts) -> Result<ReapPlan, String> {
        if !opts.ratio.is_finite() || !(0.0..1.0).contains(&opts.ratio) {
            return Err(format!(
                "invalid REAP prune ratio {}: expected 0.0 <= ratio < 1.0",
                opts.ratio
            ));
        }
        if opts.preserve_super_experts && opts.preserve_outliers {
            return Err("cannot set both preserve_super_experts and preserve_outliers".to_owned());
        }
        let min_live = opts.min_live_per_layer.max(self.top_k as usize).max(1);
        if min_live > self.experts_per_layer {
            return Err(format!(
                "min_live_per_layer ({min_live}) exceeds experts_per_layer ({})",
                self.experts_per_layer
            ));
        }
        let total = self.total_experts();
        let mut live = vec![true; total];
        let mut protected = vec![false; total];
        let mut protected_super = 0usize;
        let mut protected_address = 0usize;

        let (super_mask, super_threshold) = if opts.preserve_super_experts || opts.preserve_outliers {
            self.super_expert_mask(opts.preserve_outliers)
        } else {
            (vec![false; total], 0.0)
        };
        for key in 0..total {
            if super_mask[key] {
                protected[key] = true;
                protected_super += 1;
            }
        }

        let mut skipped_layer = vec![false; self.layers];
        for &l in &opts.skip_layers {
            if l < self.layers {
                skipped_layer[l] = true;
            }
        }
        // Exclude only trailing skipped, unvisited draft layers (e.g., ERNIE-5.5 DSpark 42..45)
        // when deriving trunk depth for MoE address-band protection, so skipping calibrated
        // trailing trunk layers (e.g., L39 in 40L or L63 in 64L) preserves the trunk preset.
        let layer_unvisited = |l: usize| {
            let base = l * self.experts_per_layer;
            self.stats[base..base + self.experts_per_layer]
                .iter()
                .all(|s| s.count == 0)
        };
        let trailing_draft = (0..self.layers)
            .rev()
            .take_while(|&l| skipped_layer[l] && layer_unvisited(l))
            .count();
        let trunk_layers = self.layers - trailing_draft;
        let guardrail = opts.protect_address_layers.then(|| {
            MoEAddressGuardrail::for_num_layers(trunk_layers + opts.dense_prefix)
        });
        for l in 0..self.layers {
            let addr_protected = l < trunk_layers
                && !skipped_layer[l]
                && guardrail
                    .as_ref()
                    .is_some_and(|g| g.is_layer_protected(l + opts.dense_prefix));
            if skipped_layer[l] || addr_protected {
                let base = l * self.experts_per_layer;
                for e in 0..self.experts_per_layer {
                    let key = base + e;
                    if addr_protected && !protected[key] {
                        protected_address += 1;
                    }
                    protected[key] = true;
                }
            }
        }

        let cmp_prune_order = |&a: &usize, &b: &usize| {
            self.stats[a]
                .score(opts.metric)
                .total_cmp(&self.stats[b].score(opts.metric))
                .then_with(|| self.stats[a].count.cmp(&self.stats[b].count))
                .then_with(|| a.cmp(&b))
        };

        if opts.global {
            let eligible_layers = (0..self.layers)
                .filter(|&l| {
                    let base = l * self.experts_per_layer;
                    (base..base + self.experts_per_layer).any(|k| !protected[k])
                })
                .count();
            let target_prune = ((eligible_layers * self.experts_per_layer) as f64 * opts.ratio)
                .round() as usize;
            let mut cands: Vec<usize> = (0..total).filter(|&k| !protected[k]).collect();
            cands.sort_unstable_by(cmp_prune_order);
            let mut layer_live = vec![self.experts_per_layer; self.layers];
            let mut pruned = 0usize;
            for key in cands {
                if pruned >= target_prune {
                    break;
                }
                let l = key / self.experts_per_layer;
                if layer_live[l] > min_live {
                    live[key] = false;
                    layer_live[l] -= 1;
                    pruned += 1;
                }
            }
        } else {
            let target_per_layer = ((self.experts_per_layer as f64) * opts.ratio).round() as usize;
            for l in 0..self.layers {
                let base = l * self.experts_per_layer;
                let mut cands: Vec<usize> = (base..base + self.experts_per_layer)
                    .filter(|&k| !protected[k])
                    .collect();
                if cands.is_empty() {
                    continue;
                }
                cands.sort_unstable_by(cmp_prune_order);
                let max_prunable = self.experts_per_layer.saturating_sub(min_live);
                let to_prune = target_per_layer.min(max_prunable).min(cands.len());
                for &key in &cands[..to_prune] {
                    live[key] = false;
                }
            }
        }

        let mut per_layer_live = vec![0usize; self.layers];
        let mut live_experts = 0usize;
        for (key, &is_live) in live.iter().enumerate() {
            if is_live {
                per_layer_live[key / self.experts_per_layer] += 1;
                live_experts += 1;
            }
        }
        Ok(ReapPlan {
            live_mask: live,
            total_experts: total,
            live_experts,
            pruned_experts: total - live_experts,
            protected_super_experts: protected_super,
            protected_address_experts: protected_address,
            super_threshold,
            per_layer_live,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ReapPlanOpts {
    pub ratio: f64,
    pub metric: ReapMetric,
    pub min_live_per_layer: usize,
    pub preserve_super_experts: bool,
    pub preserve_outliers: bool,
    pub protect_address_layers: bool,
    pub dense_prefix: usize,
    pub skip_layers: Vec<usize>,
    pub global: bool,
}

impl Default for ReapPlanOpts {
    fn default() -> Self {
        Self {
            ratio: 0.25,
            metric: ReapMetric::Reap,
            min_live_per_layer: 8,
            preserve_super_experts: true,
            preserve_outliers: false,
            protect_address_layers: false,
            dense_prefix: 0,
            skip_layers: Vec::new(),
            global: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReapPlan {
    pub live_mask: Vec<bool>,
    pub total_experts: usize,
    pub live_experts: usize,
    pub pruned_experts: usize,
    pub protected_super_experts: usize,
    pub protected_address_experts: usize,
    pub super_threshold: f64,
    pub per_layer_live: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reap_profile_roundtrip_and_corruption_checks() {
        let mut p = ReapProfile::new(2, 4);
        p.add_tokens(512);
        p.observe(0, 0.25, 10.0, 2.5);
        p.observe(0, 0.75, 20.0, 5.0);
        p.observe(5, 0.50, 8.0, 1.25);

        assert_eq!(p.stats[0].count, 2);
        assert!((p.stats[0].score(ReapMetric::Reap) - 8.75).abs() < 1e-9);
        assert!((p.stats[0].score(ReapMetric::WeightedEanSum) - 17.5).abs() < 1e-9);
        assert!((p.stats[0].score(ReapMetric::EanMean) - 15.0).abs() < 1e-9);
        assert_eq!(p.stats[0].score(ReapMetric::Frequency), 2.0);
        assert_eq!(p.stats[1].score(ReapMetric::Reap), 0.0);

        let path = std::env::temp_dir().join(format!("m3tis_reap_test_{}.reap", std::process::id()));
        p.save(&path).unwrap();
        let loaded = ReapProfile::load(&path).unwrap();
        assert_eq!(loaded, p);

        // Corrupt magic and NaN stat must be rejected.
        let mut bad = std::fs::read(&path).unwrap();
        bad[0] = b'X';
        std::fs::write(&path, &bad).unwrap();
        assert!(ReapProfile::load(&path).is_err());

        let mut nan_bytes = std::fs::read(&path).unwrap();
        nan_bytes[0] = b'M';
        nan_bytes[HEADER_BYTES + 8..HEADER_BYTES + 16].copy_from_slice(&f64::NAN.to_le_bytes());
        std::fs::write(&path, &nan_bytes).unwrap();
        assert!(ReapProfile::load(&path).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reap_distinguishes_frequency_from_router_weighted_norm_and_preserves_super_experts() {
        // 4 layers x 128 experts = 512 experts (2 super-experts = 0.39% < 0.5% P99.5 cutoff).
        let epl = 128usize;
        let mut p = ReapProfile::new(4, epl);
        for l in 0..4 {
            for e in 0..epl {
                let key = l * epl + e;
                if e == 0 {
                    // High frequency, tiny router*norm (REAP = 0.1) -> Frequency keeps, REAP prunes!
                    for _ in 0..100 {
                        p.observe(key, 0.05, 2.0, 0.5);
                    }
                } else if e == 1 {
                    // Low frequency, high router*norm (REAP = 25.0) -> Frequency prunes, REAP keeps!
                    p.observe(key, 0.5, 50.0, 4.0);
                } else if l == 0 && e == 2 {
                    // Super expert in layer 0: low REAP (0.05) but huge max_activation = 1000.0!
                    p.observe(key, 0.01, 5.0, 1000.0);
                } else if l == 3 && e == 2 {
                    // Last-layer outlier (layer 3 >= 75% of 4): max_activation = 1000.0.
                    p.observe(key, 0.01, 5.0, 1000.0);
                } else {
                    for _ in 0..10 {
                        p.observe(key, 0.2, 10.0 + (e as f32) * 0.1, 2.0);
                    }
                }
            }
        }

        // REAP with preserve_super_experts=true, ratio=0.25 (prune 32 of 128 per layer):
        let plan = p
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                metric: ReapMetric::Reap,
                min_live_per_layer: 8,
                preserve_super_experts: true,
                preserve_outliers: false,
                ..Default::default()
            })
            .unwrap();
        // Layer 0: e=0 (REAP 0.1) is pruned, e=1 (REAP 25.0) is kept, e=2 (super expert!) is kept!
        assert!(!plan.live_mask[0]);
        assert!(plan.live_mask[1]);
        assert!(plan.live_mask[2]);
        assert_eq!(plan.protected_super_experts, 1);
        // Layer 3 (last 25%): e=2 is NOT protected when preserve_outliers=false, so e=2 (0.05) & e=0 (0.1) are pruned.
        assert!(!plan.live_mask[3 * epl]);
        assert!(!plan.live_mask[3 * epl + 2]);
        assert!(plan.live_mask[3 * epl + 1]);

        // With preserve_outliers=true, layer 3's e=2 IS also protected.
        let plan_out = p
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                metric: ReapMetric::Reap,
                min_live_per_layer: 8,
                preserve_super_experts: false,
                preserve_outliers: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(plan_out.protected_super_experts, 2);
        assert!(plan_out.live_mask[3 * epl + 2]);

        // Frequency metric does the opposite of REAP: keeps e=0 (100 hits), prunes e=1 (1 hit).
        let plan_freq = p
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                metric: ReapMetric::Frequency,
                min_live_per_layer: 8,
                preserve_super_experts: false,
                preserve_outliers: false,
                ..Default::default()
            })
            .unwrap();
        assert!(plan_freq.live_mask[0]);
        assert!(!plan_freq.live_mask[1]);
    }

    #[test]
    fn reap_respects_address_guardrail_skip_layers_and_min_live_floor() {
        let mut p = ReapProfile::new(8, 8);
        for k in 0..64 {
            p.observe(k, 0.1, (k % 8) as f32 + 1.0, 1.0);
        }
        let plan = p
            .build_plan(&ReapPlanOpts {
                ratio: 0.75,
                metric: ReapMetric::Reap,
                min_live_per_layer: 4,
                preserve_super_experts: false,
                preserve_outliers: false,
                protect_address_layers: true,
                dense_prefix: 0,
                skip_layers: vec![2],
                global: false,
            })
            .unwrap();
        // L0 (Encode), L4..=6 (Address band for 8L), and L2 (skipped) stay 8/8 live.
        for l in [0, 2, 4, 5, 6] {
            assert_eq!(plan.per_layer_live[l], 8, "layer {l} should be protected");
        }
        // Unprotected layers L1, L3, L7 clamp at min_live_per_layer=4 (not 2!).
        for l in [1, 3, 7] {
            assert_eq!(plan.per_layer_live[l], 4, "layer {l} should clamp at min_live");
        }
    }

    #[test]
    fn reap_s4_top_k_floor_s8_trailing_draft_layers_and_s12_negative_max() {
        // S12: all-negative activation maxima are preserved across observe & merge.
        let mut neg = ExpertStats::default();
        neg.observe(0.5, 2.0, -2.0);
        assert_eq!(neg.max_activation, -2.0);
        neg.observe(0.5, 3.0, -5.0);
        assert_eq!(neg.max_activation, -2.0);
        neg.observe(0.5, 1.0, -0.5);
        assert_eq!(neg.max_activation, -0.5);
        let mut dst = ExpertStats::default();
        dst.merge(&neg);
        assert_eq!(dst.max_activation, -0.5);
        dst.merge(&ExpertStats::default());
        assert_eq!(dst.max_activation, -0.5);

        // S4: profile.top_k roundtrips in M3TISRP1 header and enforces global min-live >= 10 (ERNIE).
        let mut ernie_trunk = ReapProfile::new(42, 512).with_top_k(10);
        ernie_trunk.add_tokens(256);
        for l in 0..42 {
            for e in 0..512 {
                // Make layer 0 much weaker so --global concentrates pruning there.
                let score = if l == 0 { 0.001 * (e as f32 + 1.0) } else { 10.0 + e as f32 };
                ernie_trunk.observe(l * 512 + e, 0.2, score, score);
            }
        }
        let path = std::env::temp_dir().join(format!("m3tis_reap_s4_{}.reap", std::process::id()));
        ernie_trunk.save(&path).unwrap();
        let reloaded = ReapProfile::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(reloaded.top_k, 10);
        let gplan = reloaded
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                metric: ReapMetric::Reap,
                min_live_per_layer: 8, // lower than top_k=10 -> clamped up to 10!
                preserve_super_experts: false,
                preserve_outliers: false,
                global: true,
                ..Default::default()
            })
            .unwrap();
        assert!(
            gplan.per_layer_live.iter().all(|&n| n >= 10),
            "expected all layers >= top_k=10, got min={:?}",
            gplan.per_layer_live.iter().min()
        );

        // S8: adding 3 skipped trailing DSpark draft layers preserves exact ERNIE 43L address band (25..=36).
        let mut ernie_with_draft = ReapProfile::new(45, 16).with_top_k(10);
        let mut ernie_no_draft = ReapProfile::new(42, 16).with_top_k(10);
        for l in 0..42 {
            for e in 0..16 {
                ernie_with_draft.observe(l * 16 + e, 0.2, (e + 1) as f32, 1.0);
                ernie_no_draft.observe(l * 16 + e, 0.2, (e + 1) as f32, 1.0);
            }
        }
        let p_no = ernie_no_draft
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                min_live_per_layer: 10,
                preserve_super_experts: false,
                protect_address_layers: true,
                dense_prefix: 1,
                ..Default::default()
            })
            .unwrap();
        let p_with = ernie_with_draft
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                min_live_per_layer: 10,
                preserve_super_experts: false,
                protect_address_layers: true,
                dense_prefix: 1,
                skip_layers: vec![42, 43, 44],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(p_with.per_layer_live[..42], p_no.per_layer_live[..42]);
        assert_eq!(p_with.protected_address_experts, p_no.protected_address_experts);

        // S14: skipping a calibrated trailing trunk layer (L39 in 40L, L63 in 64L) must NOT
        // shrink trunk depth or drop preset address-band protection (L34 in 40L, L32..=36 in 64L).
        let mut p40 = ReapProfile::new(40, 16);
        for l in 0..40 {
            for e in 0..16 {
                p40.observe(l * 16 + e, 0.2, (e + 1) as f32, 1.0);
            }
        }
        let plan40 = p40
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                min_live_per_layer: 8,
                preserve_super_experts: false,
                protect_address_layers: true,
                skip_layers: vec![39],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(plan40.per_layer_live[34], 16, "40L preset must keep L34 protected");
        assert_eq!(plan40.per_layer_live[39], 16, "skipped L39 stays intact");

        let mut p64 = ReapProfile::new(64, 16);
        for l in 0..64 {
            for e in 0..16 {
                p64.observe(l * 16 + e, 0.2, (e + 1) as f32, 1.0);
            }
        }
        let plan64 = p64
            .build_plan(&ReapPlanOpts {
                ratio: 0.25,
                min_live_per_layer: 8,
                preserve_super_experts: false,
                protect_address_layers: true,
                skip_layers: vec![63],
                ..Default::default()
            })
            .unwrap();
        for l in 32..=36 {
            assert_eq!(plan64.per_layer_live[l], 16, "64L preset must keep L{l} protected");
        }
        assert_eq!(plan64.per_layer_live[63], 16, "skipped L63 stays intact");
    }
}

/// Greedy global allocation where each expert has its own sorted candidate width grid
/// (e.g. when the input pack already has non-uniform dead-neuron-compacted expert widths).
/// `expert_widths[l][e][0]` is that expert's floor and `expert_widths[l][e].last()` is its cap.
/// The scale is the sum of squared full outputs for the layer (1 disables RelNorm).
pub fn allocate_ragged_widths_per_expert(
    err_curves: &[Vec<Vec<f64>>],
    layer_scales: &[f64],
    expert_widths: &[Vec<Vec<usize>>],
    target_mean_width: f64,
) -> Result<Vec<Vec<usize>>, String> {
    use std::cmp::{Ordering, Reverse};
    use std::collections::BinaryHeap;

    #[derive(PartialEq, PartialOrd)]
    struct Rate(f64);
    impl Eq for Rate {}
    impl Ord for Rate {
        fn cmp(&self, other: &Self) -> Ordering {
            self.partial_cmp(other).unwrap() // finite by construction
        }
    }

    if !target_mean_width.is_finite() || target_mean_width < 0.0 {
        return Err("expected a finite nonnegative target".into());
    }
    let experts = err_curves.first().map_or(0, Vec::len);
    if experts == 0
        || err_curves.len() != layer_scales.len()
        || err_curves.len() != expert_widths.len()
        || layer_scales.iter().any(|s| !s.is_finite() || *s < 0.0)
    {
        return Err("invalid error curve dimensions, errors or layer scales".into());
    }
    let mut floor = 0usize;
    for l in 0..err_curves.len() {
        if err_curves[l].len() != experts || expert_widths[l].len() != experts {
            return Err("invalid error curve dimensions, errors or layer scales".into());
        }
        for e in 0..experts {
            let ws = &expert_widths[l][e];
            let curve = &err_curves[l][e];
            if ws.is_empty()
                || ws.iter().any(|&w| w == 0 || w % 32 != 0)
                || ws.windows(2).any(|w| w[0] >= w[1])
            {
                return Err("expected increasing positive widths divisible by 32".into());
            }
            if curve.len() != ws.len() || curve.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err("invalid error curve dimensions, errors or layer scales".into());
            }
            floor = floor.checked_add(ws[0]).ok_or("width budget overflow")?;
        }
    }
    let count = err_curves
        .len()
        .checked_mul(experts)
        .ok_or("expert count overflow")?;
    let target = (count as f64 * target_mean_width).round_ties_even() as usize;
    let mut budget = target.checked_sub(floor).ok_or_else(|| {
        format!("infeasible width target {target} below combined expert floor {floor}")
    })?;
    let mut chosen = vec![vec![0usize; experts]; err_curves.len()];
    let mut heap = BinaryHeap::new();
    let candidate = |l: usize, e: usize, i: usize, remaining: usize| -> Result<_, String> {
        let scale = layer_scales[l].max(1e-12);
        let ws = &expert_widths[l][e];
        let curve = &err_curves[l][e];
        let mut best = None;
        // Only record lows can lie on the decreasing envelope. Restrict the
        // slope search to feasible points so a shorter jump can still compete.
        let mut lowest = curve[i];
        for j in i + 1..ws.len() {
            if ws[j] - ws[i] > remaining {
                break;
            }
            if curve[j] >= lowest {
                continue;
            }
            lowest = curve[j];
            let rate = (curve[i] / scale - curve[j] / scale) / (ws[j] - ws[i]) as f64;
            if !rate.is_finite() {
                return Err("non-finite normalized marginal gain".into());
            }
            if rate > 0.0 {
                best = best.max(Some((Rate(rate), Reverse((l, e, j)))));
            }
        }
        Ok(best)
    };
    for l in 0..err_curves.len() {
        for e in 0..experts {
            if let Some(step) = candidate(l, e, 0, budget)? {
                heap.push(step);
            }
        }
    }
    while budget > 0 {
        let Some((_, Reverse((l, e, j)))) = heap.pop() else {
            break;
        };
        let i = chosen[l][e];
        let ws = &expert_widths[l][e];
        let cost = ws[j] - ws[i];
        if cost <= budget {
            budget -= cost;
            chosen[l][e] = j;
        }
        // A stale jump that no longer fits must re-enter the heap at its new rate.
        if let Some(step) = candidate(l, e, chosen[l][e], budget)? {
            heap.push(step);
        }
    }
    for (l, row) in chosen.iter_mut().enumerate() {
        for (e, slot) in row.iter_mut().enumerate() {
            *slot = expert_widths[l][e][*slot];
        }
    }
    Ok(chosen)
}

/// Consecutive frames for one pack layer, concatenated in prefill order.
#[derive(Debug, Default, PartialEq)]
pub struct ReapTrace {
    pub lat: usize,
    pub topk: usize,
    pub latent_in: Vec<u16>,
    pub tags: Vec<i32>,
    pub weights: Vec<f32>,
}

fn invalid_trace(reason: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("invalid REAP trace: {reason}"),
    )
}

pub fn write_trace_frame(
    out: &mut impl Write,
    pack_layer: usize,
    lat: usize,
    topk: usize,
    latent_in: &[u16],
    tags: &[i32],
    weights: &[f32],
) -> io::Result<()> {
    if lat == 0
        || topk == 0
        || latent_in.is_empty()
        || latent_in.len() % lat != 0
        || (latent_in.len() / lat).checked_mul(topk) != Some(tags.len())
        || weights.len() != tags.len()
    {
        return Err(invalid_trace("frame dimensions"));
    }
    let dims = [latent_in.len() / lat, lat, topk, pack_layer];
    if dims.iter().any(|&v| v > u32::MAX as usize) {
        return Err(invalid_trace("header overflow"));
    }
    let mut w = BufWriter::new(out);
    for v in dims {
        w.write_all(&(v as u32).to_le_bytes())?;
    }
    for v in latent_in {
        w.write_all(&v.to_le_bytes())?;
    }
    for v in tags {
        w.write_all(&v.to_le_bytes())?;
    }
    for v in weights {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()
}

impl ReapTrace {
    pub fn read(mut bytes: &[u8], pack_layer: usize) -> io::Result<Self> {
        let mut trace = Self::default();
        while !bytes.is_empty() {
            let (header, payload) = bytes
                .split_at_checked(16)
                .ok_or_else(|| invalid_trace("short header"))?;
            let dim = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize;
            let (rows, lat, topk) = (dim(0), dim(4), dim(8));
            if rows == 0
                || lat == 0
                || topk == 0
                || dim(12) != pack_layer
                || (trace.lat != 0 && (lat, topk) != (trace.lat, trace.topk))
            {
                return Err(invalid_trace("inconsistent dimensions or pack layer"));
            }
            trace.lat = lat;
            trace.topk = topk;
            let size = |n: usize, stride: usize| {
                rows.checked_mul(n)
                    .and_then(|v| v.checked_mul(stride))
                    .ok_or_else(|| invalid_trace("frame length overflow"))
            };
            let short = || invalid_trace("short payload");
            let (x, rest) = payload.split_at_checked(size(lat, 2)?).ok_or_else(short)?;
            let (tags, rest) = rest.split_at_checked(size(topk, 4)?).ok_or_else(short)?;
            let (weights, rest) = rest.split_at_checked(tags.len()).ok_or_else(short)?;
            trace.latent_in.extend(
                x.chunks_exact(2)
                    .map(|b| u16::from_le_bytes(b.try_into().unwrap())),
            );
            trace.tags.extend(
                tags.chunks_exact(4)
                    .map(|b| i32::from_le_bytes(b.try_into().unwrap())),
            );
            trace.weights.extend(
                weights
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
            );
            bytes = rest;
        }
        if trace.lat == 0 {
            return Err(invalid_trace("empty file"));
        }
        Ok(trace)
    }
}

#[cfg(test)]
mod ragged_tests {
    use super::*;

    #[test]
    fn dominated_jump_and_infeasible_floor() {
        let curves = [vec![vec![10., 20., 0.], vec![4., 2., 0.]]];
        let grids = [vec![vec![256, 512, 768]; 2]];
        let allocate = |target| allocate_ragged_widths_per_expert(&curves, &[1.], &grids, target);
        assert_eq!(allocate(384.).unwrap(), [vec![256, 512]]);
        assert!(allocate(255.).is_err());
        assert_eq!(allocate(512.).unwrap(), [vec![768, 256]]);

        // C takes the first 256. A's queued jump no longer fits and its
        // replacement must compete with B at the lower, feasible rate.
        let curves = [vec![vec![10., 9., 0.], vec![4., 2., 0.], vec![12., 0., 0.]]];
        let grids = [vec![vec![256, 512, 768]; 3]];
        let actual = allocate_ragged_widths_per_expert(&curves, &[1.], &grids, 1280. / 3.).unwrap();
        assert_eq!(actual, [vec![256, 512, 512]]);
    }

    #[test]
    fn global_relnorm_lookahead_budget_and_ties() {
        let uniform = |curves: &[Vec<Vec<f64>>], scales: &[f64], widths: &[usize], target| {
            let grids = vec![vec![widths.to_vec(); curves[0].len()]; curves.len()];
            allocate_ragged_widths_per_expert(curves, scales, &grids, target)
        };
        let curves = [vec![vec![20., 19., 0.]], vec![vec![6., 0., 0.]]];
        let alloc = |scales: &[f64], target| uniform(&curves, scales, &[32, 64, 96], target).unwrap();
        assert_eq!(alloc(&[1., 1.], 64.), [vec![96], vec![32]]);
        assert_eq!(alloc(&[20., 6.], 64.), [vec![64], vec![64]]);
        assert_eq!(alloc(&[1., 1.], 48.), [vec![32], vec![64]]);
        let tied = vec![vec![vec![3., 2., 1.]; 2]; 2];
        for _ in 0..4 {
            let result = uniform(&tied, &[1., 1.], &[32, 64, 96], 56.).unwrap();
            assert_eq!(result, [vec![96, 64], vec![32, 32]]);
            assert_eq!(result.iter().flatten().sum::<usize>(), 224);
        }
        for widths in [[32, 32, 64], [32, 65, 96], [32, 96, 64], [0, 32, 64]] {
            assert!(uniform(&curves, &[1., 1.], &widths, 64.).is_err());
        }
    }

    #[test]
    fn per_expert_caps_redirect_budget_and_preserve_floors() {
        // Expert 0 is already compacted to 96 (% 64 == 32), expert 1 is at 32 (< floor 64),
        // expert 2 is full at 160 (% 64 == 32).
        let widths = [vec![vec![64, 96], vec![32], vec![64, 128, 160]]];
        let curves = [vec![vec![10., 0.], vec![0.], vec![12., 4., 0.]]];
        // Floor = 64 + 32 + 64 = 160 (mean 53.33). Target mean 80 => total 240, budget 80.
        // Expert 0 step 64->96 (cost 32, rate 10/32=0.3125) wins first -> budget 48;
        // Expert 2 step 64->128 costs 64 > 48 so cannot fit; expert 0 is capped at 96!
        let r1 = allocate_ragged_widths_per_expert(&curves, &[1.], &widths, 80.).unwrap();
        assert_eq!(r1, [vec![96, 32, 64]]);
        // Target mean 100 => total 300, budget 140: expert 0 caps at 96 (32),
        // expert 2 takes 64->128 (64) and 128->160 (32) -> total 288 (hits cap!).
        let r2 = allocate_ragged_widths_per_expert(&curves, &[1.], &widths, 100.).unwrap();
        assert_eq!(r2, [vec![96, 32, 160]]);
        // Target above total capacity caps cleanly at each expert's input width.
        let r3 = allocate_ragged_widths_per_expert(&curves, &[1.], &widths, 256.).unwrap();
        assert_eq!(r3, [vec![96, 32, 160]]);
        // Reject invalid per-expert grids.
        assert!(allocate_ragged_widths_per_expert(&curves, &[1.], &[vec![vec![], vec![32], vec![64, 128, 160]]], 80.).is_err());
        assert!(allocate_ragged_widths_per_expert(&curves, &[1.], &[vec![vec![64, 90], vec![32], vec![64, 128, 160]]], 80.).is_err());
        assert!(allocate_ragged_widths_per_expert(&curves, &[1.], &[vec![vec![96, 64], vec![32], vec![64, 128, 160]]], 80.).is_err());
    }

    #[test]
    fn trace_frames_roundtrip_and_reject_corruption() {
        let mut bytes = vec![];
        for _ in 0..2 {
            write_trace_frame(
                &mut bytes,
                3,
                2,
                1,
                &[0x3f80, 0, 2, 3],
                &[4, -1],
                &[0.5, 0.],
            )
            .unwrap();
        }
        let t = ReapTrace::read(&bytes, 3).unwrap();
        assert_eq!(t.latent_in, [0x3f80, 0, 2, 3].repeat(2));
        assert_eq!(t.tags, [4, -1, 4, -1]);
        assert_eq!(t.weights, [0.5, 0., 0.5, 0.]);
        let frame = bytes.len() / 2;
        for n in 0..bytes.len() {
            if n != frame {
                assert!(ReapTrace::read(&bytes[..n], 3).is_err());
            }
        }
        for i in [4, 8, 12] {
            let mut bad = bytes.clone();
            bad[frame + i] += 1;
            assert!(ReapTrace::read(&bad, 3).is_err());
        }
        bytes[..8].fill(255);
        assert!(ReapTrace::read(&bytes, 3).is_err());
        assert!(write_trace_frame(&mut vec![], 0, 1, 2, &[0], &[1], &[0.]).is_err());
    }
}
