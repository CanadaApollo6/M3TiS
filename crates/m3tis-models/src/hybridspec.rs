//! HybridSpec (arXiv:2611.04055) online Dinkelbach dynamic verify-width controller.
//!
//! Solves HybridSpec Eq. (5) per speculative round using a robust online affine latency model
//! `C_round(w) = c0 * (1 + slope * (w - 1))` and online-calibrated cumulative acceptance
//! probabilities `P_cal(i)`:
//!
//!   k* = argmax_{k in candidates} [ 1 + sum_{i=1..=k} P_cal(i) - rho * C_round(1 + k) ]
//!
//! where `rho` (`tok/ms`) is the running steady-state throughput EMA (`ema_tokens / ema_ms`).
//! Because `C_round(w)` is a ridge-regularized EWMA affine regression with winsorized outlier
//! rejection, it stays strictly monotone, avoids multi-armed bandit starvation from cold graph
//! captures, and remains invariant to uniform GPU load/clock scaling (`rho * c1` cancels).

/// Maximum verify width (`1 + max_drafts`) tracked by `HybridSpecController`.
pub const MAX_TRACKED_WIDTH: usize = 32;

/// Enable HybridSpec Stage A (Dinkelbach dynamic verify width) and Stage B (read-only GDN verify +
/// fused multi-layer commit). `M3TIS_HYBRIDSPEC=0` restores legacy static width & per-layer commit.
pub fn hybridspec_enabled() -> bool {
    match std::env::var("M3TIS_HYBRIDSPEC") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => true,
    }
}

/// Opt-in approximate block-parallel WY GDN kernels (`M3TIS_HYBRIDSPEC_WY=1`, default `false`).
/// Default HybridSpec uses bit-exact sequential arithmetic (`gdn_step(..., s_out=0)` +
/// `gdn_commit_exact_multi`) so greedy verification matches 1-row serial decode 0-ULP bit for bit.
pub fn hybridspec_wy_enabled() -> bool {
    match std::env::var("M3TIS_HYBRIDSPEC_WY") {
        Ok(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        Err(_) => false,
    }
}

/// Hardware cost-slope tier used to seed the prior marginal slope `c1 / c0` before multiple
/// verify widths have been observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyCostTier {
    /// All active weights resident in VRAM (flat batch scaling, ~4% marginal cost per extra row).
    VramResident,
    /// Experts fit across VRAM + pinned host RAM (zero NVMe misses, ~8% marginal cost per row).
    TieredRam,
    /// 3-tier streaming with active NVMe demand misses (~16% marginal cost per extra row).
    TieredStreaming,
}

impl VerifyCostTier {
    #[inline]
    pub fn prior_slope(self) -> f64 {
        match self {
            VerifyCostTier::VramResident => 0.04,
            VerifyCostTier::TieredRam => 0.08,
            VerifyCostTier::TieredStreaming => 0.16,
        }
    }
}

/// Online Dinkelbach dynamic verify-width & Branch-B tree admission controller.
#[derive(Debug, Clone)]
pub struct HybridSpecController {
    max_width: usize,
    slope_prior: f64,
    c0_ms: f64,
    slope_ratio: f64,
    wt_sum: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    latency_obs: u64,
    total_rounds: u64,
    ema_tokens: f64,
    ema_ms: f64,
    ema_pred_accept: f64,
    ema_actual_accept: f64,
}

impl HybridSpecController {
    pub fn new(max_width: usize, tier: VerifyCostTier) -> Self {
        let slope_prior = tier.prior_slope();
        Self {
            max_width: max_width.clamp(2, MAX_TRACKED_WIDTH),
            slope_prior,
            c0_ms: 10.0,
            slope_ratio: slope_prior,
            wt_sum: 0.0,
            sx: 0.0,
            sy: 0.0,
            sxx: 0.0,
            sxy: 0.0,
            latency_obs: 0,
            total_rounds: 0,
            ema_tokens: 0.0,
            ema_ms: 0.0,
            // Seed with mild neutral prior (2.0 / 2.0 = 1.0x) so round-0 calibration is smooth.
            ema_pred_accept: 2.0,
            ema_actual_accept: 2.0,
        }
    }

    /// Online acceptance calibration multiplier `clamp(ema_actual / ema_pred, 0.4, 2.0)`.
    /// Upper bound > 1.0 handles conservative drafter scores (e.g. DICE `sigma=1.0` at `T>0`).
    #[inline]
    pub fn alpha_cal(&self) -> f64 {
        (self.ema_actual_accept / self.ema_pred_accept.max(1e-6)).clamp(0.4, 2.0)
    }

    /// Current running steady-state throughput `rho` in `tokens / ms` (`0.0` before first timed round).
    #[inline]
    pub fn rho(&self) -> f64 {
        if self.latency_obs == 0 || self.ema_ms <= 0.0 {
            0.0
        } else {
            self.ema_tokens / self.ema_ms
        }
    }

    #[inline]
    pub fn total_rounds(&self) -> u64 {
        self.total_rounds
    }

    /// Current learned marginal slope ratio `c1 / c0` per extra verify row.
    #[inline]
    pub fn slope_ratio(&self) -> f64 {
        self.slope_ratio
    }

    /// Convert per-slot marginal acceptance probabilities `p_1..p_n` into cumulative path
    /// probabilities `P_i = prod_{j=1..=i} p_j`.
    pub fn marginals_to_cumulative(slot_probs: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(slot_probs.len());
        let mut cum = 1.0f64;
        for &p in slot_probs {
            let p_clamped = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 };
            cum *= p_clamped;
            out.push(cum);
        }
        out
    }

    /// Expected accepted draft count (uncalibrated) for choosing the first `k` drafts.
    pub fn expected_accept_raw(cum_probs: &[f64], k: usize) -> f64 {
        cum_probs
            .iter()
            .take(k)
            .map(|&p| if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 })
            .sum()
    }

    /// Estimate round latency in ms for verify width `w` (`w >= 1`, clamped to `self.max_width`):
    /// `c0 * (1 + slope * (w - 1))`.
    #[inline]
    pub fn estimate_cost_ms(&self, w: usize) -> f64 {
        let w_clamped = w.clamp(1, self.max_width);
        self.c0_ms * (1.0 + self.slope_ratio * (w_clamped - 1) as f64)
    }

    /// Choose optimal draft length `k` from explicit candidate widths `candidates` given cumulative
    /// path probabilities `cum_probs[i - 1] = P(accept >= i)`. Strictly bounded by `self.max_width - 1`.
    pub fn choose_draft_len_from_candidates(&self, cum_probs: &[f64], candidates: &[usize]) -> usize {
        let max_k_cfg = self.max_width.saturating_sub(1);
        if cum_probs.is_empty() || candidates.is_empty() || max_k_cfg == 0 {
            return 0;
        }
        let max_avail = cum_probs.len().min(max_k_cfg).min(MAX_TRACKED_WIDTH - 1);
        let max_cand = candidates
            .iter()
            .copied()
            .filter(|&k| k <= max_avail)
            .max()
            .unwrap_or(0);
        if max_cand == 0 {
            return 0;
        }
        let alpha = self.alpha_cal();

        // Precompute calibrated expected tokens `E[tok(k)] = 1 + sum_{i=1..=k} clamp(alpha * P_i, 0, 1)`.
        let mut exp_toks = [0.0f64; MAX_TRACKED_WIDTH];
        exp_toks[0] = 1.0;
        for i in 1..=max_cand {
            let p = cum_probs[i - 1];
            let p_cal = if p.is_finite() {
                (alpha * p.clamp(0.0, 1.0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            exp_toks[i] = exp_toks[i - 1] + p_cal;
        }

        let use_dinkelbach = self.latency_obs >= 1 && self.ema_ms > 0.0;
        let rho = self.rho();
        let mut best_k = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for &k in candidates {
            if k > max_avail {
                continue;
            }
            let w = 1 + k;
            let c_w = self.estimate_cost_ms(w).max(1e-6);
            let score = if use_dinkelbach {
                exp_toks[k] - rho * c_w
            } else {
                exp_toks[k] / c_w
            };
            if score > best_score + 1e-12 {
                best_score = score;
                best_k = k;
            }
        }
        best_k
    }

    /// Choose optimal draft length `k in min_k..=max_k` given cumulative path probabilities
    /// `cum_probs[i - 1] = P(accept >= i)`. Strictly bounded by `self.max_width - 1`.
    pub fn choose_draft_len_from_cumulative(
        &self,
        cum_probs: &[f64],
        min_k: usize,
        max_k: usize,
    ) -> usize {
        let max_k_cfg = self.max_width.saturating_sub(1);
        let hi = max_k.min(cum_probs.len()).min(max_k_cfg).min(MAX_TRACKED_WIDTH - 1);
        if hi == 0 {
            return 0;
        }
        let lo = min_k.min(hi);
        let mut cands = [0usize; MAX_TRACKED_WIDTH];
        let mut n = 0usize;
        for k in lo..=hi {
            cands[n] = k;
            n += 1;
        }
        self.choose_draft_len_from_candidates(cum_probs, &cands[..n])
    }

    /// Choose optimal draft length `k in min_k..=max_k` given per-slot marginal probabilities `p_1..p_n`.
    pub fn choose_draft_len(&self, slot_probs: &[f64], min_k: usize, max_k: usize) -> usize {
        let cum = Self::marginals_to_cumulative(slot_probs);
        self.choose_draft_len_from_cumulative(&cum, min_k, max_k)
    }

    /// Decide whether adding `b_rows` Branch-B tree rows (on top of `base_rows`) increases
    /// steady-state throughput under Dinkelbach (`cal_gain > rho * delta_cost_ms`).
    /// Rejects any tree whose total width exceeds `self.max_width` (with checked addition).
    pub fn should_include_branch_b(
        &self,
        base_rows: usize,
        b_rows: usize,
        branch_b_ev_gain: f64,
    ) -> bool {
        if base_rows == 0 || b_rows == 0 || !branch_b_ev_gain.is_finite() || branch_b_ev_gain <= 0.0 {
            return false;
        }
        let Some(total_w) = base_rows.checked_add(b_rows) else {
            return false;
        };
        if total_w > self.max_width || total_w > MAX_TRACKED_WIDTH {
            return false;
        }
        let cal_gain = branch_b_ev_gain * self.alpha_cal();
        let c_base = self.estimate_cost_ms(base_rows);
        let c_tree = self.estimate_cost_ms(total_w);
        let delta_c = (c_tree - c_base).max(0.0);
        if self.latency_obs == 0 || self.ema_ms <= 0.0 {
            let rel_delta = delta_c / c_base.max(1e-6);
            cal_gain > 0.25 * rel_delta
        } else {
            cal_gain > self.rho() * delta_c
        }
    }

    /// Record one completed speculative round.
    /// Set `skip_latency = true` on one-time CUDA graph capture rounds so capture overhead
    /// never biases the latency curve while acceptance calibration still updates.
    pub fn observe_round_ext(
        &mut self,
        verify_rows: usize,
        predicted_accept: f64,
        actual_accept: usize,
        round_ms: f64,
        skip_latency: bool,
    ) {
        if verify_rows == 0 {
            return;
        }
        let pred = if predicted_accept.is_finite() {
            predicted_accept.max(0.0)
        } else {
            0.0
        };
        self.ema_pred_accept = 0.85 * self.ema_pred_accept + 0.15 * pred;
        self.ema_actual_accept = 0.85 * self.ema_actual_accept + 0.15 * (actual_accept as f64);
        self.total_rounds += 1;

        if skip_latency || !round_ms.is_finite() || round_ms <= 0.0 {
            return;
        }
        let w = verify_rows.clamp(1, self.max_width);
        let x = (w - 1) as f64;
        let raw_ms = round_ms.clamp(0.05, 60_000.0);
        let tokens = 1.0 + (actual_accept as f64);

        // Winsorize extreme OS / background-GPU outliers once the baseline scale is known.
        let ms = if self.latency_obs >= 2 {
            let pred_ms = self.estimate_cost_ms(w);
            raw_ms.clamp(0.45 * pred_ms, 2.2 * pred_ms)
        } else {
            raw_ms
        };

        if self.latency_obs == 0 {
            self.c0_ms = (ms / (1.0 + self.slope_prior * x)).max(0.05);
            self.ema_tokens = tokens;
            self.ema_ms = ms;
        } else {
            self.ema_tokens = 0.85 * self.ema_tokens + 0.15 * tokens;
            self.ema_ms = 0.85 * self.ema_ms + 0.15 * ms;
        }

        // Ridge-regularized EWMA affine regression of `ms` on `x = w - 1`.
        const DECAY: f64 = 0.90;
        const RIDGE: f64 = 4.0;
        self.wt_sum = DECAY * self.wt_sum + 1.0;
        self.sx = DECAY * self.sx + x;
        self.sy = DECAY * self.sy + ms;
        self.sxx = DECAY * self.sxx + x * x;
        self.sxy = DECAY * self.sxy + x * ms;

        let mean_x = self.sx / self.wt_sum;
        let mean_y = self.sy / self.wt_sum;
        let var_x = (self.sxx - self.sx * mean_x).max(0.0);
        let cov_xy = self.sxy - self.sx * mean_y;
        let c1_prior = self.slope_prior * self.c0_ms;
        let c1_hat = ((cov_xy + RIDGE * c1_prior) / (var_x + RIDGE)).max(0.0);
        let c0_tmp = (mean_y - c1_hat * mean_x).max(0.05);
        self.slope_ratio = (c1_hat / c0_tmp).clamp(0.01, 0.45);
        self.c0_ms = (mean_y / (1.0 + self.slope_ratio * mean_x)).max(0.05);
        self.latency_obs += 1;
    }

    /// Record one completed speculative round (updates both acceptance calibration and latency curve).
    #[inline]
    pub fn observe_round(
        &mut self,
        verify_rows: usize,
        predicted_accept: f64,
        actual_accept: usize,
        round_ms: f64,
    ) {
        self.observe_round_ext(verify_rows, predicted_accept, actual_accept, round_ms, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_vram_cost_selects_wider_width_than_steep_tiered_cost() {
        let mut flat = HybridSpecController::new(16, VerifyCostTier::VramResident);
        let mut steep = HybridSpecController::new(16, VerifyCostTier::TieredStreaming);

        // Feed realistic VRAM-resident timings (almost flat: ~10.0 ms at w=2, ~10.6 ms at w=8).
        for _ in 0..10 {
            flat.observe_round(2, 0.8, 1, 10.0);
            flat.observe_round(8, 3.2, 3, 10.6);
        }
        // Feed realistic tiered RAM/NVMe timings (steep: ~12 ms at w=2, ~36 ms at w=8).
        for _ in 0..10 {
            steep.observe_round(2, 0.8, 1, 12.0);
            steep.observe_round(8, 3.2, 3, 36.0);
        }

        // Moderate confidence profile: slot marginals decay gracefully.
        let marginals = [0.85, 0.72, 0.65, 0.55, 0.45, 0.35, 0.25];
        let k_flat = flat.choose_draft_len(&marginals, 1, 7);
        let k_steep = steep.choose_draft_len(&marginals, 1, 7);
        assert!(
            k_flat > k_steep,
            "expected VRAM flat cost to pick wider k ({k_flat}) than steep tiered cost ({k_steep})"
        );
        assert!(k_flat >= 4, "flat VRAM cost should keep useful moderate-prob drafts (got {k_flat})");
        assert!(k_steep <= 3, "steep tiered cost should trim low-margin tail drafts (got {k_steep})");
    }

    #[test]
    fn high_confidence_easy_span_expands_while_low_confidence_trims() {
        let mut ctrl = HybridSpecController::new(16, VerifyCostTier::TieredStreaming);
        for _ in 0..8 {
            ctrl.observe_round(2, 0.7, 1, 14.0);
            ctrl.observe_round(6, 2.5, 3, 24.0);
        }
        let easy = [0.98, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88];
        let hard = [0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02];
        let k_easy = ctrl.choose_draft_len(&easy, 1, 7);
        let k_hard = ctrl.choose_draft_len(&hard, 1, 7);
        assert_eq!(k_easy, 7, "easy high-confidence span should use full width");
        assert_eq!(k_hard, 1, "hard low-confidence span should trim immediately to min_k=1");
    }

    #[test]
    fn calibration_converges_and_clamps_safely() {
        let mut overconf = HybridSpecController::new(8, VerifyCostTier::VramResident);
        for _ in 0..50 {
            // Drafter predicts 4.0 accepted, target only accepts 1.0 -> alpha hits 0.4 floor.
            overconf.observe_round(6, 4.0, 1, 10.0);
        }
        assert!(
            (overconf.alpha_cal() - 0.4).abs() < 1e-6,
            "overconfident drafter calibration should clamp at 0.4, got {}",
            overconf.alpha_cal()
        );

        let mut underconf = HybridSpecController::new(8, VerifyCostTier::VramResident);
        for _ in 0..50 {
            // Drafter predicts 1.0 accepted, target accepts 4.0 -> alpha hits 2.0 ceiling.
            underconf.observe_round(6, 1.0, 4, 10.0);
        }
        assert!(
            (underconf.alpha_cal() - 2.0).abs() < 1e-6,
            "underconfident drafter calibration should clamp at 2.0, got {}",
            underconf.alpha_cal()
        );
    }

    #[test]
    fn outlier_spike_does_not_starve_or_break_monotonicity() {
        let mut ctrl = HybridSpecController::new(12, VerifyCostTier::TieredRam);
        for _ in 0..6 {
            ctrl.observe_round(2, 1.0, 1, 10.0);
            ctrl.observe_round(6, 2.8, 3, 13.0);
        }
        // Inject massive background-GPU latency spike on w=2 and w=8; affine model must stay
        // strictly monotone and never collapse easy spans to k=1!
        ctrl.observe_round(2, 1.0, 1, 150.0);
        ctrl.observe_round(8, 3.0, 3, 250.0);
        let mut prev = 0.0;
        for w in 1..=10 {
            let c = ctrl.estimate_cost_ms(w);
            assert!(c > prev, "affine cost curve must stay strictly increasing at w={w}: {c} <= {prev}");
            prev = c;
        }
        let easy = [0.95, 0.92, 0.90, 0.88, 0.85, 0.80, 0.75];
        assert!(ctrl.choose_draft_len(&easy, 1, 7) >= 5);
    }

    #[test]
    fn candidate_ladder_and_branch_b_admission_respect_cost_curve() {
        let mut ctrl = HybridSpecController::new(16, VerifyCostTier::TieredStreaming);
        for _ in 0..10 {
            ctrl.observe_round(4, 2.0, 2, 16.0);
            ctrl.observe_round(8, 3.0, 3, 28.0);
        }
        let cum = [0.95, 0.85, 0.70, 0.30, 0.10, 0.05, 0.02];
        let k = ctrl.choose_draft_len_from_candidates(&cum, &[1, 2, 4, 7]);
        assert!([1, 2, 4, 7].contains(&k));
        assert!(k <= 4);

        // Branch B: 3 extra rows cost ~9 ms; at rho ~ 0.16 tok/ms, needs > ~1.44 EV gain.
        assert!(!ctrl.should_include_branch_b(5, 3, 0.15));
        assert!(ctrl.should_include_branch_b(5, 3, 2.5));
        assert!(!ctrl.should_include_branch_b(5, 3, 0.0));
        assert!(!ctrl.should_include_branch_b(5, 3, f64::NAN));
    }

    #[test]
    fn enforces_max_width_and_handles_extreme_usize_without_overflow() {
        for tier in [
            VerifyCostTier::VramResident,
            VerifyCostTier::TieredRam,
            VerifyCostTier::TieredStreaming,
        ] {
            let mut ctrl = HybridSpecController::new(2, tier);
            let easy = [0.99; 8];
            assert_eq!(ctrl.choose_draft_len(&easy, 1, 7), 1);
            assert_eq!(ctrl.choose_draft_len_from_candidates(&easy, &[1, 3, 7, usize::MAX]), 1);
            assert_eq!(ctrl.choose_draft_len_from_candidates(&easy, &[3, 7]), 0);
            let ctrl4 = HybridSpecController::new(4, tier);
            assert_eq!(ctrl4.choose_draft_len_from_candidates(&easy, &[1, 2, 4, 7]), 2);
            assert!(!ctrl.should_include_branch_b(2, 1, 10.0));
            assert!(!ctrl.should_include_branch_b(usize::MAX, 1, 10.0));
            assert!(!ctrl.should_include_branch_b(0, 1, 10.0));
            ctrl.observe_round(usize::MAX, f64::INFINITY, usize::MAX, 10.0);
            assert!(ctrl.estimate_cost_ms(usize::MAX).is_finite());
        }
    }
}
