//! Per-request speculative width selection. Only the draft count crosses back
//! into the decoder. Sampling and verification remain with the target model.

const P0: f64 = 0.65;
const INITIAL_PAUSE: u8 = 10;

/// Resolve the override once per request, outside the decode loop.
pub fn reflex_enabled(flag: bool) -> bool {
    resolve_flag(std::env::var("M3TIS_REFLEX").ok().as_deref(), flag)
}

fn resolve_flag(value: Option<&str>, flag: bool) -> bool {
    match value {
        Some(s) if s == "1" || s.eq_ignore_ascii_case("true") => true,
        Some(s) if s == "0" || s.eq_ignore_ascii_case("false") => false,
        _ => flag,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflexProfile {
    ParallelDFlash,
    MoEDSpark,
    SequentialMtp,
}

impl ReflexProfile {
    // Fixed overhead relative to serial, then marginal cost relative to the intercept.
    fn priors(self) -> (f64, f64) {
        match self {
            Self::ParallelDFlash => (0.20, 0.08),
            Self::MoEDSpark => (0.30, 0.12),
            Self::SequentialMtp => (0.05, 0.16),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Active,
    Calibrate(u8),
    Serial(u8),
    Probe,
    AssessProbe,
}

#[derive(Debug, Clone)]
pub struct NeuralReflex {
    max_drafts: usize,
    enabled: bool,
    profile: ReflexProfile,
    phase: Phase,
    pause_len: u8,
    rounds: u32,
    full_streak: u8,
    zero_streak: u8,
    ema_succ: f64,
    ema_trials: f64,
    serial_obs: u32,
    c_serial_ms: f64,
    spec_obs: u32,
    c_base_ms: f64,
    c_slope_ms: f64,
    wt_sum: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
}

impl NeuralReflex {
    pub fn new(enabled: bool, max_drafts: usize, profile: ReflexProfile) -> Self {
        let (overhead, slope) = profile.priors();
        Self {
            max_drafts,
            enabled,
            profile,
            phase: Phase::Active,
            pause_len: INITIAL_PAUSE,
            rounds: 0,
            full_streak: 0,
            zero_streak: 0,
            ema_succ: P0 * 2.0,
            ema_trials: 2.0,
            // Arbitrary common time scale until the first valid measurement.
            serial_obs: 0,
            c_serial_ms: 1.0,
            spec_obs: 0,
            c_base_ms: 1.0 + overhead,
            c_slope_ms: (1.0 + overhead) * slope,
            wt_sum: 0.0,
            sx: 0.0,
            sy: 0.0,
            sxx: 0.0,
            sxy: 0.0,
        }
    }

    #[inline]
    pub fn p_hat(&self) -> f64 {
        ((self.ema_succ + P0 * 0.5) / (self.ema_trials + 0.5)).clamp(0.0, 0.99)
    }

    /// The second result marks a serial calibration (zero width) or a
    /// speculative probe (positive width). Pass it to the matching observer.
    #[inline]
    pub fn choose_k(&mut self, avail_max: usize) -> (usize, bool) {
        let cap = avail_max.min(self.max_drafts);
        if !self.enabled || cap == 0 {
            return (cap, false);
        }
        match self.phase {
            Phase::Calibrate(left) => {
                self.phase = if left <= 1 {
                    Phase::Active
                } else {
                    Phase::Calibrate(left - 1)
                };
                return (0, true);
            }
            Phase::Serial(left) => {
                self.phase = if left == 1 {
                    Phase::Probe
                } else {
                    Phase::Serial(left - 1)
                };
                return (0, false);
            }
            Phase::Probe => {
                self.phase = Phase::Active;
                return (cap.min(4), true);
            }
            Phase::Active | Phase::AssessProbe => {}
        }
        if self.rounds < 2 {
            return (cap, false);
        }

        let p = self.p_hat();
        let (mut expected, mut marginal) = (1.0, 1.0);
        let (mut best_k, mut best_rate) = (1, 0.0);
        for k in 1..=cap {
            marginal *= p;
            expected += marginal;
            let rate = expected / (self.c_base_ms + self.c_slope_ms * k as f64);
            // Declining marginal gains at constant marginal cost cannot recover.
            if rate <= best_rate {
                break;
            }
            best_k = k;
            best_rate = rate;
        }
        if best_rate < 0.94 / self.c_serial_ms {
            if self.phase == Phase::AssessProbe {
                self.pause_len = (self.pause_len + 4).min(24);
            }
            self.phase = Phase::Serial(self.pause_len);
            return (0, false);
        }
        self.phase = Phase::Active;
        self.pause_len = INITIAL_PAUSE;
        (best_k, false)
    }

    pub fn observe_serial(&mut self, elapsed_ms: f64, was_calibration: bool) {
        if !self.enabled || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        self.c_serial_ms = if self.serial_obs == 0 || was_calibration {
            elapsed_ms
        } else {
            let ms = winsorize(elapsed_ms, self.c_serial_ms, self.serial_obs);
            0.90 * self.c_serial_ms + 0.10 * ms
        };
        self.serial_obs = self.serial_obs.saturating_add(1);
        if self.spec_obs == 0 {
            let (overhead, slope) = self.profile.priors();
            self.c_base_ms = self.c_serial_ms * (1.0 + overhead);
            self.c_slope_ms = self.c_base_ms * slope;
        }
        if !was_calibration && matches!(self.phase, Phase::Calibrate(_)) {
            self.phase = Phase::Active;
        }
    }

    /// Count only trials up to the first mismatch. A fully accepted proposal
    /// is right-censored: there was no observed failure at the next position.
    #[inline]
    pub fn observe_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        elapsed_ms: f64,
        was_probe: bool,
        skip_latency: bool,
    ) {
        if !self.enabled || drafted == 0 {
            return;
        }
        let a = accepted.min(drafted);
        self.full_streak = if a == drafted {
            self.full_streak.saturating_add(1)
        } else {
            0
        };
        self.zero_streak = if a == 0 {
            self.zero_streak.saturating_add(1)
        } else {
            0
        };
        let shifted = (self.full_streak >= 2 && self.p_hat() < 0.75)
            || (self.zero_streak >= 2 && self.p_hat() > 0.45);
        let decay = if shifted { 0.30 } else { 0.72 };
        let trials = a + usize::from(a < drafted);
        self.ema_succ = decay * self.ema_succ + a as f64;
        self.ema_trials = decay * self.ema_trials + trials as f64;
        self.rounds = self.rounds.saturating_add(1);

        if self.serial_obs == 0 && self.rounds >= 2 && self.p_hat() < 0.45 {
            // Run two serial steps so the first can warm/capture 1-row CUDA
            // graphs and the second records steady-state serial latency.
            self.phase = Phase::Calibrate(2);
        } else if was_probe {
            // Judge the updated model at the next available cap, which can
            // exceed the four-token probe width.
            self.phase = Phase::AssessProbe;
        }
        if !skip_latency && elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.fit_latency(drafted as f64, elapsed_ms);
        }
    }

    #[inline]
    fn fit_latency(&mut self, k: f64, elapsed_ms: f64) {
        const DECAY: f64 = 0.90;
        const RIDGE: f64 = 4.0;
        let (overhead, slope) = self.profile.priors();
        let pred = self.c_base_ms + self.c_slope_ms * k;
        let ms = winsorize(elapsed_ms, pred, self.spec_obs);
        self.wt_sum = DECAY * self.wt_sum + 1.0;
        self.sx = DECAY * self.sx + k;
        self.sy = DECAY * self.sy + ms;
        self.sxx = DECAY * self.sxx + k * k;
        self.sxy = DECAY * self.sxy + k * ms;

        let mean_k = self.sx / self.wt_sum;
        let mean_ms = self.sy / self.wt_sum;
        let variance = (self.sxx - self.sx * mean_k).max(0.0);
        let covariance = self.sxy - self.sx * mean_ms;
        // Ridge toward slope * intercept, substituting intercept = mean_ms - b * mean_k.
        // This anchors even a single observed width without a clock-specific ms floor.
        let b =
            (covariance + RIDGE * slope * mean_ms) / (variance + RIDGE * (1.0 + slope * mean_k));
        self.c_slope_ms = b.clamp(0.0, mean_ms / (1.0 + mean_k));
        self.c_base_ms = mean_ms - self.c_slope_ms * mean_k;
        self.spec_obs = self.spec_obs.saturating_add(1);
        if self.serial_obs == 0 {
            self.c_serial_ms = self.c_base_ms / (1.0 + overhead);
        }
    }
}

fn winsorize(ms: f64, pred: f64, observations: u32) -> f64 {
    if observations >= 2 {
        ms.clamp(0.45 * pred, 2.2 * pred)
    } else {
        ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::mem::{align_of, size_of};
    use std::time::Instant;

    fn parallel() -> NeuralReflex {
        NeuralReflex::new(true, 7, ReflexProfile::ParallelDFlash)
    }

    #[test]
    fn fits_in_three_cache_lines() {
        let bytes = size_of::<NeuralReflex>();
        let align = align_of::<NeuralReflex>();
        println!("NeuralReflex: {bytes} bytes, alignment {align}");
        assert!(bytes <= 192);
        assert_eq!(align, align_of::<f64>());
        assert!(!std::mem::needs_drop::<NeuralReflex>());
    }

    #[test]
    fn override_and_disabled_identity() {
        for flag in [true, false] {
            for value in ["1", "TrUe"] {
                assert!(resolve_flag(Some(value), flag));
            }
            for value in ["0", "FALSE"] {
                assert!(!resolve_flag(Some(value), flag));
            }
            for value in [None, Some(""), Some("invalid")] {
                assert_eq!(resolve_flag(value, flag), flag);
            }
        }
        let mut r = NeuralReflex::new(false, 7, ReflexProfile::SequentialMtp);
        for cap in [0, 1, 3, 7, 10, usize::MAX] {
            r.observe_round(7, 0, 10.0, false, false);
            r.observe_serial(0.1, false);
            assert_eq!(r.choose_k(cap), (cap.min(7), false));
        }
        assert_eq!(r.p_hat(), P0);
        assert_eq!(r.serial_obs + r.spec_obs, 0);
    }

    #[test]
    fn censored_trials_and_capture_only_update_acceptance() {
        let mut r = parallel();
        r.observe_round(7, 1, 15.6, false, false);
        let succ = 0.72 * 1.3 + 1.0;
        let trials = 0.72 * 2.0 + 2.0;
        assert_eq!(r.p_hat(), (succ + 0.325) / (trials + 0.5));
        let before = (r.c_base_ms, r.c_slope_ms, r.spec_obs);
        r.observe_round(3, usize::MAX, 500.0, false, true);
        assert_eq!(
            r.p_hat(),
            (0.72 * succ + 3.0 + 0.325) / (0.72 * trials + 3.0 + 0.5)
        );
        assert_eq!((r.c_base_ms, r.c_slope_ms, r.spec_obs), before);
        assert_eq!(r.choose_k(2), (2, false));
    }

    #[test]
    fn adapts_to_prose_and_recovers_within_three_speculative_rounds() {
        let mut r = parallel();
        let cost = |k| 12.0 * (1.0 + 0.08 * k as f64);
        for a in [7, 2, 7, 2, 7, 2, 7, 2] {
            let (k, probe) = r.choose_k(7);
            assert_eq!((k, probe), (7, false));
            r.observe_round(k, a, cost(k), probe, false);
        }
        assert!((0.85..0.95).contains(&r.p_hat()));
        assert_eq!(r.choose_k(4), (4, false));
        assert_eq!(r.choose_k(99), (7, false));

        let mut shrank = false;
        for _ in 0..12 {
            let (k, calibration) = r.choose_k(7);
            if k == 0 {
                assert!(calibration);
                assert!(r.p_hat() < 0.45);
                // First calibration step may include one-time 1-row CUDA graph capture.
                r.observe_serial(250.0, calibration);
                assert_eq!(r.choose_k(7), (0, true));
                // Second step overwrites with steady-state warm serial latency.
                r.observe_serial(10.0, true);
                break;
            }
            shrank |= k < 7;
            r.observe_round(k, 0, cost(k), false, false);
        }
        assert!(shrank);
        assert_eq!(r.serial_obs, 2);
        assert_eq!(r.c_serial_ms, 10.0);
        for _ in 0..8 {
            let (k, probe) = r.choose_k(7);
            if k == 0 {
                assert!(!probe);
                r.observe_serial(10.0, false);
                break;
            }
            r.observe_round(k, 0, cost(k), probe, false);
        }
        assert!(r.p_hat() < 0.2);
        for _ in 0..10 {
            assert_eq!(r.choose_k(7), (0, false));
            r.observe_serial(10.0, false);
        }
        assert_eq!(r.choose_k(0), (0, false));
        assert_eq!(r.choose_k(7), (4, true));
        r.observe_round(4, 4, cost(4), true, false);
        for _ in 0..2 {
            let (k, probe) = r.choose_k(7);
            if k == 7 {
                break;
            }
            assert!(k > 0 && !probe);
            r.observe_round(k, k, cost(k), probe, false);
        }
        assert_eq!(r.choose_k(7), (7, false));
    }

    #[test]
    fn failed_probes_back_off_and_a_win_resets_the_pause() {
        let mut r = parallel();
        r.observe_serial(10.0, false);
        for _ in 0..10 {
            r.observe_round(4, 0, 15.84, false, false);
        }
        for pause in [10, 14, 18, 22, 24, 24] {
            for _ in 0..=pause {
                assert_eq!(r.choose_k(7), (0, false));
                r.observe_serial(10.0, false);
            }
            assert_eq!(r.choose_k(3), (3, true));
            r.observe_round(3, 0, 14.88, true, false);
        }
        // Recover while the next re-probe is capped at four.
        for _ in 0..=24 {
            assert_eq!(r.choose_k(7), (0, false));
        }
        assert_eq!(r.choose_k(7), (4, true));
        r.observe_round(4, 4, 15.84, true, false);
        assert!(r.choose_k(7).0 > 0);
        assert_eq!(r.pause_len, INITIAL_PAUSE);
    }

    #[test]
    fn width_tracks_slope_at_equal_acceptance_and_is_clock_invariant() {
        for scale in [0.001, 1.0, 1000.0] {
            let mut flat = parallel();
            let mut steep = NeuralReflex::new(true, 7, ReflexProfile::SequentialMtp);
            for _ in 0..3 {
                flat.observe_round(4, 1, 13.2 * scale, false, false);
                steep.observe_round(4, 1, 16.4 * scale, false, false);
            }
            assert_eq!(flat.p_hat(), steep.p_hat());
            assert!((0.52..0.58).contains(&flat.p_hat()));
            assert_eq!(flat.choose_k(7), (3, false));
            assert_eq!(steep.choose_k(7), (2, false));
        }
    }

    #[test]
    fn learns_marginal_cost_and_holds_within_six_percent_of_serial() {
        let mut flat = NeuralReflex::new(true, 7, ReflexProfile::MoEDSpark);
        let mut steep = flat.clone();
        for k in [2, 7].into_iter().cycle().take(32) {
            flat.observe_round(k, 1, 10.0 + 0.1 * k as f64, false, false);
            steep.observe_round(k, 1, 10.0 + 2.0 * k as f64, false, false);
        }
        let (k, _) = flat.choose_k(7);
        assert!(k > steep.choose_k(7).0);
        let expected: f64 = (0..=k).map(|i| flat.p_hat().powi(i as i32)).sum();
        let rate = expected / (flat.c_base_ms + flat.c_slope_ms * k as f64);
        for (ratio, width) in [(0.95, k), (0.93, 0)] {
            let mut r = flat.clone();
            r.observe_serial(ratio / rate, true);
            assert_eq!(r.choose_k(7), (width, false));
        }
    }

    #[test]
    fn rejects_invalid_timings_and_clips_outliers_in_both_directions() {
        let mut r = parallel();
        r.observe_round(0, 1, 50.0, false, false);
        assert_eq!(r.rounds, 0);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            r.observe_round(3, 3, invalid, false, false);
            r.observe_serial(invalid, false);
        }
        assert_eq!((r.serial_obs, r.spec_obs), (0, 0));
        for _ in 0..2 {
            r.observe_round(3, 3, 12.4, false, false);
            r.observe_serial(10.0, false);
        }
        for (outlier, limit) in [(1e9, 2.2), (1e-9, 0.45)] {
            let mut trial = r.clone();
            trial.observe_round(3, 3, outlier, false, false);
            trial.observe_serial(outlier, false);
            let pred = trial.c_base_ms + 3.0 * trial.c_slope_ms;
            let clipped = 12.4 * (0.9 * 1.9 + limit) / 2.71;
            assert!((pred - clipped).abs() < 1e-10);
            assert!((trial.c_serial_ms - (9.0 + limit)).abs() < 1e-10);
        }
    }

    #[test]
    fn choose_and_observe_latency() {
        const STEPS: u32 = 100_000;
        let mut times = [0.0; 5];
        for ns in &mut times {
            let mut r = parallel();
            let mut total = 0;
            let start = Instant::now();
            for i in 0..STEPS {
                let (k, probe) = r.choose_k(black_box(7));
                total += k;
                let a = if i % 2 == 0 { k } else { 2 };
                r.observe_round(k, black_box(a), black_box(18.72), probe, false);
            }
            black_box(&r);
            *ns = start.elapsed().as_nanos() as f64 / STEPS as f64;
            assert_eq!(r.spec_obs, STEPS);
            assert_eq!(total, 7 * STEPS as usize);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "choose_k + observe_round (k=7, {STEPS} steps per run): {times:.2?} ns/step, median {:.2}",
            times[2]
        );
        if !cfg!(debug_assertions) {
            assert!(times[2] < 400.0, "release median exceeded 400 ns/step");
        }
    }
}
