//! Clean-room model implementations for M3TiS (`sm_86` CUDA + 3-tier MoE streaming).

pub mod akv;
pub mod dense_rope;
pub mod dflash2;
pub mod dflash_gen;
pub mod dice;
pub mod engine;
pub mod ernie55;
pub(crate) mod fs_private;
pub mod glm53;
pub mod hybridspec;
pub mod inkling2;
pub mod inkling2_dspark;
mod inkling2_exl3;
pub mod mistral5;
pub mod muse_glimmer;
pub mod nemotron_h;
pub mod ngram_index;
mod pack_identity;
pub mod prefix_disk;
pub mod qwen35_moe;
pub mod qwen4_exp;
pub mod reflex;
pub(crate) mod rt_lora;
pub mod vision;
pub mod weight_cache;
pub mod weight_patch;
mod wsp_probe;

/// Synchronization state guarding a reusable pinned host staging buffer across async `htod_async` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagingFence {
    Idle,
    Event,
    Poisoned(m3tis_cuda::CuResult),
}

impl StagingFence {
    /// Wait until any prior async `htod_async` reading the guarded pinned host buffer has finished.
    pub(crate) fn wait_idle(&mut self, ev: &m3tis_cuda::Event) -> m3tis_cuda::Result<()> {
        match *self {
            StagingFence::Idle => Ok(()),
            StagingFence::Event => {
                ev.synchronize()?;
                *self = StagingFence::Idle;
                Ok(())
            }
            StagingFence::Poisoned(code) => Err(m3tis_cuda::CudaError {
                op: "staging_fence",
                code,
                msg: "pinned staging buffer poisoned after failed stream sync".to_string(),
            }),
        }
    }

    /// Record `ev` on `stream` after at least one `htod_async` has been enqueued.
    /// If any subsequent staging step or `ev.record` fails, immediately drains `stream` so the
    /// pinned buffer is either proven finished (`Idle`) or permanently fenced off (`Poisoned`).
    pub(crate) fn record_after_enqueue(
        &mut self,
        stream: &m3tis_cuda::Stream,
        ev: &m3tis_cuda::Event,
        stage_tail: m3tis_cuda::Result<()>,
    ) -> m3tis_cuda::Result<()> {
        match stage_tail.and_then(|()| ev.record(stream)) {
            Ok(()) => {
                *self = StagingFence::Event;
                Ok(())
            }
            Err(e) => {
                if let Err(sync_err) = stream.synchronize() {
                    *self = StagingFence::Poisoned(sync_err.code);
                } else {
                    *self = StagingFence::Idle;
                }
                Err(e)
            }
        }
    }
}

/// Environment override for cumulative MTP `p_max` early-stop threshold (`M3TIS_MTP_TAU`).
pub(crate) fn env_mtp_tau() -> Option<f32> {
    std::env::var("M3TIS_MTP_TAU")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
}

/// Resolve the effective cumulative MTP `p_max` early-stop threshold (`tau`).
///
/// Precedence: `M3TIS_MTP_TAU` env override -> `configured_tau` (from `ForwardOpts::mtp_tau`).
/// Non-finite or `<= 0.0` values disable early stopping (`0.0`); values above `1.0` clamp to `1.0`.
#[inline]
pub(crate) fn resolve_mtp_tau(configured_tau: f32) -> f32 {
    let raw = env_mtp_tau().unwrap_or(configured_tau);
    if raw.is_finite() && raw > 0.0 {
        raw.min(1.0)
    } else {
        0.0
    }
}

/// Evaluate cumulative `p_max` early stopping for MTP draft `step_idx` (0-indexed: draft 1 is `0`).
///
/// Returns `(keep_draft, continue_chain)`:
/// - When `tau <= 0.0` (or non-finite): always returns `(true, true)`.
/// - Draft 1 (`step_idx == 0`) is ALWAYS kept (its catch-up forward pass was already paid for);
///   if `p_max < tau`, returns `(true, false)` to skip drafting steps `2..k` and avoid extra
///   verify rows.
/// - Drafts `>= 2` (`step_idx >= 1`) are kept only while cumulative `p_max >= tau`; once
///   cumulative `p_max < tau`, returns `(false, false)` to drop the low-probability tail draft
///   and stop chaining immediately.
#[inline]
pub(crate) fn mtp_tau_step(step_idx: usize, cum_p: &mut f32, p_max: f32, tau: f32) -> (bool, bool) {
    let p = if p_max.is_finite() {
        p_max.clamp(0.0, 1.0)
    } else {
        0.0
    };
    *cum_p *= p;
    if !(tau > 0.0 && tau.is_finite()) {
        return (true, true);
    }
    let ok = *cum_p >= tau;
    if step_idx == 0 {
        (true, ok)
    } else {
        (ok, ok)
    }
}

/// Exact distribution top-1 softmax probability `p_max` over raw FP32 logits (independent of any
/// RNG draw, `temperature`, or `top_p`), matching the CUDA `argmax_prob_f32` definition.
pub(crate) fn raw_logits_p_max(logits: &[f32]) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            let d = (v - mx) as f64;
            if d > -104.0 {
                sum += d.exp();
            }
        }
    }
    let denom = sum.max(1.0);
    let inv = (1.0 / denom) as f32;
    if inv.is_finite() && inv > 0.0 && inv <= 1.0 {
        inv
    } else {
        0.0
    }
}

/// Exact 6-gram suffix lookup over recent prompt and generated history (`history` + `cur_tok`).
/// Returns `Some(drafts)` (up to `want_d` tokens) on an exact match with at least 2 continuation
/// tokens, avoiding a GPU drafter pass during code edits, quotes, and repetitive spans.
#[cfg(test)]
pub(crate) fn propose_ngram_copy(history: &[i32], cur_tok: i32, want_d: usize) -> Option<Vec<i32>> {
    const NGRAM: usize = 6;
    if want_d < 2 || history.len() < NGRAM + 2 {
        return None;
    }
    let tail = &history[history.len() - (NGRAM - 1)..];
    let end_limit = history.len() - 2; // need at least 2 continuation tokens after match
    let scan_lo = end_limit.saturating_sub(16_384).max(NGRAM - 1);
    for j in (scan_lo..end_limit).rev() {
        if history[j] == cur_tok && &history[j + 1 - NGRAM..j] == tail {
            let take = want_d.min(history.len() - (j + 1));
            if take >= 2 {
                return Some(history[j + 1..j + 1 + take].to_vec());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{mtp_tau_step, propose_ngram_copy, raw_logits_p_max, resolve_mtp_tau};

    #[test]
    fn mtp_tau_chain_keeps_draft_one_and_stops_on_cumulative_threshold() {
        // tau == 0.0 (disabled): never stops even when p_max == 0.0.
        let mut cum = 1.0;
        for step in 0..4 {
            assert_eq!(mtp_tau_step(step, &mut cum, 0.0, 0.0), (true, true));
        }

        // Non-finite / negative tau behaves identically to disabled.
        let mut cum = 1.0;
        assert_eq!(mtp_tau_step(0, &mut cum, 0.1, f32::NAN), (true, true));
        assert_eq!(mtp_tau_step(1, &mut cum, 0.1, -0.5), (true, true));

        // Low draft-1 p_max < tau: always keep draft 1, break before step 2.
        let mut cum = 1.0;
        assert_eq!(mtp_tau_step(0, &mut cum, 0.2, 0.35), (true, false));
        assert!((cum - 0.2).abs() < 1e-6);

        // Cumulative drop on step 2: keep d1, drop d2, stop chain.
        let mut cum = 1.0;
        assert_eq!(mtp_tau_step(0, &mut cum, 0.9, 0.35), (true, true));
        assert_eq!(mtp_tau_step(1, &mut cum, 0.3, 0.35), (false, false));
        assert!((cum - 0.27).abs() < 1e-6);

        // Cumulative drop on step 3: keep d1 & d2, drop d3, stop chain.
        let mut cum = 1.0;
        assert_eq!(mtp_tau_step(0, &mut cum, 0.8, 0.35), (true, true));
        assert_eq!(mtp_tau_step(1, &mut cum, 0.7, 0.35), (true, true));
        assert_eq!(mtp_tau_step(2, &mut cum, 0.6, 0.35), (false, false));
        assert!((cum - 0.336).abs() < 1e-6);

        // Non-finite p_max is treated safely as 0.0 (never NaNs cum_p).
        let mut cum = 1.0;
        assert_eq!(mtp_tau_step(0, &mut cum, f32::NAN, 0.35), (true, false));
        assert_eq!(cum, 0.0);

        // resolve_mtp_tau clamps and sanitizes when env override is absent.
        if std::env::var_os("M3TIS_MTP_TAU").is_none() {
            assert_eq!(resolve_mtp_tau(0.0), 0.0);
            assert_eq!(resolve_mtp_tau(-0.1), 0.0);
            assert_eq!(resolve_mtp_tau(f32::NAN), 0.0);
            assert_eq!(resolve_mtp_tau(f32::INFINITY), 0.0);
            assert_eq!(resolve_mtp_tau(0.35), 0.35);
            assert_eq!(resolve_mtp_tau(1.5), 1.0);
        }
    }

    #[test]
    fn raw_logits_p_max_matches_stable_softmax() {
        let logits = [1000.0f32, 1000.0, f32::NEG_INFINITY, f32::NAN];
        let p = raw_logits_p_max(&logits);
        assert!((p - 0.5).abs() < 1e-6, "p_max={p}");
        assert_eq!(raw_logits_p_max(&[f32::NEG_INFINITY, f32::NAN]), 0.0);
        assert!((raw_logits_p_max(&[5.0, -500.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ngram_copy_matches_most_recent_span() {
        let mut hist = vec![10, 20, 30, 40, 50, 60, 101, 102, 103, 999];
        hist.extend_from_slice(&[10, 20, 30, 40, 50, 60, 201, 202, 203, 204, 888]);
        hist.extend_from_slice(&[10, 20, 30, 40, 50]);
        assert_eq!(
            propose_ngram_copy(&hist, 60, 3),
            Some(vec![201, 202, 203])
        );
        assert_eq!(
            propose_ngram_copy(&hist, 60, 7),
            Some(vec![201, 202, 203, 204, 888, 10, 20])
        );
    }

    #[test]
    fn ngram_copy_rejects_short_continuation_and_small_want() {
        let hist = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
        assert_eq!(propose_ngram_copy(&hist, 6, 1), None);
        assert_eq!(propose_ngram_copy(&hist, 99, 5), None);
        assert_eq!(propose_ngram_copy(&[1, 2, 3, 4, 5, 6, 7], 6, 4), None);
        // Exact 6-gram [1, 2, 1, 2, 1, 2] at indices 1..=6 has only 1 continuation token left -> None
        let one_cont = vec![99, 1, 2, 1, 2, 1, 2, 1];
        assert_eq!(propose_ngram_copy(&one_cont, 2, 4), None);
    }
}

pub mod deepseek_v4;
