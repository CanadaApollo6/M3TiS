//! DICE (Draw-Informed Candidate Selection, arXiv:2611.27891) shared host-side drafter
//! selection and configuration helpers.
//!
//! Pairs with `m3tis_cuda::dice::DiceOpsKernels` so drafters and verifiers share the exact
//! stateless counter-based FP64 Gumbel-Max draw `g(seed, abs_pos, vocab_id)` without storing or
//! transferring full-vocabulary logits across PCIe.

use m3tis_cuda::dice::dice_gumbel_f64;

#[derive(Debug, Clone, Copy)]
pub struct DiceConfig {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub alpha: f32,
    pub sigma: f32,
}

/// Enable DICE synchronized Gumbel-Max speculative decoding at `temperature > 0`
/// (`M3TIS_DICE=0` disables for A/B comparison against legacy paths).
pub fn dice_enabled() -> bool {
    match std::env::var("M3TIS_DICE") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => true,
    }
}

/// Draft logit scaling `alpha` in DICE Eq. (3): `softmax((alpha * d_x + T * g) / sigma)`.
pub fn dice_alpha() -> f32 {
    std::env::var("M3TIS_DICE_ALPHA")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or(1.0)
}

/// Path-score concentration `sigma` in DICE Eq. (3), validated to `>= 1e-3`.
pub fn dice_sigma() -> f32 {
    std::env::var("M3TIS_DICE_SIGMA")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&v| v.is_finite() && v >= 1e-3)
        .unwrap_or(1.0)
}

/// True when sampling should collapse to deterministic greedy argmax
/// (`temperature <= 1e-5`, `top_p <= 0.0`, or non-finite).
#[inline]
pub fn is_effective_greedy(temperature: f32, top_p: f32) -> bool {
    !(temperature > 1e-5) || !(top_p > 0.0)
}

/// Build a `DiceConfig` when DICE is enabled and sampling is stochastic (`temperature > 1e-5`
/// and `top_p > 0.0`). When `top_p <= 0.0` (greedy nucleus boundary), returns `None` so callers
/// consistently take the exact greedy path.
pub fn dice_config(seed: u64, temperature: f32, top_p: f32) -> Option<DiceConfig> {
    if dice_enabled() && !is_effective_greedy(temperature, top_p) {
        Some(DiceConfig {
            seed,
            temperature,
            top_p,
            alpha: dice_alpha(),
            sigma: dice_sigma(),
        })
    } else {
        None
    }
}

/// Effective draft temperature `T / alpha` guaranteed to stay strictly above the `1e-5`
/// greedy threshold whenever `dcfg.temperature > 1e-5` (prevents tiny `T / alpha` from
/// silently flipping stochastic MTP/DSpark drafting into greedy mode).
#[inline]
pub fn dice_draft_eff_temp(dcfg: DiceConfig) -> f32 {
    if dcfg.temperature <= 1e-5 || dcfg.top_p <= 0.0 {
        0.0
    } else {
        (dcfg.temperature / dcfg.alpha.max(1e-5)).max(1.0001e-5)
    }
}

/// Select the top-2 distinct DICE candidate tokens and Eq. (3) probabilities `(tok1, r1, tok2, r2)`
/// from a drafter's top-K candidates `(c_ids, scores)` at output decision position `draw_pos`.
///
/// - Duplicate candidate IDs are deduplicated by keeping the highest finite score per ID.
/// - Returns `(0, 0.0, 0, 0.0)` when no valid finite candidates exist.
/// - Treats `top_p <= 0.0` as greedy (`(best, 1.0, second, 0.0)`).
/// - When `0 < top_p < 1.0`, restricts candidates to the drafter's nucleus (plus a `+0.03`
///   margin) before applying centered synchronized Gumbel perturbation
///   `alpha * (d_x - max_d) + T * g(seed, draw_pos, cid)`.
pub fn dice_select_top2(
    c_ids: &[i32],
    scores: &[f32],
    valid_vocab: usize,
    cfg: DiceConfig,
    draw_pos: u64,
) -> (i32, f64, i32, f64) {
    let n = c_ids.len().min(scores.len());
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(n);
    for m in 0..n {
        let cid = c_ids[m];
        let raw = scores[m];
        if cid >= 0 && (cid as usize) < valid_vocab && raw.is_finite() {
            let sc = if raw == 0.0 { 0.0 } else { raw };
            if let Some(existing) = cands.iter_mut().find(|(id, _)| *id == cid) {
                if sc > existing.1 {
                    existing.1 = sc;
                }
            } else {
                cands.push((cid, sc));
            }
        }
    }
    if cands.is_empty() {
        return (0, 0.0, 0, 0.0);
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if !(cfg.temperature > 1e-5) || !(cfg.top_p > 0.0) {
        let tok2 = cands.get(1).map_or(cands[0].0, |c| c.0);
        return (cands[0].0, 1.0, tok2, 0.0);
    }

    let max_s = cands[0].1 as f64;
    let kept_len = if cfg.top_p < 1.0 && cands.len() > 1 {
        let inv_t = 1.0f64 / (cfg.temperature as f64);
        let mut ws = Vec::with_capacity(cands.len());
        let mut z = 0.0f64;
        for &(_, s) in &cands {
            let delta = ((max_s - s as f64) * inv_t).max(0.0);
            let w = if delta >= 745.0 { 0.0 } else { (-delta).exp() };
            ws.push(w);
            z += w;
        }
        let cutoff = ((cfg.top_p as f64) + 0.03).min(1.0) * z;
        let mut cum = 0.0f64;
        let mut k = 0usize;
        for &w in &ws {
            k += 1;
            cum += w;
            if cum >= cutoff {
                break;
            }
        }
        k.max(1)
    } else {
        cands.len()
    };

    let mut scored: Vec<(i32, f64)> = Vec::with_capacity(kept_len);
    for &(cid, raw) in &cands[..kept_len] {
        let g = dice_gumbel_f64(cfg.seed, draw_pos, cid as u32);
        let ds = (cfg.alpha as f64) * ((raw as f64) - max_s) + (cfg.temperature as f64) * g;
        scored.push((cid, ds));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if scored.len() == 1 {
        return (scored[0].0, 1.0, scored[0].0, 0.0);
    }

    let inv_sig = 1.0f64 / (cfg.sigma as f64).max(1e-3);
    let max_ds = scored[0].1;
    let mut z = 0.0f64;
    for &(_, ds) in &scored {
        z += ((ds - max_ds) * inv_sig).exp();
    }
    let p1 = 1.0 / z.max(1.0);
    let p2 = (((scored[1].1 - max_ds) * inv_sig).exp()) / z.max(1.0);
    (scored[0].0, p1, scored[1].0, p2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_cuda::dice::dice_sample_host_f32;

    #[test]
    fn dice_select_top2_dramatically_beats_uncoupled_matching_at_temp_1() {
        let vocab = 64usize;
        let temp = 1.0f32;
        let top_p = 0.9f32;
        let target_logits: Vec<f32> = (0..vocab)
            .map(|v| match v {
                3 => 3.4,
                7 => 3.2,
                15 => 3.0,
                22 => 2.7,
                31 => 2.3,
                40 => 1.8,
                _ => -8.0,
            })
            .collect();
        let c_ids: Vec<i32> = (0..16)
            .map(|i| match i {
                0 => 3,
                1 => 7,
                2 => 15,
                3 => 22,
                4 => 31,
                5 => 40,
                _ => (i as i32) + 41,
            })
            .collect();
        let d_scores: Vec<f32> = c_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| target_logits[id as usize] + if i % 2 == 0 { 0.15 } else { -0.15 })
            .collect();

        let trials = 2_000u64;
        let mut dice_hits = 0usize;
        let mut greedy_hits = 0usize;
        let mut tree_hits = 0usize;
        for pos in 0..trials {
            let seed = 0xfeed_face_0000_0001u64;
            let tgt = dice_sample_host_f32(&target_logits, vocab, seed, pos, temp, top_p, 0.0);
            let cfg = DiceConfig {
                seed,
                temperature: temp,
                top_p,
                alpha: 1.0,
                sigma: 1.0,
            };
            let (t1, p1, t2, p2) = dice_select_top2(&c_ids, &d_scores, vocab, cfg, pos);
            assert!(p1 > 0.0 && p1 <= 1.0 && p2 >= 0.0 && p1 + p2 <= 1.0001);
            if t1 == tgt {
                dice_hits += 1;
            }
            if t1 == tgt || t2 == tgt {
                tree_hits += 1;
            }
            if c_ids[0] == tgt {
                greedy_hits += 1;
            }
        }
        assert!(
            dice_hits > greedy_hits * 2,
            "DICE top-1 ({dice_hits}/{trials}) should massively beat greedy ({greedy_hits}/{trials})"
        );
        assert!(
            tree_hits > dice_hits,
            "DICE top-2 tree ({tree_hits}) should exceed top-1 ({dice_hits})"
        );
    }

    #[test]
    fn dice_select_top2_edge_cases_dedup_empty_and_zero_top_p() {
        let cfg = DiceConfig {
            seed: 1,
            temperature: 1.0,
            top_p: 0.9,
            alpha: 1.0,
            sigma: 1.0,
        };
        // Duplicate IDs must deduplicate to distinct (tok1, tok2)
        let (t1, p1, t2, p2) = dice_select_top2(&[4, 4, 3], &[2.0, 2.5, 2.0], 16, cfg, 5);
        assert_ne!(t1, t2);
        assert!(p1 > 0.0 && p2 > 0.0);

        // All non-finite candidates return confidence 0.0 (not 1.0)
        let (_, ep1, _, ep2) = dice_select_top2(&[1, 2], &[f32::NAN, f32::NEG_INFINITY], 16, cfg, 5);
        assert_eq!(ep1, 0.0);
        assert_eq!(ep2, 0.0);

        // top_p = 0.0 is greedy across dice_config, dice_select_top2, and legacy sample_next_token
        assert!(is_effective_greedy(1.0, 0.0));
        assert!(dice_config(1, 0.7, 0.0).is_none());
        let greedy_cfg = DiceConfig { top_p: 0.0, ..cfg };
        let (g1, gp1, _, gp2) = dice_select_top2(&[0, 1], &[0.0, -0.1], 16, greedy_cfg, 5);
        assert_eq!(g1, 0);
        assert_eq!(gp1, 1.0);
        assert_eq!(gp2, 0.0);
        let mut flat = vec![0.0f32; 1024];
        flat[0] = 0.1;
        for s in 1..=100u64 {
            let mut r = s;
            assert_eq!(crate::qwen35_moe::sample_next_token(&flat, 1.0, 0.0, &mut r), 0);
        }

        // Tiny T / alpha stays strictly stochastic above 1e-5
        let tiny_cfg = DiceConfig {
            temperature: 0.000016,
            alpha: 2.0,
            ..cfg
        };
        assert!(dice_draft_eff_temp(tiny_cfg) > 1e-5);
    }
}
