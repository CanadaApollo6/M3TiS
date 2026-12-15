//! AKV Cache Engineering primitives (`arXiv:2610.28577`): canonical KV `drop` + RoPE `repos`
//! descriptors, deterministic `(tokens, op_seq_hash)` fingerprinting, and hybrid-model guardrails.

/// Canonical stateless cache-mutation specification for `/v1/chat/completions` and `InferenceEngine`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AkvCacheOps {
    /// Sorted, non-overlapping half-open token ranges `[start, end)` to drop from the KV cache.
    pub drop_ranges: Vec<(usize, usize)>,
    /// Reposition surviving RoPE keys (`K <- R(q - p) K`) after compaction (default: `true`).
    pub repos: bool,
    /// Explicitly allow approximate token-drop on hybrid GDN/KDA/HCA/SConv models (default: `false`).
    pub allow_hybrid_approx: bool,
}

impl Default for AkvCacheOps {
    fn default() -> Self {
        Self {
            drop_ranges: Vec::new(),
            repos: true,
            allow_hybrid_approx: false,
        }
    }
}

impl AkvCacheOps {
    /// Validate, sort, and merge raw half-open drop ranges `[start, end)`.
    pub fn normalize(
        raw_ranges: &[(usize, usize)],
        repos: bool,
        allow_hybrid_approx: bool,
    ) -> Result<Self, String> {
        let mut sorted = Vec::with_capacity(raw_ranges.len());
        for &(start, end) in raw_ranges {
            if start >= end {
                return Err(format!(
                    "invalid cache_ops drop range [{start}, {end}): start must be < end"
                ));
            }
            sorted.push((start, end));
        }
        sorted.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        for (s, e) in sorted {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        Ok(Self {
            drop_ranges: merged,
            repos,
            allow_hybrid_approx,
        })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.drop_ranges.is_empty()
    }

    /// Total number of tokens removed by `drop_ranges`.
    pub fn total_dropped(&self) -> usize {
        self.drop_ranges.iter().map(|&(s, e)| e - s).sum()
    }

    /// Maximum `end` position across all drop ranges (`0` if empty).
    pub fn max_drop_end(&self) -> usize {
        self.drop_ranges.last().map_or(0, |&(_, e)| e)
    }

    /// Number of raw tokens strictly before `raw_pos` that survive `drop_ranges`.
    pub fn surviving_before(&self, raw_pos: usize) -> usize {
        let mut dropped = 0usize;
        for &(s, e) in &self.drop_ranges {
            if s >= raw_pos {
                break;
            }
            dropped += e.min(raw_pos) - s;
        }
        raw_pos.saturating_sub(dropped)
    }

    /// Raw prefix length that must be prefilled before compacting on a cold cache when `repos == false`.
    ///
    /// With 0 or 1 drop range (`[(s, e)]`), no surviving tokens lie between drops, so cold
    /// `repos == false` requires 0 raw prefill (`0..s` keep original positions `0..s` and `e..`
    /// start at `s`). With 2+ drop ranges (`[(s0, e0), ..., (sk, ek)]`), surviving tokens between
    /// `e0` and `sk` must be prefilled at their original positions up to `sk` before compacting
    /// `drop_ranges[..k]`, then skipping `[sk, ek)`.
    pub fn cold_norepos_raw_prefill_end(&self) -> usize {
        if self.repos || self.drop_ranges.len() < 2 {
            0
        } else {
            self.drop_ranges.last().unwrap().0
        }
    }

    /// Validate that all drop ranges lie inside `0..=prompt_len` and leave at least 1 surviving token.
    /// Returns the surviving `effective_len`.
    pub fn validate_for_prompt(&self, prompt_len: usize) -> Result<usize, String> {
        let mut prev_end = 0usize;
        let mut dropped = 0usize;
        for &(s, e) in &self.drop_ranges {
            if s >= e || s < prev_end || e > prompt_len {
                return Err(format!(
                    "cache_ops drop range [{s}, {e}) invalid or out of bounds for prompt_len={prompt_len}"
                ));
            }
            prev_end = e;
            dropped += e - s;
        }
        let eff = prompt_len.saturating_sub(dropped);
        if eff == 0 {
            return Err(format!(
                "cache_ops drop_ranges remove all {prompt_len} prompt tokens"
            ));
        }
        Ok(eff)
    }

    /// Return the surviving token sequence after excising `drop_ranges` from `tokens`.
    pub fn apply_to_tokens(&self, tokens: &[i32]) -> Vec<i32> {
        apply_drop_ranges_to_slice(tokens, &self.drop_ranges)
    }

    /// If `self` is a monotonic forward extension of `prev` (same `repos` and `allow_hybrid_approx`,
    /// and every newly dropped position in `self` lies at or after `prev.max_drop_end()`), return
    /// the incremental drop ranges expressed in `prev`'s already-compacted token coordinate space.
    ///
    /// Returns `Some(vec![])` when `self == prev`, `Some(delta)` when an in-place GPU compaction
    /// on top of `prev`'s live KV cache produces the exact same sequence and RoPE positions as
    /// `self`, or `None` when a cold re-prefill is required.
    pub fn incremental_delta_from(&self, prev: &AkvCacheOps) -> Option<Vec<(usize, usize)>> {
        if prev.drop_ranges.is_empty() {
            return Some(self.drop_ranges.clone());
        }
        if self.repos != prev.repos || self.allow_hybrid_approx != prev.allow_hybrid_approx {
            return None;
        }
        if self.drop_ranges.len() < prev.drop_ranges.len() {
            return None;
        }
        let k = prev.drop_ranges.len() - 1;
        if self.drop_ranges[..k] != prev.drop_ranges[..k] {
            return None;
        }
        let (ps_last, pe_last) = prev.drop_ranges[k];
        let (ns_last, ne_last) = self.drop_ranges[k];
        if ns_last != ps_last || ne_last < pe_last {
            return None;
        }
        let prev_dropped = prev.total_dropped();
        let mut delta = Vec::with_capacity(self.drop_ranges.len() - k);
        if ne_last > pe_last {
            delta.push((pe_last - prev_dropped, ne_last - prev_dropped));
        }
        for &(s, e) in &self.drop_ranges[k + 1..] {
            delta.push((s - prev_dropped, e - prev_dropped));
        }
        Some(delta)
    }

    /// Deterministic 64-bit operation-sequence fingerprint (`0` iff `drop_ranges` is empty).
    /// Guarantees a non-zero hash whenever any cache operation is active so transformed caches
    /// never collide with raw unmodified prefixes (`op_seq_hash == 0`) in RAM or `M3TISPFX` v2 disk stores.
    pub fn op_seq_hash(&self) -> u64 {
        if self.drop_ranges.is_empty() {
            return 0;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, word: u64| {
            *state ^= word;
            *state = state.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, u64::from_le_bytes(*b"AKVOPSV1"));
        mix(&mut h, u64::from(self.repos));
        mix(&mut h, u64::from(self.allow_hybrid_approx));
        mix(&mut h, self.drop_ranges.len() as u64);
        for &(s, e) in &self.drop_ranges {
            mix(&mut h, s as u64);
            mix(&mut h, e as u64);
        }
        // Final avalanche (SplitMix64)
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        if h == 0 { 1 } else { h }
    }
}

/// Excise sorted, non-overlapping half-open `drop_ranges` from `tokens`.
pub fn apply_drop_ranges_to_slice(tokens: &[i32], drop_ranges: &[(usize, usize)]) -> Vec<i32> {
    if drop_ranges.is_empty() {
        return tokens.to_vec();
    }
    let dropped: usize = drop_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    let mut out = Vec::with_capacity(tokens.len().saturating_sub(dropped));
    let mut cur = 0usize;
    for &(s, e) in drop_ranges {
        let s_clamped = s.min(tokens.len());
        let e_clamped = e.min(tokens.len());
        if s_clamped > cur {
            out.extend_from_slice(&tokens[cur..s_clamped]);
        }
        cur = cur.max(e_clamped);
    }
    if cur < tokens.len() {
        out.extend_from_slice(&tokens[cur..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn akv_normalize_merge_apply_and_hash_invariants() {
        let empty = AkvCacheOps::normalize(&[], true, false).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.op_seq_hash(), 0);
        assert_eq!(empty.validate_for_prompt(10).unwrap(), 10);

        // Unsorted + overlapping + adjacent ranges merge canonically.
        let a = AkvCacheOps::normalize(&[(20, 30), (5, 10), (10, 14), (25, 35)], true, false).unwrap();
        assert_eq!(a.drop_ranges, vec![(5, 14), (20, 35)]);
        assert_eq!(a.total_dropped(), 24);
        assert_eq!(a.max_drop_end(), 35);
        assert_eq!(a.validate_for_prompt(40).unwrap(), 16);

        let b = AkvCacheOps::normalize(&[(5, 14), (20, 35)], true, false).unwrap();
        assert_eq!(a.op_seq_hash(), b.op_seq_hash());
        assert_ne!(a.op_seq_hash(), 0);

        // Changing `repos` produces a distinct op_seq_hash!
        let c = AkvCacheOps::normalize(&[(5, 14), (20, 35)], false, false).unwrap();
        assert_ne!(a.op_seq_hash(), c.op_seq_hash());

        let toks: Vec<i32> = (0..40).collect();
        let kept = a.apply_to_tokens(&toks);
        assert_eq!(kept.len(), 16);
        assert_eq!(&kept[..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&kept[5..11], &[14, 15, 16, 17, 18, 19]);
        assert_eq!(&kept[11..], &[35, 36, 37, 38, 39]);

        // Reject invalid ranges & full-prompt deletion.
        assert!(AkvCacheOps::normalize(&[(10, 10)], true, false).is_err());
        assert!(AkvCacheOps::normalize(&[(12, 8)], true, false).is_err());
        assert!(a.validate_for_prompt(34).is_err());
        let drop_all = AkvCacheOps::normalize(&[(0, 10)], true, false).unwrap();
        assert!(drop_all.validate_for_prompt(10).is_err());

        // Incremental delta from raw (empty) -> a, and raw (empty) -> c (repos=false)
        assert_eq!(a.incremental_delta_from(&empty), Some(vec![(5, 14), (20, 35)]));
        assert_eq!(c.incremental_delta_from(&empty), Some(vec![(5, 14), (20, 35)]));
        // Identical ops -> empty delta
        assert_eq!(a.incremental_delta_from(&b), Some(vec![]));
        // Changing repos after a non-empty drop -> incompatible (None)
        assert_eq!(c.incremental_delta_from(&a), None);

        // Monotonic extension: both adjacent merge (35..42 extends 20..35) and new range (50..60)
        let ext = AkvCacheOps::normalize(&[(5, 14), (20, 42), (50, 60)], true, false).unwrap();
        let delta = ext.incremental_delta_from(&a).expect("monotonic forward extension");
        // a dropped 9 + 15 = 24 tokens: orig 35..42 sits at live 11..18, orig 50..60 sits at live 26..36.
        assert_eq!(delta, vec![(11, 18), (26, 36)]);
        let orig: Vec<i32> = (0..80).collect();
        let live_after_a = a.apply_to_tokens(&orig);
        let live_after_delta = apply_drop_ranges_to_slice(&live_after_a, &delta);
        assert_eq!(live_after_delta, ext.apply_to_tokens(&orig));

        // Non-monotonic earlier drop or shrinking drop -> None (must cold re-prefill)
        let earlier = AkvCacheOps::normalize(&[(1, 3), (5, 14), (20, 35)], true, false).unwrap();
        assert_eq!(earlier.incremental_delta_from(&a), None);
        let shrunk = AkvCacheOps::normalize(&[(5, 14)], true, false).unwrap();
        assert_eq!(shrunk.incremental_delta_from(&a), None);

        // surviving_before & cold_norepos_raw_prefill_end
        assert_eq!(a.surviving_before(5), 5);
        assert_eq!(a.surviving_before(10), 5);
        assert_eq!(a.surviving_before(20), 11);
        assert_eq!(a.surviving_before(35), 11);
        assert_eq!(a.surviving_before(40), 16);
        let single_nr = AkvCacheOps::normalize(&[(0, 170)], false, false).unwrap();
        assert_eq!(single_nr.cold_norepos_raw_prefill_end(), 0);
        let single_mid_nr = AkvCacheOps::normalize(&[(10, 170)], false, false).unwrap();
        assert_eq!(single_mid_nr.cold_norepos_raw_prefill_end(), 0);
        assert_eq!(c.cold_norepos_raw_prefill_end(), 20);
        assert_eq!(a.cold_norepos_raw_prefill_end(), 0);
    }
}
