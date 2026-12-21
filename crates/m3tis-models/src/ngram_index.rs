//! Per-request intrusive trigram lookup index, warm forward cursor, and anti-hijack hybrid fusion
//! with a neural/MTP/block drafter.
//!
//! Design adapted from `lxe/inference-optimization`:
//! - `hybrid-lookup-plus-model-drafter`: on normal rounds, run the model drafter alongside lookup;
//!   accept lookup drafts unconditionally on strong matches (`>= 10` tokens or a cursor-window hit
//!   while locked), and require 2-token agreement with the model drafter on short (`3..=9`) matches
//!   so chance 3-grams cannot hijack ordinary decode.
//! - `burst-edit-predicted-outputs`: zero-realloc generation-stamped intrusive `FlatNgramIndex`
//!   over 3-grams (`BURST_N = 3`), LZ77-style self-overlapping history continuation for repetitive
//!   spans, and a warm forward cursor (`FWD_WIN = 512`, `+16` score bonus, expiry `> 512`) that
//!   re-locks onto the next unchanged line across edit hunks; full high-confidence wide bursts
//!   (`LookupProposal::qualifies_wide_burst`) bypass the narrower model drafter for a single wide
//!   verify pass.

/// N-gram order indexed by `FlatNgramIndex`.
pub const BURST_N: usize = 3;
/// Number of open-hash buckets (power of two; 2 MiB packed `u64` table).
pub const NUM_BUCKETS: usize = 1 << 18;
/// Maximum hash-chain hops inspected per probe (strict O(1) worst-case bound).
pub const MAX_CHAIN_HOPS: usize = 16;
/// Maximum backward context length compared when scoring a trigram hit.
pub const MAX_BACK_MATCH: usize = 64;
/// Forward window length (`cursor_pos..cursor_pos + FWD_WIN`) eligible for `FWD_BONUS`.
pub const FWD_WIN: usize = 512;
/// Effective match-length bonus for candidates inside the active forward cursor window.
pub const FWD_BONUS: usize = 16;
/// Maximum steps/tokens without an accepted lookup hit before the cursor expires (`> 512`).
pub const MAX_CURSOR_AGE: usize = 512;
/// Consecutive accepted lookup steps required before `is_cursor_locked()` returns `true`.
pub const LOCK_GOOD_STEPS: usize = 4;
/// Minimum backward match length for an unconditional strong lookup match.
pub const STRONG_MATCH_LEN: usize = 10;
/// Minimum backward match length required when `model_drafts` has fewer than 2 tokens.
pub const AGREE_FALLBACK_MATCH_LEN: usize = 6;
/// Number of leading draft tokens that must agree with the model drafter for medium matches.
pub const MIN_AGREE_TOKENS: usize = 2;

const BUCKET_MASK: usize = NUM_BUCKETS - 1;
const NONE: u32 = u32::MAX;

#[inline]
fn hash_trigram(a: i32, b: i32, c: i32) -> usize {
    let mut h = (a as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = h.rotate_left(31).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= (c as u32 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    (h as usize) & BUCKET_MASK
}

#[inline]
fn pack_entry(epoch: u32, pos: u32) -> u64 {
    ((epoch as u64) << 32) | (pos as u64)
}

#[inline]
fn unpack_entry(entry: u64, epoch: u32) -> Option<u32> {
    if (entry >> 32) as u32 == epoch {
        Some(entry as u32)
    } else {
        None
    }
}

#[inline]
fn backward_match_len(src: &[i32], match_end: usize, hist: &[i32]) -> usize {
    let max_extra = MAX_BACK_MATCH
        .saturating_sub(BURST_N)
        .min(match_end + 1 - BURST_N)
        .min(hist.len() + 1 - BURST_N);
    let mut extra = 0;
    while extra < max_extra {
        let s_idx = match_end - BURST_N - extra;
        let h_idx = hist.len() - BURST_N - extra;
        if src[s_idx] != hist[h_idx] {
            break;
        }
        extra += 1;
    }
    BURST_N + extra
}

#[derive(Debug, Clone, Copy)]
struct MatchCandidate {
    match_end: usize,
    match_len: usize,
    score: usize,
    from_cursor: bool,
}

struct TokenIndex {
    tokens: Vec<i32>,
    prev: Vec<u32>,
    buckets: Vec<u64>,
    epoch: u32,
}

impl TokenIndex {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            prev: Vec::new(),
            buckets: vec![0u64; NUM_BUCKETS],
            epoch: 1,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.tokens.clear();
        self.prev.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.buckets.fill(0);
            self.epoch = 1;
        }
    }

    #[inline]
    fn push_token(&mut self, tok: i32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);
        if pos >= BURST_N - 1 && pos < NONE as usize {
            let h = hash_trigram(self.tokens[pos - 2], self.tokens[pos - 1], tok);
            let prev_head = unpack_entry(self.buckets[h], self.epoch).unwrap_or(NONE);
            self.prev.push(prev_head);
            self.buckets[h] = pack_entry(self.epoch, pos as u32);
        } else {
            self.prev.push(NONE);
        }
    }

    #[inline]
    fn extend_tokens(&mut self, toks: &[i32]) {
        self.tokens.reserve(toks.len());
        self.prev.reserve(toks.len());
        for &tok in toks {
            self.push_token(tok);
        }
    }

    fn probe(&self, hist: &[i32], cur_tok: i32, cursor: Option<usize>) -> Option<MatchCandidate> {
        let len = self.tokens.len();
        if len < BURST_N + 2 {
            return None;
        }
        let end_limit = len - 2; // require >= 2 history continuation tokens after match_end
        let t2 = hist[hist.len() - 2];
        let t1 = hist[hist.len() - 1];
        let mut best: Option<MatchCandidate> = None;

        // Probe the active forward cursor window directly first so distant repeated boilerplate
        // later in the file cannot evict the next unchanged line out of the bounded hash chain.
        if let Some(c) = cursor {
            let lo = c.max(BURST_N - 1);
            let hi = c.saturating_add(FWD_WIN).min(end_limit);
            let mut fwd_hits = 0usize;
            for j in lo..hi {
                if self.tokens[j] == cur_tok
                    && self.tokens[j - 1] == t1
                    && self.tokens[j - 2] == t2
                {
                    let match_len = backward_match_len(&self.tokens, j, hist);
                    let score = match_len + FWD_BONUS;
                    if best.is_none_or(|b| score > b.score) {
                        best = Some(MatchCandidate {
                            match_end: j,
                            match_len,
                            score,
                            from_cursor: true,
                        });
                        if match_len == MAX_BACK_MATCH {
                            return best;
                        }
                    }
                    fwd_hits += 1;
                    if fwd_hits >= MAX_CHAIN_HOPS {
                        break;
                    }
                }
            }
        }

        // No non-cursor candidate can beat a score >= MAX_BACK_MATCH (strict `>` tie-break).
        if best.is_some_and(|b| b.score >= MAX_BACK_MATCH) {
            return best;
        }

        let h = hash_trigram(t2, t1, cur_tok);
        let Some(mut idx) = unpack_entry(self.buckets[h], self.epoch) else {
            return best;
        };

        let mut hops = 0usize;
        while idx != NONE && hops < MAX_CHAIN_HOPS {
            let j = idx as usize;
            idx = self.prev[j];
            if j >= end_limit {
                continue;
            }
            hops += 1;
            if j < BURST_N - 1 {
                continue;
            }
            if self.tokens[j] == cur_tok
                && self.tokens[j - 1] == t1
                && self.tokens[j - 2] == t2
            {
                let match_len = backward_match_len(&self.tokens, j, hist);
                let from_cursor =
                    cursor.is_some_and(|c| j >= c && j < c.saturating_add(FWD_WIN));
                let score = match_len + if from_cursor { FWD_BONUS } else { 0 };
                if best.is_none_or(|b| score > b.score) {
                    best = Some(MatchCandidate {
                        match_end: j,
                        match_len,
                        score,
                        from_cursor,
                    });
                    if score >= MAX_BACK_MATCH && !from_cursor {
                        break;
                    }
                    if match_len == MAX_BACK_MATCH && from_cursor {
                        break;
                    }
                }
            }
        }

        best
    }
}

/// Candidate continuation produced by [`FlatNgramIndex::propose`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupProposal {
    /// Draft continuation tokens (length in `2..=want_d`; LZ77-extended over history).
    pub tokens: Vec<i32>,
    /// Exact backward suffix match length in `BURST_N..=MAX_BACK_MATCH`.
    pub match_len: usize,
    /// True if the winning candidate lay inside `cursor_pos..cursor_pos + FWD_WIN`.
    pub from_cursor: bool,
    /// True if the winning candidate lay inside the forward cursor window AND the cursor is locked.
    pub cursor_locked: bool,
}

impl LookupProposal {
    /// Strong match determined purely by history (independent of any sampled model drafts).
    #[inline]
    pub fn is_strong(&self) -> bool {
        self.match_len >= STRONG_MATCH_LEN || self.cursor_locked
    }

    /// True when this history-only proposal can stand alone without model-draft corroboration
    /// (`is_strong()` or `match_len >= AGREE_FALLBACK_MATCH_LEN`, matching the legacy 6-gram gate
    /// plus locked warm-cursor hits).
    #[inline]
    pub fn is_standalone_accepted(&self) -> bool {
        self.is_strong() || self.match_len >= AGREE_FALLBACK_MATCH_LEN
    }

    /// True when this proposal qualifies for a full `wide_d`-token BurstEdit verify pass,
    /// bypassing the narrower model drafter.
    #[inline]
    pub fn qualifies_wide_burst(&self, wide_d: usize) -> bool {
        self.is_strong() && self.tokens.len() >= wide_d
    }
}

/// Shared opt-out check matching `muse_glimmer`: `M3TIS_DISABLE_NGRAM` disables `FlatNgramIndex`.
#[inline]
pub fn ngram_disabled_from_env() -> bool {
    std::env::var_os("M3TIS_DISABLE_NGRAM").is_some()
}

/// Per-request intrusive trigram lookup index with a warm forward cursor.
pub struct FlatNgramIndex {
    history: TokenIndex,
    cursor_pos: Option<usize>,
    cursor_age: usize,
    good_steps: usize,
    last_proposal: Option<usize>,
}

impl Default for FlatNgramIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatNgramIndex {
    /// Allocate a new index (single 2 MiB hash bucket table reused across requests).
    pub fn new() -> Self {
        Self {
            history: TokenIndex::new(),
            cursor_pos: None,
            cursor_age: 0,
            good_steps: 0,
            last_proposal: None,
        }
    }

    /// O(1) generation-stamped reset for a new request without reallocating backing buffers.
    pub fn clear(&mut self) {
        self.history.clear();
        self.reset_cursor();
    }

    /// Incrementally append and index one prompt or generated token in O(1).
    #[inline]
    pub fn push_token(&mut self, tok: i32) {
        self.history.push_token(tok);
    }

    /// Incrementally append and index a slice of tokens in O(1) per token.
    #[inline]
    pub fn extend_tokens(&mut self, toks: &[i32]) {
        self.history.extend_tokens(toks);
    }

    /// Number of indexed history tokens.
    #[inline]
    pub fn len(&self) -> usize {
        self.history.tokens.len()
    }

    /// True if no history tokens have been indexed yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.history.tokens.is_empty()
    }

    /// Update warm forward cursor and sticky lock-on state after verification completes.
    ///
    /// - When `from_lookup && matched_len > 0`, promotes the last proposed continuation (or
    ///   advances the active cursor), resets `cursor_age` to `0`, and increments `good_steps`.
    /// - When `from_lookup && matched_len == 0` (lookup miss), clears `good_steps` immediately
    ///   and ages the cursor by `1`, keeping it warm for re-lock across an edit hunk until
    ///   `cursor_age > MAX_CURSOR_AGE`.
    /// - When `!from_lookup`, clears `good_steps`, discards any unaccepted proposal candidate,
    ///   and ages the cursor by `matched_len.max(1)`, expiring it when `cursor_age > MAX_CURSOR_AGE`.
    pub fn record_accepted(&mut self, matched_len: usize, from_lookup: bool) {
        if from_lookup && matched_len > 0 {
            if let Some(cont_start) = self.last_proposal.take() {
                self.cursor_pos = Some(cont_start.saturating_add(matched_len));
                self.cursor_age = 0;
                self.good_steps = self.good_steps.saturating_add(1);
            } else if let Some(pos) = self.cursor_pos {
                self.cursor_pos = Some(pos.saturating_add(matched_len));
                self.cursor_age = 0;
                self.good_steps = self.good_steps.saturating_add(1);
            }
            return;
        }

        self.last_proposal = None;
        self.good_steps = 0;
        if self.cursor_pos.is_some() {
            let delta = if from_lookup { 1 } else { matched_len.max(1) };
            self.cursor_age = self.cursor_age.saturating_add(delta);
            if self.cursor_age > MAX_CURSOR_AGE {
                self.cursor_pos = None;
            }
        }
    }

    /// True when at least [`LOCK_GOOD_STEPS`] consecutive lookup steps succeeded and the cursor
    /// has not expired (`cursor_age <= MAX_CURSOR_AGE`).
    #[inline]
    pub fn is_cursor_locked(&self) -> bool {
        self.good_steps >= LOCK_GOOD_STEPS
            && self.cursor_pos.is_some()
            && self.cursor_age <= MAX_CURSOR_AGE
    }

    /// Probe history for the trailing context `history + cur_tok`.
    ///
    /// Requires `want_d >= 2` and at least 2 history continuation tokens past the matched trigram.
    /// When the match lies within `want_d` tokens of the end of history, continues LZ77-style
    /// through `cur_tok` and the draft's own emitted tokens up to `want_d`.
    /// Hash-chain traversal is strictly capped at [`MAX_CHAIN_HOPS`] for O(1) probe latency.
    pub fn propose(&mut self, cur_tok: i32, want_d: usize) -> Option<LookupProposal> {
        self.last_proposal = None;
        if want_d < 2 || self.history.tokens.len() < BURST_N - 1 {
            return None;
        }

        let cursor = if self.cursor_pos.is_some() && self.cursor_age <= MAX_CURSOR_AGE {
            self.cursor_pos
        } else {
            None
        };

        let hist = &self.history.tokens;
        let winner = self.history.probe(hist, cur_tok, cursor)?;
        let cont_start = winner.match_end + 1;
        let avail = hist.len() - cont_start;
        if avail < 2 {
            return None;
        }

        let direct = want_d.min(avail);
        let mut tokens = Vec::with_capacity(want_d);
        tokens.extend_from_slice(&hist[cont_start..cont_start + direct]);
        if tokens.len() < want_d {
            // LZ77 self-overlapping continuation over `[history[cont_start..], cur_tok, tokens...]`.
            let period = tokens.len() + 1;
            tokens.push(cur_tok);
            while tokens.len() < want_d {
                let next = tokens[tokens.len() - period];
                tokens.push(next);
            }
        }

        self.last_proposal = Some(cont_start);

        Some(LookupProposal {
            tokens,
            match_len: winner.match_len,
            from_cursor: winner.from_cursor,
            cursor_locked: winner.from_cursor && self.is_cursor_locked(),
        })
    }

    #[inline]
    fn reset_cursor(&mut self) {
        self.cursor_pos = None;
        self.cursor_age = 0;
        self.good_steps = 0;
        self.last_proposal = None;
    }
}

/// Source selected by [`fuse_lookup_and_model_draft`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    /// Keep the neural/MTP/block model's draft tokens.
    ModelOnly,
    /// Accept the lookup draft on a strong match within `want_d`.
    LookupStrong,
    /// Accept a medium (`3..=9`) lookup draft corroborated by the model drafter.
    LookupAgreed,
}

/// Output of [`fuse_lookup_and_model_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridDraftDecision {
    pub tokens: Vec<i32>,
    pub source: DraftSource,
}

/// Fuse a context-lookup proposal with the model drafter's tokens on a normal (`<= want_d`) round.
///
/// Anti-hijack rules:
/// - Strong match ([`LookupProposal::is_strong`]): accept lookup unconditionally.
/// - Medium match (`3..=9`, unlocked):
///   - `model_drafts.len() >= 2`: require exact agreement on the first [`MIN_AGREE_TOKENS`] tokens.
///   - `model_drafts.len() == 1`: require agreement on token 0 and `match_len >= 6`.
///   - `model_drafts.is_empty()`: require `match_len >= 6`.
///   Disagreement rejects the chance match and returns [`DraftSource::ModelOnly`].
pub fn fuse_lookup_and_model_draft(
    lookup: Option<&LookupProposal>,
    model_drafts: &[i32],
    want_d: usize,
) -> HybridDraftDecision {
    let model_only = || HybridDraftDecision {
        tokens: model_drafts[..model_drafts.len().min(want_d)].to_vec(),
        source: DraftSource::ModelOnly,
    };

    let Some(prop) = lookup else {
        return model_only();
    };
    if prop.tokens.is_empty() {
        return model_only();
    }

    if prop.is_strong() {
        let take = prop.tokens.len().min(want_d);
        return HybridDraftDecision {
            tokens: prop.tokens[..take].to_vec(),
            source: DraftSource::LookupStrong,
        };
    }

    if prop.match_len < BURST_N {
        return model_only();
    }

    let agreed = if model_drafts.len() >= MIN_AGREE_TOKENS {
        prop.tokens.len() >= MIN_AGREE_TOKENS
            && prop.tokens[0] == model_drafts[0]
            && prop.tokens[1] == model_drafts[1]
    } else if model_drafts.len() == 1 {
        prop.tokens[0] == model_drafts[0] && prop.match_len >= AGREE_FALLBACK_MATCH_LEN
    } else {
        prop.match_len >= AGREE_FALLBACK_MATCH_LEN
    };

    if agreed {
        let take = prop.tokens.len().min(want_d);
        HybridDraftDecision {
            tokens: prop.tokens[..take].to_vec(),
            source: DraftSource::LookupAgreed,
        }
    } else {
        model_only()
    }
}

/// Build lossless per-position draft distributions for a hybrid lookup decision at `T > 0`.
///
/// For [`DraftSource::LookupAgreed`], the branch decision was conditioned on the model drafter's
/// sampled prefix agreeing with the lookup; preserving `model_dists` for that agreed prefix
/// ensures the unconditional proposal law matches across both branches, while positions past
/// the agreed prefix (reached only after the prefix is accepted) and history-only strong/wide
/// lookups safely use exact delta distributions `[(tok, 1.0)]`.
pub fn build_hybrid_draft_dists(
    decision: &HybridDraftDecision,
    model_dists: &[Vec<(usize, f64)>],
) -> Vec<Vec<(usize, f64)>> {
    let keep_model = match decision.source {
        DraftSource::LookupAgreed => model_dists
            .len()
            .min(MIN_AGREE_TOKENS)
            .min(decision.tokens.len()),
        _ => 0,
    };
    let mut out = Vec::with_capacity(decision.tokens.len());
    for (i, &tok) in decision.tokens.iter().enumerate() {
        if i < keep_model {
            out.push(model_dists[i].clone());
        } else {
            out.push(vec![(tok as usize, 1.0f64)]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn exact_trigram_and_longest_most_recent_match() {
        let mut idx = FlatNgramIndex::new();
        // Earlier 3-gram [1, 2, 3] -> [10, 11, 12]
        idx.extend_tokens(&[900, 1, 2, 3, 10, 11, 12, 901]);
        // More recent 3-gram [1, 2, 3] -> [20, 21, 22]
        idx.extend_tokens(&[902, 1, 2, 3, 20, 21, 22, 903]);
        // Trailing context ending in [904, 1, 2] + cur_tok=3 -> only 3-gram matches; most recent wins.
        idx.extend_tokens(&[904, 1, 2]);
        let p = idx.propose(3, 3).expect("trigram hit");
        assert_eq!(p.tokens, vec![20, 21, 22]);
        assert_eq!(p.match_len, 3);
        assert!(!p.from_cursor);
        assert!(!p.cursor_locked);

        // Longer 6-gram span earlier in history beats shorter recent match.
        idx.clear();
        assert!(idx.is_empty());
        idx.extend_tokens(&[100, 101, 102, 1, 2, 3, 40, 41, 42, 999]);
        idx.extend_tokens(&[888, 777, 666, 1, 2, 3, 50, 51, 52, 998]);
        idx.extend_tokens(&[100, 101, 102, 1, 2]);
        let p = idx.propose(3, 3).expect("6-gram hit");
        assert_eq!(p.tokens, vec![40, 41, 42]);
        assert_eq!(p.match_len, 6);

        // Short continuation / want_d < 2 rejected.
        assert_eq!(idx.propose(3, 1), None);
        idx.clear();
        idx.extend_tokens(&[1, 2, 1, 2]);
        assert_eq!(idx.propose(1, 4), None);

        // Epoch wrap-around clears stale entries safely.
        idx.clear();
        idx.extend_tokens(&[1, 2, 3, 40, 41, 42]);
        idx.history.epoch = u32::MAX;
        idx.clear();
        assert_eq!(idx.history.epoch, 1);
        idx.extend_tokens(&[1, 2]);
        assert_eq!(idx.propose(3, 3), None);
    }

    #[test]
    fn lz77_history_extension_covers_periodic_sequences() {
        for period in [1usize, 2, 3, 4, 6, 8, 12] {
            let mut idx = FlatNgramIndex::new();
            let unit: Vec<i32> = (0..period).map(|i| 100 + i as i32).collect();
            let repeats = (40 / period).max(4);
            let mut stream = Vec::with_capacity(repeats * period);
            for _ in 0..repeats {
                stream.extend_from_slice(&unit);
            }
            let cur_pos = stream.len() - 1;
            idx.extend_tokens(&stream[..cur_pos]);
            let cur_tok = stream[cur_pos];
            let prop = idx.propose(cur_tok, 31).expect("periodic LZ77 hit");
            assert_eq!(
                prop.tokens.len(),
                31,
                "period {period} must extend to full 31 tokens"
            );
            let expected: Vec<i32> = (1..=31)
                .map(|k| unit[(cur_pos + k) % period])
                .collect();
            assert_eq!(
                prop.tokens, expected,
                "period {period} LZ77 continuation mismatch"
            );
            assert!(prop.qualifies_wide_burst(31));
        }
    }

    #[test]
    fn warm_forward_cursor_bonus_picks_forward_boilerplate() {
        let mut idx = FlatNgramIndex::new();
        idx.extend_tokens(&[10, 11, 12, 13, 14, 15, 700, 701, 1, 2, 3, 111, 112, 113]);
        for i in 0..600 {
            idx.push_token(10_000 + i);
        }
        idx.extend_tokens(&[50, 51, 52, 53, 54, 55, 56, 1, 2, 3, 222, 223, 224]);
        idx.extend_tokens(&[10, 11, 12, 13, 14]);
        let p0 = idx.propose(15, 3).expect("anchor hit");
        assert_eq!(p0.tokens, vec![700, 701, 1]);
        idx.record_accepted(2, true);

        idx.extend_tokens(&[15, 999, 50, 51, 52, 53, 54, 55, 56, 1, 2]);
        let p1 = idx.propose(3, 3).expect("cursor boilerplate hit");
        assert_eq!(p1.tokens, vec![111, 112, 113]);
        assert!(p1.from_cursor);
        assert_eq!(p1.match_len, 3);

        // A distant match longer than 3 + 16 = 19 (e.g., 22 tokens) overrides the cursor bonus.
        idx.clear();
        idx.extend_tokens(&[10, 11, 12, 13, 14, 15, 700, 701, 1, 2, 3, 111, 112, 113]);
        for i in 0..600 {
            idx.push_token(10_000 + i);
        }
        let long_prefix: Vec<i32> = (500..519).collect();
        idx.extend_tokens(&long_prefix);
        idx.extend_tokens(&[1, 2, 3, 222, 223, 224]);
        idx.extend_tokens(&[10, 11, 12, 13, 14]);
        idx.propose(15, 3).expect("anchor hit");
        idx.record_accepted(2, true);
        idx.extend_tokens(&[15, 999]);
        idx.extend_tokens(&long_prefix);
        idx.extend_tokens(&[1, 2]);
        let p2 = idx.propose(3, 3).expect("long distant match wins");
        assert_eq!(p2.tokens, vec![222, 223, 224]);
        assert!(!p2.from_cursor);
        assert_eq!(p2.match_len, 22);
    }

    #[test]
    fn warm_forward_cursor_survives_many_later_duplicate_trigrams() {
        let mut idx = FlatNgramIndex::new();
        idx.extend_tokens(&[10, 11, 12, 13, 14, 15, 1, 2, 3, 333, 334, 335]);
        for i in 0..600 {
            idx.push_token(20_000 + i);
        }
        for k in 0..30 {
            idx.extend_tokens(&[30_000 + k, 1, 2, 3, 444, 445, 446]);
        }
        idx.extend_tokens(&[10, 11, 12, 13, 14]);
        let p0 = idx.propose(15, 3).expect("anchor hit");
        assert_eq!(p0.tokens[0], 1);
        idx.record_accepted(1, true);

        idx.extend_tokens(&[15, 1, 2]);
        let p1 = idx.propose(3, 3).expect("cursor hit beyond chain cap");
        assert_eq!(p1.tokens, vec![333, 334, 335]);
        assert!(p1.from_cursor);
    }

    #[test]
    fn cursor_lock_on_and_reset_on_miss_and_age_expiry() {
        let mut idx = FlatNgramIndex::new();
        let seq: Vec<i32> = (100..160).collect();
        idx.extend_tokens(&seq);
        idx.extend_tokens(&[100, 101]);

        let mut cur = 102;
        for step in 0..LOCK_GOOD_STEPS {
            assert!(!idx.is_cursor_locked(), "should not lock before step 4");
            let p = idx.propose(cur, 4).expect("lock step hit");
            assert!(!p.cursor_locked);
            assert_eq!(p.tokens.len(), 4);
            let accepted = p.tokens.clone();
            idx.record_accepted(2, true);
            idx.push_token(cur);
            idx.push_token(accepted[0]);
            idx.push_token(accepted[1]);
            cur = accepted[2];
            if step + 1 == LOCK_GOOD_STEPS {
                assert!(idx.is_cursor_locked());
            }
        }

        let locked_prop = idx.propose(cur, 4).expect("locked hit");
        assert!(locked_prop.cursor_locked);
        assert!(locked_prop.from_cursor);

        // Lookup miss immediately unlocks good_steps while keeping cursor warm for re-lock.
        idx.record_accepted(0, true);
        assert!(!idx.is_cursor_locked());
        let relock = idx.propose(cur, 4).expect("cursor remains warm on single miss");
        assert!(relock.from_cursor);
        assert!(!relock.cursor_locked);

        // One miss aged cursor to 1; aging by MAX_CURSOR_AGE - 1 reaches exactly 512 (still warm).
        idx.record_accepted(MAX_CURSOR_AGE - 1, false);
        let edge_prop = idx.propose(cur, 4).expect("cursor still warm at age 512");
        assert!(edge_prop.from_cursor);

        // One more step (age 513 > 512): cursor expires!
        idx.record_accepted(1, false);
        let expired_prop = idx.propose(cur, 4).expect("history match still exists");
        assert!(!expired_prop.from_cursor);
        assert!(!expired_prop.cursor_locked);
    }

    #[test]
    fn locked_cursor_does_not_vouch_for_non_cursor_match() {
        let mut idx = FlatNgramIndex::new();
        // Put a distant unrelated 3-gram [777, 778, 779] followed by 40 tokens well past FWD_WIN.
        let seq: Vec<i32> = (100..160).collect();
        idx.extend_tokens(&seq);
        for i in 0..600 {
            idx.push_token(10_000 + i);
        }
        idx.extend_tokens(&[777, 778, 779]);
        for i in 0..40 {
            idx.push_token(20_000 + i);
        }

        // Lock cursor inside `seq`.
        idx.extend_tokens(&[100, 101]);
        let mut cur = 102;
        for _ in 0..LOCK_GOOD_STEPS {
            let p = idx.propose(cur, 4).expect("lock hit");
            let next_toks = p.tokens.clone();
            idx.record_accepted(2, true);
            idx.push_token(cur);
            idx.push_token(next_toks[0]);
            idx.push_token(next_toks[1]);
            cur = next_toks[2];
        }
        assert!(idx.is_cursor_locked());

        // Now jump to the distant unrelated 3-gram [777, 778] + 779 outside cursor_pos..+FWD_WIN.
        idx.extend_tokens(&[999_001, 777, 778]);
        let distant = idx.propose(779, 31).expect("distant 3-gram hit");
        assert!(!distant.from_cursor);
        assert!(
            !distant.cursor_locked,
            "locked cursor must NOT vouch for a non-cursor match"
        );
        assert!(!distant.is_strong());
        assert!(!distant.qualifies_wide_burst(31));
        let dec = fuse_lookup_and_model_draft(Some(&distant), &[1, 2, 3, 4], 4);
        assert_eq!(dec.source, DraftSource::ModelOnly);
    }

    #[test]
    fn clear_o1_and_64k_repetitive_probe_latency() {
        let mut idx = FlatNgramIndex::new();
        // Worst case 1: pure 3-token cycle -> all 21,844 occurrences collide in one bucket.
        let pure_cycle: Vec<i32> = (0..65_534).map(|i| [7, 13, 29][i % 3]).collect();
        idx.extend_tokens(&pure_cycle);
        let t_clear = Instant::now();
        idx.clear();
        let clear_us = t_clear.elapsed().as_secs_f64() * 1e6;
        assert!(clear_us < 1_000.0, "O(1) clear took {clear_us:.2} us");

        idx.extend_tokens(&pure_cycle);
        let probes = 1_000usize;
        let t0 = Instant::now();
        let mut hits = 0usize;
        for _ in 0..probes {
            if let Some(p) = idx.propose(29, 8) {
                assert_eq!(p.match_len, MAX_BACK_MATCH);
                assert_eq!(p.tokens, vec![7, 13, 29, 7, 13, 29, 7, 13]);
                hits += p.tokens.len();
            }
        }
        let pure_avg_us = t0.elapsed().as_secs_f64() * 1e6 / probes as f64;
        assert_eq!(hits, probes * 8);
        assert!(
            pure_avg_us < 50.0,
            "64K pure-cycle probe avg {pure_avg_us:.2} us >= 50 us"
        );

        // Worst case 2: 64K prompt where [7, 13, 29] repeats every 4 tokens with distinct prefix
        // so all MAX_CHAIN_HOPS = 16 entries must be traversed without early exit.
        idx.clear();
        let mut salted = Vec::with_capacity(65_539);
        for i in 0..16_384 {
            salted.extend_from_slice(&[100_000 + i, 7, 13, 29]);
        }
        salted.extend_from_slice(&[999_999, 7, 13]);
        idx.extend_tokens(&salted);

        let mut max_us = 0.0f64;
        let mut total_us = 0.0f64;
        for _ in 0..probes {
            let s = Instant::now();
            let p = idx.propose(29, 8);
            let dt = s.elapsed().as_secs_f64() * 1e6;
            assert_eq!(p.as_ref().map(|x| x.match_len), Some(3));
            total_us += dt;
            if dt > max_us {
                max_us = dt;
            }
        }
        let salted_avg_us = total_us / probes as f64;

        // Worst case 3: same 64K salted prompt WITH an active warm forward cursor covering 128
        // repeating trigrams, forcing both bounded forward scan and bounded hash-chain traversal.
        idx.cursor_pos = Some(10_000);
        idx.cursor_age = 0;
        let mut cursor_max_us = 0.0f64;
        let mut cursor_total_us = 0.0f64;
        for _ in 0..probes {
            let s = Instant::now();
            let p = idx.propose(29, 8);
            let dt = s.elapsed().as_secs_f64() * 1e6;
            assert!(p.as_ref().is_some_and(|x| x.from_cursor && x.match_len == 3));
            cursor_total_us += dt;
            if dt > cursor_max_us {
                cursor_max_us = dt;
            }
        }
        let cursor_avg_us = cursor_total_us / probes as f64;
        eprintln!(
            "ngram_index 64K bench: clear={clear_us:.3}us, pure_cycle_avg={pure_avg_us:.3}us, \
             salted_16hop_avg={salted_avg_us:.3}us, salted_16hop_max={max_us:.3}us, \
             cursor_16hop_avg={cursor_avg_us:.3}us, cursor_16hop_max={cursor_max_us:.3}us"
        );
        assert!(
            salted_avg_us < 50.0,
            "64K 16-hop probe avg {salted_avg_us:.2} us >= 50 us"
        );
        assert!(
            cursor_avg_us < 50.0,
            "64K cursor+16-hop probe avg {cursor_avg_us:.2} us >= 50 us"
        );
    }

    #[test]
    fn hybrid_fusion_anti_hijack_rules() {
        let model = vec![10, 20, 30, 40, 50];

        // 1. None -> ModelOnly
        let d = fuse_lookup_and_model_draft(None, &model, 4);
        assert_eq!(d.source, DraftSource::ModelOnly);
        assert_eq!(d.tokens, vec![10, 20, 30, 40]);

        // 2. Chance 3-gram disagree -> rejected to ModelOnly
        let chance = LookupProposal {
            tokens: vec![99, 88, 77, 66],
            match_len: 3,
            from_cursor: false,
            cursor_locked: false,
        };
        let d = fuse_lookup_and_model_draft(Some(&chance), &model, 4);
        assert_eq!(d.source, DraftSource::ModelOnly);
        assert_eq!(d.tokens, vec![10, 20, 30, 40]);

        // 3. 3-gram agreeing on only 1 token when model has >= 2 -> rejected
        let one_tok = LookupProposal {
            tokens: vec![10, 88, 77, 66],
            match_len: 5,
            from_cursor: false,
            cursor_locked: false,
        };
        let d = fuse_lookup_and_model_draft(Some(&one_tok), &model, 4);
        assert_eq!(d.source, DraftSource::ModelOnly);

        // 4. 3-gram agreeing on 2 tokens -> LookupAgreed
        let agreed = LookupProposal {
            tokens: vec![10, 20, 77, 66, 55, 44],
            match_len: 3,
            from_cursor: false,
            cursor_locked: false,
        };
        let d = fuse_lookup_and_model_draft(Some(&agreed), &model, 4);
        assert_eq!(d.source, DraftSource::LookupAgreed);
        assert_eq!(d.tokens, vec![10, 20, 77, 66]);

        // 5. >= 10-token strong match -> LookupStrong + qualifies_wide_burst
        let long_tokens: Vec<i32> = (100..135).collect();
        let strong = LookupProposal {
            tokens: long_tokens.clone(),
            match_len: 10,
            from_cursor: false,
            cursor_locked: false,
        };
        assert!(strong.qualifies_wide_burst(31));
        let d = fuse_lookup_and_model_draft(Some(&strong), &model, 4);
        assert_eq!(d.source, DraftSource::LookupStrong);
        assert_eq!(d.tokens, long_tokens[..4]);

        // 6. Locked cursor-window match even with 3-gram -> LookupStrong + qualifies_wide_burst
        let locked = LookupProposal {
            tokens: long_tokens.clone(),
            match_len: 3,
            from_cursor: true,
            cursor_locked: true,
        };
        assert!(locked.qualifies_wide_burst(31));
        let d = fuse_lookup_and_model_draft(Some(&locked), &model, 4);
        assert_eq!(d.source, DraftSource::LookupStrong);
        assert_eq!(d.tokens, long_tokens[..4]);

        // 7. Empty model_drafts fallback requires >= 6-gram match
        let short_empty = LookupProposal {
            tokens: vec![1, 2, 3, 4],
            match_len: 5,
            from_cursor: false,
            cursor_locked: false,
        };
        assert_eq!(
            fuse_lookup_and_model_draft(Some(&short_empty), &[], 4).source,
            DraftSource::ModelOnly
        );
        let six_empty = LookupProposal {
            tokens: vec![1, 2, 3, 4],
            match_len: 6,
            from_cursor: false,
            cursor_locked: false,
        };
        let d = fuse_lookup_and_model_draft(Some(&six_empty), &[], 4);
        assert_eq!(d.source, DraftSource::LookupAgreed);
        assert_eq!(d.tokens, vec![1, 2, 3, 4]);

        // 8. Single model draft requires token 0 agreement AND match_len >= 6
        let one_agree_short = LookupProposal {
            tokens: vec![10, 2, 3, 4],
            match_len: 5,
            from_cursor: false,
            cursor_locked: false,
        };
        assert_eq!(
            fuse_lookup_and_model_draft(Some(&one_agree_short), &[10], 4).source,
            DraftSource::ModelOnly
        );
        let one_agree_six = LookupProposal {
            tokens: vec![10, 2, 3, 4],
            match_len: 6,
            from_cursor: false,
            cursor_locked: false,
        };
        assert_eq!(
            fuse_lookup_and_model_draft(Some(&one_agree_six), &[10], 4).source,
            DraftSource::LookupAgreed
        );
    }

    #[test]
    fn build_hybrid_draft_dists_preserves_agreed_model_prefix_and_standalone_gate() {
        let model_dists = vec![
            vec![(10, 0.7), (11, 0.3)],
            vec![(20, 0.6), (21, 0.4)],
            vec![(30, 0.9), (31, 0.1)],
        ];
        // LookupAgreed MUST preserve model_dists[..MIN_AGREE_TOKENS] for S1 lossless T > 0.
        let agreed = HybridDraftDecision {
            tokens: vec![10, 20, 77, 88],
            source: DraftSource::LookupAgreed,
        };
        let built = build_hybrid_draft_dists(&agreed, &model_dists);
        assert_eq!(built.len(), 4);
        assert_eq!(built[0], model_dists[0]);
        assert_eq!(built[1], model_dists[1]);
        assert_eq!(built[2], vec![(77, 1.0)]);
        assert_eq!(built[3], vec![(88, 1.0)]);

        // LookupStrong is history-only -> exact delta distributions everywhere.
        let strong = HybridDraftDecision {
            tokens: vec![10, 20, 77],
            source: DraftSource::LookupStrong,
        };
        let built_strong = build_hybrid_draft_dists(&strong, &model_dists);
        assert_eq!(
            built_strong,
            vec![vec![(10, 1.0)], vec![(20, 1.0)], vec![(77, 1.0)]]
        );

        // ModelOnly -> exact delta fallback when passed directly (callers normally keep model_dists).
        let model_only = HybridDraftDecision {
            tokens: vec![10, 20],
            source: DraftSource::ModelOnly,
        };
        assert_eq!(
            build_hybrid_draft_dists(&model_only, &model_dists),
            vec![vec![(10, 1.0)], vec![(20, 1.0)]]
        );

        // LookupAgreed with shorter model_dists (e.g., 1 token on 6-gram fallback) clamps cleanly.
        let short_agreed = HybridDraftDecision {
            tokens: vec![10, 77, 88],
            source: DraftSource::LookupAgreed,
        };
        let built_short = build_hybrid_draft_dists(&short_agreed, &model_dists[..1]);
        assert_eq!(built_short[0], model_dists[0]);
        assert_eq!(built_short[1], vec![(77, 1.0)]);
        assert_eq!(built_short[2], vec![(88, 1.0)]);

        // Standalone gate matches legacy >= 6-gram threshold plus locked cursor matches.
        let five = LookupProposal {
            tokens: vec![1, 2, 3],
            match_len: 5,
            from_cursor: false,
            cursor_locked: false,
        };
        let six = LookupProposal {
            tokens: vec![1, 2, 3],
            match_len: 6,
            from_cursor: false,
            cursor_locked: false,
        };
        let locked = LookupProposal {
            tokens: vec![1, 2, 3],
            match_len: 3,
            from_cursor: true,
            cursor_locked: true,
        };
        assert!(!five.is_standalone_accepted());
        assert!(six.is_standalone_accepted());
        assert!(locked.is_standalone_accepted());
    }
}
