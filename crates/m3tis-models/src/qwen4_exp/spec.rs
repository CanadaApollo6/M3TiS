//! Greedy speculative decode with the MTP head (eager reference version).
//!
//! Each round verifies the pending token plus up to k MTP drafts as one multi-row trunk
//! forward, keeps the drafts that match the trunk's greedy picks plus one bonus token, and
//! catches the MTP block up on the accepted rows, which also drafts the next round.
//! A rejected draft leaves stale rows past the accepted position: attention KV and the
//! index's raw keys are indexed by position and rewritten later, and a pooled index block is
//! rebuilt from raw keys once its fourth row lands. The GDN conv and recurrent states, the
//! PLE conv and the n-gram history roll forward with every row, so a partial accept restores
//! them from a snapshot taken before the verify and runs the accepted rows again.
use super::*;

/// Drafts per round when `M3TIS_QWEN4_MTP_K` is unset.
const DEFAULT_K: usize = 2;
const MAX_K: usize = 7;

fn env_mtp_k() -> Option<usize> {
    std::env::var("M3TIS_QWEN4_MTP_K").ok().and_then(|v| v.parse().ok())
}

pub(super) fn drafts_per_round() -> usize {
    env_mtp_k().unwrap_or(DEFAULT_K).clamp(1, MAX_K)
}

/// Adaptive MTP off-switch (`M3TIS_QWEN4_MTP_ADAPTIVE=0` keeps drafting unconditionally).
fn mtp_adaptive() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_MTP_ADAPTIVE").map_or(true, |v| v != "0"))
}

/// Rolling acceptance controller for MTP speculative decode.
///
/// Tracks an EMA of excess tokens per MTP round (`gained - scaled_threshold`) so speculative
/// drafting pauses for `PAUSE_TOKENS` serial `DecodeGraph` steps when acceptance drops below
/// break-even (without mixing thresholds across variable-length `tau`-truncated rounds) and
/// resumes cleanly on positive-margin re-probes.
#[derive(Clone, Copy, Debug)]
struct AdaptiveMtp {
    enabled: bool,
    ema_margin: f64,
    rounds: usize,
    pause_remaining: usize,
}

impl AdaptiveMtp {
    const MIN_ROUNDS: usize = 5;
    const PAUSE_EMA_DENSE: f64 = 1.45;
    const PAUSE_EMA_SPARSE: f64 = 1.85;
    const PAUSE_TOKENS: usize = 16;

    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ema_margin: 0.75,
            rounds: 0,
            pause_remaining: 0,
        }
    }

    fn is_paused(&self) -> bool {
        self.enabled && self.pause_remaining > 0
    }

    fn tick_serial_step(&mut self) {
        self.pause_remaining = self.pause_remaining.saturating_sub(1);
    }

    fn scaled_threshold(base_threshold: f64, drafted: usize, max_k: usize) -> f64 {
        if max_k == 0 || drafted >= max_k {
            base_threshold
        } else {
            1.0 + (base_threshold - 1.0) * (drafted as f64 / max_k as f64)
        }
    }

    fn observe_round(&mut self, accepted: usize, drafted: usize, max_k: usize, sparse: bool) {
        if !self.enabled {
            return;
        }
        let gained = (1 + accepted) as f64;
        let base_threshold = if sparse {
            Self::PAUSE_EMA_SPARSE
        } else {
            Self::PAUSE_EMA_DENSE
        };
        let threshold = Self::scaled_threshold(base_threshold, drafted, max_k);
        let margin = gained - threshold;
        self.rounds += 1;
        self.ema_margin = 0.70 * self.ema_margin + 0.30 * margin;
        if self.rounds >= Self::MIN_ROUNDS && self.ema_margin < 0.0 {
            self.pause_remaining = Self::PAUSE_TOKENS;
            // Reset slightly above 0.0 so a single positive-margin re-probe stays active
            // regardless of the previous round's draft length.
            self.ema_margin = 0.15;
        }
    }
}

/// 53-bit uniform draw in `[0, 1)` matching scalar `qwen35_moe::sample_next_token`.
fn next_rand_f64(rng: &mut u64) -> f64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    ((*rng >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Filtered softmax distribution (`temperature` + `top_p`) built from the exact same
/// `top_p_candidates` helper as scalar `sample_next_token`, so scalar decode, adaptive pause
/// fallback, draft `q`, and target `p` always share one identical target distribution in `f64`.
fn filtered_softmax(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f64> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let mut probs = vec![0.0f64; n];
    let (cands, cum) = crate::qwen35_moe::top_p_candidates(logits, temperature, top_p);
    if cands.is_empty() || cum <= 0.0 {
        probs[argmax_host(logits) as usize] = 1.0;
        return probs;
    }
    let inv_cum = 1.0 / cum;
    for (idx, p) in cands {
        probs[idx] = (p as f64) * inv_cum;
    }
    probs
}

fn sample_from_probs_with_u(probs: &[f64], u01: f64) -> i32 {
    let mut total = 0.0f64;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            total += p;
            last_nonzero = i;
        }
    }
    if total <= 0.0 {
        return 0;
    }
    let target = u01.clamp(0.0, 1.0) * total;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            acc += p;
            if target < acc {
                return i as i32;
            }
        }
    }
    last_nonzero as i32
}

fn sample_from_probs(probs: &[f64], rng: &mut u64) -> i32 {
    sample_from_probs_with_u(probs, next_rand_f64(rng))
}

/// Exact speculative rejection step (Leviathan / Chen): returns `(accepted, bonus_token)`.
fn speculative_reject_sample(
    drafts: &[i32],
    draft_probs: &[Vec<f64>],
    target_logits_flat: &[f32],
    vocab: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut u64,
) -> (usize, i32) {
    let drafted = drafts.len();
    for j in 0..drafted {
        let p = filtered_softmax(&target_logits_flat[j * vocab..(j + 1) * vocab], temperature, top_p);
        let q = &draft_probs[j];
        let tok = drafts[j] as usize;
        let pt = p.get(tok).copied().unwrap_or(0.0);
        let qt = q.get(tok).copied().unwrap_or(0.0);
        let accept = if qt <= 0.0 {
            false
        } else if pt >= qt {
            true
        } else {
            next_rand_f64(rng) * qt < pt
        };
        if !accept {
            let mut residual = vec![0.0f64; vocab];
            let mut rsum = 0.0f64;
            for i in 0..vocab {
                let d = (p[i] - q[i]).max(0.0);
                residual[i] = d;
                rsum += d;
            }
            let bonus = if rsum > 0.0 {
                sample_from_probs(&residual, rng)
            } else {
                sample_from_probs(&p, rng)
            };
            return (j, bonus);
        }
    }
    let p_last = filtered_softmax(
        &target_logits_flat[drafted * vocab..(drafted + 1) * vocab],
        temperature,
        top_p,
    );
    (drafted, sample_from_probs(&p_last, rng))
}

/// Exact speculative rejection step (Leviathan / Chen) for sparse top-K draft distributions
/// (`DFlashGenDrafter`), where `q` is given as normalized `(token_id, prob)` pairs in `f64`.
fn speculative_reject_sample_sparse(
    drafts: &[i32],
    draft_dists: &[Vec<(usize, f64)>],
    target_logits_flat: &[f32],
    vocab: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut u64,
) -> (usize, i32) {
    let drafted = drafts.len();
    for j in 0..drafted {
        let p = filtered_softmax(
            &target_logits_flat[j * vocab..(j + 1) * vocab],
            temperature,
            top_p,
        );
        let q_raw = &draft_dists[j];
        let q_sum: f64 = q_raw.iter().map(|&(_, v)| v.max(0.0)).sum();
        let inv_q = if q_sum > 0.0 { 1.0 / q_sum } else { 0.0 };
        let tok = drafts[j] as usize;
        let pt = p.get(tok).copied().unwrap_or(0.0);
        let qt = q_raw
            .iter()
            .filter(|&&(id, _)| id == tok)
            .map(|&(_, v)| v.max(0.0) * inv_q)
            .sum::<f64>();
        let accept = if qt <= 0.0 {
            false
        } else if pt >= qt {
            true
        } else {
            next_rand_f64(rng) * qt < pt
        };
        if !accept {
            let mut residual = p.clone();
            for &(id, qv) in q_raw {
                if id < vocab {
                    residual[id] -= qv.max(0.0) * inv_q;
                }
            }
            let mut rsum = 0.0f64;
            for r in &mut residual {
                if *r > 0.0 {
                    rsum += *r;
                } else {
                    *r = 0.0;
                }
            }
            let bonus = if rsum > 0.0 {
                sample_from_probs(&residual, rng)
            } else {
                sample_from_probs(&p, rng)
            };
            return (j, bonus);
        }
    }
    let p_last = filtered_softmax(
        &target_logits_flat[drafted * vocab..(drafted + 1) * vocab],
        temperature,
        top_p,
    );
    (drafted, sample_from_probs(&p_last, rng))
}

fn env_dflash_k() -> Option<usize> {
    std::env::var("M3TIS_QWEN4_DFLASH_K").ok().and_then(|v| v.parse().ok())
}

fn env_dflash_conf() -> Option<f64> {
    std::env::var("M3TIS_QWEN4_DFLASH_CONF")
        .ok()
        .and_then(|v| v.parse().ok())
}

/// `M3TIS_QWEN4_VERIFY_ROWS=n` (n > 0): teacher_forced runs its decode positions as eager
/// n-row verify forwards instead of decode graph steps, so the KL tool can gate that path.
pub(super) fn verify_rows() -> usize {
    std::env::var("M3TIS_QWEN4_VERIFY_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// `M3TIS_QWEN4_VERIFY_FRESH=1`: after each verify chunk, restore the state and advance it
/// with one-row forwards (bit-identical to decode), so every chunk starts on the decode
/// trajectory and the KL measures one verify step rather than accumulated state.
fn verify_fresh() -> bool {
    std::env::var("M3TIS_QWEN4_VERIFY_FRESH").is_ok_and(|v| v == "1")
}

/// The recurrent state a verify forward advances past the accepted rows.
/// Under HybridSpec read-only GDN verification, `gdn` stays unallocated (`None`),
/// saving ~115 MiB VRAM and ~230 MiB/round DtoD while `ple` (~96 KiB) covers partial rollback.
pub(super) struct Snapshot {
    gdn: Option<Vec<Option<(DeviceBuf, DeviceBuf)>>>,
    ple: DeviceBuf,
    history: [i32; 2],
    position: usize,
}

impl Snapshot {
    /// Allocates only the tiny PLE conv buffer upfront; GDN buffers (~115 MiB) are allocated
    /// lazily on first full `save()` (eager verify or `M3TIS_HYBRIDSPEC=0`).
    pub(super) fn new(d: &Device, st: &Qwen4ExpState) -> Result<Self> {
        Ok(Self { gdn: None, ple: d.ctx.alloc_device(st.ple_conv.len())?, history: st.history, position: st.position })
    }

    fn ensure_gdn(&mut self, d: &Device, st: &Qwen4ExpState) -> Result<()> {
        if self.gdn.is_none() {
            let gdn = st.mixers.iter().map(|m| match m {
                MixerState::Gdn { conv, recurrent } =>
                    Ok(Some((d.ctx.alloc_device(conv.len())?, d.ctx.alloc_device(recurrent.len())?))),
                MixerState::Attn { .. } | MixerState::ArkGdn { .. } => Ok(None),
            }).collect::<Result<Vec<_>>>()?;
            self.gdn = Some(gdn);
        }
        Ok(())
    }

    fn copy(d: &Device, st: &Qwen4ExpState, snap: &Snapshot, save: bool, include_gdn: bool) -> Result<()> {
        let pair = |live: &DeviceBuf, saved: &DeviceBuf| if save {
            d.s.dtod_async(saved.ptr(), live.ptr(), live.len())
        } else {
            d.s.dtod_async(live.ptr(), saved.ptr(), live.len())
        };
        if include_gdn {
            if let Some(ref gdn) = snap.gdn {
                for (m, saved) in st.mixers.iter().zip(gdn) {
                    if let (MixerState::Gdn { conv, recurrent }, Some((c, r))) = (m, saved) {
                        pair(conv, c)?;
                        pair(recurrent, r)?;
                    }
                }
            }
        }
        pair(&st.ple_conv, &snap.ple)?;
        Ok(())
    }

    pub(super) fn save(&mut self, d: &Device, st: &Qwen4ExpState) -> Result<()> {
        self.ensure_gdn(d, st)?;
        Self::copy(d, st, self, true, true)?;
        self.history = st.history;
        self.position = st.position;
        Ok(())
    }

    fn save_ple_only(&mut self, d: &Device, st: &Qwen4ExpState) -> Result<()> {
        Self::copy(d, st, self, true, false)?;
        self.history = st.history;
        self.position = st.position;
        Ok(())
    }

    fn restore(&self, d: &Device, st: &mut Qwen4ExpState) -> Result<()> {
        Self::copy(d, st, self, false, true)?;
        st.history = self.history;
        st.position = self.position;
        Ok(())
    }

    fn restore_ple_only(&self, d: &Device, st: &mut Qwen4ExpState) -> Result<()> {
        Self::copy(d, st, self, false, false)?;
        st.history = self.history;
        st.position = self.position;
        Ok(())
    }
}

/// `M3TIS_QWEN4_VERIFY_EXACT=0` runs verify forwards through the batched multi-row
/// hyper-connection sites instead of per-row INT8 sites (for comparison).
fn exact_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_VERIFY_EXACT").map_or(true, |v| v != "0"))
}

/// With decode graphs on, verify rows replay the decode graph (one row) or a verify graph.
/// Verify graphs run only the exact per-row sites and the flash decode attention, so
/// `M3TIS_QWEN4_VERIFY_EXACT=0` or `M3TIS_QWEN4_FLASH=0` falls back to eager verify forwards
/// with a warning, as `M3TIS_QWEN4_VERIFY_GRAPH=0` does silently.
fn verify_graph() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("M3TIS_QWEN4_VERIFY_GRAPH").map_or(true, |v| v != "0");
        let able = exact_verify() && flash_decode();
        if asked && !able {
            eprintln!("[qwen4 mtp] M3TIS_QWEN4_VERIFY_EXACT=0 or M3TIS_QWEN4_FLASH=0: verify rows run as \
                       eager forwards (verify graphs need the exact sites and flash attention)");
        }
        asked && able
    })
}

/// The residual stacks of verify rows: a graph's fixed output buffer (valid until that graph
/// runs again) or an eager forward's own buffer.
pub(super) enum Stacks {
    Graph(CuDevicePtr),
    Eager(DeviceBuf),
}

impl Stacks {
    pub(super) fn ptr(&self) -> CuDevicePtr {
        match self {
            Stacks::Graph(ptr) => *ptr,
            Stacks::Eager(x) => x.ptr(),
        }
    }
}

pub(super) enum Taps {
    Graph(CuDevicePtr),
    Eager(DeviceBuf),
}

impl Qwen4ExpModel {
    /// `forward` for verify rows: INT8 hyper-connection sites run the one-row kernels per row
    /// (see `Device::exact_rows`), so every row matches a one-row decode forward bit for bit.
    pub(super) fn verify(&mut self, st: &mut Qwen4ExpState, tokens: &[i32]) -> Result<DeviceBuf> {
        self.dev.exact_rows.set(exact_verify());
        self.dev.ark_verify_mode.set(tokens.len() >= 2);
        let x = self.forward_inner(st, tokens, &[], None, false, |_, _| {});
        self.dev.ark_verify_mode.set(false);
        self.dev.exact_rows.set(false);
        x
    }

    pub(super) fn verify_with_taps(
        &mut self,
        st: &mut Qwen4ExpState,
        tokens: &[i32],
    ) -> Result<(DeviceBuf, DeviceBuf)> {
        let capture = self
            .dflash_taps
            .as_ref()
            .ok_or("verify_with_taps called without DFlash target layers")?;
        let taps = self
            .dev
            .ctx
            .alloc_device(tokens.len() * capture.layers.len() * self.dev.dims.d * 2)?;
        *self.dev.tap_capture.borrow_mut() = Some(TapCapture::new(
            taps.ptr(),
            capture,
            self.layers.len(),
        ));
        let res = self.verify(st, tokens);
        *self.dev.tap_capture.borrow_mut() = None;
        Ok((res?, taps))
    }

    /// Logits of one row of a verify forward. The final site mixes it alone, through the same
    /// one-row kernels as decode, so this step matches decode bit for bit.
    pub(super) fn row_scores(&self, x: CuDevicePtr, row: usize) -> Result<Temporary> {
        let d = &self.dev;
        let hd = d.dims.hd;
        let one = d.temp(hd * 4)?;
        d.s.dtod_async(one.ptr(), x + (row * hd * 4) as CuDevicePtr, hd * 4)?;
        let (mixed, _) = d.mix(&one, &self.final_site, 1)?;
        self.device_logits_row(&mixed, 0)
    }

    /// Batched logits for `rows` verify rows (`1..=MAX_VERIFY_GRAPH_ROWS`): runs exact per-row
    /// final HC mix and reads `lm_head` ONCE for all `rows` rows simultaneously.
    pub(super) fn verify_scores_batch(&self, x: CuDevicePtr, rows: usize) -> Result<Temporary> {
        let d = &self.dev;
        let hd = d.dims.hd;
        let buf = d.temp(rows * hd * 4)?;
        d.s.dtod_async(buf.ptr(), x, rows * hd * 4)?;
        let prev = d.exact_rows.replace(exact_verify());
        let mixed = d.mix(&buf, &self.final_site, rows);
        d.exact_rows.set(prev);
        let (mixed, _) = mixed?;
        d.exl(mixed.ptr(), InputDType::F32, &self.head, rows, InputDType::F32)
    }

    /// Batched greedy winners for `rows` verify rows: one `lm_head` read + one batched GPU argmax.
    pub(super) fn verify_greedy_picks(&self, x: CuDevicePtr, rows: usize) -> Result<Vec<i32>> {
        let scores = self.verify_scores_batch(x, rows)?;
        self.greedy_batch(&scores, rows)
    }

    /// Batched DICE Gumbel-Max winners for `rows` verify rows (`temp > 0`): one `lm_head` read
    /// + one batched GPU DICE sample (zero full-vocab logit DtoH!).
    pub(super) fn verify_dice_picks(
        &self,
        x: CuDevicePtr,
        rows: usize,
        pos_base: u64,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<Vec<i32>> {
        let scores = self.verify_scores_batch(x, rows)?;
        self.dice_pick_batch(&scores, rows, pos_base, dcfg)
    }

    /// Catch the MTP block up on `tokens.len()` rows starting at `pos` (`stacks` are the
    /// trunk stacks of those rows; `tokens` the tokens after them), then chain `k - 1` more
    /// drafts from its own output using pre-allocated zero-alloc buffers.
    fn mtp_drafts(
        &mut self,
        stacks: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        k: usize,
        tau: f32,
    ) -> Result<Vec<i32>> {
        let hd = self.dev.dims.hd;
        if tokens.len() > self.mtp_room(pos) {
            return Ok(Vec::new());
        }
        let mut drafts = Vec::with_capacity(k);
        let mut cum_p = 1.0f32;
        let (mut cur_ptr, mut cur_r) = if tokens.len() <= MAX_VERIFY_GRAPH_ROWS {
            let (ptr, draft, p_max) = self.mtp_forward_fast_greedy_prob(stacks, tokens, pos, true)?;
            drafts.push(draft);
            let (_, cont) = crate::mtp_tau_step(0, &mut cum_p, p_max, tau);
            if !cont {
                return Ok(drafts);
            }
            (ptr, tokens.len())
        } else {
            let mut done = 0;
            let mut last = None;
            let mut first_p = 1.0f32;
            while done < tokens.len() {
                let r = (tokens.len() - done).min(CHUNK);
                let end = done + r == tokens.len();
                let (x, pair) = self.mtp_forward_with_prob(
                    stacks + (done * hd * 4) as u64,
                    &tokens[done..done + r],
                    pos + done,
                    end,
                    true,
                )?;
                last = Some((x, r));
                if end {
                    let (draft, p_max) = pair.expect("MTP draft");
                    drafts.push(draft);
                    first_p = p_max;
                }
                done += r;
            }
            let (x, r) = last.ok_or("empty MTP catch-up")?;
            let (_, cont) = crate::mtp_tau_step(0, &mut cum_p, first_p, tau);
            let mut at = pos + tokens.len();
            if cont && drafts.len() < k && self.mtp_room(at) > 0 {
                let previous = *drafts.last().unwrap();
                let (ptr, draft, p_max) =
                    self.mtp_forward_fast_greedy_prob(x.at((r - 1) * hd * 4), &[previous], at, false)?;
                let (keep, cont) = crate::mtp_tau_step(drafts.len(), &mut cum_p, p_max, tau);
                if keep {
                    drafts.push(draft);
                }
                if !cont {
                    return Ok(drafts);
                }
                at += 1;
                return self.mtp_chain_greedy(ptr, drafts, at, k, cum_p, tau);
            }
            return Ok(drafts);
        };
        let mut at = pos + tokens.len();
        while drafts.len() < k && self.mtp_room(at) > 0 {
            let previous = *drafts.last().unwrap();
            let (next_ptr, draft, p_max) = self.mtp_forward_fast_greedy_prob(
                cur_ptr + ((cur_r - 1) * hd * 4) as CuDevicePtr,
                &[previous],
                at,
                false,
            )?;
            let (keep, cont) = crate::mtp_tau_step(drafts.len(), &mut cum_p, p_max, tau);
            if keep {
                drafts.push(draft);
            }
            if !cont {
                break;
            }
            cur_ptr = next_ptr;
            cur_r = 1;
            at += 1;
        }
        Ok(drafts)
    }

    fn mtp_chain_greedy(
        &mut self,
        mut cur_ptr: CuDevicePtr,
        mut drafts: Vec<i32>,
        mut at: usize,
        k: usize,
        mut cum_p: f32,
        tau: f32,
    ) -> Result<Vec<i32>> {
        while drafts.len() < k && self.mtp_room(at) > 0 {
            let prev = *drafts.last().unwrap();
            let (next_ptr, draft, p_max) =
                self.mtp_forward_fast_greedy_prob(cur_ptr, &[prev], at, false)?;
            let (keep, cont) = crate::mtp_tau_step(drafts.len(), &mut cum_p, p_max, tau);
            if keep {
                drafts.push(draft);
            }
            if !cont {
                break;
            }
            cur_ptr = next_ptr;
            at += 1;
        }
        Ok(drafts)
    }

    /// Stochastic MTP drafting (`temperature > 0`): returns `(draft_tokens, draft_probs)` for
    /// exact speculative rejection sampling. When `tau > 0.0`, stops on cumulative raw-logit
    /// distribution `p_max` (never on the sampled token's probability!).
    #[allow(clippy::too_many_arguments)]
    fn mtp_drafts_stochastic(
        &mut self,
        stacks: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        k: usize,
        temperature: f32,
        top_p: f32,
        tau: f32,
        rng: &mut u64,
    ) -> Result<(Vec<i32>, Vec<Vec<f64>>)> {
        let hd = self.dev.dims.hd;
        if tokens.len() > self.mtp_room(pos) || tokens.len() > MAX_VERIFY_GRAPH_ROWS {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut drafts = Vec::with_capacity(k);
        let mut probs = Vec::with_capacity(k);
        let mut cum_p = 1.0f32;
        let (mut cur_ptr, _, logits) = self.mtp_forward_fast(stacks, tokens, pos, false, true, true)?;
        let raw0 = logits.expect("MTP draft logits");
        let p0 = if tau > 0.0 {
            crate::raw_logits_p_max(&raw0)
        } else {
            1.0
        };
        let q0 = filtered_softmax(&raw0, temperature, top_p);
        let d0 = sample_from_probs(&q0, rng);
        drafts.push(d0);
        probs.push(q0);
        let (_, cont) = crate::mtp_tau_step(0, &mut cum_p, p0, tau);
        if !cont {
            return Ok((drafts, probs));
        }
        let mut cur_r = tokens.len();
        let mut at = pos + tokens.len();
        while drafts.len() < k && self.mtp_room(at) > 0 {
            let prev = *drafts.last().unwrap();
            let (next_ptr, _, logits) = self.mtp_forward_fast(
                cur_ptr + ((cur_r - 1) * hd * 4) as CuDevicePtr,
                &[prev],
                at,
                false,
                true,
                false,
            )?;
            let raw = logits.expect("MTP draft logits");
            let pj = if tau > 0.0 {
                crate::raw_logits_p_max(&raw)
            } else {
                1.0
            };
            let (keep, cont) = crate::mtp_tau_step(drafts.len(), &mut cum_p, pj, tau);
            if keep {
                let q = filtered_softmax(&raw, temperature, top_p);
                let dj = sample_from_probs(&q, rng);
                drafts.push(dj);
                probs.push(q);
            }
            if !cont {
                break;
            }
            cur_ptr = next_ptr;
            cur_r = 1;
            at += 1;
        }
        Ok((drafts, probs))
    }

    /// GPU-native DICE synchronized Gumbel-Max MTP drafting (`temperature > 0`, 4-byte D2H/step).
    /// Draft `j` predicts the token at `draw_pos = pos + tokens.len() + 1 + j`.
    /// When `tau > 0.0`, stops on cumulative raw-logit `p_max` (never the sampled token's draw!).
    fn mtp_drafts_dice(
        &mut self,
        stacks: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        k: usize,
        dcfg: crate::dice::DiceConfig,
        tau: f32,
    ) -> Result<Vec<i32>> {
        let hd = self.dev.dims.hd;
        if tokens.is_empty() || tokens.len() > self.mtp_room(pos) {
            return Ok(Vec::new());
        }
        let want_pmax = tau > 0.0;
        let mut drafts = Vec::with_capacity(k);
        let mut cum_p = 1.0f32;
        let draw_pos0 = (pos + tokens.len() + 1) as u64;
        let (mut cur_ptr, mut cur_r, p0) = if tokens.len() <= MAX_VERIFY_GRAPH_ROWS {
            let (ptr, d0, p0) =
                self.mtp_forward_fast_dice(stacks, tokens, pos, draw_pos0, dcfg, want_pmax, true)?;
            drafts.push(d0);
            (ptr, tokens.len(), p0)
        } else {
            let catch = tokens.len();
            let mut done = 0usize;
            while done < catch - 1 {
                let r = (catch - 1 - done).min(CHUNK);
                self.mtp_forward(
                    stacks + (done * hd * 4) as CuDevicePtr,
                    &tokens[done..done + r],
                    pos + done,
                    false,
                    true,
                )?;
                done += r;
            }
            let (ptr, d0, p0) = self.mtp_forward_fast_dice(
                stacks + ((catch - 1) * hd * 4) as CuDevicePtr,
                &tokens[catch - 1..],
                pos + catch - 1,
                draw_pos0,
                dcfg,
                want_pmax,
                true,
            )?;
            drafts.push(d0);
            (ptr, 1, p0)
        };
        let (_, cont) = crate::mtp_tau_step(0, &mut cum_p, p0, tau);
        if !cont {
            return Ok(drafts);
        }
        let mut at = pos + tokens.len();
        while drafts.len() < k && self.mtp_room(at) > 0 {
            let prev = *drafts.last().unwrap();
            let draw_pos = (at + 2) as u64;
            let (next_ptr, dj, pj) = self.mtp_forward_fast_dice(
                cur_ptr + ((cur_r - 1) * hd * 4) as CuDevicePtr,
                &[prev],
                at,
                draw_pos,
                dcfg,
                want_pmax,
                false,
            )?;
            let (keep, cont) = crate::mtp_tau_step(drafts.len(), &mut cum_p, pj, tau);
            if keep {
                drafts.push(dj);
            }
            if !cont {
                break;
            }
            cur_ptr = next_ptr;
            cur_r = 1;
            at += 1;
        }
        Ok(drafts)
    }
}

impl Qwen4ExpEngine {
    /// Advance the state by verify rows (see `verify_graph`). Call `check_decode` after
    /// reading anything computed from the stacks.
    pub(super) fn verify_rows(&mut self, tokens: &[i32]) -> Result<Stacks> {
        if self.is_ark_gdn() {
            let max_v = self.model.dev.max_verify_rows();
            if tokens.len() > max_v {
                return Err(format!(
                    "Ark-GDN verify width {} exceeds adapter limit {max_v}",
                    tokens.len()
                )
                .into());
            }
            // Reserve headroom for the full verify width BEFORE obtaining the graph output stack so
            // `commit_verified` never grows a pool and drops `VerifyGraph::x` while callers still hold `x.ptr()`.
            self.ensure_ark_pool_headroom(tokens.len())?;
        }
        self.ensure_graphs_fresh()?;
        match &mut self.graphs {
            Some(graphs) if verify_graph() && tokens.len() <= MAX_VERIFY_GRAPH_ROWS => {
                let ptr = graphs.rows(&mut self.model, &mut self.state, tokens)?;
                if self.model.dev.is_ark_gdn() && tokens.len() == 1 {
                    self.state.ark_pool_safe_steps = self.state.ark_pool_safe_steps.saturating_sub(1);
                }
                Ok(Stacks::Graph(ptr))
            }
            _ => {
                let x = self.model.verify(&mut self.state, tokens);
                self.drop_stale_graphs();
                Ok(Stacks::Eager(x?))
            }
        }
    }

    /// Reserve Ark headroom, refresh graphs, materialize the `rows`-wide `VerifyGraph` (when enabled),
    /// and return `(readonly_gdn, captured_new_graph)` from the live materialized graph BEFORE saving
    /// any snapshot so snapshot mode can never go stale across pool growth or graph refresh.
    fn prepare_and_check_readonly_verify(&mut self, rows: usize) -> Result<(bool, bool)> {
        if rows < 2 {
            return Ok((false, false));
        }
        if self.is_ark_gdn() {
            let max_v = self.model.dev.max_verify_rows();
            if rows > max_v {
                return Err(format!(
                    "Ark-GDN verify width {rows} exceeds adapter limit {max_v}"
                )
                .into());
            }
            self.ensure_ark_pool_headroom(rows)?;
        }
        self.ensure_graphs_fresh()?;
        if rows > MAX_VERIFY_GRAPH_ROWS || !verify_graph() {
            return Ok((false, false));
        }
        let was_cached = self
            .graphs
            .as_ref()
            .is_some_and(|g| g.cached_verify_readonly_gdn(rows).is_some());
        if let Some(ref mut graphs) = self.graphs {
            graphs.prepare_verify(&mut self.model, &mut self.state, std::iter::once(rows))?;
            let ro = graphs.cached_verify_readonly_gdn(rows).unwrap_or(false);
            Ok((ro, !was_cached))
        } else {
            Ok((false, false))
        }
    }

    /// Restore recurrent state for a partial acceptance, then archive only the consumed KV rows.
    pub(super) fn commit_verified(&mut self, pos: usize, rows: &[i32], keep: usize, graph: bool) -> Result<()> {
        let accepted = &rows[..keep];
        if rows.len() <= 1 {
            return self.state.commit_kv(&self.model.dev, pos, keep);
        }
        let readonly_gdn = graph
            && self
                .graphs
                .as_ref()
                .filter(|g| !self.is_ark_gdn() || g.ark_pool_gen == self.state.ark_pool_gen)
                .and_then(|g| g.cached_verify_readonly_gdn(rows.len()))
                .unwrap_or(false);
        if readonly_gdn {
            if keep < rows.len() {
                self.mtp_snapshot
                    .as_ref()
                    .expect("speculative snapshot")
                    .restore_ple_only(&self.model.dev, &mut self.state)?;
            }
            let replayed = self
                .graphs
                .as_ref()
                .expect("verify graph")
                .replay_commit(&self.model, &mut self.state, rows.len(), accepted)?;
            debug_assert!(replayed, "read-only GDN VerifyGraph must replay_commit for 1..=rows");
            if self.is_ark_gdn() {
                self.commit_ark_gdn_verify(pos, keep)?;
            }
            self.state.commit_kv(&self.model.dev, pos, keep)?;
            if keep < rows.len() {
                self.check_decode()?;
            }
            return Ok(());
        }
        if self.is_ark_gdn() {
            if keep < rows.len() {
                self.mtp_snapshot
                    .as_ref()
                    .expect("speculative snapshot")
                    .restore(&self.model.dev, &mut self.state)?;
                // Replay GDN + PLE BEFORE any Ark-GDN pool growth so `VerifyGraph::replay` stays live.
                let replayed = if graph {
                    match self
                        .graphs
                        .as_ref()
                        .filter(|g| g.ark_pool_gen == self.state.ark_pool_gen)
                    {
                        Some(g) => g.replay_commit(&self.model, &mut self.state, rows.len(), accepted)?,
                        None => false,
                    }
                } else {
                    false
                };
                if replayed {
                    self.commit_ark_gdn_verify(pos, keep)?;
                    self.state.commit_kv(&self.model.dev, pos, keep)?;
                } else {
                    // Replay accepted tokens serially so each row uses exact 1-row INT8 HC + Ark-GDN decode arithmetic.
                    // `forward` commits both Ark-GDN and any kept-Reader KV layers at each step.
                    for &tok in accepted {
                        let res = self.model.forward(&mut self.state, &[tok]);
                        self.drop_stale_graphs();
                        res?;
                    }
                }
                self.check_decode()?;
            } else {
                self.commit_ark_gdn_verify(pos, keep)?;
                self.state.commit_kv(&self.model.dev, pos, keep)?;
            }
            return Ok(());
        }
        if keep < rows.len() {
            self.mtp_snapshot.as_ref().expect("speculative snapshot")
                .restore(&self.model.dev, &mut self.state)?;
            let replayed = if graph {
                self.graphs.as_ref().expect("verify graph")
                    .replay_commit(&self.model, &mut self.state, rows.len(), accepted)?
            } else { false };
            if !replayed { self.verify_rows(accepted)?; }
            self.check_decode()?;
        }
        self.state.commit_kv(&self.model.dev, pos, keep)
    }

    /// Capture the verify graphs up to `widest` rows before a timed section.
    pub(super) fn prepare_verify(&mut self, widest: usize) -> Result<()> {
        self.ensure_graphs_fresh()?;
        if let (Some(graphs), true) = (&mut self.graphs, verify_graph()) {
            graphs.prepare_verify(&mut self.model, &mut self.state, 2..=widest.min(MAX_VERIFY_GRAPH_ROWS))?;
        }
        Ok(())
    }

    /// Advance the state by verify rows (see `verify_graph`), also returning DFlash2 target taps.
    fn verify_rows_with_taps(&mut self, tokens: &[i32]) -> Result<(Stacks, Taps)> {
        if self.is_ark_gdn() {
            let max_v = self.model.dev.max_verify_rows();
            if tokens.len() > max_v {
                return Err(format!(
                    "Ark-GDN verify width {} exceeds adapter limit {max_v}",
                    tokens.len()
                )
                .into());
            }
            self.ensure_ark_pool_headroom(tokens.len())?;
        }
        self.ensure_graphs_fresh()?;
        match &mut self.graphs {
            Some(graphs) if verify_graph() && tokens.len() <= MAX_VERIFY_GRAPH_ROWS => {
                let (stacks, taps) = graphs.rows_with_taps(&mut self.model, &mut self.state, tokens)?;
                let taps_ptr = taps.ok_or("DFlash2 graph missing tap buffer")?;
                if self.model.dev.is_ark_gdn() && tokens.len() == 1 {
                    self.state.ark_pool_safe_steps = self.state.ark_pool_safe_steps.saturating_sub(1);
                }
                Ok((Stacks::Graph(stacks), Taps::Graph(taps_ptr)))
            }
            _ => {
                let res = self.model.verify_with_taps(&mut self.state, tokens);
                self.drop_stale_graphs();
                let (x, taps) = res?;
                Ok((Stacks::Eager(x), Taps::Eager(taps)))
            }
        }
    }

    /// Capture only the verify graph of exact width `width` before a timed section.
    pub(super) fn prepare_verify_width(&mut self, width: usize) -> Result<()> {
        self.ensure_graphs_fresh()?;
        if let (Some(graphs), true) = (&mut self.graphs, verify_graph()) {
            if (2..=MAX_VERIFY_GRAPH_ROWS).contains(&width) {
                graphs.prepare_verify(&mut self.model, &mut self.state, std::iter::once(width))?;
            }
        }
        Ok(())
    }

    /// Speculative decode with an external DFlash / DFlash2 standalone block-diffusion drafter
    /// (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`, `block_size=8`). Supports bit-exact greedy and
    /// exact 53-bit `f64` stochastic rejection sampling, zero-sync resident `VerifyGraph` + GDN/PLE
    /// replay commit, multimodal vision prompts, and RAM + NVMe prefix caching.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_dflash(
        &mut self,
        prompt: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_all: Option<&(Vec<i32>, i32)>,
        limit: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        on_token: &mut dyn FnMut(i32) -> bool,
        result: &mut GenerateResult,
    ) -> Result<()> {
        let greedy = crate::dice::is_effective_greedy(temperature, top_p);
        let dice_seed = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        let mut rng = dice_seed;
        let dice_cfg = crate::dice::dice_config(dice_seed, temperature, top_p);
        let (block_size, ring_cap) = {
            let dr = self.drafter.as_ref().expect("generate_dflash requires drafter");
            (dr.cfg.block_size, dr.max_ring_cap())
        };
        let max_k = block_size
            .saturating_sub(1)
            .clamp(1, self.model.dev.max_verify_rows().saturating_sub(1).max(1));
        let k = env_dflash_k().unwrap_or(max_drafts).clamp(1, max_k);
        let conf_threshold = env_dflash_conf().unwrap_or(conf_threshold).max(0.0);
        let max_room = limit
            .saturating_sub(1)
            .min(self.max_ctx().saturating_sub(prompt.len()).saturating_sub(1));
        let prep_k = k.min(max_room);
        if prep_k > 0 {
            self.prepare_verify_width(prep_k + 1)?;
        }
        let start = Instant::now();
        let use_cache = self.prefix_cache.enabled();
        let req_vision_keys: Vec<crate::vision::VisionSpanKey> = vision_spans
            .iter()
            .map(crate::vision::VisionSpanKey::from_span)
            .collect();
        let hit = if use_cache {
            self.prefix_cache.prepare_prefix(
                &mut self.model,
                &mut self.state,
                prompt,
                vision_spans,
                prefix_cache::DrafterNeed::DFlash(ring_cap),
            )?
        } else {
            prefix_cache::PrefixHit {
                cached_len: 0,
                from_disk: false,
                rope_delta: 0,
                last_logits: None,
                last_stack: None,
                dflash: None,
            }
        };
        result.prefix_cached_tokens = hit.cached_len;
        result.prefix_from_disk = hit.from_disk;
        if hit.cached_len == 0 {
            self.reset()?;
        } else {
            let df_snap = hit
                .dflash
                .expect("DFlash prefix hit must include drafter snapshot");
            self.drafter_ctx_log = df_snap.drafter_ctx.clone();
            let dr = self.drafter.as_mut().expect("dflash drafter");
            dr.reset(df_snap.drafter_from_pos as i64);
            dr.ingest_saved_ctx_host(
                &self.model.dev.s,
                &self.model.dev.linear,
                &df_snap.drafter_ctx,
                df_snap.drafter_from_pos,
            )?;
        }
        let n = prompt.len();
        let final_rope_delta = if hit.cached_len == n {
            hit.rope_delta
        } else {
            mrope_all.map_or(0, |(_, d)| *d)
        };
        let d_dim = self.model.dev.dims.d;
        let mut token = if hit.cached_len == n {
            self.state.rope_delta = final_rope_delta;
            self.model.dev.rope_delta.set(final_rope_delta);
            let logits = hit
                .last_logits
                .expect("exact DFlash prefix hit must include last_logits");
            if greedy {
                argmax_host(&logits)
            } else if let Some(dcfg) = dice_cfg {
                m3tis_cuda::dice::dice_sample_host_f32(
                    &logits,
                    VOCAB,
                    dcfg.seed,
                    n as u64,
                    dcfg.temperature,
                    dcfg.top_p,
                    0.0,
                )
            } else {
                crate::qwen35_moe::sample_next_token(&logits, temperature, top_p, &mut rng)
            }
        } else {
            if hit.cached_len > 0 {
                self.prefix_cache.invalidate_live();
                self.state.rope_delta = hit.rope_delta;
                self.model.dev.rope_delta.set(hit.rope_delta);
            }
            let mut first = None;
            let mut base = hit.cached_len;
            self.state.start_prefill_tail(&mut self.model, n)?;
            let mut chunks = prompt[hit.cached_len..].chunks(self.chunk).peekable();
            while let Some(tokens) = chunks.next() {
                let _ngram_pf = self.arm_next_ngram_prefetch(tokens, chunks.peek().copied());
                let chunk_mr = mrope_all.map(|(mp, _)| &mp[base * 3..(base + tokens.len()) * 3]);
                let (x, taps) = self.model.prefill_batch_multimodal_with_taps(
                    &mut self.state,
                    tokens,
                    vision_spans,
                    chunk_mr,
                )?;
                let dr = self.drafter.as_mut().expect("dflash drafter");
                dr.ingest_taps(
                    &self.model.dev.s,
                    &self.model.dev.linear,
                    taps.ptr(),
                    tokens.len(),
                    base,
                    if use_cache {
                        Some(&mut self.drafter_ctx_log)
                    } else {
                        None
                    },
                )?;
                drop(taps);
                base += tokens.len();
                if self.state.position == n {
                    self.state.finish_prefill_tail(&mut self.model)?;
                    self.state.rope_delta = final_rope_delta;
                    self.model.dev.rope_delta.set(final_rope_delta);
                    let last_rows = (tokens.len() - 1) % CHUNK + 1;
                    let scores = self.model.last_device_logits(&x, last_rows)?;
                    if use_cache || (!greedy && dice_cfg.is_none()) {
                        let host_logits = self.model.dev.read::<f32>(&scores)?;
                        first = Some(if greedy {
                            argmax_host(&host_logits)
                        } else if let Some(dcfg) = dice_cfg {
                            m3tis_cuda::dice::dice_sample_host_f32(
                                &host_logits,
                                VOCAB,
                                dcfg.seed,
                                n as u64,
                                dcfg.temperature,
                                dcfg.top_p,
                                0.0,
                            )
                        } else {
                            crate::qwen35_moe::sample_next_token(
                                &host_logits,
                                temperature,
                                top_p,
                                &mut rng,
                            )
                        });
                        if use_cache {
                            let dr = self.drafter.as_mut().expect("dflash drafter");
                            dr.flush_ctx_log(&mut self.drafter_ctx_log);
                            let logged_rows = self.drafter_ctx_log.len() / d_dim;
                            let keep_rows = logged_rows.min(ring_cap).min(n);
                            let df_snap = (keep_rows > 0).then(|| prefix_cache::DFlashPrefixSnapshot {
                                drafter_ctx: self.drafter_ctx_log
                                    [(logged_rows - keep_rows) * d_dim..]
                                    .to_vec(),
                                drafter_from_pos: n - keep_rows,
                            });
                            self.model.dev.check_kv_fault()?;
                            self.prefix_cache.record_live_after_prefill(
                                prompt,
                                &req_vision_keys,
                                final_rope_delta,
                                Some(host_logits.clone()),
                                None,
                                None,
                                df_snap.clone(),
                            );
                            self.prefix_cache.save_current(
                                &self.model,
                                &self.state,
                                prompt,
                                &req_vision_keys,
                                final_rope_delta,
                                Some(host_logits),
                                None,
                                None,
                                df_snap,
                            )?;
                        }
                    } else if let Some(dcfg) = dice_cfg {
                        first = Some(self.model.dice_pick(&scores, n as u64, dcfg)?);
                    } else {
                        let (mixed, _) = self.model.dev.mix(&x, &self.model.final_site, last_rows)?;
                        first = Some(self.model.greedy_row(&mixed, last_rows - 1)?);
                    }
                    self.model.dev.check_kv_fault()?;
                }
            }
            first.expect("nonempty Qwen4 prompt")
        };
        result.prefill_secs = start.elapsed().as_secs_f64();
        self.prefix_cache.invalidate_live();
        self.refresh_ark_graphs_after_prefill((prep_k > 0).then_some(prep_k + 1), false)?;
        let start = Instant::now();
        let stats = &mut result.spec_stats;
        if prep_k > 0 && self.mtp_snapshot.is_none() {
            self.mtp_snapshot = Some(Snapshot::new(&self.model.dev, &self.state)?);
        }
        let use_hs = (greedy || dice_cfg.is_some())
            && crate::hybridspec::hybridspec_enabled()
            && env_dflash_k().is_none()
            && env_dflash_conf().is_none();
        let hs_tier = if self.model.all_experts_vram_resident() {
            crate::hybridspec::VerifyCostTier::VramResident
        } else {
            crate::hybridspec::VerifyCostTier::TieredStreaming
        };
        let mut hs_ctrl = crate::hybridspec::HybridSpecController::new(k.saturating_add(1), hs_tier);
        if self.use_ngram_lookup {
            self.ngram_index.clear();
            self.ngram_index.extend_tokens(prompt);
        }

        loop {
            if token == self.model.cfg.eos || token == 248046 {
                result.finish_reason = "stop";
                break;
            }
            result.generated_tokens.push(token);
            if !on_token(token) {
                result.finish_reason = "stop";
                break;
            }
            if result.generated_tokens.len() == limit {
                break;
            }
            if self.state.position >= self.max_ctx() {
                break;
            }

            let t_round = Instant::now();
            let room = (limit - result.generated_tokens.len())
                .min(self.max_ctx().saturating_sub(self.state.position).saturating_sub(1));
            let room = self.state.tile_rows(self.state.position, room + 1) - 1;
            let want_k = k.min(room);
            let position = self.state.position;
            let mut hs_pred_accept: Option<f64> = None;
            let mut used_lookup = false;
            let (drafts, draft_dists) = if want_k > 0 {
                let t = Instant::now();
                let lookup = if self.use_ngram_lookup && want_k >= 2 {
                    self.ngram_index.propose(token, want_k)
                } else {
                    None
                };
                let (ds, dists) = if lookup.as_ref().is_some_and(|lp| lp.is_strong()) {
                    let lp = lookup.as_ref().unwrap();
                    let take = lp.tokens.len().min(want_k);
                    let ds = lp.tokens[..take].to_vec();
                    let dists = if greedy || dice_cfg.is_some() {
                        Vec::new()
                    } else {
                        ds.iter().map(|&tok| vec![(tok as usize, 1.0f64)]).collect()
                    };
                    used_lookup = true;
                    (ds, dists)
                } else {
                    let dr = self.drafter.as_mut().expect("dflash drafter");
                    let d = &self.model.dev;
                    let head = &self.model.head;
                    let embed = &self.model.embed;
                    let mask_id = dr.cfg.mask_token_id;
                    let eff_conf = if use_hs { 0.0 } else { conf_threshold };
                    let (mut ds, mut dists, slot_probs) = if let Some(dcfg) = dice_cfg {
                        let (ds, sp) = dr.propose_dice(
                            &d.s,
                            &d.linear,
                            |toks, mask_ov, dst| embed.gather_bf16(toks, mask_id, mask_ov, dst),
                            |s, hn_ptr, logits_ptr, rows| {
                                d.dense
                                    .linear_exl3(s, &d.ds, hn_ptr, d_dim, head, logits_ptr, VOCAB, rows, true)
                                    .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
                            },
                            token,
                            position,
                            want_k,
                            eff_conf,
                            dcfg,
                        )?;
                        (ds, Vec::new(), sp)
                    } else {
                        dr.propose_sampled_with_probs(
                            &d.s,
                            &d.linear,
                            |toks, mask_ov, dst| embed.gather_bf16(toks, mask_id, mask_ov, dst),
                            |s, hn_ptr, logits_ptr, rows| {
                                d.dense
                                    .linear_exl3(s, &d.ds, hn_ptr, d_dim, head, logits_ptr, VOCAB, rows, true)
                                    .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
                            },
                            token,
                            position,
                            want_k,
                            eff_conf,
                            temperature,
                            top_p,
                            if greedy { None } else { Some(&mut rng) },
                        )?
                    };
                    if self.use_ngram_lookup && lookup.is_some() {
                        let decision = crate::ngram_index::fuse_lookup_and_model_draft(
                            lookup.as_ref(),
                            &ds,
                            want_k,
                        );
                        if decision.source != crate::ngram_index::DraftSource::ModelOnly {
                            // S1 lossless T > 0 invariant: preserve model_dists[..MIN_AGREE_TOKENS]
                            // for LookupAgreed; strong matches use exact delta distributions.
                            dists = if greedy || dice_cfg.is_some() {
                                Vec::new()
                            } else {
                                crate::ngram_index::build_hybrid_draft_dists(&decision, &dists)
                            };
                            ds = decision.tokens;
                            used_lookup = true;
                        }
                    }
                    if use_hs && !used_lookup && !ds.is_empty() {
                        // Use a compact ladder of at most 4 widths so VerifyGraph capture stays minimal.
                        let n_avail = ds.len();
                        let mut ladder = [0usize; 4];
                        let mut ln = 0usize;
                        for &cand in &[1usize, 2, 4, n_avail] {
                            let c = cand.min(n_avail);
                            if c > 0 && !ladder[..ln].contains(&c) {
                                ladder[ln] = c;
                                ln += 1;
                            }
                        }
                        let cum = crate::hybridspec::HybridSpecController::marginals_to_cumulative(&slot_probs);
                        let chosen_k = hs_ctrl
                            .choose_draft_len_from_candidates(&cum, &ladder[..ln])
                            .max(1)
                            .min(n_avail);
                        ds.truncate(chosen_k);
                        if !dists.is_empty() {
                            dists.truncate(chosen_k);
                        }
                        hs_pred_accept = Some(
                            crate::hybridspec::HybridSpecController::expected_accept_raw(&cum, chosen_k),
                        );
                    }
                    (ds, dists)
                };
                stats.draft_secs += t.elapsed().as_secs_f64();
                (ds, dists)
            } else {
                (Vec::new(), Vec::new())
            };

            let drafted = drafts.len().min(room);
            let mut rows = Vec::with_capacity(drafted + 1);
            rows.push(token);
            rows.extend_from_slice(&drafts[..drafted]);

            let t = Instant::now();
            let (ro_verify, captured_verify_graph) = if drafted > 0 {
                let (ro, cap) = self.prepare_and_check_readonly_verify(rows.len())?;
                let snap = self.mtp_snapshot.as_mut().expect("DFlash snapshot");
                if ro {
                    snap.save_ple_only(&self.model.dev, &self.state)?;
                } else {
                    snap.save(&self.model.dev, &self.state)?;
                }
                (ro, cap)
            } else {
                (false, false)
            };
            let _ = ro_verify;
            let (x, taps) = self.verify_rows_with_taps(&rows)?;
            let used_verify_graph = matches!(x, Stacks::Graph(_)) && rows.len() >= 2;
            let (accepted, bonus) = if greedy || dice_cfg.is_some() {
                let picks = if let Some(dcfg) = dice_cfg {
                    self.model
                        .verify_dice_picks(x.ptr(), rows.len(), (position + 1) as u64, dcfg)?
                } else {
                    self.model.verify_greedy_picks(x.ptr(), rows.len())?
                };
                let mut acc = 0usize;
                let b = loop {
                    let pick = picks[acc];
                    if acc < drafted && pick == drafts[acc] {
                        acc += 1;
                    } else {
                        break pick;
                    }
                };
                (acc, b)
            } else {
                let scores = self.model.verify_scores_batch(x.ptr(), rows.len())?;
                let flat = self.model.dev.read::<f32>(&scores)?;
                speculative_reject_sample_sparse(
                    &drafts[..drafted],
                    &draft_dists[..drafted],
                    &flat,
                    VOCAB,
                    temperature,
                    top_p,
                    &mut rng,
                )
            };
            self.check_decode()?;
            stats.verify_secs += t.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.total_drafted += drafted;
            stats.total_accepted += accepted;

            let mut stopped = false;
            let mut round_steps = 0usize;
            for &draft in &drafts[..accepted] {
                round_steps += 1;
                if draft == self.model.cfg.eos || draft == 248046 {
                    result.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                result.generated_tokens.push(draft);
                if !on_token(draft) {
                    result.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                if result.generated_tokens.len() == limit {
                    stopped = true;
                    break;
                }
            }
            // The terminal draft was produced by the previous input row. Keep exactly
            // the inputs that a serial decode would have consumed before stopping.
            let keep = if stopped { round_steps } else { accepted + 1 };
            result.decode_steps += keep;

            // Ingest the consumed target taps `[0..keep]` BEFORE any eager fallback could
            // overwrite `taps`. When `taps` is a fixed graph buffer, `ingest_taps_async` runs
            // inside a zero-sync CUDA Graph on the same stream right before the next `propose`.
            let t_ing = Instant::now();
            let dr = self.drafter.as_mut().expect("dflash drafter");
            match &taps {
                Taps::Graph(ptr) => {
                    dr.ingest_taps_async(
                        &self.model.dev.s,
                        &self.model.dev.linear,
                        *ptr,
                        keep,
                        position,
                        None,
                    )?;
                }
                Taps::Eager(buf) => {
                    dr.ingest_taps(
                        &self.model.dev.s,
                        &self.model.dev.linear,
                        buf.ptr(),
                        keep,
                        position,
                        None,
                    )?;
                }
            }
            stats.draft_secs += t_ing.elapsed().as_secs_f64();

            let t_c = Instant::now();
            self.commit_verified(position, &rows, keep, used_verify_graph)?;
            if self.use_ngram_lookup {
                self.ngram_index.record_accepted(accepted, used_lookup);
                self.ngram_index.extend_tokens(&rows[..keep]);
            }
            stats.commit_secs += t_c.elapsed().as_secs_f64();
            if let Some(pred_acc) = hs_pred_accept {
                if !stopped {
                    hs_ctrl.observe_round_ext(
                        rows.len(),
                        pred_acc,
                        accepted,
                        t_round.elapsed().as_secs_f64() * 1000.0,
                        captured_verify_graph,
                    );
                }
            }
            if stopped { break; }
            token = bonus;
        }
        result.decode_secs = start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Speculative decode with MTP drafts (`M3TIS_QWEN4_MTP=1`; k comes from `M3TIS_QWEN4_MTP_K`
    /// if set, else `max_drafts` clamped to `1..=MAX_K`). Supports both bit-exact greedy
    /// (`temperature <= 1e-5`) and exact stochastic rejection sampling (`temperature > 1e-5`),
    /// GDN/PLE replay commit on partial accepts, and adaptive pausing when acceptance dips.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_mtp(
        &mut self,
        prompt: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_all: Option<&(Vec<i32>, i32)>,
        limit: usize,
        max_drafts: usize,
        mtp_tau: f32,
        temperature: f32,
        top_p: f32,
        seed: u64,
        on_token: &mut dyn FnMut(i32) -> bool,
        result: &mut GenerateResult,
    ) -> Result<()> {
        let greedy = crate::dice::is_effective_greedy(temperature, top_p);
        let tau = crate::resolve_mtp_tau(mtp_tau);
        let dice_seed = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        let mut rng = dice_seed;
        let dice_cfg = crate::dice::dice_config(dice_seed, temperature, top_p);
        let max_k = MAX_K.min(self.model.dev.max_verify_rows().saturating_sub(1).max(1));
        let k = env_mtp_k().unwrap_or(max_drafts).clamp(1, max_k);
        let max_room = limit
            .saturating_sub(1)
            .min(self.max_ctx().saturating_sub(prompt.len()).saturating_sub(1));
        let prep_k = k.min(max_room);
        if prep_k > 0 {
            self.prepare_verify(prep_k + 1)?;
        }
        let start = Instant::now();
        let use_cache = self.prefix_cache.enabled();
        let req_vision_keys: Vec<crate::vision::VisionSpanKey> = vision_spans
            .iter()
            .map(crate::vision::VisionSpanKey::from_span)
            .collect();
        let hit = if use_cache {
            self.prefix_cache.prepare_prefix(
                &mut self.model,
                &mut self.state,
                prompt,
                vision_spans,
                prefix_cache::DrafterNeed::Mtp,
            )?
        } else {
            prefix_cache::PrefixHit {
                cached_len: 0,
                from_disk: false,
                rope_delta: 0,
                last_logits: None,
                last_stack: None,
                dflash: None,
            }
        };
        result.prefix_cached_tokens = hit.cached_len;
        result.prefix_from_disk = hit.from_disk;
        if hit.cached_len == 0 {
            self.reset()?;
        }
        self.model.dev.activate_kv_session(&self.state)?;
        let n = prompt.len();
        let final_rope_delta = if hit.cached_len == n {
            hit.rope_delta
        } else {
            mrope_all.map_or(0, |(_, d)| *d)
        };
        let hd = self.model.dev.dims.hd;
        // Prefill the way generate_stream does, keeping every row's stack for the MTP block.
        let last_stack = self.model.dev.ctx.alloc_device(hd * 4)?;
        let mut token = if hit.cached_len == n {
            self.state.rope_delta = final_rope_delta;
            self.model.dev.rope_delta.set(final_rope_delta);
            let logits = hit.last_logits.expect("exact MTP prefix hit must include last_logits");
            let stack_host = hit.last_stack.expect("exact MTP prefix hit must include last_stack");
            unsafe {
                self.model.dev.s.htod_async(
                    last_stack.ptr(),
                    stack_host.as_ptr().cast(),
                    hd * 4,
                )?;
            }
            self.model.dev.s.synchronize()?;
            if greedy {
                argmax_host(&logits)
            } else if let Some(dcfg) = dice_cfg {
                m3tis_cuda::dice::dice_sample_host_f32(
                    &logits,
                    VOCAB,
                    dcfg.seed,
                    n as u64,
                    dcfg.temperature,
                    dcfg.top_p,
                    0.0,
                )
            } else {
                crate::qwen35_moe::sample_next_token(&logits, temperature, top_p, &mut rng)
            }
        } else {
            let shift = mtp::position_shift();
            self.state.start_prefill_tail(&mut self.model, n)?;
            if hit.cached_len > 0 {
                self.prefix_cache.invalidate_live();
                self.state.rope_delta = hit.rope_delta;
                self.model.dev.rope_delta.set(hit.rope_delta);
                // Bridge the cached boundary row (`cached_len - 1`) paired with `prompt[cached_len]`.
                let stack_host = hit.last_stack.expect("partial MTP prefix hit must include last_stack");
                unsafe {
                    self.model.dev.s.htod_async(
                        last_stack.ptr(),
                        stack_host.as_ptr().cast(),
                        hd * 4,
                    )?;
                }
                self.model.dev.s.synchronize()?;
                let bridge_pos = hit.cached_len - 1;
                let bridge_mr = mrope_all.and_then(|(mp, _)| {
                    let s0 = bridge_pos + shift;
                    (s0 < n).then(|| &mp[s0 * 3..(s0 + 1) * 3])
                });
                self.model.mtp_forward_multimodal(
                    last_stack.ptr(),
                    &prompt[hit.cached_len..hit.cached_len + 1],
                    bridge_pos,
                    hit.cached_len,
                    vision_spans,
                    bridge_mr,
                    false,
                    true,
                )?;
            }
            let mut first = None;
            let mut base = hit.cached_len;
            let mut chunks = prompt[hit.cached_len..].chunks(self.chunk).peekable();
            while let Some(tokens) = chunks.next() {
                let _ngram_pf = self.arm_next_ngram_prefetch(tokens, chunks.peek().copied());
                let chunk_mr = mrope_all.map(|(mp, _)| &mp[base * 3..(base + tokens.len()) * 3]);
                let tiles = if tokens.len() <= CHUNK {
                    vec![self.model.forward_multimodal(
                        &mut self.state,
                        tokens,
                        vision_spans,
                        chunk_mr,
                    )?]
                } else {
                    self.model.prefill_streams_multimodal(
                        &mut self.state,
                        tokens,
                        vision_spans,
                        chunk_mr,
                    )?
                };
                let mut row = base;
                for x in &tiles {
                    let rows = x.len() / (hd * 4);
                    // Rows whose next token is still in the prompt; the last prompt row waits for
                    // the first generated token.
                    let ready = rows.min(n - 1 - row);
                    let mut p = 0;
                    while p < ready {
                        let r = (ready - p).min(CHUNK);
                        let mtp_mr = mrope_all.and_then(|(mp, _)| {
                            let s0 = row + p + shift;
                            (s0 + r <= n).then(|| &mp[s0 * 3..(s0 + r) * 3])
                        });
                        self.model.mtp_forward_multimodal(
                            x.at(p * hd * 4),
                            &prompt[row + p + 1..row + p + 1 + r],
                            row + p,
                            row + p + 1,
                            vision_spans,
                            mtp_mr,
                            false,
                            true,
                        )?;
                        p += r;
                    }
                    row += rows;
                }
                base += tokens.len();
                if self.state.position == n {
                    self.state.finish_prefill_tail(&mut self.model)?;
                    self.state.rope_delta = final_rope_delta;
                    self.model.dev.rope_delta.set(final_rope_delta);
                    let tail = self.model.prefill_tail(tiles, tokens.len())?;
                    let tail_rows = tail.len() / (hd * 4);
                    let (mixed, _) = self.model.dev.mix(&tail, &self.model.final_site, tail_rows)?;
                    self.model.dev.s.dtod_async(last_stack.ptr(), tail.at((tail_rows - 1) * hd * 4), hd * 4)?;
                    if use_cache || (!greedy && dice_cfg.is_none()) {
                        let scores = self.model.device_logits_row(&mixed, tail_rows - 1)?;
                        let host_logits = self.model.dev.read::<f32>(&scores)?;
                        first = Some(if greedy {
                            argmax_host(&host_logits)
                        } else if let Some(dcfg) = dice_cfg {
                            m3tis_cuda::dice::dice_sample_host_f32(
                                &host_logits,
                                VOCAB,
                                dcfg.seed,
                                n as u64,
                                dcfg.temperature,
                                dcfg.top_p,
                                0.0,
                            )
                        } else {
                            crate::qwen35_moe::sample_next_token(&host_logits, temperature, top_p, &mut rng)
                        });
                        if use_cache {
                            let stack_host = self.model.dev.read::<f32>(&last_stack)?;
                            self.model.dev.check_kv_fault()?;
                            let mtp_pos = n.saturating_sub(1) + shift;
                            self.prefix_cache.record_live_after_prefill(
                                prompt,
                                &req_vision_keys,
                                final_rope_delta,
                                Some(host_logits.clone()),
                                Some(stack_host.clone()),
                                Some(mtp_pos),
                                None,
                            );
                            self.prefix_cache.save_current(
                                &self.model,
                                &self.state,
                                prompt,
                                &req_vision_keys,
                                final_rope_delta,
                                Some(host_logits),
                                Some(stack_host),
                                Some(mtp_pos),
                                None,
                            )?;
                        }
                    } else if let Some(dcfg) = dice_cfg {
                        let scores = self.model.device_logits_row(&mixed, tail_rows - 1)?;
                        first = Some(self.model.dice_pick(&scores, n as u64, dcfg)?);
                    } else {
                        first = Some(self.model.greedy_row(&mixed, tail_rows - 1)?);
                    }
                    self.model.dev.check_kv_fault()?;
                }
            }
            first.expect("nonempty Flash-Next prompt")
        };
        result.prefill_secs = start.elapsed().as_secs_f64();
        // Once speculative drafts advance the MTP KV past the prompt boundary, invalidate live
        // state (the clean post-prefill snapshot remains cached in RAM and on NVMe disk).
        self.prefix_cache.invalidate_live();
        self.refresh_ark_graphs_after_prefill((prep_k > 0).then_some(prep_k + 1), true)?;
        let start = Instant::now();
        let stats = &mut result.spec_stats;
        if prep_k > 0 && self.mtp_snapshot.is_none() {
            self.mtp_snapshot = Some(Snapshot::new(&self.model.dev, &self.state)?);
        }
        let mut adaptive = AdaptiveMtp::new(mtp_adaptive() && self.graphs.is_some());
        let mut pause_stacks: Option<DeviceBuf> = None;
        let mut pause_tokens: Vec<i32> = Vec::new();
        let mut pause_start_pos = 0usize;
        if self.use_ngram_lookup {
            self.ngram_index.clear();
            self.ngram_index.extend_tokens(prompt);
        }

        let (mut drafts, mut draft_probs, mut used_lookup) = {
            let t = Instant::now();
            let want0 = k
                .min(limit.saturating_sub(1))
                .min(self.max_ctx().saturating_sub(n).saturating_sub(1));
            let lookup0 = if self.use_ngram_lookup && want0 >= 2 {
                self.ngram_index
                    .propose(token, want0)
                    .filter(|lp| lp.is_standalone_accepted())
            } else {
                None
            };
            let triple = if let Some(lp) = lookup0 {
                if self.model.mtp_room(n - 1) >= 1 {
                    self.model.mtp_forward_fast(last_stack.ptr(), &[token], n - 1, false, false, true)?;
                }
                let take = lp.tokens.len().min(want0);
                let ds = lp.tokens[..take].to_vec();
                let dp = if greedy || dice_cfg.is_some() {
                    Vec::new()
                } else {
                    ds.iter()
                        .map(|&tok| {
                            let mut q = vec![0.0f64; VOCAB];
                            if (0..VOCAB as i32).contains(&tok) {
                                q[tok as usize] = 1.0;
                            }
                            q
                        })
                        .collect()
                };
                (ds, dp, true)
            } else if greedy {
                (self.model.mtp_drafts(last_stack.ptr(), &[token], n - 1, k, tau)?, Vec::new(), false)
            } else if let Some(dcfg) = dice_cfg {
                (
                    self.model.mtp_drafts_dice(last_stack.ptr(), &[token], n - 1, k, dcfg, tau)?,
                    Vec::new(),
                    false,
                )
            } else {
                let (ds, dp) = self.model.mtp_drafts_stochastic(
                    last_stack.ptr(),
                    &[token],
                    n - 1,
                    k,
                    temperature,
                    top_p,
                    tau,
                    &mut rng,
                )?;
                (ds, dp, false)
            };
            stats.draft_secs += t.elapsed().as_secs_f64();
            triple
        };
        loop {
            if token == self.model.cfg.eos || token == 248046 {
                result.finish_reason = "stop";
                break;
            }
            result.generated_tokens.push(token);
            if !on_token(token) {
                result.finish_reason = "stop";
                break;
            }
            if result.generated_tokens.len() == limit {
                break;
            }

            // Adaptive pause: run full-speed 1-row `DecodeGraph` while recording trunk stacks so
            // the MTP block catches up in one batched call when re-probing.
            if adaptive.is_paused() {
                if pause_tokens.is_empty() {
                    pause_start_pos = self.state.position;
                    if pause_stacks.is_none() {
                        pause_stacks = Some(
                            self.model
                                .dev
                                .ctx
                                .alloc_device(AdaptiveMtp::PAUSE_TOKENS * hd * 4)?,
                        );
                    }
                }
                if self.is_ark_gdn() {
                    self.ensure_ark_pool_headroom(1)?;
                }
                self.ensure_graphs_fresh()?;
                let graphs = self.graphs.as_mut().expect("adaptive pause requires decode graphs");
                let (scores, stack_ptr) =
                    graphs.step_with_stack(&mut self.model, &mut self.state, token)?;
                if self.model.dev.is_ark_gdn() {
                    self.state.ark_pool_safe_steps = self.state.ark_pool_safe_steps.saturating_sub(1);
                }
                let next_tok = if greedy {
                    self.model.greedy(&scores)?
                } else if let Some(dcfg) = dice_cfg {
                    self.model.dice_pick(&scores, self.state.position as u64, dcfg)?
                } else {
                    let host = self.model.dev.read::<f32>(&scores)?;
                    crate::qwen35_moe::sample_next_token(&host, temperature, top_p, &mut rng)
                };
                self.check_decode()?;
                let slot = pause_tokens.len();
                let dst = pause_stacks.as_ref().unwrap().at(slot * hd * 4);
                self.model.dev.s.dtod_async(dst, stack_ptr, hd * 4)?;
                pause_tokens.push(next_tok);
                if self.use_ngram_lookup {
                    self.ngram_index.record_accepted(0, false);
                    self.ngram_index.push_token(token);
                }
                result.decode_steps += 1;
                token = next_tok;
                adaptive.tick_serial_step();
                if !adaptive.is_paused() {
                    let t = Instant::now();
                    let buf = pause_stacks.as_ref().unwrap().ptr();
                    let rem_gen = limit.saturating_sub(result.generated_tokens.len() + 1);
                    let rem_ctx = self.max_ctx().saturating_sub(self.state.position).saturating_sub(1);
                    let want_next = k.min(rem_gen).min(rem_ctx);
                    let lookup_p = if self.use_ngram_lookup && want_next >= 2 {
                        self.ngram_index
                            .propose(token, want_next)
                            .filter(|lp| lp.is_standalone_accepted())
                    } else {
                        None
                    };
                    let triple = if let Some(lp) = lookup_p {
                        let catch = pause_tokens.len();
                        if catch <= self.model.mtp_room(pause_start_pos) {
                            let mut done = 0usize;
                            while done < catch {
                                let r = (catch - done).min(CHUNK);
                                self.model.mtp_forward(
                                    buf + (done * hd * 4) as CuDevicePtr,
                                    &pause_tokens[done..done + r],
                                    pause_start_pos + done,
                                    false,
                                    true,
                                )?;
                                done += r;
                            }
                        }
                        let take = lp.tokens.len().min(want_next);
                        let ds = lp.tokens[..take].to_vec();
                        let dp = if greedy || dice_cfg.is_some() {
                            Vec::new()
                        } else {
                            ds.iter()
                                .map(|&tok| {
                                    let mut q = vec![0.0f64; VOCAB];
                                    if (0..VOCAB as i32).contains(&tok) {
                                        q[tok as usize] = 1.0;
                                    }
                                    q
                                })
                                .collect()
                        };
                        (ds, dp, true)
                    } else if greedy {
                        (
                            self.model.mtp_drafts(buf, &pause_tokens, pause_start_pos, k, tau)?,
                            Vec::new(),
                            false,
                        )
                    } else if let Some(dcfg) = dice_cfg {
                        (
                            self.model
                                .mtp_drafts_dice(buf, &pause_tokens, pause_start_pos, k, dcfg, tau)?,
                            Vec::new(),
                            false,
                        )
                    } else {
                        // Catch up first rows in batch, then draft from last row stochastically.
                        let catch = pause_tokens.len();
                        if catch > 1 {
                            self.model.mtp_forward(
                                buf,
                                &pause_tokens[..catch - 1],
                                pause_start_pos,
                                false,
                                true,
                            )?;
                        }
                        let (ds, dp) = self.model.mtp_drafts_stochastic(
                            buf + ((catch - 1) * hd * 4) as CuDevicePtr,
                            &pause_tokens[catch - 1..],
                            pause_start_pos + catch - 1,
                            k,
                            temperature,
                            top_p,
                            tau,
                            &mut rng,
                        )?;
                        (ds, dp, false)
                    };
                    drafts = triple.0;
                    draft_probs = triple.1;
                    used_lookup = triple.2;
                    pause_tokens.clear();
                    stats.draft_secs += t.elapsed().as_secs_f64();
                }
                continue;
            }

            // Verify the pending token and as many drafts as the limit and context leave room for.
            let room = (limit - result.generated_tokens.len())
                .min(self.max_ctx().saturating_sub(self.state.position).saturating_sub(1));
            let room = self.state.tile_rows(self.state.position, room + 1) - 1;
            let drafted = drafts.len().min(room);
            let mut rows = Vec::with_capacity(drafted + 1);
            rows.push(token);
            rows.extend_from_slice(&drafts[..drafted]);
            let position = self.state.position;
            let t = Instant::now();
            if drafted > 0 {
                let (ro, _) = self.prepare_and_check_readonly_verify(rows.len())?;
                let snap = self.mtp_snapshot.as_mut().expect("MTP snapshot");
                if ro {
                    snap.save_ple_only(&self.model.dev, &self.state)?;
                } else {
                    snap.save(&self.model.dev, &self.state)?;
                }
            }
            let x = self.verify_rows(&rows)?;
            let used_verify_graph = matches!(x, Stacks::Graph(_)) && rows.len() >= 2;
            let (accepted, bonus) = if greedy || dice_cfg.is_some() {
                let picks = if let Some(dcfg) = dice_cfg {
                    self.model
                        .verify_dice_picks(x.ptr(), rows.len(), (position + 1) as u64, dcfg)?
                } else {
                    self.model.verify_greedy_picks(x.ptr(), rows.len())?
                };
                let mut acc = 0usize;
                let b = loop {
                    let pick = picks[acc];
                    if acc < drafted && pick == drafts[acc] {
                        acc += 1;
                    } else {
                        break pick;
                    }
                };
                (acc, b)
            } else {
                let scores = self.model.verify_scores_batch(x.ptr(), rows.len())?;
                let flat = self.model.dev.read::<f32>(&scores)?;
                speculative_reject_sample(
                    &drafts[..drafted],
                    &draft_probs[..drafted],
                    &flat,
                    VOCAB,
                    temperature,
                    top_p,
                    &mut rng,
                )
            };
            self.check_decode()?;
            stats.verify_secs += t.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.total_drafted += drafted;
            stats.total_accepted += accepted;
            // Emit the accepted drafts; the bonus becomes the next pending token.
            // Count actual decode steps executed under the scalar convention (includes any
            // terminal EOS-producing step).
            let mut stopped = false;
            let mut round_steps = 0usize;
            for &draft in &drafts[..accepted] {
                round_steps += 1;
                if draft == self.model.cfg.eos || draft == 248046 {
                    result.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                result.generated_tokens.push(draft);
                if !on_token(draft) {
                    result.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                if result.generated_tokens.len() == limit {
                    stopped = true;
                    break;
                }
            }
            let keep = if stopped { round_steps } else { accepted + 1 };
            let t = Instant::now();
            self.commit_verified(position, &rows, keep, used_verify_graph)?;
            if self.use_ngram_lookup {
                self.ngram_index.record_accepted(accepted, used_lookup);
                self.ngram_index.extend_tokens(&rows[..keep]);
            }
            stats.commit_secs += t.elapsed().as_secs_f64();
            result.decode_steps += keep;
            if stopped { break; }
            if drafted > 0 && !used_lookup {
                adaptive.observe_round(accepted, drafted, k, position >= DENSE_LIMIT);
            }
            token = bonus;
            let t = Instant::now();
            let mut next = rows[1..accepted + 1].to_vec();
            next.push(bonus);
            let rem_gen = limit.saturating_sub(result.generated_tokens.len() + 1);
            let rem_ctx = self.max_ctx().saturating_sub(self.state.position).saturating_sub(1);
            let want_next = k.min(rem_gen).min(rem_ctx);
            let lookup_next = if !adaptive.is_paused() && self.use_ngram_lookup && want_next >= 2 {
                self.ngram_index
                    .propose(token, want_next)
                    .filter(|lp| lp.is_standalone_accepted())
            } else {
                None
            };
            if adaptive.is_paused() {
                // Keep MTP caught up through the accepted rows + bonus before entering serial pause.
                if next.len() <= self.model.mtp_room(position) {
                    self.model.mtp_forward_fast(x.ptr(), &next, position, false, false, true)?;
                }
                drafts.clear();
                draft_probs.clear();
                used_lookup = false;
            } else if let Some(lp) = lookup_next {
                if next.len() <= self.model.mtp_room(position) {
                    self.model.mtp_forward_fast(x.ptr(), &next, position, false, false, true)?;
                }
                let take = lp.tokens.len().min(want_next);
                drafts = lp.tokens[..take].to_vec();
                draft_probs = if greedy || dice_cfg.is_some() {
                    Vec::new()
                } else {
                    drafts
                        .iter()
                        .map(|&tok| {
                            let mut q = vec![0.0f64; VOCAB];
                            if (0..VOCAB as i32).contains(&tok) {
                                q[tok as usize] = 1.0;
                            }
                            q
                        })
                        .collect()
                };
                used_lookup = true;
            } else if greedy {
                drafts = self.model.mtp_drafts(x.ptr(), &next, position, k, tau)?;
                used_lookup = false;
            } else if let Some(dcfg) = dice_cfg {
                drafts = self.model.mtp_drafts_dice(x.ptr(), &next, position, k, dcfg, tau)?;
                draft_probs.clear();
                used_lookup = false;
            } else {
                let (d_toks, d_probs) = self.model.mtp_drafts_stochastic(
                    x.ptr(),
                    &next,
                    position,
                    k,
                    temperature,
                    top_p,
                    tau,
                    &mut rng,
                )?;
                drafts = d_toks;
                draft_probs = d_probs;
                used_lookup = false;
            }
            // The drafts were read back after any commit replay finished.
            self.check_decode()?;
            stats.draft_secs += t.elapsed().as_secs_f64();
        }
        result.decode_secs = start.elapsed().as_secs_f64();
        Ok(())
    }
}

/// (layer, point, values) of every traced buffer of one forward.
type Trace = Vec<(usize, &'static str, Vec<f32>)>;

/// Where row `row` of one multi-row forward first departs from the matching one-row forward
/// from the same state: the largest absolute difference at one trace point of one layer.
#[derive(Debug, Clone)]
pub struct LayerDrift {
    pub layer: usize,
    pub point: &'static str,
    pub row: usize,
    pub max_diff: f32,
    pub max_abs: f32,
    pub differing: usize,
}

impl Qwen4ExpModel {
    /// `forward` with every intermediate read back: (layer, point, `[r, width]` values).
    /// Routes come back as floats under the point "routes".
    /// With `reference` (one one-row trace per row), every traced buffer is overwritten with
    /// the reference rows after it is read, so each point measures only its own stage.
    fn forward_trace(&mut self, st: &mut Qwen4ExpState, tokens: &[i32], reference: Option<&[Trace]>) -> Result<Trace> {
        self.dev.activate_kv_session(st)?;
        let r = tokens.len();
        let mut pending = Some(self.store.start(tokens, st.history)?);
        let x = self.expand(&self.embedding(tokens)?, r)?;
        let mut out: Trace = Vec::new();
        let point = |out: &mut Trace, layer: usize, name: &'static str, buf: CuDevicePtr, len: usize| -> Result<()> {
            let d = &self.dev;
            let mut host = vec![0f32; len];
            d.s.synchronize()?;
            unsafe { d.s.dtoh_async(host.as_mut_ptr().cast(), buf, len * 4)? };
            d.s.synchronize()?;
            let k = out.len();
            out.push((layer, name, host));
            if let Some(reference) = reference {
                let rows: Vec<f32> = reference.iter().flat_map(|t| t[k].2.iter().copied()).collect();
                debug_assert_eq!(rows.len(), len);
                unsafe { d.s.htod_async(buf, rows.as_ptr().cast(), len * 4)? };
                d.s.synchronize()?;
            }
            Ok(())
        };
        let dims = self.dev.dims;
        for i in 0..self.layers.len() {
            if i == 1 {
                let packed = pending.take().expect("layer one n-grams").finish(&mut st.history)?;
                self.apply_ple_rows(&x, &packed, st)?;
                point(&mut out, i, "ple", x.ptr(), r * dims.hd)?;
            }
            let d = &self.dev;
            let l = &self.layers[i];
            let (mixed, post) = d.mix_after(&x, &l.attn_site, r, None, None)?;
            let post = post.expect("attention site post");
            point(&mut out, i, "attn_in", mixed.ptr(), r * dims.d)?;
            point(&mut out, i, "attn_post", post.ptr(), r * 4)?;
            let mixer = d.mixer(&mixed, &l.mixer, &mut st.mixers[i], r, st.position, None)?;
            point(&mut out, i, "mixer", mixer.ptr(), r * dims.d)?;
            let (y, next) = d.mix_after(&x, &l.mlp_site, r, Some((post.ptr(), mixer.ptr())), None)?;
            let next = next.expect("MLP site post");
            point(&mut out, i, "x_mid", x.ptr(), r * dims.hd)?;
            point(&mut out, i, "mlp_in", y.ptr(), r * dims.d)?;
            point(&mut out, i, "mlp_post", next.ptr(), r * 4)?;
            let (o, routes) = d.moe(&y, &l.moe, &mut self.moe, i, r)?;
            out.push((i, "routes", routes.iter().map(|&id| id as f32).collect()));
            point(&mut out, i, "moe", o.ptr(), r * dims.d)?;
            d.op.apply(&d.s, x.ptr(), next.ptr(), o.ptr(), dims.d, r * dims.hd)?;
            point(&mut out, i, "x", x.ptr(), r * dims.hd)?;
        }
        st.position += r;
        Ok(out)
    }
}

impl Qwen4ExpEngine {
    /// Prefill like generate_stream and discard the logits.
    fn prefill_only(&mut self, prompt: &[i32]) -> Result<()> {
        self.reset()?;
        for tokens in prompt.chunks(self.chunk) {
            self.model.prefill_batch(&mut self.state, tokens)?;
        }
        Ok(())
    }

    /// Teacher-forced logits through eager `rows`-row forwards (see `verify_rows`).
    pub(super) fn teacher_forced_verify(&mut self, tokens: &[i32], split: usize, rows: usize,
                                        on_logits: &mut dyn FnMut(usize, &[f32], bool) -> Result<()>) -> Result<()> {
        let mut snapshot = if verify_fresh() { Some(Snapshot::new(&self.model.dev, &self.state)?) } else { None };
        let step_rows = if self.is_ark_gdn() {
            rows.min(self.model.dev.max_verify_rows())
        } else {
            rows
        };
        let mut start = split;
        while start < tokens.len() {
            let pos = self.state.position;
            let n = self.state.tile_rows(pos, (tokens.len() - start).min(step_rows));
            let chunk = &tokens[start..start + n];
            if let Some(s) = snapshot.as_mut() {
                s.save(&self.model.dev, &self.state)?;
            }
            let x = self.verify_rows(chunk)?;
            let used_graph = matches!(x, Stacks::Graph(_)) && chunk.len() >= 2;
            let mut step_logits = Vec::with_capacity(chunk.len());
            for row in 0..chunk.len() {
                let scores = self.model.row_scores(x.ptr(), row)?;
                step_logits.push(self.model.dev.read::<f32>(&scores)?);
            }
            self.check_decode()?;
            for (row, logits) in step_logits.iter().enumerate() {
                on_logits(start + row, logits, true)?;
            }
            if let Some(s) = snapshot.as_ref() {
                if chunk.len() >= 2 || !self.is_ark_gdn() {
                    s.restore(&self.model.dev, &mut self.state)?;
                    for &token in chunk {
                        self.model.forward(&mut self.state, &[token])?;
                    }
                } else {
                    self.state.commit_kv(&self.model.dev, pos, chunk.len())?;
                }
            } else {
                self.commit_verified(pos, chunk, chunk.len(), used_graph)?;
            }
            start += n;
        }
        Ok(())
    }

    /// Prefill `tokens[..at]`, then time `n` verify forwards of each width in `widths` from that
    /// same state: the trunk forward, every row's final mix and logits, and a device argmax.
    /// One untimed forward per width first loads its experts. Each width runs after a 200 ms idle
    /// gap so a trace can split the phases.
    /// Returns the mean wall milliseconds per forward for each width.
    pub fn verify_timing(&mut self, tokens: &[i32], at: usize, n: usize, widths: &[usize]) -> Result<Vec<f64>> {
        if self.is_ark_gdn() {
            let max_v = self.model.dev.max_verify_rows();
            if max_v < 2 {
                return Err(
                    "verify_timing with --ark-gdn requires max_verify_rows >= 2 (adapter supports serial decode only)"
                        .into(),
                );
            }
            if widths.iter().any(|&w| w < 2 || w > max_v) {
                return Err(format!(
                    "verify_timing with --ark-gdn supports read-only verify widths in 2..={max_v}"
                )
                .into());
            }
        }
        let widest = widths.iter().copied().max().unwrap_or(1);
        if at == 0 || at + widest > tokens.len() || at + widest > self.max_ctx() {
            return Err("invalid verify timing range".into());
        }
        self.prefill_only(&tokens[..at])?;
        self.prepare_verify(widest)?;
        let mut snapshot = Snapshot::new(&self.model.dev, &self.state)?;
        snapshot.save(&self.model.dev, &self.state)?;
        let mut out = Vec::with_capacity(widths.len());
        for &rows in widths {
            self.model.dev.s.synchronize()?;
            std::thread::sleep(std::time::Duration::from_millis(200));
            let mut total = 0.;
            for i in 0..=n {
                snapshot.restore(&self.model.dev, &mut self.state)?;
                self.model.dev.s.synchronize()?;
                let start = std::time::Instant::now();
                let x = self.verify_rows(&tokens[at..at + rows])?;
                self.model.verify_greedy_picks(x.ptr(), rows)?;
                self.model.dev.s.synchronize()?;
                self.check_decode()?;
                if i > 0 {
                    total += start.elapsed().as_secs_f64() * 1e3;
                }
            }
            out.push(total / n as f64);
        }
        snapshot.restore(&self.model.dev, &mut self.state)?;
        Ok(out)
    }

    /// Prefill `tokens[..at]`, run `tokens[at..at + rows]` once as one `rows`-row forward and
    /// once as `rows` one-row forwards from the same state, and compare every trace point.
    /// `forced` feeds each stage of the wide forward the one-row results of the stage before,
    /// so a point differs only when its own multi-row kernels differ per row.
    pub fn verify_layer_drift(&mut self, tokens: &[i32], at: usize, rows: usize, forced: bool) -> Result<Vec<LayerDrift>> {
        if self.is_ark_gdn() {
            return Err("verify_layer_drift is not supported with --ark-gdn".into());
        }
        if at == 0 || rows == 0 || at + rows > tokens.len() || at + rows > self.max_ctx() {
            return Err("invalid verify drift range".into());
        }
        self.prefill_only(&tokens[..at])?;
        let mut snapshot = Snapshot::new(&self.model.dev, &self.state)?;
        snapshot.save(&self.model.dev, &self.state)?;
        let mut single = Vec::with_capacity(rows);
        for j in 0..rows {
            single.push(self.model.forward_trace(&mut self.state, &tokens[at + j..at + j + 1], None)?);
        }
        snapshot.restore(&self.model.dev, &mut self.state)?;
        self.model.dev.exact_rows.set(exact_verify());
        let wide = self.model.forward_trace(&mut self.state, &tokens[at..at + rows], forced.then_some(&single[..]));
        self.model.dev.exact_rows.set(false);
        let wide = wide?;
        let mut out = Vec::new();
        for (k, (layer, point, a)) in wide.iter().enumerate() {
            let width = a.len() / rows;
            for (row, b) in single.iter().enumerate() {
                let (layer_b, point_b, b) = &b[k];
                debug_assert_eq!((layer, point), (layer_b, point_b));
                let a = &a[row * width..(row + 1) * width];
                let mut drift = LayerDrift { layer: *layer, point, row, max_diff: 0., max_abs: 0., differing: 0 };
                for (x, y) in a.iter().zip(b) {
                    if x.to_bits() != y.to_bits() {
                        drift.differing += 1;
                    }
                    drift.max_diff = drift.max_diff.max((x - y).abs());
                    drift.max_abs = drift.max_abs.max(y.abs());
                }
                out.push(drift);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Flash-Next weights, GPU and M3TIS_QWEN4_MTP=1"]
    fn tiered_speculation_commits_only_kept_rows_and_resets_both_caches() -> Result<()> {
        use m3tis_cuda::tiered_kv::ColdKvFormat;
        let cfg = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 65, 2048);
        let opts = LoadOptions {
            max_ctx: 4096, prefill_batch: 256, vram_gib: Some(1.8), ram_gib: 1.0,
            tiered_kv: cfg, ..Default::default()
        };
        let (model, opts) = super::super::parity::load_model_with(4, opts)?;
        let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
        let mtp_frontier = |model: &Qwen4ExpModel| {
            let MixerState::Attn { kv, .. } = model.mtp.as_ref().unwrap().state_ref().unwrap()
                else { panic!("MTP needs a KV cache") };
            (kv.hot_cap, kv.cold_end())
        };
        let (cap, _) = mtp_frontier(&engine.model);
        assert!(cap < opts.max_ctx);
        assert_eq!(engine.model.mtp_room(cap), opts.max_ctx - cap - mtp::position_shift());

        let boundary = cfg.n_sink + cfg.hot_window + cfg.flush_block;
        let pos = boundary - 2;
        let prompt = vec![42; pos];
        let tiles = engine.model.prefill_streams(&mut engine.state, &prompt)?;
        let stride = engine.model.dev.dims.hd * 4;
        let mut off = 0;
        for tile in tiles {
            let rows = tile.len() / stride;
            for j in (0..rows).step_by(CHUNK) {
                let n = CHUNK.min(rows-j);
                engine.model.mtp_forward(tile.at(j*stride), &prompt[off+j..off+j+n], off+j, false, true)?;
            }
            off += rows;
        }
        assert_eq!(engine.state.tile_rows(pos, 8), 2);
        assert_eq!(engine.state.tile_rows(boundary, 256), cfg.flush_block);
        assert_eq!(engine.state.first_kv().unwrap().cold_end(), 0);
        assert_eq!(mtp_frontier(&engine.model).1, 0);
        let rows = [42; 8];
        engine.mtp_snapshot.as_mut().unwrap().save(&engine.model.dev, &engine.state)?;
        let x = engine.verify_rows(&rows)?;
        engine.check_decode()?;
        assert_eq!(engine.state.first_kv().unwrap().cold_end(), 0);
        engine.model.mtp_forward_fast(x.ptr(), &rows, pos, false, false, false)?;
        assert_eq!(mtp_frontier(&engine.model).1, 0);
        let graph = matches!(x, Stacks::Graph(_));
        engine.commit_verified(pos, &rows, 1, graph)?;
        assert_eq!(engine.state.position, boundary - 1);
        assert_eq!(engine.state.first_kv().unwrap().cold_end(), 0);
        let stack = engine.model.forward(&mut engine.state, &rows[..1])?;
        let end = cfg.n_sink + cfg.flush_block;
        assert_eq!(engine.state.first_kv().unwrap().cold_end(), end);
        engine.model.mtp_forward_fast(x.ptr(), &rows[..2], pos, false, false, true)?;
        assert_eq!(mtp_frontier(&engine.model).1, end);
        assert_eq!(stack.len(), stride);
        engine.reset()?;
        assert_eq!(engine.state.first_kv().unwrap().cold_end(), 0);
        assert_eq!(mtp_frontier(&engine.model).1, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires Flash-Next weights, GPU and M3TIS_QWEN4_MTP=1"]
    fn tiered_teacher_forced_and_mtp_acceptance_span_prefill_batches() -> Result<()> {
        use m3tis_cuda::tiered_kv::ColdKvFormat;
        let split = PREFILL_BATCH + 1;
        let tokens = vec![42; split + 3];
        let opts = LoadOptions {
            max_ctx: tokens.len() + 8, prefill_batch: 256, vram_gib: Some(1.8), ram_gib: 1.0,
            tiered_kv: TieredKvConfig::tiered(ColdKvFormat::Int8, 65, 2048),
            ..Default::default()
        };
        let (model, opts) = super::super::parity::load_model_with(4, opts)?;
        let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
        let mut seen = Vec::new();
        engine.teacher_forced(&tokens, split, PREFILL_BATCH, &mut |pos, logits, decode| {
            assert_eq!(logits.len(), VOCAB);
            assert!(logits.iter().all(|v| v.is_finite()));
            seen.push((pos, decode));
            Ok(())
        })?;
        assert_eq!(seen, [(PREFILL_BATCH - 1, false), (split, true), (split + 1, true), (split + 2, true)]);
        let sample = engine.mtp_acceptance(&tokens, split - 2, split + 1, 2)?;
        assert_eq!(sample.positions, 3);
        assert_eq!(sample.accepted.len(), 2);
        assert!(sample.accepted[1] <= sample.accepted[0] && sample.accepted[0] <= sample.positions);
        let Some(MixerState::Attn { kv, .. }) = engine.model.mtp.as_ref().and_then(|mtp| mtp.state_ref())
            else { panic!("expected MTP KV") };
        assert!(kv.cold_end() > 0 && engine.state.first_kv().unwrap().cold_end() > 0);
        Ok(())
    }

    #[test]
    fn adaptive_mtp_pauses_on_low_acceptance_and_reprobes() {
        let mut ctrl = AdaptiveMtp::new(true);
        assert!(!ctrl.is_paused());
        for _ in 0..4 {
            ctrl.observe_round(0, 2, 2, false);
            assert!(!ctrl.is_paused(), "must wait MIN_ROUNDS before pausing");
        }
        ctrl.observe_round(0, 2, 2, false);
        assert!(ctrl.is_paused(), "pauses once EMA drops below threshold");
        for _ in 0..AdaptiveMtp::PAUSE_TOKENS {
            assert!(ctrl.is_paused());
            ctrl.tick_serial_step();
        }
        assert!(!ctrl.is_paused(), "resumes for re-probe after PAUSE_TOKENS");
        ctrl.observe_round(2, 2, 2, false);
        assert!(!ctrl.is_paused(), "high-acceptance re-probe keeps MTP active");
    }

    #[test]
    fn adaptive_mtp_scales_threshold_for_tau_truncated_rounds() {
        // Formula: 1.0 + (base - 1.0) * (drafted / k) when drafted < k.
        let dense_scaled = AdaptiveMtp::scaled_threshold(AdaptiveMtp::PAUSE_EMA_DENSE, 1, 3);
        let sparse_scaled = AdaptiveMtp::scaled_threshold(AdaptiveMtp::PAUSE_EMA_SPARSE, 1, 3);
        assert!((dense_scaled - (1.0 + 0.45 / 3.0)).abs() < 1e-12);
        assert!((sparse_scaled - (1.0 + 0.85 / 3.0)).abs() < 1e-12);
        assert_eq!(
            AdaptiveMtp::scaled_threshold(AdaptiveMtp::PAUSE_EMA_SPARSE, 3, 3),
            AdaptiveMtp::PAUSE_EMA_SPARSE
        );

        // Tau-truncated rounds drafting 1 token with accepted = 1 (yield 2.0/2.0) must NEVER pause
        // on either dense or sparse positions, even over many consecutive rounds.
        let mut dense_ctrl = AdaptiveMtp::new(true);
        let mut sparse_ctrl = AdaptiveMtp::new(true);
        for _ in 0..32 {
            dense_ctrl.observe_round(1, 1, 3, false);
            sparse_ctrl.observe_round(1, 1, 3, true);
            assert!(!dense_ctrl.is_paused());
            assert!(!sparse_ctrl.is_paused());
        }

        // Even 50% acceptance (yield 1.5/2.0) on drafted=1, k=4 sparse rounds stays unpaused
        // because scaled threshold is 1.0 + 0.85/4 = 1.2125 < 1.5 (unscaled 1.85 would pause!).
        let mut half_ctrl = AdaptiveMtp::new(true);
        for i in 0..24 {
            half_ctrl.observe_round(i % 2, 1, 4, true);
            assert!(!half_ctrl.is_paused(), "round {i}: false pause on tau-truncated round");
        }

        // Genuine 0% acceptance (yield 1.0/2.0) still pauses properly even when drafted=1.
        let mut fail_ctrl = AdaptiveMtp::new(true);
        for _ in 0..16 {
            fail_ctrl.observe_round(0, 1, 3, false);
        }
        assert!(fail_ctrl.is_paused(), "0% accept should still pause on truncated rounds");

        // S3 regression: after pausing on a sparse 1-draft round (k=3), a full 3-draft retry
        // yielding 2 tokens (margin +0.15 > 0) must stay active instead of falsely re-pausing.
        let mut mixed_ctrl = AdaptiveMtp::new(true);
        for _ in 0..12 {
            mixed_ctrl.observe_round(0, 1, 3, true);
        }
        assert!(mixed_ctrl.is_paused(), "must pause on repeated 0-accept sparse 1-draft rounds");
        for _ in 0..AdaptiveMtp::PAUSE_TOKENS {
            mixed_ctrl.tick_serial_step();
        }
        assert!(!mixed_ctrl.is_paused());
        mixed_ctrl.observe_round(1, 3, 3, true);
        assert!(
            !mixed_ctrl.is_paused(),
            "positive-margin full retry (2.0 > 1.85) after 1-draft pause must not re-pause"
        );
    }

    #[test]
    fn speculative_rejection_preserves_target_distribution() {
        // Target p = [0.6, 0.3, 0.1], draft q = [0.2, 0.5, 0.3]: empirical output of 1-draft
        // rejection sampling must match target p closely over 40,000 trials.
        let target_logits = vec![
            0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln(),
            0.25f32.ln(), 0.5f32.ln(), 0.25f32.ln(),
        ];
        let q0 = vec![0.2f64, 0.5, 0.3];
        let mut counts = [0usize; 3];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let trials = 40_000usize;
        for _ in 0..trials {
            let d = sample_from_probs(&q0, &mut rng);
            let (acc, bonus) = speculative_reject_sample(
                &[d],
                &[q0.clone()],
                &target_logits,
                3,
                1.0,
                1.0,
                &mut rng,
            );
            let tok0 = if acc >= 1 { d } else { bonus };
            counts[tok0 as usize] += 1;
        }
        let f0 = counts[0] as f64 / trials as f64;
        let f1 = counts[1] as f64 / trials as f64;
        let f2 = counts[2] as f64 / trials as f64;
        assert!((f0 - 0.6).abs() < 0.015, "p[0]={f0:.4}");
        assert!((f1 - 0.3).abs() < 0.015, "p[1]={f1:.4}");
        assert!((f2 - 0.1).abs() < 0.015, "p[2]={f2:.4}");
    }

    #[test]
    fn filtered_softmax_matches_scalar_top_p_on_flat_tail() {
        // Exact scenario: token 0 has mass 0.80, remaining 0.20 spread uniformly over 248,319
        // tail tokens at temperature=1.0, top_p=0.95 -> tail mass after truncation must be
        // 0.15 / 0.95 = 15.79%, matching scalar `sample_next_token`.
        let vocab = VOCAB;
        let tail_logit = ((0.2f64 / (vocab - 1) as f64) / 0.8f64).ln() as f32;
        let mut logits = vec![tail_logit; vocab];
        logits[0] = 0.0;
        let probs = filtered_softmax(&logits, 1.0, 0.95);
        let tail_mass: f64 = probs[1..].iter().sum();
        let expected_tail = 0.15 / 0.95;
        assert!(
            (tail_mass - expected_tail).abs() < 1e-3,
            "flat-tail mass {tail_mass:.5} diverged from scalar top_p {expected_tail:.5}"
        );
    }

    #[test]
    fn sample_from_probs_reaches_final_tokens_on_uniform_full_vocab() {
        let logits = vec![0.0f32; VOCAB];
        let probs = filtered_softmax(&logits, 1.0, 1.0);
        // Largest 53-bit draw `(2^53 - 1) / 2^53` must select the final token (`VOCAB - 1`),
        // not truncate short of the last 725 tokens due to f32 subtraction drift.
        let max_u = ((1u64 << 53) - 1) as f64 / ((1u64 << 53) as f64);
        assert_eq!(sample_from_probs_with_u(&probs, max_u), (VOCAB - 1) as i32);
        // Check a point inside the last 725 tokens is reachable cleanly.
        let near_end_u = ((VOCAB - 10) as f64 + 0.5) / (VOCAB as f64);
        assert_eq!(sample_from_probs_with_u(&probs, near_end_u), (VOCAB - 10) as i32);
    }

    #[test]
    fn speculative_rejection_never_accepts_zero_target_prob_on_zero_draw() {
        // RNG state `0xbe6df32f185a864d` produces an exact 0.0 draw from `next_rand_f64`.
        // Strict `<` in `u * qt < pt` must reject a drafted token whose target probability is 0.
        let mut probe = 0xbe6df32f_185a864du64;
        assert_eq!(next_rand_f64(&mut probe), 0.0);

        let target_logits = vec![
            f32::NEG_INFINITY, 0.0, // row 0: p = [0.0, 1.0]
            0.0, f32::NEG_INFINITY, // row 1 (bonus row if accepted)
        ];
        let q0 = vec![1.0f64, 0.0];
        let mut rng = 0xbe6df32f_185a864du64;
        let (acc, bonus) = speculative_reject_sample(
            &[0],
            &[q0],
            &target_logits,
            2,
            1.0,
            1.0,
            &mut rng,
        );
        assert_eq!(acc, 0, "zero target-probability token must never be accepted on u == 0");
        assert_eq!(bonus, 1);
    }

    #[test]
    fn sparse_speculative_rejection_preserves_target_distribution_and_rejects_zero_prob() {
        let target_logits = vec![
            0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln(),
            0.25f32.ln(), 0.5f32.ln(), 0.25f32.ln(),
        ];
        // Draft puts mass only on top-2 tokens [0, 1] (`q = [0.25, 0.75]`, zero on token 2).
        let q_sparse = vec![(0usize, 0.25f64), (1usize, 0.75f64)];
        let q_dense = vec![0.25f64, 0.75, 0.0];
        let mut counts = [0usize; 3];
        let mut rng = 0x5555_1234_ABCD_EF01u64;
        let trials = 40_000usize;
        for _ in 0..trials {
            let d = sample_from_probs(&q_dense, &mut rng);
            let (acc, bonus) = speculative_reject_sample_sparse(
                &[d],
                &[q_sparse.clone()],
                &target_logits,
                3,
                1.0,
                1.0,
                &mut rng,
            );
            let tok0 = if acc >= 1 { d } else { bonus };
            counts[tok0 as usize] += 1;
        }
        let f0 = counts[0] as f64 / trials as f64;
        let f1 = counts[1] as f64 / trials as f64;
        let f2 = counts[2] as f64 / trials as f64;
        assert!((f0 - 0.6).abs() < 0.015, "p[0]={f0:.4}");
        assert!((f1 - 0.3).abs() < 0.015, "p[1]={f1:.4}");
        assert!((f2 - 0.1).abs() < 0.015, "p[2]={f2:.4}");

        let mut zero_rng = 0xbe6df32f_185a864du64;
        let zero_target = vec![f32::NEG_INFINITY, 0.0, 0.0, f32::NEG_INFINITY];
        let (acc, bonus) = speculative_reject_sample_sparse(
            &[0],
            &[vec![(0usize, 1.0f64)]],
            &zero_target,
            2,
            1.0,
            1.0,
            &mut zero_rng,
        );
        assert_eq!(acc, 0);
        assert_eq!(bonus, 1);
    }

    #[test]
    fn speculative_rejection_samples_tiny_positive_residual_without_zero_mass_fallback() {
        // Target p = [0.5, 0.5]; draft q puts 5.68e-14 extra mass on token 0 so residual is
        // [0.0, 5.68e-14] (positive exclusively on token 1, well below 1e-12).
        // Whenever token 0 is rejected, the bonus token MUST be token 1, never token 0.
        let eps = 5.68e-14f64;
        let q0 = 0.5 + eps;
        let q1 = 0.5 - eps;
        let target_logits = vec![
            0.0f32, 0.0, // row 0: p = [0.5, 0.5]
            0.0, 0.0,    // row 1
        ];
        // Invert xorshift64(13, 7, 17) so the first draw is `(2^53 - 1) / 2^53` (guaranteed to
        // reject token 0 because `u * (0.5 + 5.68e-14) > 0.5`), while varying the low 11 bits
        // explores different second draws (including draws `< 0.5` where fallback to `p` returns 0).
        fn inv_xorshift64(mut y: u64) -> u64 {
            y ^= y << 17;
            y ^= y << 34;
            y ^= y >> 7;
            y ^= y >> 14;
            y ^= y >> 28;
            y ^= y >> 56;
            y ^= y << 13;
            y ^= y << 26;
            y ^= y << 52;
            y
        }
        let mut saw_low_second_draw = false;
        for low in 0u64..128 {
            let seed = inv_xorshift64(u64::MAX - low);
            let mut probe = seed;
            let u1 = next_rand_f64(&mut probe);
            let u2 = next_rand_f64(&mut probe);
            assert!(u1 * q0 >= 0.5, "first draw must reject token 0");
            if u2 < 0.5 {
                saw_low_second_draw = true;
            }

            let mut rng_s = seed;
            let (acc_s, bonus_s) = speculative_reject_sample_sparse(
                &[0],
                &[vec![(0usize, q0), (1usize, q1)]],
                &target_logits,
                2,
                1.0,
                1.0,
                &mut rng_s,
            );
            assert_eq!(acc_s, 0);
            assert_eq!(bonus_s, 1, "sparse rejection emitted zero-residual token 0");

            let mut rng_d = seed;
            let (acc_d, bonus_d) = speculative_reject_sample(
                &[0],
                &[vec![q0, q1]],
                &target_logits,
                2,
                1.0,
                1.0,
                &mut rng_d,
            );
            assert_eq!(acc_d, 0);
            assert_eq!(bonus_d, 1, "dense rejection emitted zero-residual token 0");
        }
        assert!(saw_low_second_draw, "must cover bonus draws < 0.5 that would trigger fallback bug");
    }
}
