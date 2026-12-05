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
pub(super) struct Snapshot {
    gdn: Vec<Option<(DeviceBuf, DeviceBuf)>>,
    ple: DeviceBuf,
    history: [i32; 2],
    position: usize,
}

impl Snapshot {
    /// About 115 MB in 73 buffers; the engine keeps one for generate_mtp (`mtp_snapshot`).
    pub(super) fn new(d: &Device, st: &Qwen4ExpState) -> Result<Self> {
        let gdn = st.mixers.iter().map(|m| match m {
            MixerState::Gdn { conv, recurrent } =>
                Ok(Some((d.ctx.alloc_device(conv.len())?, d.ctx.alloc_device(recurrent.len())?))),
            MixerState::Attn { .. } => Ok(None),
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { gdn, ple: d.ctx.alloc_device(st.ple_conv.len())?, history: st.history, position: st.position })
    }

    fn copy(d: &Device, st: &Qwen4ExpState, snap: &Snapshot, save: bool) -> Result<()> {
        let pair = |live: &DeviceBuf, saved: &DeviceBuf| if save {
            d.s.dtod_async(saved.ptr(), live.ptr(), live.len())
        } else {
            d.s.dtod_async(live.ptr(), saved.ptr(), live.len())
        };
        for (m, saved) in st.mixers.iter().zip(&snap.gdn) {
            if let (MixerState::Gdn { conv, recurrent }, Some((c, r))) = (m, saved) {
                pair(conv, c)?;
                pair(recurrent, r)?;
            }
        }
        pair(&st.ple_conv, &snap.ple)?;
        Ok(())
    }

    fn save(&mut self, d: &Device, st: &Qwen4ExpState) -> Result<()> {
        Self::copy(d, st, self, true)?;
        self.history = st.history;
        self.position = st.position;
        Ok(())
    }

    fn restore(&self, d: &Device, st: &mut Qwen4ExpState) -> Result<()> {
        Self::copy(d, st, self, false)?;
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

impl Qwen4ExpModel {
    /// `forward` for verify rows: INT8 hyper-connection sites run the one-row kernels per row
    /// (see `Device::exact_rows`), so every row matches a one-row decode forward bit for bit.
    pub(super) fn verify(&mut self, st: &mut Qwen4ExpState, tokens: &[i32]) -> Result<DeviceBuf> {
        self.dev.exact_rows.set(exact_verify());
        let x = self.forward(st, tokens);
        self.dev.exact_rows.set(false);
        x
    }

    /// Logits of one row of a verify forward. The final site mixes it alone, through the same
    /// one-row kernels as decode, so this step matches decode bit for bit.
    pub(super) fn row_scores(&self, x: CuDevicePtr, row: usize) -> Result<Temporary> {
        let d = &self.dev;
        let one = d.temp(HD * 4)?;
        d.s.dtod_async(one.ptr(), x + (row * HD * 4) as CuDevicePtr, HD * 4)?;
        let (mixed, _) = d.mix(&one, &self.final_site, 1)?;
        self.device_logits_row(&mixed, 0)
    }

    /// Catch the MTP block up on `tokens.len()` rows starting at `pos` (`stacks` are the
    /// trunk stacks of those rows; `tokens` the tokens after them), then chain `k - 1` more
    /// drafts from its own output. Returns the k drafts, or fewer at the end of the MTP cache.
    fn mtp_drafts(&mut self, stacks: CuDevicePtr, tokens: &[i32], pos: usize, k: usize) -> Result<Vec<i32>> {
        if tokens.len() > self.mtp_room(pos) {
            return Ok(Vec::new());
        }
        let mut drafts = Vec::with_capacity(k);
        let mut done = 0;
        let mut last = None;
        while done < tokens.len() {
            let r = (tokens.len() - done).min(CHUNK);
            let end = done + r == tokens.len();
            let (x, draft) = self.mtp_forward(stacks + (done * HD * 4) as u64, &tokens[done..done + r], pos + done, end)?;
            last = Some((x, r));
            if end {
                drafts.push(draft.expect("MTP draft"));
            }
            done += r;
        }
        let (mut x, mut r) = last.ok_or("empty MTP catch-up")?;
        let mut at = pos + tokens.len();
        while drafts.len() < k && self.mtp_room(at) > 0 {
            let previous = *drafts.last().unwrap();
            let (next, draft) = self.mtp_forward(x.at((r - 1) * HD * 4), &[previous], at, true)?;
            drafts.push(draft.expect("MTP draft"));
            x = next;
            r = 1;
            at += 1;
        }
        Ok(drafts)
    }
}

impl Qwen4ExpEngine {
    /// Advance the state by verify rows (see `verify_graph`). Call `check_decode` after
    /// reading anything computed from the stacks.
    pub(super) fn verify_rows(&mut self, tokens: &[i32]) -> Result<Stacks> {
        match &mut self.graphs {
            Some(graphs) if verify_graph() && tokens.len() <= MAX_VERIFY_GRAPH_ROWS =>
                Ok(Stacks::Graph(graphs.rows(&mut self.model, &mut self.state, tokens)?)),
            _ => Ok(Stacks::Eager(self.model.verify(&mut self.state, tokens)?)),
        }
    }

    /// Capture the verify graphs up to `widest` rows before a timed section.
    fn prepare_verify(&mut self, widest: usize) -> Result<()> {
        if let (Some(graphs), true) = (&mut self.graphs, verify_graph()) {
            graphs.prepare_verify(&mut self.model, &mut self.state, 2..=widest.min(MAX_VERIFY_GRAPH_ROWS))?;
        }
        Ok(())
    }

    /// Greedy decode with MTP drafts (`M3TIS_QWEN4_MTP=1`; k comes from `M3TIS_QWEN4_MTP_K` if set,
    /// else `max_drafts` clamped to `1..=MAX_K`). Emits the same tokens as greedy decode.
    pub(super) fn generate_mtp(&mut self, prompt: &[i32], limit: usize, max_drafts: usize,
                               on_token: &mut dyn FnMut(i32) -> bool,
                               result: &mut GenerateResult) -> Result<()> {
        let k = env_mtp_k().unwrap_or(max_drafts).clamp(1, MAX_K);
        self.prepare_verify(k + 1)?;
        let start = Instant::now();
        let use_cache = self.prefix_cache.enabled();
        let hit = if use_cache {
            self.prefix_cache
                .prepare_prefix(&mut self.model, &mut self.state, prompt, &[], true)?
        } else {
            prefix_cache::PrefixHit {
                cached_len: 0,
                from_disk: false,
                rope_delta: 0,
                last_logits: None,
                last_stack: None,
            }
        };
        result.prefix_cached_tokens = hit.cached_len;
        result.prefix_from_disk = hit.from_disk;
        if hit.cached_len == 0 {
            self.reset()?;
        }
        let n = prompt.len();
        // Prefill the way generate_stream does, keeping every row's stack for the MTP block.
        let last_stack = self.model.dev.ctx.alloc_device(HD * 4)?;
        let mut token = if hit.cached_len == n {
            let logits = hit.last_logits.expect("exact MTP prefix hit must include last_logits");
            let stack_host = hit.last_stack.expect("exact MTP prefix hit must include last_stack");
            unsafe {
                self.model.dev.s.htod_async(
                    last_stack.ptr(),
                    stack_host.as_ptr().cast(),
                    HD * 4,
                )?;
            }
            self.model.dev.s.synchronize()?;
            argmax_host(&logits)
        } else {
            if hit.cached_len > 0 {
                // Bridge the cached boundary row (`cached_len - 1`) paired with `prompt[cached_len]`.
                let stack_host = hit.last_stack.expect("partial MTP prefix hit must include last_stack");
                unsafe {
                    self.model.dev.s.htod_async(
                        last_stack.ptr(),
                        stack_host.as_ptr().cast(),
                        HD * 4,
                    )?;
                }
                self.model.dev.s.synchronize()?;
                self.model.mtp_forward(
                    last_stack.ptr(),
                    &prompt[hit.cached_len..hit.cached_len + 1],
                    hit.cached_len - 1,
                    false,
                )?;
            }
            let mut first = None;
            let mut base = hit.cached_len;
            for tokens in prompt[hit.cached_len..].chunks(self.chunk) {
                let tiles = if tokens.len() <= CHUNK {
                    vec![self.model.forward(&mut self.state, tokens)?]
                } else {
                    self.model.prefill_streams(&mut self.state, tokens)?
                };
                let mut row = base;
                for x in &tiles {
                    let rows = x.len() / (HD * 4);
                    // Rows whose next token is still in the prompt; the last prompt row waits for
                    // the first generated token.
                    let ready = rows.min(n - 1 - row);
                    let mut p = 0;
                    while p < ready {
                        let r = (ready - p).min(CHUNK);
                        self.model.mtp_forward(x.at(p * HD * 4), &prompt[row + p + 1..row + p + 1 + r], row + p, false)?;
                        p += r;
                    }
                    row += rows;
                }
                base += tokens.len();
                if self.state.position == n {
                    let last = tiles.last().expect("prefill tile");
                    let rows = last.len() / (HD * 4);
                    // prefill_batch hands the last partial tile (not the whole stream) to the head.
                    let tail_rows = (tokens.len() - 1) % CHUNK + 1;
                    let tail = self.model.dev.ctx.alloc_device(tail_rows * HD * 4)?;
                    self.model.dev.s.dtod_async(tail.ptr(), last.at((rows - tail_rows) * HD * 4), tail_rows * HD * 4)?;
                    let (mixed, _) = self.model.dev.mix(&tail, &self.model.final_site, tail_rows)?;
                    self.model.dev.s.dtod_async(last_stack.ptr(), last.at((rows - 1) * HD * 4), HD * 4)?;
                    if use_cache {
                        let scores = self.model.device_logits_row(&mixed, tail_rows - 1)?;
                        let host_logits = self.model.dev.read::<f32>(&scores)?;
                        let stack_host = self.model.dev.read::<f32>(&last_stack)?;
                        let mtp_pos = n.saturating_sub(1) + mtp::position_shift();
                        first = Some(argmax_host(&host_logits));
                        self.prefix_cache.record_live_after_prefill(
                            prompt,
                            &[],
                            0,
                            Some(host_logits.clone()),
                            Some(stack_host.clone()),
                            Some(mtp_pos),
                        );
                        self.prefix_cache.save_current(
                            &self.model,
                            &self.state,
                            prompt,
                            &[],
                            0,
                            Some(host_logits),
                            Some(stack_host),
                            Some(mtp_pos),
                        )?;
                    } else {
                        first = Some(self.model.greedy_row(&mixed, tail_rows - 1)?);
                    }
                }
            }
            first.expect("nonempty Flash-Next prompt")
        };
        result.prefill_secs = start.elapsed().as_secs_f64();
        // Once speculative drafts advance the MTP KV past the prompt boundary, invalidate live
        // state (the clean post-prefill snapshot remains cached in RAM and on NVMe disk).
        self.prefix_cache.invalidate_live();
        let start = Instant::now();
        let stats = &mut result.spec_stats;
        if self.mtp_snapshot.is_none() {
            self.mtp_snapshot = Some(Snapshot::new(&self.model.dev, &self.state)?);
        }
        // The pending MTP input: trunk stacks and the tokens after them, from position `from`.
        let mut drafts = {
            let t = Instant::now();
            let drafts = self.model.mtp_drafts(last_stack.ptr(), &[token], n - 1, k)?;
            stats.draft_secs += t.elapsed().as_secs_f64();
            drafts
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
            // Verify the pending token and as many drafts as the limit and context leave room for.
            let room = (limit - result.generated_tokens.len()).min(self.max_ctx() - self.state.position - 1);
            let drafted = drafts.len().min(room);
            let mut rows = Vec::with_capacity(drafted + 1);
            rows.push(token);
            rows.extend_from_slice(&drafts[..drafted]);
            let position = self.state.position;
            let t = Instant::now();
            if drafted > 0 {
                self.mtp_snapshot.as_mut().expect("MTP snapshot").save(&self.model.dev, &self.state)?;
            }
            let x = self.verify_rows(&rows)?;
            let mut accepted = 0;
            let bonus = loop {
                let pick = self.model.greedy(&*self.model.row_scores(x.ptr(), accepted)?)?;
                if accepted < drafted && pick == drafts[accepted] {
                    accepted += 1;
                } else {
                    break pick;
                }
            };
            self.check_decode()?;
            stats.verify_secs += t.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.total_drafted += drafted;
            stats.total_accepted += accepted;
            result.decode_steps += 1;
            if accepted < drafted {
                let t = Instant::now();
                self.mtp_snapshot.as_ref().expect("MTP snapshot").restore(&self.model.dev, &mut self.state)?;
                // A narrower width than the verify, so its graph leaves the verify stacks intact.
                self.verify_rows(&rows[..accepted + 1])?;
                stats.commit_secs += t.elapsed().as_secs_f64();
            }
            // Emit the accepted drafts; the bonus becomes the next pending token.
            let mut stopped = false;
            for &draft in &drafts[..accepted] {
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
            if stopped {
                break;
            }
            token = bonus;
            let t = Instant::now();
            let mut next = rows[1..accepted + 1].to_vec();
            next.push(bonus);
            drafts = self.model.mtp_drafts(x.ptr(), &next, position, k)?;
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
        for i in 0..self.layers.len() {
            if i == 1 {
                let packed = pending.take().expect("layer one n-grams").finish(&mut st.history)?;
                self.apply_ple_rows(&x, &packed, st)?;
                point(&mut out, i, "ple", x.ptr(), r * HD)?;
            }
            let d = &self.dev;
            let l = &self.layers[i];
            let (mixed, post) = d.mix_after(&x, &l.attn_site, r, None, None)?;
            let post = post.expect("attention site post");
            point(&mut out, i, "attn_in", mixed.ptr(), r * D)?;
            point(&mut out, i, "attn_post", post.ptr(), r * 4)?;
            let mixer = d.mixer(&mixed, &l.mixer, &mut st.mixers[i], r, st.position)?;
            point(&mut out, i, "mixer", mixer.ptr(), r * D)?;
            let (y, next) = d.mix_after(&x, &l.mlp_site, r, Some((post.ptr(), mixer.ptr())), None)?;
            let next = next.expect("MLP site post");
            point(&mut out, i, "x_mid", x.ptr(), r * HD)?;
            point(&mut out, i, "mlp_in", y.ptr(), r * D)?;
            point(&mut out, i, "mlp_post", next.ptr(), r * 4)?;
            let (o, routes) = d.moe(&y, &l.moe, &mut self.moe, i, r)?;
            out.push((i, "routes", routes.iter().map(|&id| id as f32).collect()));
            point(&mut out, i, "moe", o.ptr(), r * D)?;
            d.op.apply(&d.s, x.ptr(), next.ptr(), o.ptr(), D, r * HD)?;
            point(&mut out, i, "x", x.ptr(), r * HD)?;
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
        for (c, chunk) in tokens[split..].chunks(rows).enumerate() {
            if let Some(s) = snapshot.as_mut() {
                s.save(&self.model.dev, &self.state)?;
            }
            let x = self.verify_rows(chunk)?;
            for row in 0..chunk.len() {
                let scores = self.model.row_scores(x.ptr(), row)?;
                on_logits(split + c * rows + row, &self.model.dev.read::<f32>(&scores)?, true)?;
            }
            self.check_decode()?;
            if let Some(s) = snapshot.as_ref() {
                s.restore(&self.model.dev, &mut self.state)?;
                for &token in chunk {
                    self.model.forward(&mut self.state, &[token])?;
                }
            }
        }
        Ok(())
    }

    /// Prefill `tokens[..at]`, then time `n` verify forwards of each width in `widths` from that
    /// same state: the trunk forward, every row's final mix and logits, and a device argmax.
    /// One untimed forward per width first loads its experts. Each width runs after a 200 ms idle
    /// gap so a trace can split the phases.
    /// Returns the mean wall milliseconds per forward for each width.
    pub fn verify_timing(&mut self, tokens: &[i32], at: usize, n: usize, widths: &[usize]) -> Result<Vec<f64>> {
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
                for row in 0..rows {
                    let scores = self.model.row_scores(x.ptr(), row)?;
                    self.model.greedy(&scores)?;
                }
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
