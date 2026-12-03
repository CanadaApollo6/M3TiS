//! Live and last-request speed stats behind `GET /stats`, read by the `metis` Pi status bar.

use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Exact engine numbers for one finished request.
#[derive(Clone, Copy, Default)]
pub struct Last {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub from_disk: bool,
    pub prefill_secs: f64,
    pub prefill_tps: f64,
    pub gen_tokens: usize,
    pub decode_secs: f64,
    pub decode_tps: f64,
    /// Tokens per draft-and-verify round; 0 when no drafter ran.
    pub tok_per_round: f64,
    /// Accepted draft tokens over drafted tokens, in percent; 0 when no drafter ran.
    pub accept_pct: f64,
    pub vram_hit_pct: f64,
    pub disk_gb: f64,
}

struct State {
    active: bool,
    started: Option<Instant>,
    first_token: Option<Instant>,
    prompt_tokens: usize,
    gen_tokens: usize,
    last: Option<Last>,
    last_unix: u64,
    requests: u64,
    total_prompt: u64,
    total_gen: u64,
    total_decode_secs: f64,
}

static STATE: Mutex<State> = Mutex::new(State {
    active: false,
    started: None,
    first_token: None,
    prompt_tokens: 0,
    gen_tokens: 0,
    last: None,
    last_unix: 0,
    requests: 0,
    total_prompt: 0,
    total_gen: 0,
    total_decode_secs: 0.0,
});

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut s)
}

/// Marks a streamed request as running until the returned guard drops.
pub fn begin(prompt_tokens: usize) -> Guard {
    with(|s| {
        s.active = true;
        s.started = Some(Instant::now());
        s.first_token = None;
        s.prompt_tokens = prompt_tokens;
        s.gen_tokens = 0;
    });
    Guard
}

/// Counts one generated token of the running request.
pub fn token() {
    with(|s| {
        if s.first_token.is_none() {
            s.first_token = Some(Instant::now());
        }
        s.gen_tokens += 1;
    });
}

pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        with(|s| s.active = false);
    }
}

/// Stores the finished request's engine numbers and adds it to the session totals.
pub fn record(last: Last) {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    with(|s| {
        s.last = Some(last);
        s.last_unix = now;
        s.requests += 1;
        s.total_prompt += last.prompt_tokens as u64;
        s.total_gen += last.gen_tokens as u64;
        s.total_decode_secs += last.decode_secs;
    });
}

/// The `/stats` body.
pub fn json(model: &str, max_ctx: usize) -> String {
    with(|s| {
        let now = Instant::now();
        let elapsed = s.started.map_or(0.0, |t| now.duration_since(t).as_secs_f64());
        let (phase, live_tps) = match (s.active, s.first_token) {
            (false, _) => ("idle", 0.0),
            (true, None) => ("prefill", 0.0),
            (true, Some(t)) => {
                let secs = now.duration_since(t).as_secs_f64();
                // The first token ends prefill, so it is not part of the decode rate.
                let rate = if secs > 0.05 { s.gen_tokens.saturating_sub(1) as f64 / secs } else { 0.0 };
                ("decode", rate)
            }
        };
        let last = match s.last {
            Some(l) => format!(
                r#"{{"prompt_tokens":{},"cached_tokens":{},"from_disk":{},"prefill_secs":{:.3},"prefill_tps":{:.1},"gen_tokens":{},"decode_secs":{:.3},"decode_tps":{:.2},"tok_per_round":{:.2},"accept_pct":{:.1},"vram_hit_pct":{:.1},"disk_gb":{:.3},"finished_unix":{}}}"#,
                l.prompt_tokens,
                l.cached_tokens,
                l.from_disk,
                l.prefill_secs,
                l.prefill_tps,
                l.gen_tokens,
                l.decode_secs,
                l.decode_tps,
                l.tok_per_round,
                l.accept_pct,
                l.vram_hit_pct,
                l.disk_gb,
                s.last_unix
            ),
            None => "null".to_owned(),
        };
        format!(
            r#"{{"model":{},"max_ctx":{max_ctx},"live":{{"phase":"{phase}","elapsed_secs":{elapsed:.2},"prompt_tokens":{},"gen_tokens":{},"decode_tps":{live_tps:.2}}},"last":{last},"totals":{{"requests":{},"prompt_tokens":{},"gen_tokens":{},"decode_secs":{:.3}}}}}"#,
            m3tis_format::json::json_quote(model),
            s.prompt_tokens,
            s.gen_tokens,
            s.requests,
            s.total_prompt,
            s.total_gen,
            s.total_decode_secs
        )
    })
}
