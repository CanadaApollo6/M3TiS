//! Zero-dependency OpenAI-compatible HTTP/1.1 + SSE inference server (`m3tis serve`).
//!
//! Endpoints:
//! - `GET  /health`                : Live status, architecture, context window, VRAM/RAM slots, drafter state
//! - `GET  /v1/models`             : OpenAI model catalog
//! - `POST /v1/chat/completions`   : OpenAI Chat Completions (streaming SSE & JSON) with `<think>`
//!                                   -> `reasoning_content` and `<tool_call>` -> `tool_calls` support
//! - `POST /v1/completions`        : Raw text completion endpoint

use m3tis_cache::PoolStats;
use m3tis_format::chat::{
    format_glm53_messages, format_inkling2_messages_segments, format_qwen35_messages_segments,
    format_qwen38_messages_segments, parse_openai_message_content, parse_openai_tools,
    parse_tool_call_args_kv, Glm53StreamParser, Inkling2StreamParser, ParsedToolCall,
    PromptSegment, RichChatMessage, StreamDelta, ToolCallMsg,
};
use m3tis_format::image::{decode_image_url_with_budget, DecodedImage};
use m3tis_format::json::{json_quote, parse_json, JsonVal};
use m3tis_format::tokenizer::{BpeTokenizer, StreamDecoder};
use m3tis_models::engine::{ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine};
use m3tis_models::glm53::{ForwardOpts, GenerateResult};
use m3tis_models::vision::{VisionEmbedSpan, VisionImageLayout, VisionSpec};
use std::error::Error;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub fwd_opts: ForwardOpts,
    pub max_drafts: usize,
    pub draft_conf: f64,
    pub default_thinking: bool,
}

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

const HTTP_WORKERS: usize = 12;
const MAX_INFLIGHT_GEN: usize = 8;
const CONN_QUEUE_CAP: usize = 32;
const JOB_QUEUE_CAP: usize = MAX_INFLIGHT_GEN;
const TOKEN_CHANNEL_CAP: usize = 256;
const GPU_TOKEN_SEND_DEADLINE: Duration = Duration::from_secs(2);
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_LINES: usize = 128;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const HEADER_READ_DEADLINE: Duration = Duration::from_secs(5);
const REQUEST_READ_DEADLINE: Duration = Duration::from_secs(30);
const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(60);

struct ServerMeta {
    chat_template: ChatTemplateKind,
    vision_spec: Option<VisionSpec>,
    max_ctx: usize,
    health: Mutex<EngineHealth>,
    active_gen: AtomicUsize,
}

struct GenPermit<'a>(&'a AtomicUsize);

impl<'a> GenPermit<'a> {
    fn try_acquire(counter: &'a AtomicUsize, limit: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(counter)),
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for GenPermit<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct InferDone {
    res: GenerateResult,
    pre_stats: PoolStats,
    post_stats: PoolStats,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PlannedImageSpan {
    pub image_idx: usize,
    pub token_start: usize,
    pub token_len: usize,
}

/// Tokenize multimodal [`PromptSegment`]s, replacing each [`PromptSegment::ImagePlaceholder`]
/// directly with `layouts[image_idx].token_count` copies of `image_token_id` and recording exact spans.
pub(crate) fn tokenize_prompt_segments(
    tokenizer: &BpeTokenizer,
    segments: &[PromptSegment],
    layouts: &[VisionImageLayout],
    image_token_id: i32,
) -> (Vec<i32>, Vec<PlannedImageSpan>) {
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    for seg in segments {
        match seg {
            PromptSegment::Text(t) => {
                if !t.is_empty() {
                    tokens.extend(tokenizer.encode(t));
                }
            }
            PromptSegment::ImagePlaceholder { image_idx } => {
                let lay = layouts[*image_idx];
                let start = tokens.len();
                tokens.resize(start + lay.token_count, image_token_id);
                spans.push(PlannedImageSpan {
                    image_idx: *image_idx,
                    token_start: start,
                    token_len: lay.token_count,
                });
            }
        }
    }
    (tokens, spans)
}

struct EngineJob {
    prompt_tokens: Vec<i32>,
    images: Vec<DecodedImage>,
    image_spans: Vec<PlannedImageSpan>,
    max_tokens: usize,
    max_drafts: usize,
    conf_threshold: f64,
    temperature: f32,
    top_p: f32,
    seed: u64,
    fwd_opts: ForwardOpts,
    cancel: Arc<AtomicBool>,
    tok_tx: SyncSender<i32>,
    done_tx: SyncSender<Result<InferDone, String>>,
}

/// Incremental stop-sequence matcher that holds back the longest suffix matching any stop prefix
/// so stops inside a single token piece, across multiple pieces, and at EOF are handled identically
/// across SSE streaming, non-streaming chat, and `/v1/completions`.
struct StopMatcher {
    stops: Vec<String>,
    max_stop_bytes: usize,
    pending: String,
    matched: bool,
}

impl StopMatcher {
    fn new(raw_stops: Vec<String>) -> Self {
        let stops: Vec<String> = raw_stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_bytes = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_bytes,
            pending: String::new(),
            matched: false,
        }
    }

    fn matched(&self) -> bool {
        self.matched
    }

    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.matched {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_owned(), false);
        }
        self.pending.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(cut) = earliest {
            let emit = self.pending[..cut].to_owned();
            self.pending.clear();
            self.matched = true;
            return (emit, true);
        }

        let mut start = self
            .pending
            .len()
            .saturating_sub(self.max_stop_bytes.saturating_sub(1));
        while start < self.pending.len() && !self.pending.is_char_boundary(start) {
            start += 1;
        }
        let mut hold = 0usize;
        for (rel_off, _) in self.pending[start..].char_indices() {
            let suf = &self.pending[start + rel_off..];
            if self.stops.iter().any(|s| s.starts_with(suf)) {
                hold = suf.len();
                break;
            }
        }
        let emit_len = self.pending.len() - hold;
        let emit = self.pending[..emit_len].to_owned();
        self.pending.drain(..emit_len);
        (emit, false)
    }

    fn finish(&mut self) -> String {
        if self.matched {
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

pub fn run_server(
    engine: &mut dyn InferenceEngine,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)?;
    let ls = engine.load_summary();
    let vision_spec = engine.vision_spec();
    println!(
        "[m3tis serve] listening on http://{addr} | model={} ({}) | drafter={} | vision={} | vram_slots={} | ram_slots={} | max_ctx={} | thinking={} | workers={}",
        cfg.model_name,
        engine.arch().as_str(),
        engine.has_drafter(),
        vision_spec.as_ref().map_or("none", VisionSpec::arch_name),
        ls.vram_slots,
        ls.ram_slots,
        engine.max_ctx(),
        cfg.default_thinking,
        HTTP_WORKERS,
    );
    println!("[m3tis serve] endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions");

    let meta = Arc::new(ServerMeta {
        chat_template: engine.chat_template(),
        vision_spec,
        max_ctx: engine.max_ctx(),
        health: Mutex::new(engine.health()),
        active_gen: AtomicUsize::new(0),
    });
    let (conn_tx, conn_rx) = mpsc::sync_channel::<TcpStream>(CONN_QUEUE_CAP);
    let conn_rx = Arc::new(Mutex::new(conn_rx));
    let (job_tx, job_rx) = mpsc::sync_channel::<EngineJob>(JOB_QUEUE_CAP);

    std::thread::scope(|s| {
        // Bounded HTTP I/O workers: parse/tokenize/write concurrently without blocking accept or /health
        for _ in 0..HTTP_WORKERS {
            let rx = Arc::clone(&conn_rx);
            let meta = Arc::clone(&meta);
            let job_tx = job_tx.clone();
            s.spawn(move || loop {
                let stream = {
                    let guard = rx.lock().unwrap();
                    guard.recv()
                };
                let Ok(mut stream) = stream else { break };
                if let Err(e) = handle_connection(&mut stream, &meta, &job_tx, tokenizer, cfg) {
                    eprintln!("[serve] connection error: {e}");
                }
            });
        }
        drop(job_tx);

        // Non-blocking TCP accept thread
        s.spawn(move || {
            for incoming in listener.incoming() {
                match incoming {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));
                        match conn_tx.try_send(stream) {
                            Ok(()) => {}
                            Err(TrySendError::Full(mut s_full)) => {
                                let _ = write_response(
                                    &mut s_full,
                                    503,
                                    "Service Unavailable",
                                    "application/json",
                                    br#"{"error":{"message":"server busy","type":"server_error"}}"#,
                                );
                            }
                            Err(TrySendError::Disconnected(_)) => break,
                        }
                    }
                    Err(e) => eprintln!("[serve] accept error: {e}"),
                }
            }
        });

        // Dedicated single GPU/CUDA owner loop on the thread that created the CUDA context
        while let Ok(job) = job_rx.recv() {
            let pre_stats = engine.pool_stats();
            let cancel = &job.cancel;
            let tok_tx = job.tok_tx;
            let mut send_timed_out = false;

            let encoded_res = if job.images.is_empty() {
                Ok(Vec::new())
            } else {
                let t_vis = Instant::now();
                let enc = engine.encode_images(&job.images);
                if let Ok(ref imgs) = enc {
                    let n_toks: usize = imgs.iter().map(|i| i.token_count).sum();
                    println!(
                        "[vision] encoded {} image(s) -> {} tokens in {:.1} ms",
                        imgs.len(),
                        n_toks,
                        t_vis.elapsed().as_secs_f64() * 1e3
                    );
                }
                enc
            };

            let res = match encoded_res {
                Ok(encoded) => {
                    let vision_spans: Vec<VisionEmbedSpan<'_>> = job
                        .image_spans
                        .iter()
                        .map(|sp| {
                            let img = &encoded[sp.image_idx];
                            VisionEmbedSpan {
                                token_start: sp.token_start,
                                token_len: sp.token_len,
                                grid_thw: img.grid_thw,
                                embeds_bf16: &img.embeds_bf16,
                                content_sha256: img.content_sha256,
                            }
                        })
                        .collect();
                    let gen_req = GenerateRequest {
                        prompt_tokens: &job.prompt_tokens,
                        vision_spans: &vision_spans,
                        max_tokens: job.max_tokens,
                        max_drafts: job.max_drafts,
                        conf_threshold: job.conf_threshold,
                        temperature: job.temperature,
                        top_p: job.top_p,
                        seed: job.seed,
                        fwd_opts: job.fwd_opts,
                    };
                    engine.generate_stream(&gen_req, &mut |tok_id| {
                        if cancel.load(Ordering::Acquire) {
                            return false;
                        }
                        match tok_tx.try_send(tok_id) {
                            Ok(()) => true,
                            Err(TrySendError::Disconnected(_)) => false,
                            Err(TrySendError::Full(mut pending)) => {
                                let deadline = Instant::now() + GPU_TOKEN_SEND_DEADLINE;
                                loop {
                                    if cancel.load(Ordering::Acquire) {
                                        return false;
                                    }
                                    if Instant::now() >= deadline {
                                        send_timed_out = true;
                                        return false;
                                    }
                                    std::thread::sleep(Duration::from_millis(1));
                                    match tok_tx.try_send(pending) {
                                        Ok(()) => return true,
                                        Err(TrySendError::Disconnected(_)) => return false,
                                        Err(TrySendError::Full(v)) => pending = v,
                                    }
                                }
                            }
                        }
                    })
                }
                Err(e) => Err(e),
            };
            drop(tok_tx);
            let post_stats = engine.pool_stats();
            if let Ok(mut h) = meta.health.lock() {
                *h = engine.health();
            }
            let payload = if send_timed_out {
                Err("stream consumer timed out".to_owned())
            } else {
                match res {
                    Ok(r) => Ok(InferDone {
                        res: r,
                        pre_stats,
                        post_stats,
                    }),
                    Err(e) => Err(e.to_string()),
                }
            };
            let _ = job.done_tx.send(payload);
        }
    });
    Ok(())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

enum HttpReadErr {
    Timeout,
    HeaderTooLarge,
    BodyTooLarge,
    BadRequest(&'static str),
    Io(io::Error),
}

fn write_http_read_err(stream: &mut TcpStream, err: HttpReadErr) -> Result<(), Box<dyn Error>> {
    match err {
        HttpReadErr::Timeout => {
            let _ = write_response(
                stream,
                408,
                "Request Timeout",
                "application/json",
                br#"{"error":{"message":"request read deadline exceeded","type":"invalid_request_error"}}"#,
            );
            Ok(())
        }
        HttpReadErr::HeaderTooLarge => {
            let _ = write_response(
                stream,
                431,
                "Request Header Fields Too Large",
                "application/json",
                br#"{"error":{"message":"request headers exceed limit","type":"invalid_request_error"}}"#,
            );
            Ok(())
        }
        HttpReadErr::BodyTooLarge => {
            let _ = write_response(
                stream,
                413,
                "Payload Too Large",
                "application/json",
                br#"{"error":{"message":"request body exceeds 64 MiB","type":"invalid_request_error"}}"#,
            );
            Ok(())
        }
        HttpReadErr::BadRequest(msg) => {
            let err = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(msg)
            );
            let _ = write_response(stream, 400, "Bad Request", "application/json", err.as_bytes());
            Ok(())
        }
        HttpReadErr::Io(e) => Err(e.into()),
    }
}

fn handle_connection(
    stream: &mut TcpStream,
    meta: &ServerMeta,
    job_tx: &SyncSender<EngineJob>,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let head_deadline = Instant::now() + HEADER_READ_DEADLINE;
    let body_deadline = Instant::now() + REQUEST_READ_DEADLINE;
    let (method, path, content_length, mut reader) = match read_http_head(stream, head_deadline) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => return write_http_read_err(stream, e),
    };
    let clean_path = path.split('?').next().unwrap_or(&path);

    if method == "OPTIONS" {
        write_response(stream, 204, "No Content", "text/plain", b"")?;
        return Ok(());
    }

    match (method.as_str(), clean_path) {
        ("GET", "/health") => {
            let h = *meta.health.lock().unwrap();
            let body = format!(
                r#"{{"status":"ok","model":{},"arch":{},"drafter":{},"vision":{},"max_ctx":{},"vram_slots":{},"ram_slots":{},"vram_am_pinned":{},"ram_am_pinned":{}}}"#,
                json_quote(&cfg.model_name),
                json_quote(h.arch),
                h.drafter,
                h.vision,
                h.max_ctx,
                h.vram_slots,
                h.ram_slots,
                h.vram_am_pinned,
                h.ram_am_pinned,
            );
            write_response(stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", "/v1/models") => {
            let now = unix_now();
            let body = format!(
                r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"m3tis"}}]}}"#,
                json_quote(&cfg.model_name),
                now
            );
            write_response(stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            // Admit generation requests BEFORE reading potentially large bodies or tokenizing
            // so reserved control workers stay immediately available for /health, /v1/models, and 503s.
            let Some(_gen_permit) = GenPermit::try_acquire(&meta.active_gen, MAX_INFLIGHT_GEN) else {
                write_response(
                    stream,
                    503,
                    "Service Unavailable",
                    "application/json",
                    br#"{"error":{"message":"inference queue full","type":"server_error"}}"#,
                )?;
                return Ok(());
            };
            let body = match read_http_body(stream, &mut reader, content_length, body_deadline) {
                Ok(b) => b,
                Err(e) => return write_http_read_err(stream, e),
            };
            if clean_path == "/v1/chat/completions" {
                handle_chat_completions(stream, &body, meta, job_tx, tokenizer, cfg)?;
            } else {
                handle_completions(stream, &body, meta, job_tx, tokenizer, cfg)?;
            }
        }
        _ => {
            let err = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&format!("unknown route {method} {clean_path}"))
            );
            write_response(stream, 404, "Not Found", "application/json", err.as_bytes())?;
        }
    }
    Ok(())
}

fn read_line_bounded(
    stream: &TcpStream,
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
    max_bytes: usize,
) -> Result<Option<String>, HttpReadErr> {
    let mut line = Vec::new();
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(HttpReadErr::Timeout);
        };
        if rem.is_zero() {
            return Err(HttpReadErr::Timeout);
        }
        let _ = stream.set_read_timeout(Some(rem));
        let buf = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                return Err(HttpReadErr::Timeout);
            }
            Err(e) => return Err(HttpReadErr::Io(e)),
        };
        if buf.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return String::from_utf8(line)
                .map(Some)
                .map_err(|_| HttpReadErr::BadRequest("non-UTF-8 request headers"));
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if line.len() + take > max_bytes {
                return Err(HttpReadErr::HeaderTooLarge);
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return String::from_utf8(line)
                .map(Some)
                .map_err(|_| HttpReadErr::BadRequest("non-UTF-8 request headers"));
        }
        let take = buf.len();
        if line.len() + take > max_bytes {
            return Err(HttpReadErr::HeaderTooLarge);
        }
        line.extend_from_slice(buf);
        reader.consume(take);
    }
}

fn read_http_head(
    stream: &mut TcpStream,
    deadline: Instant,
) -> Result<Option<(String, String, usize, BufReader<TcpStream>)>, HttpReadErr> {
    let mut reader = BufReader::new(stream.try_clone().map_err(HttpReadErr::Io)?);
    let mut budget = MAX_HEADER_BYTES;
    let Some(request_line) = read_line_bounded(stream, &mut reader, deadline, budget)? else {
        return Ok(None);
    };
    budget = budget.saturating_sub(request_line.len());
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("/").to_owned();
    if method.is_empty() {
        return Err(HttpReadErr::BadRequest("empty HTTP request line"));
    }

    let mut content_length = 0usize;
    let mut header_count = 0usize;
    loop {
        let Some(line) = read_line_bounded(stream, &mut reader, deadline, budget)? else {
            break;
        };
        budget = budget.saturating_sub(line.len());
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_LINES {
            return Err(HttpReadErr::HeaderTooLarge);
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| HttpReadErr::BadRequest("invalid Content-Length header"))?;
            }
        }
    }
    if content_length > MAX_BODY_BYTES {
        return Err(HttpReadErr::BodyTooLarge);
    }
    Ok(Some((method, path, content_length, reader)))
}

fn read_http_body(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    content_length: usize,
    deadline: Instant,
) -> Result<Vec<u8>, HttpReadErr> {
    let mut body = vec![0u8; content_length];
    let mut read_off = 0usize;
    while read_off < content_length {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(HttpReadErr::Timeout);
        };
        if rem.is_zero() {
            return Err(HttpReadErr::Timeout);
        }
        let _ = stream.set_read_timeout(Some(rem));
        match reader.read(&mut body[read_off..]) {
            Ok(0) => return Err(HttpReadErr::BadRequest("unexpected EOF while reading body")),
            Ok(n) => read_off += n,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                return Err(HttpReadErr::Timeout);
            }
            Err(e) => return Err(HttpReadErr::Io(e)),
        }
    }
    Ok(body)
}

#[cfg(test)]
fn read_http_request(
    stream: &mut TcpStream,
    read_deadline: Duration,
) -> Result<Option<(String, String, Vec<u8>)>, HttpReadErr> {
    let deadline = Instant::now() + read_deadline;
    let Some((method, path, content_length, mut reader)) = read_http_head(stream, deadline)? else {
        return Ok(None);
    };
    let body = read_http_body(stream, &mut reader, content_length, deadline)?;
    Ok(Some((method, path, body)))
}

fn write_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: *\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

/// Resolve thinking toggle across OpenAI (`reasoning_effort`), Z.AI/DeepSeek (`thinking.type`),
/// Qwen (`enable_thinking`), and `chat_template_kwargs.enable_thinking`.
fn resolve_thinking_mode(req: &JsonVal, default_thinking: bool) -> (bool, Option<String>) {
    let effort = req.get_str("reasoning_effort").map(|s| s.to_owned());

    if let Some(thinking_v) = req.get("thinking") {
        match thinking_v {
            JsonVal::Bool(b) => return (*b, effort),
            JsonVal::Str(s) => {
                let on = !matches!(s.to_ascii_lowercase().as_str(), "off" | "disabled" | "none" | "false");
                return (on, effort);
            }
            JsonVal::Obj(_) => {
                if let Some(t) = thinking_v.get_str("type") {
                    let on = !matches!(t.to_ascii_lowercase().as_str(), "disabled" | "off" | "none");
                    return (on, effort);
                }
            }
            _ => {}
        }
    }
    if let Some(b) = req.get_bool("enable_thinking") {
        return (b, effort);
    }
    if let Some(b) = req
        .get("chat_template_kwargs")
        .and_then(|kw| kw.get_bool("enable_thinking"))
    {
        return (b, effort);
    }
    if let Some(ref eff) = effort {
        let low = eff.to_ascii_lowercase();
        if matches!(low.as_str(), "none" | "off" | "disabled") {
            return (false, None);
        }
        return (true, effort);
    }
    (default_thinking, None)
}

fn parse_chat_messages(req: &JsonVal) -> Result<(Vec<RichChatMessage>, Vec<String>), String> {
    let arr = req
        .get("messages")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing 'messages' array".to_owned())?;
    let mut msgs = Vec::with_capacity(arr.len());
    let mut image_urls = Vec::new();
    for item in arr {
        if item.as_obj().is_none() {
            continue;
        }
        let role = item.get_str("role").unwrap_or("user").to_owned();
        let (content, content_parts) =
            parse_openai_message_content(item.get("content"), &mut image_urls)?;
        let reasoning_content = item.get_str("reasoning_content").map(|s| s.to_owned());
        let tool_call_id = item.get_str("tool_call_id").map(|s| s.to_owned());

        let mut tool_calls = Vec::new();
        if let Some(tcs) = item.get("tool_calls").and_then(JsonVal::as_arr) {
            for tc in tcs {
                let id = tc.get_str("id").unwrap_or("").to_owned();
                let fn_obj = tc.get("function").unwrap_or(tc);
                let Some(name) = fn_obj.get_str("name") else {
                    continue;
                };
                let args_kv = parse_tool_call_args_kv(fn_obj.get("arguments"));
                tool_calls.push(ToolCallMsg {
                    id,
                    name: name.to_owned(),
                    args_kv,
                });
            }
        }
        msgs.push(RichChatMessage {
            role,
            content,
            content_parts,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    Ok((msgs, image_urls))
}

fn format_sse_delta(req_id: &str, created: u64, model: &str, delta: &StreamDelta) -> String {
    match delta {
        StreamDelta::Reasoning(text) => format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
            json_quote(req_id),
            created,
            json_quote(model),
            json_quote(text),
        ),
        StreamDelta::Content(text) => format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
            json_quote(req_id),
            created,
            json_quote(model),
            json_quote(text),
        ),
        StreamDelta::ToolCall(tc) => format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}\n\n",
            json_quote(req_id),
            created,
            json_quote(model),
            tc.index,
            json_quote(&tc.id),
            json_quote(&tc.name),
            json_quote(&tc.arguments_json),
        ),
    }
}

fn format_tool_calls_json(calls: &[ParsedToolCall]) -> String {
    let mut out = String::from("[");
    for (i, tc) in calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_quote(&tc.id),
            json_quote(&tc.name),
            json_quote(&tc.arguments_json),
        ));
    }
    out.push(']');
    out
}

#[allow(clippy::too_many_arguments)]
fn submit_engine_job(
    stream: &mut TcpStream,
    job_tx: &SyncSender<EngineJob>,
    prompt_tokens: Vec<i32>,
    images: Vec<DecodedImage>,
    image_spans: Vec<PlannedImageSpan>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    cfg: &ServerConfig,
) -> Result<
    Option<(
        Arc<AtomicBool>,
        mpsc::Receiver<i32>,
        mpsc::Receiver<Result<InferDone, String>>,
    )>,
    Box<dyn Error>,
> {
    let cancel = Arc::new(AtomicBool::new(false));
    let (tok_tx, tok_rx) = mpsc::sync_channel::<i32>(TOKEN_CHANNEL_CAP);
    let (done_tx, done_rx) = mpsc::sync_channel::<Result<InferDone, String>>(1);
    let job = EngineJob {
        prompt_tokens,
        images,
        image_spans,
        max_tokens,
        max_drafts: cfg.max_drafts,
        conf_threshold: cfg.draft_conf,
        temperature,
        top_p,
        seed,
        fwd_opts: cfg.fwd_opts,
        cancel: Arc::clone(&cancel),
        tok_tx,
        done_tx,
    };
    match job_tx.try_send(job) {
        Ok(()) => Ok(Some((cancel, tok_rx, done_rx))),
        Err(TrySendError::Full(_)) => {
            write_response(
                stream,
                503,
                "Service Unavailable",
                "application/json",
                br#"{"error":{"message":"inference queue full","type":"server_error"}}"#,
            )?;
            Ok(None)
        }
        Err(TrySendError::Disconnected(_)) => Err("engine worker stopped".into()),
    }
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    meta: &ServerMeta,
    job_tx: &SyncSender<EngineJob>,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let req = match parse_json(body) {
        Ok(v @ JsonVal::Obj(_)) => v,
        Ok(_) => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"JSON body must be an object","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&format!("invalid JSON: {e}"))
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };

    let req_model = req.get_str("model").unwrap_or(&cfg.model_name).to_owned();
    let max_cap = meta.max_ctx.min(32768) as i64;
    let max_tokens = req
        .get_i64("max_completion_tokens")
        .or_else(|| req.get_i64("max_tokens"))
        .unwrap_or(2048)
        .clamp(1, max_cap) as usize;
    let temperature = req.get_f64("temperature").unwrap_or(0.0) as f32;
    let top_p = req.get_f64("top_p").unwrap_or(0.95) as f32;
    let do_stream = req.get_bool("stream").unwrap_or(false);
    let (enable_thinking, reasoning_effort) = resolve_thinking_mode(&req, cfg.default_thinking);
    let seed = req.get_i64("seed").map(|v| v as u64).unwrap_or_else(unix_now);
    let stop_seqs = extract_stops(&req);
    let tools = parse_openai_tools(req.get("tools"));

    let (messages, image_urls) = match parse_chat_messages(&req) {
        Ok(m) => m,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };

    // Decode & plan images on the HTTP worker thread (never stalling the GPU worker or /health).
    let (decoded_images, image_layouts, image_token_id) = if !image_urls.is_empty() {
        let Some(ref vspec) = meta.vision_spec else {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"this model does not have a vision encoder","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        };
        let (imgs, lays) = match decode_and_plan_request_images(
            &image_urls,
            vspec,
            meta.max_ctx,
            MAX_REQUEST_DECODED_IMAGE_BYTES,
        ) {
            Ok(v) => v,
            Err(e) => {
                let msg = format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_quote(&e)
                );
                write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
                return Ok(());
            }
        };
        (imgs, lays, vspec.image_token_id())
    } else {
        (Vec::new(), Vec::new(), 0i32)
    };

    let segments_res: Result<Vec<PromptSegment>, String> = match meta.chat_template {
        ChatTemplateKind::Glm5 => {
            if !decoded_images.is_empty() {
                Err("this model does not support image inputs".to_owned())
            } else {
                Ok(vec![PromptSegment::Text(format_glm53_messages(
                    &messages,
                    &tools,
                    enable_thinking,
                    reasoning_effort.as_deref(),
                ))])
            }
        }
        ChatTemplateKind::ChatMl => {
            format_qwen35_messages_segments(&messages, &tools, enable_thinking)
        }
        ChatTemplateKind::ChatMlQwen38 => format_qwen38_messages_segments(
            &messages,
            &tools,
            enable_thinking,
            reasoning_effort.as_deref(),
        ),
        ChatTemplateKind::Inkling2 => format_inkling2_messages_segments(
            &messages,
            &tools,
            enable_thinking,
            reasoning_effort.as_deref(),
        ),
    };
    let segments = match segments_res {
        Ok(s) => s,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };

    let is_inkling2 = meta.chat_template == ChatTemplateKind::Inkling2;
    let skip_special_decode = !is_inkling2;
    let (prompt_tokens, image_spans) =
        tokenize_prompt_segments(tokenizer, &segments, &image_layouts, image_token_id);
    if prompt_tokens.is_empty() || prompt_tokens.len() >= meta.max_ctx {
        let msg = format!(
            r#"{{"error":{{"message":"prompt {} tokens out of range 1..{}","type":"invalid_request_error"}}}}"#,
            prompt_tokens.len(),
            meta.max_ctx
        );
        write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
        return Ok(());
    }

    let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-m3tis-{req_seq}");
    let call_prefix = format!("call_m3tis_{req_seq}");
    let created = unix_now();

    let Some((cancel, tok_rx, done_rx)) = submit_engine_job(
        stream,
        job_tx,
        prompt_tokens,
        decoded_images,
        image_spans,
        max_tokens,
        temperature,
        top_p,
        seed,
        cfg,
    )?
    else {
        return Ok(());
    };

    let mut matcher = StopMatcher::new(stop_seqs);

    if do_stream {
        if write_sse_headers(stream).is_err() {
            cancel.store(true, Ordering::Release);
            drop(tok_rx);
            return Ok(());
        }
        let init_chunk = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
            json_quote(&req_id),
            created,
            json_quote(&req_model)
        );
        if stream.write_all(init_chunk.as_bytes()).is_err() || stream.flush().is_err() {
            cancel.store(true, Ordering::Release);
            drop(tok_rx);
            return Ok(());
        }

        let mut dec = StreamDecoder::new();
        let mut glm_parser = (!is_inkling2).then(|| Glm53StreamParser::new(enable_thinking, &tools, &call_prefix));
        let mut ink_parser = is_inkling2.then(|| Inkling2StreamParser::new(&call_prefix));
        let mut write_failed = false;

        let mut emit_text = |text: &str, stream: &mut TcpStream| -> bool {
            if text.is_empty() {
                return true;
            }
            let deltas = if let Some(ref mut p) = ink_parser {
                p.push(text)
            } else {
                glm_parser.as_mut().unwrap().push(text)
            };
            for delta in deltas {
                let chunk = format_sse_delta(&req_id, created, &req_model, &delta);
                if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    return false;
                }
            }
            true
        };

        let mut consumed_toks = 0usize;
        for tok_id in &tok_rx {
            consumed_toks += 1;
            let piece = dec.push(tokenizer, tok_id, skip_special_decode);
            if piece.is_empty() {
                continue;
            }
            let (ready, hit_stop) = matcher.push(&piece);
            if !emit_text(&ready, stream) {
                write_failed = true;
                cancel.store(true, Ordering::Release);
                break;
            }
            if hit_stop {
                cancel.store(true, Ordering::Release);
                break;
            }
        }
        drop(tok_rx);

        let done = match done_rx.recv() {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                if !write_failed {
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\n",
                        json_quote(&e)
                    );
                    let _ = stream.write_all(err_chunk.as_bytes());
                    let _ = stream.flush();
                }
                return Err(e.into());
            }
            Err(_) => return Err("engine worker disconnected".into()),
        };
        let res = &done.res;

        if !write_failed {
            let tail_piece = dec.flush();
            if !tail_piece.is_empty() && !matcher.matched() {
                let (ready, _) = matcher.push(&tail_piece);
                let _ = emit_text(&ready, stream);
            }
            let tail = matcher.finish();
            if !tail.is_empty() {
                let _ = emit_text(&tail, stream);
            }
            let fin_deltas = if let Some(ref mut p) = ink_parser {
                p.finish()
            } else {
                glm_parser.as_mut().unwrap().finish()
            };
            for delta in fin_deltas {
                let chunk = format_sse_delta(&req_id, created, &req_model, &delta);
                let _ = stream.write_all(chunk.as_bytes());
            }
            let n_calls = if let Some(ref p) = ink_parser {
                p.tool_call_count()
            } else {
                glm_parser.as_ref().unwrap().tool_call_count()
            };
            let finish_reason = if n_calls > 0 {
                "tool_calls"
            } else if matcher.matched() {
                "stop"
            } else {
                res.finish_reason
            };
            let comp_toks = consumed_toks;
            let done_chunk = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                json_quote(&req_id),
                created,
                json_quote(&req_model),
                json_quote(finish_reason),
                res.prompt_tokens,
                res.prefix_cached_tokens,
                comp_toks,
                res.prompt_tokens + comp_toks
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        }
        log_request_stats(&req_id, true, res, &done.pre_stats, &done.post_stats);
    } else {
        let mut dec = StreamDecoder::new();
        let mut full_text = String::new();
        let mut consumed_toks = 0usize;
        for tok_id in &tok_rx {
            consumed_toks += 1;
            let piece = dec.push(tokenizer, tok_id, skip_special_decode);
            if piece.is_empty() {
                continue;
            }
            let (ready, hit_stop) = matcher.push(&piece);
            full_text.push_str(&ready);
            if hit_stop {
                cancel.store(true, Ordering::Release);
                break;
            }
        }
        drop(tok_rx);

        let done = match done_rx.recv() {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => return Err("engine worker disconnected".into()),
        };
        let res = &done.res;

        let tail_piece = dec.flush();
        if !tail_piece.is_empty() && !matcher.matched() {
            let (ready, _) = matcher.push(&tail_piece);
            full_text.push_str(&ready);
        }
        full_text.push_str(&matcher.finish());

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let deltas: Vec<StreamDelta> = if is_inkling2 {
            let mut p = Inkling2StreamParser::new(&call_prefix);
            let mut d = p.push(&full_text);
            d.extend(p.finish());
            d
        } else {
            let mut p = Glm53StreamParser::new(enable_thinking, &tools, &call_prefix);
            let mut d = p.push(&full_text);
            d.extend(p.finish());
            d
        };
        for delta in deltas {
            match delta {
                StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                StreamDelta::Content(s) => content.push_str(&s),
                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
            }
        }

        let comp_toks = consumed_toks;
        let gen_toks = res.generated_tokens.len();
        let pf_tps = res.prompt_tokens as f64 / res.prefill_secs.max(1e-6);
        let dec_tps = gen_toks.saturating_sub(1) as f64 / res.decode_secs.max(1e-6);
        let vh = done.post_stats.vram_hits - done.pre_stats.vram_hits;
        let vm = done.post_stats.vram_misses - done.pre_stats.vram_misses;
        let vhit_pct = 100.0 * vh as f64 / (vh + vm).max(1) as f64;
        let tok_rd = if res.spec_stats.rounds > 0 {
            gen_toks.saturating_sub(1) as f64 / res.spec_stats.rounds as f64
        } else {
            1.0
        };

        let reasoning_trimmed = reasoning.trim();
        let reasoning_field = if !reasoning_trimmed.is_empty() {
            format!(",\"reasoning_content\":{}", json_quote(reasoning_trimmed))
        } else {
            String::new()
        };
        let content_json = if content.is_empty() && !tool_calls.is_empty() {
            "null".to_owned()
        } else {
            json_quote(&content)
        };
        let tool_calls_field = if !tool_calls.is_empty() {
            format!(",\"tool_calls\":{}", format_tool_calls_json(&tool_calls))
        } else {
            String::new()
        };
        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else if matcher.matched() {
            "stop"
        } else {
            res.finish_reason
        };

        let resp = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens\":{},\"total_tokens\":{}}},\"m3tis_stats\":{{\"prefill_secs\":{:.3},\"prefill_tps\":{:.2},\"decode_tps\":{:.2},\"vram_hit_pct\":{:.1},\"tok_per_round\":{:.2},\"prefix_cached_tokens\":{}}}}}",
            json_quote(&req_id),
            created,
            json_quote(&req_model),
            content_json,
            reasoning_field,
            tool_calls_field,
            json_quote(finish_reason),
            res.prompt_tokens,
            res.prefix_cached_tokens,
            comp_toks,
            res.prompt_tokens + comp_toks,
            res.prefill_secs,
            pf_tps,
            dec_tps,
            vhit_pct,
            tok_rd,
            res.prefix_cached_tokens
        );
        write_response(stream, 200, "OK", "application/json", resp.as_bytes())?;
        log_request_stats(&req_id, false, res, &done.pre_stats, &done.post_stats);
    }
    Ok(())
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    meta: &ServerMeta,
    job_tx: &SyncSender<EngineJob>,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let req = match parse_json(body) {
        Ok(v @ JsonVal::Obj(_)) => v,
        _ => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"invalid JSON object","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
    };
    let prompt = match req.get_str("prompt") {
        Some(p) => p,
        None => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"missing 'prompt' string","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
    };
    let req_model = req.get_str("model").unwrap_or(&cfg.model_name).to_owned();
    let max_tokens = req
        .get_i64("max_tokens")
        .unwrap_or(128)
        .clamp(1, meta.max_ctx.min(32768) as i64) as usize;
    let temperature = req.get_f64("temperature").unwrap_or(0.0) as f32;
    let top_p = req.get_f64("top_p").unwrap_or(0.95) as f32;
    let seed = req.get_i64("seed").map(|v| v as u64).unwrap_or_else(unix_now);
    let stop_seqs = extract_stops(&req);
    let prompt_tokens = tokenizer.encode(prompt);
    if prompt_tokens.is_empty() || prompt_tokens.len() >= meta.max_ctx {
        let msg = format!(
            r#"{{"error":{{"message":"prompt {} tokens out of range 1..{}","type":"invalid_request_error"}}}}"#,
            prompt_tokens.len(),
            meta.max_ctx
        );
        write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
        return Ok(());
    }
    let req_id = format!("cmpl-m3tis-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));

    let Some((cancel, tok_rx, done_rx)) = submit_engine_job(
        stream,
        job_tx,
        prompt_tokens,
        Vec::new(),
        Vec::new(),
        max_tokens,
        temperature,
        top_p,
        seed,
        cfg,
    )?
    else {
        return Ok(());
    };

    let mut dec = StreamDecoder::new();
    let mut matcher = StopMatcher::new(stop_seqs);
    let mut text = String::new();
    let mut consumed_toks = 0usize;
    for tok_id in &tok_rx {
        consumed_toks += 1;
        let piece = dec.push(tokenizer, tok_id, true);
        if piece.is_empty() {
            continue;
        }
        let (ready, hit_stop) = matcher.push(&piece);
        text.push_str(&ready);
        if hit_stop {
            cancel.store(true, Ordering::Release);
            break;
        }
    }
    drop(tok_rx);

    let done = match done_rx.recv() {
        Ok(Ok(d)) => d,
        Ok(Err(e)) => return Err(e.into()),
        Err(_) => return Err("engine worker disconnected".into()),
    };
    let res = &done.res;

    let tail_piece = dec.flush();
    if !tail_piece.is_empty() && !matcher.matched() {
        let (ready, _) = matcher.push(&tail_piece);
        text.push_str(&ready);
    }
    text.push_str(&matcher.finish());

    let comp_toks = consumed_toks;
    let finish_reason = if matcher.matched() {
        "stop"
    } else {
        res.finish_reason
    };
    let resp = format!(
        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_quote(&req_id),
        unix_now(),
        json_quote(&req_model),
        json_quote(&text),
        json_quote(finish_reason),
        res.prompt_tokens,
        comp_toks,
        res.prompt_tokens + comp_toks
    );
    write_response(stream, 200, "OK", "application/json", resp.as_bytes())?;
    log_request_stats(&req_id, false, res, &done.pre_stats, &done.post_stats);
    Ok(())
}

fn log_request_stats(
    req_id: &str,
    streamed: bool,
    res: &m3tis_models::glm53::GenerateResult,
    pre: &m3tis_cache::PoolStats,
    post: &m3tis_cache::PoolStats,
) {
    let steps = res.generated_tokens.len().saturating_sub(1);
    let pf_tps = res.prompt_tokens as f64 / res.prefill_secs.max(1e-6);
    let dec_tps = steps as f64 / res.decode_secs.max(1e-6);
    let vh = post.vram_hits - pre.vram_hits;
    let vm = post.vram_misses - pre.vram_misses;
    let dm = post.disk_misses - pre.disk_misses;
    let vhit_pct = 100.0 * vh as f64 / (vh + vm).max(1) as f64;
    let dgb = (post.disk_bytes - pre.disk_bytes) as f64 / 1e9;
    let spec_info = if res.spec_stats.rounds > 0 {
        format!(
            " | dflash={:.2} tok/rd ({}/{})",
            steps as f64 / res.spec_stats.rounds as f64,
            res.spec_stats.total_accepted,
            res.spec_stats.total_drafted
        )
    } else {
        String::new()
    };
    println!(
        "[serve {req_id} stream={streamed}] prompt={} (cached={} in {:.3}s, {:.1} tok/s) | gen={} ({:.2} tok/s){spec_info} | vram_hit={:.1}% disk_miss={dm} ({dgb:.2} GB)",
        res.prompt_tokens,
        res.prefix_cached_tokens,
        res.prefill_secs,
        pf_tps,
        res.generated_tokens.len(),
        dec_tps,
        vhit_pct
    );
}

fn extract_stops(req: &JsonVal) -> Vec<String> {
    match req.get("stop") {
        Some(JsonVal::Str(s)) => vec![s.clone()],
        Some(JsonVal::Arr(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_owned()))
            .collect(),
        _ => Vec::new(),
    }
}

const MAX_REQUEST_DECODED_IMAGE_BYTES: usize = 256 * 1024 * 1024;

fn decode_and_plan_request_images(
    image_urls: &[String],
    vspec: &VisionSpec,
    max_ctx: usize,
    max_total_rgba_bytes: usize,
) -> Result<(Vec<DecodedImage>, Vec<VisionImageLayout>), String> {
    let mut decoded_images = Vec::with_capacity(image_urls.len());
    let mut image_layouts = Vec::with_capacity(image_urls.len());
    let mut remaining_rgba_bytes = max_total_rgba_bytes;
    let mut planned_tokens = 0usize;

    for url in image_urls {
        let img = decode_image_url_with_budget(url, remaining_rgba_bytes)?;
        remaining_rgba_bytes = remaining_rgba_bytes.saturating_sub(img.rgba().len());
        let lay = vspec.plan_image(&img)?;
        planned_tokens = planned_tokens.saturating_add(lay.token_count);
        if planned_tokens >= max_ctx {
            return Err(format!(
                "images require at least {planned_tokens} tokens, exceeding max_ctx {max_ctx}"
            ));
        }
        decoded_images.push(img);
        image_layouts.push(lay);
    }
    Ok((decoded_images, image_layouts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_request_parses_tools_thinking_dialects_and_sse_tool_chunks() {
        let body = br#"{
            "model":"glm-5.3-flash",
            "stream":true,
            "max_tokens":512,
            "thinking":{"type":"enabled"},
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}],
            "messages":[
                {"role":"developer","content":"Be terse."},
                {"role":"user","content":"Check git status"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"git status\"}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"clean"}
            ]
        }"#;
        let req = parse_json(body).unwrap();
        let (think, effort) = resolve_thinking_mode(&req, false);
        assert!(think);
        assert_eq!(effort, None);

        let (msgs, imgs) = parse_chat_messages(&req).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[2].tool_calls[0].name, "bash");
        assert_eq!(msgs[2].tool_calls[0].args_kv, vec![("command".into(), "git status".into())]);
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));

        let tc = ParsedToolCall {
            index: 0,
            id: "call_m3tis_1_1".into(),
            name: "bash".into(),
            arguments_json: r#"{"command":"ls"}"#.into(),
        };
        let sse = format_sse_delta("chatcmpl-1", 100, "glm-5.3-flash", &StreamDelta::ToolCall(tc));
        assert!(sse.starts_with("data: "));
        let json_part = sse.strip_prefix("data: ").unwrap().trim();
        let parsed = parse_json(json_part.as_bytes()).unwrap();
        let delta_tc = &parsed.get("choices").unwrap().as_arr().unwrap()[0]
            .get("delta")
            .unwrap()
            .get("tool_calls")
            .unwrap()
            .as_arr()
            .unwrap()[0];
        assert_eq!(delta_tc.get_str("id"), Some("call_m3tis_1_1"));
        assert_eq!(delta_tc.get("function").unwrap().get_str("name"), Some("bash"));
        assert_eq!(
            delta_tc.get("function").unwrap().get_str("arguments"),
            Some(r#"{"command":"ls"}"#)
        );
    }

    #[test]
    fn thinking_dialect_off_overrides_default() {
        let req1 = parse_json(br#"{"thinking":{"type":"disabled"}}"#).unwrap();
        assert_eq!(resolve_thinking_mode(&req1, true), (false, None));

        let req2 = parse_json(br#"{"reasoning_effort":"none"}"#).unwrap();
        assert_eq!(resolve_thinking_mode(&req2, true), (false, None));

        let req3 = parse_json(br#"{"chat_template_kwargs":{"enable_thinking":true}}"#).unwrap();
        assert_eq!(resolve_thinking_mode(&req3, false), (true, None));
    }

    #[test]
    fn stop_matcher_handles_mid_piece_cross_piece_and_eof() {
        // 1. Mid-piece stop ("ell" inside "hello")
        let mut m = StopMatcher::new(vec!["ell".into()]);
        let (out, hit) = m.push("hello");
        assert!(hit);
        assert_eq!(out, "h");
        assert_eq!(m.finish(), "");

        // 2. Piece-ending stop preserves prefix text before stop
        let mut m2 = StopMatcher::new(vec!["END".into()]);
        let (out, hit) = m2.push("fooEND");
        assert!(hit);
        assert_eq!(out, "foo");

        // 3. Multi-piece stop holds back suffix so no fragment leaks
        let mut m3 = StopMatcher::new(vec!["\n\nHuman:".into()]);
        let mut emitted = String::new();
        for (piece, expect_hit) in [("hi ", false), ("\n\n", false), ("Human", false), (":", true)] {
            let (s, hit) = m3.push(piece);
            emitted.push_str(&s);
            assert_eq!(hit, expect_hit);
        }
        assert_eq!(emitted, "hi ");
        assert_eq!(m3.finish(), "");

        // 4. False alarm flushes held suffix cleanly on next piece or EOF
        let mut m4 = StopMatcher::new(vec!["\n\nHuman:".into()]);
        let (s1, h1) = m4.push("ok\n\nHu");
        assert!(!h1);
        assert_eq!(s1, "ok");
        assert_eq!(m4.finish(), "\n\nHu");
    }

    #[test]
    fn read_http_request_enforces_deadline_and_header_limit() {
        // 1. Stalled peer hits read deadline cleanly instead of hanging forever
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _client = TcpStream::connect(addr).unwrap();
        let (mut srv, _) = listener.accept().unwrap();
        let res = read_http_request(&mut srv, Duration::from_millis(80));
        assert!(matches!(res, Err(HttpReadErr::Timeout)));

        // 2. Oversized header line rejected with HeaderTooLarge
        let mut c2 = TcpStream::connect(addr).unwrap();
        let (mut srv2, _) = listener.accept().unwrap();
        let big = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(MAX_HEADER_BYTES + 128));
        let h = std::thread::spawn(move || {
            let _ = c2.write_all(big.as_bytes());
        });
        let res2 = read_http_request(&mut srv2, Duration::from_secs(2));
        let _ = h.join();
        assert!(matches!(res2, Err(HttpReadErr::HeaderTooLarge)));
    }

    #[test]
    fn parse_chat_messages_extracts_multimodal_images_and_orders_spans() {
        let req = parse_json(
            br#"{
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "text", "text": "Compare with:"},
                        {"type": "image_url", "image_url": "data:image/jpeg;base64,BBBB"}
                    ]}
                ]
            }"#,
        )
        .unwrap();
        let (msgs, urls) = parse_chat_messages(&req).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(urls.len(), 2);
        assert_eq!(urls[0], "data:image/png;base64,AAAA");
        assert_eq!(urls[1], "data:image/jpeg;base64,BBBB");
        assert!(!msgs[0].has_images());
        assert!(msgs[1].has_images());

        let qwen_segs = format_qwen35_messages_segments(&msgs, &[], false).unwrap();
        let placeholders: Vec<usize> = qwen_segs
            .iter()
            .filter_map(|s| match s {
                PromptSegment::ImagePlaceholder { image_idx } => Some(*image_idx),
                _ => None,
            })
            .collect();
        assert_eq!(placeholders, vec![0, 1]);

        let ink_segs = format_inkling2_messages_segments(&msgs, &[], true, None).unwrap();
        let ink_ph: Vec<usize> = ink_segs
            .iter()
            .filter_map(|s| match s {
                PromptSegment::ImagePlaceholder { image_idx } => Some(*image_idx),
                _ => None,
            })
            .collect();
        assert_eq!(ink_ph, vec![0, 1]);

        // Image in system role is rejected by both Qwen and Inkling templates
        let bad_req = parse_json(
            br#"{"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}"#,
        )
        .unwrap();
        let (bad_msgs, _) = parse_chat_messages(&bad_req).unwrap();
        assert!(format_qwen35_messages_segments(&bad_msgs, &[], false).is_err());
        assert!(format_inkling2_messages_segments(&bad_msgs, &[], true, None).is_err());
    }

    #[test]
    fn decode_and_plan_enforces_cumulative_byte_budget_and_early_ctx_stop() {
        use m3tis_models::vision::inkling2_vision::Inkling2VisionConfig;
        let vspec = VisionSpec::Inkling2(Inkling2VisionConfig {
            num_hidden_layers: 1,
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 1,
            head_dim: 64,
            patch_size: 20,
            merge_size: 2,
            cell_height: 40,
            cell_width: 40,
            posemb_grid_size: 8,
            projection_hidden_dim: 64,
            text_hidden_size: 64,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_token_id: 200_054,
        });
        // Valid 80x40 grayscale PGM (`P5\n80 40\n255\n` + 3200 bytes) -> 12,800 RGBA bytes, 2 tokens
        let mut pgm = b"P5\n80 40\n255\n".to_vec();
        pgm.resize(pgm.len() + 80 * 40, 128);
        let b64_encode = |data: &[u8]| -> String {
            const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in data.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TAB[((n >> 18) & 63) as usize] as char);
                out.push(TAB[((n >> 12) & 63) as usize] as char);
                out.push(if chunk.len() > 1 { TAB[((n >> 6) & 63) as usize] as char } else { '=' });
                out.push(if chunk.len() > 2 { TAB[(n & 63) as usize] as char } else { '=' });
            }
            out
        };
        let uri = format!("data:image/x-portable-graymap;base64,{}", b64_encode(&pgm));

        // 1. Cumulative decoded RGBA byte budget stops before allocating the 3rd image
        let err_budget = decode_and_plan_request_images(
            &[uri.clone(), uri.clone(), uri.clone()],
            &vspec,
            1024,
            25_600,
        )
        .unwrap_err();
        assert!(err_budget.contains("budget"), "unexpected error: {err_budget}");

        // 2. Early context-limit rejection stops BEFORE attempting to decode invalid trailing URL
        let err_ctx = decode_and_plan_request_images(
            &[uri.clone(), uri, "https://should-never-be-reached.invalid/x.png".to_owned()],
            &vspec,
            4,
            1024 * 1024,
        )
        .unwrap_err();
        assert!(err_ctx.contains("max_ctx"), "unexpected error: {err_ctx}");
    }
}
