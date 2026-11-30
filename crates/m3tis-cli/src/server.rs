//! Zero-dependency OpenAI-compatible HTTP/1.1 + SSE inference server (`m3tis serve`).
//!
//! Endpoints:
//! - `GET  /health`                : Live status, architecture, context window, VRAM/RAM slots, drafter state
//! - `GET  /v1/models`             : OpenAI model catalog
//! - `POST /v1/chat/completions`   : OpenAI Chat Completions (streaming SSE & JSON) with `<think>`
//!                                   -> `reasoning_content` and `<tool_call>` -> `tool_calls` support
//! - `POST /v1/completions`        : Raw text completion endpoint

use m3tis_format::chat::{
    format_glm53_messages, format_inkling2_messages, format_qwen35_messages, parse_openai_tools,
    parse_tool_call_args_kv, Glm53StreamParser, Inkling2StreamParser, ParsedToolCall,
    RichChatMessage, StreamDelta, ToolCallMsg,
};
use m3tis_format::json::{json_quote, parse_json, JsonVal};
use m3tis_format::tokenizer::{BpeTokenizer, StreamDecoder};
use m3tis_models::engine::{ChatTemplateKind, GenerateRequest, InferenceEngine};
use m3tis_models::glm53::ForwardOpts;
use std::error::Error;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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

pub fn run_server(
    engine: &mut dyn InferenceEngine,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)?;
    let ls = engine.load_summary();
    println!(
        "[m3tis serve] listening on http://{addr} | model={} ({}) | drafter={} | vram_slots={} | ram_slots={} | max_ctx={} | thinking={}",
        cfg.model_name,
        engine.arch().as_str(),
        engine.has_drafter(),
        ls.vram_slots,
        ls.ram_slots,
        engine.max_ctx(),
        cfg.default_thinking,
    );
    println!("[m3tis serve] endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions");

    for incoming in listener.incoming() {
        match incoming {
            Ok(mut stream) => {
                if let Err(e) = handle_connection(&mut stream, engine, tokenizer, cfg) {
                    eprintln!("[serve] connection error: {e}");
                }
            }
            Err(e) => eprintln!("[serve] accept error: {e}"),
        }
    }
    Ok(())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn handle_connection(
    stream: &mut TcpStream,
    engine: &mut dyn InferenceEngine,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let (method, path, body) = match read_http_request(stream)? {
        Some(r) => r,
        None => return Ok(()),
    };
    let clean_path = path.split('?').next().unwrap_or(&path);

    if method == "OPTIONS" {
        write_response(stream, 204, "No Content", "text/plain", b"")?;
        return Ok(());
    }

    match (method.as_str(), clean_path) {
        ("GET", "/health") => {
            let h = engine.health();
            let body = format!(
                r#"{{"status":"ok","model":{},"arch":{},"drafter":{},"max_ctx":{},"vram_slots":{},"ram_slots":{},"vram_am_pinned":{},"ram_am_pinned":{}}}"#,
                json_quote(&cfg.model_name),
                json_quote(h.arch),
                h.drafter,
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
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(stream, &body, engine, tokenizer, cfg)?;
        }
        ("POST", "/v1/completions") => {
            handle_completions(stream, &body, engine, tokenizer, cfg)?;
        }
        _ => {
            let err = format!(
                r#"{{"error":{{"message":"unknown route {} {}","type":"invalid_request_error"}}}}"#,
                method, clean_path
            );
            write_response(stream, 404, "Not Found", "application/json", err.as_bytes())?;
        }
    }
    Ok(())
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<(String, String, Vec<u8>)>, Box<dyn Error>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("/").to_owned();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > 64 * 1024 * 1024 {
        return Err("request body exceeds 64 MiB".into());
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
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

fn parse_chat_messages(req: &JsonVal) -> Option<Vec<RichChatMessage>> {
    let arr = req.get("messages")?.as_arr()?;
    let mut msgs = Vec::with_capacity(arr.len());
    for item in arr {
        if item.as_obj().is_none() {
            continue;
        }
        let role = item.get_str("role").unwrap_or("user").to_owned();
        let content = extract_message_content(item.get("content"));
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
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    Some(msgs)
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

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    engine: &mut dyn InferenceEngine,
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
    let max_cap = engine.max_ctx().min(32768) as i64;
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

    let messages = match parse_chat_messages(&req) {
        Some(m) => m,
        None => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"missing 'messages' array","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
    };

    let prompt_str = match engine.chat_template() {
        ChatTemplateKind::Glm5 => {
            format_glm53_messages(&messages, &tools, enable_thinking, reasoning_effort.as_deref())
        }
        ChatTemplateKind::ChatMl => format_qwen35_messages(&messages, &tools, enable_thinking),
        ChatTemplateKind::Inkling2 => {
            format_inkling2_messages(&messages, &tools, enable_thinking, reasoning_effort.as_deref())
        }
    };
    let is_inkling2 = engine.chat_template() == ChatTemplateKind::Inkling2;
    let skip_special_decode = !is_inkling2;
    let prompt_tokens = tokenizer.encode(&prompt_str);
    if prompt_tokens.len() >= engine.max_ctx().saturating_sub(2) {
        let msg = format!(
            r#"{{"error":{{"message":"prompt {} tokens exceeds max_ctx {}","type":"invalid_request_error"}}}}"#,
            prompt_tokens.len(),
            engine.max_ctx()
        );
        write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
        return Ok(());
    }

    let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-m3tis-{req_seq}");
    let call_prefix = format!("call_m3tis_{req_seq}");
    let created = unix_now();
    let pre_stats = engine.pool_stats();
    let gen_req = GenerateRequest {
        prompt_tokens: &prompt_tokens,
        max_tokens,
        max_drafts: cfg.max_drafts,
        conf_threshold: cfg.draft_conf,
        temperature,
        top_p,
        seed,
        fwd_opts: cfg.fwd_opts,
    };

    if do_stream {
        write_sse_headers(stream)?;
        let init_chunk = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
            json_quote(&req_id),
            created,
            json_quote(&req_model)
        );
        if stream.write_all(init_chunk.as_bytes()).is_err() {
            return Ok(());
        }
        let _ = stream.flush();

        let mut dec = StreamDecoder::new();
        let mut glm_parser = (!is_inkling2).then(|| Glm53StreamParser::new(enable_thinking, &tools, &call_prefix));
        let mut ink_parser = is_inkling2.then(|| Inkling2StreamParser::new(&call_prefix));
        let mut full_text = String::new();
        let mut write_failed = false;

        let res = engine.generate_stream(&gen_req, &mut |tok_id| {
            let piece = dec.push(tokenizer, tok_id, skip_special_decode);
            if piece.is_empty() {
                return true;
            }
            full_text.push_str(&piece);
            if !stop_seqs.is_empty() && stop_seqs.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                return false;
            }
            let deltas = if let Some(ref mut p) = ink_parser {
                p.push(&piece)
            } else {
                glm_parser.as_mut().unwrap().push(&piece)
            };
            for delta in deltas {
                let chunk = format_sse_delta(&req_id, created, &req_model, &delta);
                if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    return false;
                }
            }
            true
        })?;

        if !write_failed {
            let tail = dec.flush();
            if !tail.is_empty() {
                let deltas = if let Some(ref mut p) = ink_parser {
                    p.push(&tail)
                } else {
                    glm_parser.as_mut().unwrap().push(&tail)
                };
                for delta in deltas {
                    let chunk = format_sse_delta(&req_id, created, &req_model, &delta);
                    let _ = stream.write_all(chunk.as_bytes());
                }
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
            } else {
                res.finish_reason
            };
            let comp_toks = res.generated_tokens.len();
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
        log_request_stats(&req_id, true, &res, &pre_stats, &engine.pool_stats());
    } else {
        let mut dec = StreamDecoder::new();
        let mut full_text = String::new();
        let res = engine.generate_stream(&gen_req, &mut |tok_id| {
            let piece = dec.push(tokenizer, tok_id, skip_special_decode);
            full_text.push_str(&piece);
            if !stop_seqs.is_empty() && stop_seqs.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                return false;
            }
            true
        })?;
        full_text.push_str(&dec.flush());
        for s in &stop_seqs {
            if !s.is_empty() && full_text.ends_with(s) {
                let new_len = full_text.len() - s.len();
                full_text.truncate(new_len);
                break;
            }
        }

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

        let post_stats = engine.pool_stats();
        let comp_toks = res.generated_tokens.len();
        let pf_tps = res.prompt_tokens as f64 / res.prefill_secs.max(1e-6);
        let dec_tps = comp_toks.saturating_sub(1) as f64 / res.decode_secs.max(1e-6);
        let vh = post_stats.vram_hits - pre_stats.vram_hits;
        let vm = post_stats.vram_misses - pre_stats.vram_misses;
        let vhit_pct = 100.0 * vh as f64 / (vh + vm).max(1) as f64;
        let tok_rd = if res.spec_stats.rounds > 0 {
            comp_toks.saturating_sub(1) as f64 / res.spec_stats.rounds as f64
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
        log_request_stats(&req_id, false, &res, &pre_stats, &post_stats);
    }
    Ok(())
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    engine: &mut dyn InferenceEngine,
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
        .clamp(1, engine.max_ctx().min(32768) as i64) as usize;
    let temperature = req.get_f64("temperature").unwrap_or(0.0) as f32;
    let top_p = req.get_f64("top_p").unwrap_or(0.95) as f32;
    let seed = req.get_i64("seed").map(|v| v as u64).unwrap_or_else(unix_now);
    let prompt_tokens = tokenizer.encode(prompt);
    let req_id = format!("cmpl-m3tis-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
    let pre_stats = engine.pool_stats();

    let gen_req = GenerateRequest {
        prompt_tokens: &prompt_tokens,
        max_tokens,
        max_drafts: cfg.max_drafts,
        conf_threshold: cfg.draft_conf,
        temperature,
        top_p,
        seed,
        fwd_opts: cfg.fwd_opts,
    };
    let res = engine.generate_stream(&gen_req, &mut |_| true)?;
    let text = tokenizer.decode(&res.generated_tokens, true);
    let comp_toks = res.generated_tokens.len();
    let resp = format!(
        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_quote(&req_id),
        unix_now(),
        json_quote(&req_model),
        json_quote(&text),
        json_quote(res.finish_reason),
        res.prompt_tokens,
        comp_toks,
        res.prompt_tokens + comp_toks
    );
    write_response(stream, 200, "OK", "application/json", resp.as_bytes())?;
    log_request_stats(&req_id, false, &res, &pre_stats, &engine.pool_stats());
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

fn extract_message_content(v: Option<&JsonVal>) -> String {
    match v {
        Some(JsonVal::Str(s)) => s.clone(),
        Some(JsonVal::Arr(arr)) => {
            let mut out = String::new();
            for item in arr {
                if item.get_str("type") == Some("text") {
                    if let Some(t) = item.get_str("text") {
                        out.push_str(t);
                    }
                } else if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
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

        let msgs = parse_chat_messages(&req).unwrap();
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
}
