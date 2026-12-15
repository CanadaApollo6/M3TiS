//! Streaming OpenAI-compatible `/v1/chat/completions` SSE client for `m3tis serve`.
//!
//! Uses raw `TcpStream` over HTTP/1.1 so `session/cancel` drops the socket immediately
//! (triggering instant GPU abort inside `m3tis serve`).

use crate::daemon::{connect_any_addr, parse_http_base_url, resolve_addrs_cancellable};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct LlmToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default)]
pub struct LlmUsage {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct LlmResponse {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<LlmToolCall>,
    pub finish_reason: String,
    pub usage: Option<LlmUsage>,
    pub cancelled: bool,
}

/// AKV stateless cache-drop specification sent to pure-attention `m3tis serve` endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AkvRequestCacheOps {
    pub drop_message_indices: Vec<usize>,
    pub repos: bool,
}

#[derive(Debug, Clone)]
pub struct ChatRequest<'a> {
    pub base_url: &'a str,
    pub model: &'a str,
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub enable_thinking: bool,
    pub reasoning_effort: Option<&'a str>,
    pub temperature: f64,
    pub max_tokens: usize,
    pub timeout_secs: u64,
    pub cache_ops: Option<&'a AkvRequestCacheOps>,
}

/// Stream a chat completion, invoking `on_reasoning` and `on_content` as deltas arrive.
pub fn stream_chat_completion(
    req: &ChatRequest<'_>,
    cancel: Option<&AtomicBool>,
    mut on_reasoning: impl FnMut(&str),
    mut on_content: impl FnMut(&str),
) -> Result<LlmResponse, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Ok(LlmResponse {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: "cancelled".to_owned(),
            usage: None,
            cancelled: true,
        });
    }

    let (_norm, host, port) = parse_http_base_url(req.base_url)?;
    let connect_deadline = Instant::now() + Duration::from_secs(10);
    let addrs = match resolve_addrs_cancellable(&host, port, connect_deadline, cancel) {
        Ok(a) => a,
        Err(e) if cancel.is_some_and(|c| c.load(Ordering::Acquire)) => {
            let _ = e;
            return Ok(cancelled_response());
        }
        Err(e) => return Err(e),
    };

    let mut payload = json!({
        "model": req.model,
        "messages": req.messages,
        "stream": true,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "enable_thinking": req.enable_thinking,
    });
    if !req.tools.is_empty() {
        payload["tools"] = Value::Array(req.tools.to_vec());
    }
    if let Some(eff) = req.reasoning_effort {
        payload["reasoning_effort"] = Value::String(eff.to_owned());
    }
    if let Some(ops) = req.cache_ops {
        if !ops.drop_message_indices.is_empty() {
            payload["cache_ops"] = json!({
                "drop_message_indices": ops.drop_message_indices,
                "repos": ops.repos,
            });
        }
    }
    let body_bytes =
        serde_json::to_vec(&payload).map_err(|e| format!("serialize chat request: {e}"))?;

    let mut stream = match connect_any_addr(&addrs, connect_deadline, cancel) {
        Ok(s) => s,
        Err(e) if cancel.is_some_and(|c| c.load(Ordering::Acquire)) => {
            let _ = e;
            return Ok(cancelled_response());
        }
        Err(e) => return Err(format!("connect to {host}:{port}: {e}")),
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));

    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Content-Type: application/json\r\n\
         Accept: text/event-stream\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body_bytes.len()
    );
    stream
        .write_all(http_req.as_bytes())
        .and_then(|_| stream.write_all(&body_bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write chat request: {e}"))?;

    let deadline = Instant::now() + Duration::from_secs(req.timeout_secs.max(30));
    let mut reader = BufReader::new(stream);

    // Read HTTP status line + headers.
    let status_line = read_line_cancellable(&mut reader, cancel, deadline)?;
    let Some(status_line) = status_line else {
        return Ok(cancelled_response());
    };
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut is_chunked = false;
    let mut content_type = String::new();
    loop {
        let Some(hline) = read_line_cancellable(&mut reader, cancel, deadline)? else {
            return Ok(cancelled_response());
        };
        if hline == "\r\n" || hline == "\n" || hline.is_empty() {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if kl == "content-type" {
                content_type = val.to_ascii_lowercase();
            }
        }
    }

    if status_code != 200 {
        let err_body = read_body_to_string(&mut reader, is_chunked, cancel, deadline)?;
        let msg = serde_json::from_str::<Value>(&err_body)
            .ok()
            .and_then(|v| {
                v.get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| {
                let s = err_body.trim();
                if s.is_empty() {
                    format!("HTTP {status_code}")
                } else {
                    format!("HTTP {status_code}: {s}")
                }
            });
        return Err(msg);
    }

    // If a non-streaming JSON body came back despite stream=true, parse it cleanly.
    if content_type.contains("application/json") && !content_type.contains("text/event-stream") {
        let body = read_body_to_string(&mut reader, is_chunked, cancel, deadline)?;
        return parse_non_streaming_response(&body, &mut on_reasoning, &mut on_content);
    }

    // Stream SSE lines (supporting both raw SSE and Transfer-Encoding: chunked).
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tc_acc: BTreeMap<usize, LlmToolCall> = BTreeMap::new();
    let mut finish_reason = String::new();
    let mut saw_done = false;
    let mut saw_finish_reason = false;
    let mut usage: Option<LlmUsage> = None;

    let mut handle_line = |raw_line: &str| -> Result<bool, String> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.is_empty() || line.starts_with(':') {
            return Ok(false);
        }
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(false);
        };
        let data = data.trim();
        if data.is_empty() {
            return Ok(false);
        }
        if data == "[DONE]" {
            saw_done = true;
            return Ok(true);
        }
        let val: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        if let Some(err_msg) = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
        {
            return Err(format!("m3tis serve error: {err_msg}"));
        }
        if let Some(u) = val.get("usage") {
            let pt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
            let ct = u
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let tt = u
                .get("total_tokens")
                .and_then(Value::as_u64)
                .unwrap_or((pt + ct) as u64) as usize;
            let cached = u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            usage = Some(LlmUsage {
                prompt_tokens: pt,
                cached_tokens: cached,
                completion_tokens: ct,
                total_tokens: tt,
            });
        }
        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                if !fr.is_empty() {
                    finish_reason = fr.to_owned();
                    saw_finish_reason = true;
                }
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    if !r.is_empty() {
                        reasoning.push_str(r);
                        on_reasoning(r);
                    }
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    if !c.is_empty() {
                        content.push_str(c);
                        on_content(c);
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let entry = tc_acc.entry(idx).or_insert_with(|| LlmToolCall {
                            id: String::new(),
                            name: String::new(),
                            arguments: String::new(),
                        });
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            if !id.is_empty() {
                                entry.id = id.to_owned();
                            }
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                if !name.is_empty() {
                                    entry.name.push_str(name);
                                }
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                entry.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
        }
        Ok(false)
    };

    let cancelled = if is_chunked {
        stream_chunked_lines(&mut reader, cancel, deadline, &mut handle_line)?
    } else {
        stream_raw_lines(&mut reader, cancel, deadline, &mut handle_line)?
    };

    if cancelled {
        return Ok(LlmResponse {
            reasoning,
            content,
            tool_calls: Vec::new(),
            finish_reason: "cancelled".to_owned(),
            usage,
            cancelled: true,
        });
    }

    if !saw_done && !saw_finish_reason {
        return Err("LLM stream ended unexpectedly before completion (no finish_reason or [DONE])".to_owned());
    }

    let mut tool_calls: Vec<LlmToolCall> = tc_acc
        .into_values()
        .enumerate()
        .filter(|(_, tc)| !tc.name.is_empty())
        .map(|(i, mut tc)| {
            if tc.id.is_empty() {
                tc.id = format!("call_m3tis_acp_{i}");
            }
            if tc.arguments.trim().is_empty() {
                tc.arguments = "{}".to_owned();
            }
            tc
        })
        .collect();

    if finish_reason.is_empty() {
        finish_reason = if tool_calls.is_empty() {
            "stop".to_owned()
        } else {
            "tool_calls".to_owned()
        };
    }

    // Deduplicate empty trailing call IDs just in case.
    for (i, tc) in tool_calls.iter_mut().enumerate() {
        if tc.id.is_empty() {
            tc.id = format!("call_m3tis_acp_{i}");
        }
    }

    Ok(LlmResponse {
        reasoning,
        content,
        tool_calls,
        finish_reason,
        usage,
        cancelled: false,
    })
}

fn cancelled_response() -> LlmResponse {
    LlmResponse {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: Vec::new(),
        finish_reason: "cancelled".to_owned(),
        usage: None,
        cancelled: true,
    }
}

fn read_line_cancellable<R: BufRead>(
    reader: &mut R,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<Option<String>, String> {
    let mut buf = String::new();
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(None);
        }
        if Instant::now() >= deadline {
            return Err("timed out waiting for m3tis serve response".to_owned());
        }
        match reader.read_line(&mut buf) {
            Ok(0) => return Ok(Some(buf)),
            Ok(_) => {
                if buf.ends_with('\n') {
                    return Ok(Some(buf));
                }
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read HTTP stream: {e}")),
        }
    }
}

fn read_exact_cancellable<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<bool, String> {
    let mut off = 0usize;
    while off < buf.len() {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(false);
        }
        if Instant::now() >= deadline {
            return Err("timed out reading chunked response".to_owned());
        }
        match reader.read(&mut buf[off..]) {
            Ok(0) => return Err("unexpected EOF in HTTP chunk".to_owned()),
            Ok(n) => off += n,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read HTTP chunk: {e}")),
        }
    }
    Ok(true)
}

fn stream_raw_lines<R: BufRead>(
    reader: &mut R,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
    handle_line: &mut impl FnMut(&str) -> Result<bool, String>,
) -> Result<bool, String> {
    loop {
        let Some(line) = read_line_cancellable(reader, cancel, deadline)? else {
            return Ok(true);
        };
        if line.is_empty() {
            return Ok(false);
        }
        if handle_line(&line)? {
            return Ok(false);
        }
    }
}

fn stream_chunked_lines<R: BufRead>(
    reader: &mut R,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
    handle_line: &mut impl FnMut(&str) -> Result<bool, String>,
) -> Result<bool, String> {
    let mut pending: Vec<u8> = Vec::new();
    let mut saw_zero_chunk = false;
    let mut stop_delivery = false;
    loop {
        let Some(size_line) = read_line_cancellable(reader, cancel, deadline)? else {
            return Ok(true);
        };
        if size_line.is_empty() {
            break;
        }
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            continue;
        }
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid HTTP chunk size '{size_hex}'"))?;
        if size == 0 {
            // RFC 9112 §7.1: require complete `0\r\n` last-chunk line, consume any trailer lines,
            // and verify the terminating empty line (`\r\n` or `\n`) before accepting (S20).
            if !size_line.ends_with('\n') {
                return Err("chunked HTTP stream ended before complete 0-length chunk line".to_owned());
            }
            let mut saw_final_empty = false;
            loop {
                let Some(trailer) = read_line_cancellable(reader, cancel, deadline)? else {
                    return Ok(true);
                };
                if trailer.is_empty() {
                    break;
                }
                if trailer == "\r\n" || trailer == "\n" {
                    saw_final_empty = true;
                    break;
                }
                if !trailer.ends_with('\n') {
                    break;
                }
            }
            if !saw_final_empty {
                return Err("chunked HTTP stream ended before final trailer CRLF".to_owned());
            }
            saw_zero_chunk = true;
            break;
        }
        if !size_line.ends_with('\n') {
            return Err("chunked HTTP stream ended before complete chunk size line".to_owned());
        }
        let mut rem = size;
        let mut scratch = [0u8; 8192];
        while rem > 0 {
            let want = rem.min(scratch.len());
            if !read_exact_cancellable(reader, &mut scratch[..want], cancel, deadline)? {
                return Ok(true);
            }
            rem -= want;
            if stop_delivery {
                continue;
            }
            pending.extend_from_slice(&scratch[..want]);
            while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = pending.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                if handle_line(&line)? {
                    // Stop delivering SSE frames at [DONE], but keep draining until the 0-length chunk (S20).
                    stop_delivery = true;
                    pending.clear();
                    break;
                }
            }
        }
        // Consume trailing CRLF after chunk payload.
        let mut crlf = [0u8; 2];
        if !read_exact_cancellable(reader, &mut crlf, cancel, deadline)? {
            return Ok(true);
        }
        if crlf != *b"\r\n" {
            return Err("invalid HTTP chunk terminator (expected CRLF)".to_owned());
        }
    }
    if !stop_delivery && !pending.is_empty() {
        let line = String::from_utf8_lossy(&pending);
        let _ = handle_line(&line)?;
    }
    if !saw_zero_chunk {
        return Err("chunked HTTP stream ended before terminating 0-length chunk".to_owned());
    }
    Ok(false)
}

fn read_body_to_string<R: BufRead>(
    reader: &mut R,
    is_chunked: bool,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<String, String> {
    let mut out = String::new();
    if is_chunked {
        stream_chunked_lines(reader, cancel, deadline, &mut |line| {
            out.push_str(line);
            Ok(false)
        })?;
    } else {
        loop {
            let Some(line) = read_line_cancellable(reader, cancel, deadline)? else {
                break;
            };
            if line.is_empty() {
                break;
            }
            out.push_str(&line);
        }
    }
    Ok(out)
}

fn parse_non_streaming_response(
    body: &str,
    on_reasoning: &mut impl FnMut(&str),
    on_content: &mut impl FnMut(&str),
) -> Result<LlmResponse, String> {
    let val: Value =
        serde_json::from_str(body).map_err(|e| format!("parse JSON completion response: {e}"))?;
    let choice = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| "missing choices in completion response".to_owned())?;
    let msg = choice.get("message").unwrap_or(&Value::Null);
    let reasoning = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if !reasoning.is_empty() {
        on_reasoning(&reasoning);
    }
    let content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if !content.is_empty() {
        on_content(&content);
    }
    let mut tool_calls = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(Value::as_array) {
        for (i, tc) in arr.iter().enumerate() {
            let func = tc.get("function").unwrap_or(tc);
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("call_m3tis_acp_{i}"));
            let arguments = match func.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_owned(),
            };
            tool_calls.push(LlmToolCall {
                id,
                name: name.to_owned(),
                arguments,
            });
        }
    }
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or(if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        })
        .to_owned();
    let usage = val.get("usage").map(|u| {
        let pt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
        let ct = u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        LlmUsage {
            prompt_tokens: pt,
            cached_tokens: u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            completion_tokens: ct,
            total_tokens: u
                .get("total_tokens")
                .and_then(Value::as_u64)
                .unwrap_or((pt + ct) as u64) as usize,
        }
    });
    Ok(LlmResponse {
        reasoning,
        content,
        tool_calls,
        finish_reason,
        usage,
        cancelled: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn stream_chat_completion_serializes_akv_cache_ops_only_when_non_empty() {
        let capture_body = |ops: Option<&AkvRequestCacheOps>| -> Value {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let srv = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end = loop {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let hdr_str = std::str::from_utf8(&buf[..header_end]).unwrap();
                let cl: usize = hdr_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap();
                while buf.len() < header_end + cl {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                }
                let body: Value =
                    serde_json::from_slice(&buf[header_end..header_end + cl]).unwrap();
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                    data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n\
                    data: [DONE]\n\n";
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
                body
            });
            let base = format!("http://127.0.0.1:{port}");
            let msgs = vec![json!({"role": "user", "content": "hi"})];
            let res = stream_chat_completion(
                &ChatRequest {
                    base_url: &base,
                    model: "m",
                    messages: &msgs,
                    tools: &[],
                    enable_thinking: false,
                    reasoning_effort: None,
                    temperature: 0.0,
                    max_tokens: 16,
                    timeout_secs: 5,
                    cache_ops: ops,
                },
                None,
                |_| {},
                |_| {},
            )
            .unwrap();
            assert_eq!(res.content, "ok");
            srv.join().unwrap()
        };

        let body_none = capture_body(None);
        assert!(body_none.get("cache_ops").is_none());

        let ops = AkvRequestCacheOps {
            drop_message_indices: vec![3, 5, 7],
            repos: true,
        };
        let body_some = capture_body(Some(&ops));
        assert_eq!(
            body_some.get("cache_ops"),
            Some(&json!({"drop_message_indices": [3, 5, 7], "repos": true}))
        );
    }
}
