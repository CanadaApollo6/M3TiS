//! ACP v1 JSON-RPC 2.0 bidirectional transport over newline-delimited streams.
//!
//! Design invariant: NOTHING other than JSON-RPC 2.0 frames may ever be written to the
//! outgoing writer (`stdout` in production). All diagnostics go to `stderr` or log files.

use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

/// Incoming JSON-RPC request or notification sent by the ACP client.
#[derive(Debug)]
pub struct IncomingRpc {
    pub id: Option<Value>,
    pub method: String,
    pub params: Value,
}

/// Client response to an outgoing agent->client JSON-RPC request (e.g. `session/request_permission`).
#[derive(Debug)]
pub enum ClientRpcResult {
    Ok(Value),
    Err { code: i64, message: String },
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionDecision {
    AllowOnce,
    AllowAlways,
    RejectOnce,
    RejectAlways,
    Cancelled,
}

impl PermissionDecision {
    pub fn is_allowed(self) -> bool {
        matches!(self, Self::AllowOnce | Self::AllowAlways)
    }
}

/// Option presented in `session/request_permission`.
#[derive(Debug, Clone)]
pub struct PermissionChoice {
    pub option_id: String,
    pub name: String,
    pub kind: &'static str,
}

pub fn default_permission_choices() -> Vec<PermissionChoice> {
    vec![
        PermissionChoice {
            option_id: "allow_once".to_owned(),
            name: "Allow once".to_owned(),
            kind: "allow_once",
        },
        PermissionChoice {
            option_id: "allow_always".to_owned(),
            name: "Always allow".to_owned(),
            kind: "allow_always",
        },
        PermissionChoice {
            option_id: "reject_once".to_owned(),
            name: "Reject".to_owned(),
            kind: "reject_once",
        },
    ]
}

/// Canonical key for matching JSON-RPC request/response IDs (integer or string).
fn id_key(id: &Value) -> Option<String> {
    match id {
        Value::Number(n) => Some(format!("n:{n}")),
        Value::String(s) => Some(format!("s:{s}")),
        _ => None,
    }
}

struct TransportInner {
    writer: Mutex<Box<dyn Write + Send>>,
    next_id: AtomicI64,
    pending: Mutex<HashMap<String, mpsc::SyncSender<ClientRpcResult>>>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    closed: AtomicBool,
}

/// Thread-safe handle to the ACP JSON-RPC transport.
#[derive(Clone)]
pub struct AcpTransport {
    inner: Arc<TransportInner>,
}

impl AcpTransport {
    /// Start the dedicated reader thread on `reader` and return `(transport, incoming_rx, reader_handle)`.
    pub fn spawn<R, W>(
        reader: R,
        writer: W,
    ) -> (Self, mpsc::Receiver<IncomingRpc>, thread::JoinHandle<()>)
    where
        R: BufRead + Send + 'static,
        W: Write + Send + 'static,
    {
        let inner = Arc::new(TransportInner {
            writer: Mutex::new(Box::new(writer)),
            next_id: AtomicI64::new(1_000_000),
            pending: Mutex::new(HashMap::new()),
            cancels: Mutex::new(HashMap::new()),
            closed: AtomicBool::new(false),
        });
        let (tx, rx) = mpsc::channel::<IncomingRpc>();
        let reader_inner = Arc::clone(&inner);
        let handle = thread::Builder::new()
            .name("m3tis-acp-reader".to_owned())
            .spawn(move || reader_loop(reader, reader_inner, tx))
            .expect("spawn acp reader thread");
        (Self { inner }, rx, handle)
    }

    /// Register (or replace) the active cancel flag for a session so `session/cancel`
    /// fires immediately in the reader thread without waiting for the prompt loop.
    /// If the transport is already closed (EOF), marks `flag` cancelled atomically.
    pub fn register_cancel(&self, session_id: &str, flag: Arc<AtomicBool>) -> bool {
        let Ok(mut map) = self.inner.cancels.lock() else {
            flag.store(true, Ordering::Release);
            return false;
        };
        if self.inner.closed.load(Ordering::Acquire) {
            flag.store(true, Ordering::Release);
            return false;
        }
        map.insert(session_id.to_owned(), flag);
        true
    }

    pub fn unregister_cancel(&self, session_id: &str) {
        if let Ok(mut map) = self.inner.cancels.lock() {
            map.remove(session_id);
        }
    }

    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }

    fn write_frame(&self, frame: &Value) -> std::io::Result<()> {
        let mut line = serde_json::to_string(frame)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        line.push('\n');
        let mut w = self
            .inner
            .writer
            .lock()
            .map_err(|_| std::io::Error::other("acp writer mutex poisoned"))?;
        w.write_all(line.as_bytes())?;
        w.flush()
    }

    pub fn send_response(&self, id: Value, result: Value) -> std::io::Result<()> {
        self.write_frame(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result,
        }))
    }

    pub fn send_error(&self, id: Value, code: i64, message: impl Into<String>) -> std::io::Result<()> {
        self.write_frame(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": code,
                "message": message.into(),
            }
        }))
    }

    pub fn send_notification(&self, method: &str, params: Value) -> std::io::Result<()> {
        self.write_frame(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))
    }

    pub fn send_update(&self, session_id: &str, update: Value) -> std::io::Result<()> {
        self.send_notification(
            "session/update",
            json!({
                "sessionId": session_id,
                "update": update,
            }),
        )
    }

    pub fn send_thought_chunk(&self, session_id: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        let _ = self.send_update(
            session_id,
            json!({
                "sessionUpdate": "agent_thought_chunk",
                "content": { "type": "text", "text": text },
            }),
        );
    }

    pub fn send_message_chunk(&self, session_id: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        let _ = self.send_update(
            session_id,
            json!({
                "sessionUpdate": "agent_message_chunk",
                "content": { "type": "text", "text": text },
            }),
        );
    }

    pub fn send_tool_call(
        &self,
        session_id: &str,
        tool_call_id: &str,
        name: &str,
        title: &str,
        kind: &str,
        status: &str,
        raw_input: Value,
        locations: Vec<Value>,
    ) {
        let mut obj = json!({
            "sessionUpdate": "tool_call",
            "toolCallId": tool_call_id,
            "name": name,
            "title": title,
            "kind": kind,
            "status": status,
            "rawInput": raw_input,
        });
        if !locations.is_empty() {
            obj["locations"] = Value::Array(locations);
        }
        let _ = self.send_update(session_id, obj);
    }

    pub fn send_tool_call_update(
        &self,
        session_id: &str,
        tool_call_id: &str,
        status: &str,
        content: Vec<Value>,
        raw_output: Option<Value>,
    ) {
        let mut obj = json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_call_id,
            "status": status,
            "content": content,
        });
        if let Some(raw) = raw_output {
            obj["rawOutput"] = raw;
        }
        let _ = self.send_update(session_id, obj);
    }

    pub fn send_config_options_update(&self, session_id: &str, config_options: Value) {
        let _ = self.send_update(
            session_id,
            json!({
                "sessionUpdate": "config_option_update",
                "configOptions": config_options,
            }),
        );
    }

    pub fn send_current_mode_update(&self, session_id: &str, mode_id: &str) {
        let _ = self.send_update(
            session_id,
            json!({
                "sessionUpdate": "current_mode_update",
                "currentModeId": mode_id,
            }),
        );
    }

    pub fn send_available_commands_update(&self, session_id: &str, commands: Value) {
        let _ = self.send_update(
            session_id,
            json!({
                "sessionUpdate": "available_commands_update",
                "availableCommands": commands,
            }),
        );
    }

    /// Send a `session/request_permission` request to the ACP client and block until the user
    /// chooses an option, cancels, or the connection closes.
    pub fn request_permission(
        &self,
        session_id: &str,
        tool_call: Value,
        choices: &[PermissionChoice],
        cancel: Option<&AtomicBool>,
    ) -> PermissionDecision {
        if self.is_closed() || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return PermissionDecision::Cancelled;
        }
        let req_id_num = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let req_id = json!(req_id_num);
        let key = id_key(&req_id).unwrap();
        let (tx, rx) = mpsc::sync_channel::<ClientRpcResult>(1);
        {
            let Ok(mut map) = self.inner.pending.lock() else {
                return PermissionDecision::Cancelled;
            };
            map.insert(key.clone(), tx);
        }

        let options_json: Vec<Value> = choices
            .iter()
            .map(|c| {
                json!({
                    "optionId": c.option_id,
                    "name": c.name,
                    "kind": c.kind,
                })
            })
            .collect();

        let frame = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/request_permission",
            "params": {
                "sessionId": session_id,
                "toolCall": tool_call,
                "options": options_json,
            }
        });
        if self.write_frame(&frame).is_err() {
            if let Ok(mut map) = self.inner.pending.lock() {
                map.remove(&key);
            }
            return PermissionDecision::Cancelled;
        }

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) || self.is_closed() {
                if let Ok(mut map) = self.inner.pending.lock() {
                    map.remove(&key);
                }
                return PermissionDecision::Cancelled;
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(ClientRpcResult::Ok(val)) => {
                    return parse_permission_outcome(&val, choices);
                }
                Ok(ClientRpcResult::Err { .. }) | Ok(ClientRpcResult::Closed) => {
                    return PermissionDecision::Cancelled;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return PermissionDecision::Cancelled;
                }
            }
        }
    }
}

fn parse_permission_outcome(val: &Value, choices: &[PermissionChoice]) -> PermissionDecision {
    let Some(outcome) = val.get("outcome") else {
        return PermissionDecision::Cancelled;
    };
    let kind_str = outcome.get("outcome").and_then(Value::as_str).unwrap_or("");
    if kind_str != "selected" {
        return PermissionDecision::Cancelled;
    }
    let Some(opt_id) = outcome.get("optionId").and_then(Value::as_str) else {
        return PermissionDecision::Cancelled;
    };
    if let Some(choice) = choices.iter().find(|c| c.option_id == opt_id) {
        return match choice.kind {
            "allow_once" => PermissionDecision::AllowOnce,
            "allow_always" => PermissionDecision::AllowAlways,
            "reject_once" => PermissionDecision::RejectOnce,
            "reject_always" => PermissionDecision::RejectAlways,
            _ => PermissionDecision::RejectOnce,
        };
    }
    match opt_id {
        "allow_once" => PermissionDecision::AllowOnce,
        "allow_always" => PermissionDecision::AllowAlways,
        "reject_always" => PermissionDecision::RejectAlways,
        "reject_once" => PermissionDecision::RejectOnce,
        _ => PermissionDecision::RejectOnce,
    }
}

fn reader_loop<R: BufRead>(
    mut reader: R,
    inner: Arc<TransportInner>,
    incoming_tx: mpsc::Sender<IncomingRpc>,
) {
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break, // EOF
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let _ = write_raw_frame(
                    &inner,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": {
                            "code": -32700,
                            "message": format!("Parse error: {e}"),
                        }
                    }),
                );
                continue;
            }
        };

        let Some(obj) = val.as_object() else {
            let _ = write_raw_frame(
                &inner,
                &json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: expected JSON object",
                    }
                }),
            );
            continue;
        };

        let raw_id = obj.get("id").cloned();
        let valid_err_id = match &raw_id {
            Some(v @ (Value::Number(_) | Value::String(_) | Value::Null)) => v.clone(),
            _ => Value::Null,
        };

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            let _ = write_raw_frame(
                &inner,
                &json!({
                    "jsonrpc": "2.0",
                    "id": valid_err_id,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: jsonrpc must be \"2.0\"",
                    }
                }),
            );
            continue;
        }

        // Incoming message with a "method" is a request or notification from the client.
        if let Some(method_val) = obj.get("method") {
            let Some(method) = method_val.as_str() else {
                let _ = write_raw_frame(
                    &inner,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": valid_err_id,
                        "error": {
                            "code": -32600,
                            "message": "Invalid Request: method must be a string",
                        }
                    }),
                );
                continue;
            };
            if let Some(ref id_v) = raw_id {
                if !matches!(id_v, Value::Number(_) | Value::String(_) | Value::Null) {
                    let _ = write_raw_frame(
                        &inner,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": Value::Null,
                            "error": {
                                "code": -32600,
                                "message": "Invalid Request: invalid id type",
                            }
                        }),
                    );
                    continue;
                }
            }
            if let Some(p) = obj.get("params") {
                if !matches!(p, Value::Object(_) | Value::Array(_)) {
                    let _ = write_raw_frame(
                        &inner,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": valid_err_id,
                            "error": {
                                "code": -32600,
                                "message": "Invalid Request: params must be an object or array",
                            }
                        }),
                    );
                    continue;
                }
            }
            let params = obj.get("params").cloned().unwrap_or(Value::Null);
            if method == "session/cancel" {
                if let Some(sid) = params.get("sessionId").and_then(Value::as_str) {
                    if let Ok(map) = inner.cancels.lock() {
                        if let Some(flag) = map.get(sid) {
                            flag.store(true, Ordering::Release);
                        }
                    }
                }
            }
            if incoming_tx
                .send(IncomingRpc {
                    id: raw_id,
                    method: method.to_owned(),
                    params,
                })
                .is_err()
            {
                break;
            }
            continue;
        }

        // Otherwise, it must be a response (result or error) to an outgoing agent->client request.
        if (obj.contains_key("result") || obj.contains_key("error"))
            && let Some(key) = raw_id.as_ref().and_then(id_key)
        {
            let waiter = inner.pending.lock().ok().and_then(|mut m| m.remove(&key));
            if let Some(tx) = waiter {
                let res = if let Some(err) = obj.get("error") {
                    ClientRpcResult::Err {
                        code: err.get("code").and_then(Value::as_i64).unwrap_or(-32000),
                        message: err
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("client error")
                            .to_owned(),
                    }
                } else {
                    ClientRpcResult::Ok(obj.get("result").cloned().unwrap_or(Value::Null))
                };
                let _ = tx.send(res);
            }
            continue;
        }

        let _ = write_raw_frame(
            &inner,
            &json!({
                "jsonrpc": "2.0",
                "id": valid_err_id,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: missing method or response fields",
                }
            }),
        );
    }

    // Mark closed under the cancels mutex so no new cancel flag can register after EOF,
    // then wake all active cancel flags and pending permission waiters.
    {
        if let Ok(map) = inner.cancels.lock() {
            inner.closed.store(true, Ordering::Release);
            for flag in map.values() {
                flag.store(true, Ordering::Release);
            }
        } else {
            inner.closed.store(true, Ordering::Release);
        }
    }
    if let Ok(mut pending) = inner.pending.lock() {
        for (_, tx) in pending.drain() {
            let _ = tx.send(ClientRpcResult::Closed);
        }
    }
}

fn write_raw_frame(inner: &TransportInner, frame: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_string(frame)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    line.push('\n');
    let mut w = inner
        .writer
        .lock()
        .map_err(|_| std::io::Error::other("acp writer mutex poisoned"))?;
    w.write_all(line.as_bytes())?;
    w.flush()
}

/// Helper to build a standard ACP text ToolCallContent block.
pub fn tool_text_content(text: impl Into<String>) -> Value {
    json!({
        "type": "content",
        "content": {
            "type": "text",
            "text": text.into(),
        }
    })
}

/// Helper to build a standard ACP native Diff ToolCallContent block.
pub fn tool_diff_content(path: &str, old_text: Option<&str>, new_text: &str) -> Value {
    json!({
        "type": "diff",
        "path": path,
        "oldText": old_text,
        "newText": new_text,
    })
}
