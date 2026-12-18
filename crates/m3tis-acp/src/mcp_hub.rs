//! MCP client hub + Omnara-style Unix-socket control plane (`$M3TIS_TOOL_SOCK`).
//!
//! Keeps ALL MCP tool schemas out of the LLM prompt prefix (preserving M3TiS KV prefix cache
//! hits), owns all MCP server connections and credentials inside `m3tis acp`, gates `tools/call`
//! through ACP `session/request_permission`, and emits live ACP `tool_call` updates for every
//! MCP call invoked from `bash` (`m3tis-tool`) or the persistent `python` REPL (`tools.call`).

use crate::PermissionMode;
use crate::acp::{
    AcpTransport, PermissionDecision, default_permission_choices, tool_text_content,
};
use crate::daemon::{connect_any_addr, resolve_addrs_cancellable};
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{Mode, OFlags, fcntl_getfl, fcntl_setfl};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::{self, Permissions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use ureq::http::Uri;
use ureq::http::header::{HeaderName, HeaderValue};
use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{
    Buffers, ConnectProxyConnector, ConnectionDetails, Connector, Either, LazyBuffers, NextTimeout,
    RustlsConnector, ShutdownHandle, Transport,
};

static HUB_SEQ: AtomicU64 = AtomicU64::new(1);
static MCP_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

const MCP_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(15);
const MCP_CALL_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_HTTP_MCP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_SSE_STREAM_BYTES: usize = 64 * 1024 * 1024;

/// MCP server specification parsed from ACP `session/new` `mcpServers`.
#[derive(Debug, Clone)]
pub enum McpServerSpec {
    Stdio {
        name: String,
        command: String,
        args: Vec<String>,
        env: Vec<(String, String)>,
    },
    Http {
        name: String,
        url: String,
        headers: Vec<(String, String)>,
    },
}

impl McpServerSpec {
    pub fn name(&self) -> &str {
        match self {
            Self::Stdio { name, .. } | Self::Http { name, .. } => name,
        }
    }

    pub fn parse_list(val: Option<&Value>) -> Vec<Self> {
        let Some(arr) = val.and_then(Value::as_array) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("mcp")
                .to_owned();
            let typ = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if typ == "http" || (typ.is_empty() && obj.contains_key("url")) {
                let Some(url) = obj.get("url").and_then(Value::as_str) else {
                    continue;
                };
                let headers = parse_kv_array(obj.get("headers"));
                out.push(Self::Http {
                    name,
                    url: url.to_owned(),
                    headers,
                });
            } else if typ == "stdio" || (typ.is_empty() && obj.contains_key("command")) {
                let Some(command) = obj.get("command").and_then(Value::as_str) else {
                    continue;
                };
                let args = obj
                    .get("args")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let env = parse_kv_array(obj.get("env"));
                out.push(Self::Stdio {
                    name,
                    command: command.to_owned(),
                    args,
                    env,
                });
            }
        }
        out
    }
}

fn parse_kv_array(v: Option<&Value>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    match v {
        Some(Value::Array(arr)) => {
            for item in arr {
                if let (Some(k), Some(val)) = (
                    item.get("name").and_then(Value::as_str),
                    item.get("value").and_then(Value::as_str),
                ) {
                    out.push((k.to_owned(), val.to_owned()));
                }
            }
        }
        Some(Value::Object(map)) => {
            for (k, val) in map {
                if let Some(s) = val.as_str() {
                    out.push((k.clone(), s.to_owned()));
                }
            }
        }
        _ => {}
    }
    out
}

/// Shared session permission policy accessible from both built-in tools and the Unix socket hub.
#[derive(Debug)]
pub struct PermissionState {
    pub mode: PermissionMode,
    pub allowed_always: HashSet<String>,
    pub rejected_always: HashSet<String>,
}

impl PermissionState {
    pub fn new(mode: PermissionMode) -> Self {
        Self {
            mode,
            allowed_always: HashSet::new(),
            rejected_always: HashSet::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct McpToolEntry {
    pub server_idx: usize,
    pub canonical_name: String,
    pub perm_key: String,
    pub server_name: String,
    pub raw_name: String,
    pub description: String,
    pub input_schema: Value,
}

enum McpTransport {
    Stdio(StdioMcpClient),
    Http(HttpMcpClient),
}

impl McpTransport {
    fn request_cancellable(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        match self {
            Self::Stdio(client) => client.request_cancellable(method, params, timeout, cancel),
            Self::Http(client) => client.request_cancellable(method, params, timeout, cancel),
        }
    }

    fn notify_cancellable(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        match self {
            Self::Stdio(client) => client.notify_cancellable(method, params, timeout, cancel),
            Self::Http(client) => client.notify_cancellable(method, params, timeout, cancel),
        }
    }
}

struct StdioMcpClient {
    child: Mutex<Child>,
    pgid: i32,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    /// Queued server-initiated replies (`ping` / `-32601`) retaining `(frame_bytes, written_offset)`
    /// until fully delivered so paused readers or call deadlines never drop a reply (S17).
    reply_queue: Arc<Mutex<VecDeque<(Vec<u8>, usize)>>>,
    pending: Arc<Mutex<HashMap<i64, mpsc::SyncSender<Result<Value, String>>>>>,
    closed: Arc<AtomicBool>,
    retired: Arc<AtomicBool>,
    next_id: AtomicI64,
    reader_handle: Mutex<Option<thread::JoinHandle<()>>>,
}

impl StdioMcpClient {
    fn spawn(
        command: &str,
        args: &[String],
        env: &[(String, String)],
        cwd: &Path,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .process_group(0);
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn MCP server '{command}': {e}"))?;
        let pgid = child.id() as i32;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "missing MCP stdin pipe".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "missing MCP stdout pipe".to_owned())?;

        // Set O_NONBLOCK on both pipes so writes and reads are strictly interruptible (S17).
        if let Ok(fl) = fcntl_getfl(&stdin) {
            let _ = fcntl_setfl(&stdin, fl | OFlags::NONBLOCK);
        }
        if let Ok(fl) = fcntl_getfl(&stdout) {
            let _ = fcntl_setfl(&stdout, fl | OFlags::NONBLOCK);
        }

        let stdin_arc = Arc::new(Mutex::new(Some(stdin)));
        let reply_queue: Arc<Mutex<VecDeque<(Vec<u8>, usize)>>> =
            Arc::new(Mutex::new(VecDeque::new()));
        let pending: Arc<Mutex<HashMap<i64, mpsc::SyncSender<Result<Value, String>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));
        let retired = Arc::new(AtomicBool::new(false));

        let r_stdin = Arc::clone(&stdin_arc);
        let r_reply_queue = Arc::clone(&reply_queue);
        let r_pending = Arc::clone(&pending);
        let r_closed = Arc::clone(&closed);
        let reader_handle = thread::Builder::new()
            .name("m3tis-stdio-mcp-reader".to_owned())
            .spawn(move || {
                let mut stdout = stdout;
                let mut raw_buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 8192];
                let poll_ts = Timespec {
                    tv_sec: 0,
                    tv_nsec: 20_000_000,
                };
                'read_loop: loop {
                    if r_closed.load(Ordering::Acquire) {
                        break;
                    }
                    // Progress any queued server replies non-blockingly whenever stdin becomes writable (S17).
                    try_drain_reply_queue_nonblocking(&r_stdin, &r_reply_queue, &r_closed);
                    let mut fds = [PollFd::new(&stdout, PollFlags::IN)];
                    match poll(&mut fds, Some(&poll_ts)) {
                        Ok(0) => continue,
                        Ok(_) => {}
                        Err(e) if e == rustix::io::Errno::INTR => continue,
                        Err(_) => break,
                    }
                    loop {
                        if r_closed.load(Ordering::Acquire) {
                            break 'read_loop;
                        }
                        match stdout.read(&mut chunk) {
                            Ok(0) => break 'read_loop,
                            Ok(n) => {
                                raw_buf.extend_from_slice(&chunk[..n]);
                                while let Some(pos) = raw_buf.iter().position(|&b| b == b'\n') {
                                    let line_bytes: Vec<u8> = raw_buf.drain(..=pos).collect();
                                    let line = String::from_utf8_lossy(&line_bytes);
                                    handle_stdio_mcp_line(
                                        line.trim(),
                                        &r_stdin,
                                        &r_reply_queue,
                                        &r_pending,
                                        &r_closed,
                                    );
                                }
                            }
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) => break 'read_loop,
                        }
                    }
                }
                r_closed.store(true, Ordering::Release);
                if let Ok(mut map) = r_pending.lock() {
                    for (_, tx) in map.drain() {
                        let _ = tx.send(Err("MCP server closed stdout unexpectedly".to_owned()));
                    }
                }
            })
            .map_err(|e| format!("spawn MCP stdio reader: {e}"))?;

        Ok(Self {
            child: Mutex::new(child),
            pgid,
            stdin: stdin_arc,
            reply_queue,
            pending,
            closed,
            retired,
            next_id: AtomicI64::new(1),
            reader_handle: Mutex::new(Some(reader_handle)),
        })
    }

    fn kill_group_now(&self) {
        if let Some(pid) = rustix::process::Pid::from_raw(self.pgid) {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
        if let Ok(mut c) = self.child.try_lock() {
            let _ = c.kill();
            let _ = c.try_wait();
        }
    }

    /// Write a JSON-RPC line using non-blocking `poll(POLLOUT)` so cancellation/timeout never
    /// leaves a background writer completing a large frame after ACP reports failure (S17).
    /// If interrupted mid-frame (`written > 0`), retires the transport and kills the child group.
    fn write_json_bounded(
        &self,
        val: &Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("MCP request cancelled".to_owned());
        }
        if self.closed.load(Ordering::Acquire) || self.retired.load(Ordering::Acquire) {
            return Err("MCP stdio server is closed".to_owned());
        }
        let mut s = serde_json::to_string(val).map_err(|e| format!("encode MCP JSON: {e}"))?;
        s.push('\n');
        let bytes = s.as_bytes();
        let deadline = Instant::now() + timeout;

        // Acquire stdin lock with cancellable try_lock loop so we never block indefinitely.
        let mut guard = loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err("MCP request cancelled".to_owned());
            }
            if self.closed.load(Ordering::Acquire) || self.retired.load(Ordering::Acquire) {
                return Err("MCP stdio server is closed".to_owned());
            }
            if Instant::now() >= deadline {
                return Err("MCP stdio write timed out".to_owned());
            }
            match self.stdin.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::WouldBlock) => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    return Err("MCP stdin lock poisoned".to_owned());
                }
            }
        };

        // Flush any queued server-initiated replies (e.g. ping) BEFORE starting a new frame,
        // strictly honoring this call's active deadline and cancellation without dropping frames (S17).
        drain_reply_queue_locked(&mut guard, &self.reply_queue, &self.closed, deadline, cancel)?;

        let mut written = 0usize;
        let poll_ts = Timespec {
            tv_sec: 0,
            tv_nsec: 20_000_000,
        };
        let check_abort = |guard: &mut std::sync::MutexGuard<'_, Option<ChildStdin>>,
                           written: usize|
         -> Option<String> {
            let interrupted = cancel.is_some_and(|c| c.load(Ordering::Acquire));
            let timed_out = Instant::now() >= deadline;
            let closed = self.closed.load(Ordering::Acquire);
            if interrupted || timed_out || closed {
                if written > 0 {
                    // Partial frame was written to pipe: retire transport so backend never sees a
                    // corrupted or late-delivered frame (S17).
                    self.retired.store(true, Ordering::Release);
                    self.closed.store(true, Ordering::Release);
                    let _ = guard.take();
                }
                return Some(if interrupted {
                    "MCP request cancelled".to_owned()
                } else if timed_out {
                    "MCP stdio write timed out".to_owned()
                } else {
                    "MCP stdio server is closed".to_owned()
                });
            }
            None
        };

        while written < bytes.len() {
            if let Some(err) = check_abort(&mut guard, written) {
                let retire_kill = written > 0;
                drop(guard);
                if retire_kill {
                    self.kill_group_now();
                }
                return Err(err);
            }

            let Some(ref mut w) = *guard else {
                return Err("MCP stdio stdin closed".to_owned());
            };
            let mut fds = [PollFd::new(&*w, PollFlags::OUT)];
            match poll(&mut fds, Some(&poll_ts)) {
                Ok(0) => continue,
                Ok(_) => {}
                Err(e) if e == rustix::io::Errno::INTR => continue,
                Err(e) => return Err(format!("poll MCP stdin: {e}")),
            }
            // Recheck cancellation and deadline AFTER poll wakes writable and BEFORE writing (S17).
            if let Some(err) = check_abort(&mut guard, written) {
                let retire_kill = written > 0;
                drop(guard);
                if retire_kill {
                    self.kill_group_now();
                }
                return Err(err);
            }
            let Some(ref mut w) = *guard else {
                return Err("MCP stdio stdin closed".to_owned());
            };
            let end = (written + 16 * 1024).min(bytes.len());
            match w.write(&bytes[written..end]) {
                Ok(0) => return Err("MCP stdio pipe closed during write".to_owned()),
                Ok(n) => written += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("write MCP stdio: {e}")),
            }
        }
        // Nonblocking best-effort drain after a completed request write so the caller can collect
        // its response immediately even if the server pauses reading its ping reply; ordered
        // blocking drain before the next write guarantees framing order (S17).
        try_drain_reply_queue_locked_nonblocking(&mut guard, &self.reply_queue, &self.closed);
        drop(guard);
        try_drain_reply_queue_nonblocking(&self.stdin, &self.reply_queue, &self.closed);
        Ok(())
    }

    fn notify_cancellable(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        self.write_json_bounded(
            &json!({
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }),
            timeout,
            cancel,
        )
    }

    fn request_cancellable(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        if self.closed.load(Ordering::Acquire) || self.retired.load(Ordering::Acquire) {
            return Err("MCP stdio server is closed".to_owned());
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(1);
        {
            let mut map = self
                .pending
                .lock()
                .map_err(|_| "MCP pending lock poisoned".to_owned())?;
            map.insert(id, tx);
        }
        let deadline = Instant::now() + timeout;
        if let Err(e) = self.write_json_bounded(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            timeout,
            cancel,
        ) {
            if let Ok(mut map) = self.pending.lock() {
                map.remove(&id);
            }
            return Err(e);
        }

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                if let Ok(mut map) = self.pending.lock() {
                    map.remove(&id);
                }
                let _ = self.notify_cancellable(
                    "notifications/cancelled",
                    json!({ "requestId": id, "reason": "Cancelled by user" }),
                    Duration::from_millis(250),
                    None,
                );
                return Err("MCP request cancelled".to_owned());
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                if let Ok(mut map) = self.pending.lock() {
                    map.remove(&id);
                }
                return Err(format!("MCP stdio request '{method}' timed out"));
            };
            match rx.recv_timeout(rem.min(Duration::from_millis(25))) {
                Ok(res) => return res,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    try_drain_reply_queue_nonblocking(&self.stdin, &self.reply_queue, &self.closed);
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("MCP server disconnected".to_owned());
                }
            }
        }
    }
}

/// Drain queued server-initiated replies while holding `stdin`, strictly honoring `deadline`
/// and `cancel` and retaining `(bytes, offset)` in `reply_queue` until completely delivered (S17).
fn drain_reply_queue_locked(
    guard: &mut Option<ChildStdin>,
    reply_queue: &Arc<Mutex<VecDeque<(Vec<u8>, usize)>>>,
    closed: &Arc<AtomicBool>,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    let poll_ts = Timespec {
        tv_sec: 0,
        tv_nsec: 20_000_000,
    };
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("MCP request cancelled".to_owned());
        }
        if closed.load(Ordering::Acquire) {
            return Err("MCP stdio server is closed".to_owned());
        }
        let front = reply_queue
            .lock()
            .ok()
            .and_then(|q| q.front().cloned());
        let Some((bytes, mut off)) = front else {
            return Ok(());
        };
        let Some(ref mut w) = *guard else {
            return Err("MCP stdio stdin closed".to_owned());
        };
        while off < bytes.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                update_reply_front_offset(reply_queue, off);
                return Err("MCP request cancelled".to_owned());
            }
            if closed.load(Ordering::Acquire) {
                update_reply_front_offset(reply_queue, off);
                return Err("MCP stdio server is closed".to_owned());
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                update_reply_front_offset(reply_queue, off);
                return Err("MCP stdio write timed out".to_owned());
            };
            let step = rem.min(Duration::from_millis(20));
            let step_ts = Timespec {
                tv_sec: step.as_secs() as i64,
                tv_nsec: step.subsec_nanos() as i64,
            };
            let _ = poll_ts;
            let mut fds = [PollFd::new(&*w, PollFlags::OUT)];
            match poll(&mut fds, Some(&step_ts)) {
                Ok(0) => continue,
                Ok(_) => {}
                Err(e) if e == rustix::io::Errno::INTR => continue,
                Err(e) => {
                    update_reply_front_offset(reply_queue, off);
                    return Err(format!("poll MCP stdin reply: {e}"));
                }
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                update_reply_front_offset(reply_queue, off);
                return Err("MCP request cancelled".to_owned());
            }
            if closed.load(Ordering::Acquire) {
                update_reply_front_offset(reply_queue, off);
                return Err("MCP stdio server is closed".to_owned());
            }
            if Instant::now() >= deadline {
                update_reply_front_offset(reply_queue, off);
                return Err("MCP stdio write timed out".to_owned());
            }
            match w.write(&bytes[off..]) {
                Ok(0) => {
                    update_reply_front_offset(reply_queue, off);
                    return Err("MCP stdio pipe closed during reply write".to_owned());
                }
                Ok(n) => off += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    update_reply_front_offset(reply_queue, off);
                    return Err(format!("write MCP stdio reply: {e}"));
                }
            }
        }
        // Only pop once the entire reply frame has been written to the pipe!
        if let Ok(mut q) = reply_queue.lock() {
            let _ = q.pop_front();
        }
    }
}

fn update_reply_front_offset(reply_queue: &Arc<Mutex<VecDeque<(Vec<u8>, usize)>>>, off: usize) {
    if let Ok(mut q) = reply_queue.lock() {
        if let Some(front) = q.front_mut() {
            front.1 = off;
        }
    }
}

fn try_drain_reply_queue_locked_nonblocking(
    guard: &mut Option<ChildStdin>,
    reply_queue: &Arc<Mutex<VecDeque<(Vec<u8>, usize)>>>,
    closed: &Arc<AtomicBool>,
) {
    let Some(ref mut w) = *guard else {
        return;
    };
    loop {
        if closed.load(Ordering::Acquire) {
            return;
        }
        let front = reply_queue.lock().ok().and_then(|q| q.front().cloned());
        let Some((bytes, mut off)) = front else {
            return;
        };
        while off < bytes.len() {
            match w.write(&bytes[off..]) {
                Ok(0) => {
                    update_reply_front_offset(reply_queue, off);
                    return;
                }
                Ok(n) => off += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    update_reply_front_offset(reply_queue, off);
                    return;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    update_reply_front_offset(reply_queue, off);
                    return;
                }
            }
        }
        if let Ok(mut q) = reply_queue.lock() {
            let _ = q.pop_front();
        }
    }
}

/// Pure non-blocking attempt to advance queued server replies without blocking the reader loop.
fn try_drain_reply_queue_nonblocking(
    stdin: &Arc<Mutex<Option<ChildStdin>>>,
    reply_queue: &Arc<Mutex<VecDeque<(Vec<u8>, usize)>>>,
    closed: &Arc<AtomicBool>,
) {
    if closed.load(Ordering::Acquire) {
        return;
    }
    let has_more = reply_queue.lock().ok().is_some_and(|q| !q.is_empty());
    if !has_more {
        return;
    }
    let Ok(mut g) = stdin.try_lock() else {
        return;
    };
    try_drain_reply_queue_locked_nonblocking(&mut g, reply_queue, closed);
}

fn handle_stdio_mcp_line(
    trimmed: &str,
    stdin: &Arc<Mutex<Option<ChildStdin>>>,
    reply_queue: &Arc<Mutex<VecDeque<(Vec<u8>, usize)>>>,
    pending: &Arc<Mutex<HashMap<i64, mpsc::SyncSender<Result<Value, String>>>>>,
    closed: &Arc<AtomicBool>,
) {
    if trimmed.is_empty() {
        return;
    }
    let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
        return;
    };

    // Server-to-client request (has both method and id, e.g., `ping`).
    if let (Some(method), Some(req_id)) = (
        msg.get("method").and_then(Value::as_str),
        msg.get("id").filter(|v| !v.is_null()),
    ) {
        let reply = if method == "ping" {
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {},
            })
        } else {
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": format!("client method '{method}' not supported"),
                }
            })
        };
        if let Ok(mut s) = serde_json::to_string(&reply) {
            s.push('\n');
            // Enqueue reply with offset=0 behind any active writer so server pings are never dropped (S17).
            if let Ok(mut q) = reply_queue.lock() {
                if q.len() < 256 {
                    q.push_back((s.into_bytes(), 0));
                }
            }
            try_drain_reply_queue_nonblocking(stdin, reply_queue, closed);
        }
        return;
    }

    // Response to one of our outgoing client->server requests.
    if let Some(id) = msg.get("id").and_then(Value::as_i64) {
        let waiter = pending.lock().ok().and_then(|mut m| m.remove(&id));
        if let Some(tx) = waiter {
            let res = if let Some(err) = msg.get("error") {
                let text = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("MCP error")
                    .to_owned();
                Err(text)
            } else {
                Ok(msg.get("result").cloned().unwrap_or(Value::Null))
            };
            let _ = tx.send(res);
        }
    }
}

impl Drop for StdioMcpClient {
    fn drop(&mut self) {
        // Signal reader and writers to stop, then terminate the child process group BEFORE
        // touching the stdin lock so Drop never stalls behind a paused backend (S17).
        self.closed.store(true, Ordering::Release);
        if let Some(pid) = rustix::process::Pid::from_raw(self.pgid) {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
        if let Ok(mut c) = self.child.lock() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Ok(mut g) = self.stdin.try_lock() {
            let _ = g.take();
        }
        if let Ok(mut h) = self.reader_handle.lock() {
            if let Some(handle) = h.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Validate configured MCP HTTP headers using `http` crate types and reject transport-owned
/// framing headers before opening any network connection (R3-7).
fn validate_http_headers(headers: &[(String, String)]) -> Result<Vec<(String, String)>, String> {
    let mut validated = Vec::with_capacity(headers.len());
    for (k, v) in headers {
        let name = HeaderName::from_bytes(k.as_bytes())
            .map_err(|_| format!("invalid HTTP header name '{k}'"))?;
        HeaderValue::from_str(v)
            .map_err(|_| format!("invalid HTTP header value for '{k}'"))?;
        let lower = name.as_str();
        if matches!(
            lower,
            "host"
                | "content-length"
                | "transfer-encoding"
                | "connection"
                | "content-type"
                | "accept"
                | "mcp-session-id"
                | "te"
                | "upgrade"
                | "keep-alive"
                | "proxy-connection"
        ) {
            return Err(format!(
                "HTTP header '{k}' is reserved by the MCP transport and cannot be overridden"
            ));
        }
        validated.push((k.clone(), v.clone()));
    }
    Ok(validated)
}

/// Streamable HTTP MCP client supporting:
/// - Cancellable `http://` transport via direct `TcpStream` (dual-stack addr fallback + bounded
///   reads + instant socket drop + `notifications/cancelled`).
/// - Cancellable `https://` transport via `ureq::Agent::shutdown()` + worker thread join (S13).
struct HttpMcpClient {
    url: String,
    headers: Vec<(String, String)>,
    session_id: Mutex<Option<String>>,
    next_id: AtomicI64,
    #[cfg(test)]
    test_root_pem: Option<Vec<u8>>,
}

impl HttpMcpClient {
    fn new(url: String, headers: Vec<(String, String)>) -> Result<Self, String> {
        let validated = validate_http_headers(&headers)?;
        if !url.starts_with("http://") && !url.starts_with("https://") {
            return Err(format!(
                "unsupported MCP HTTP URL '{url}': expected http:// or https://"
            ));
        }
        Ok(Self {
            url,
            headers: validated,
            session_id: Mutex::new(None),
            next_id: AtomicI64::new(1),
            #[cfg(test)]
            test_root_pem: None,
        })
    }

    #[cfg(test)]
    fn with_test_root_pem(mut self, pem: Vec<u8>) -> Self {
        self.test_root_pem = Some(pem);
        self
    }

    fn current_session_id(&self) -> Option<String> {
        self.session_id.lock().ok().and_then(|g| g.clone())
    }

    fn set_session_id(&self, sid: String) {
        if let Ok(mut g) = self.session_id.lock() {
            *g = Some(sid);
        }
    }

    fn notify_cancellable(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let (res, _sent) = self.post_json_cancellable(&payload, None, timeout, cancel);
        let _ = res?;
        Ok(())
    }

    fn request_cancellable(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("MCP request cancelled".to_owned());
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let (res, request_sent) = self.post_json_cancellable(&payload, Some(id), timeout, cancel);
        match res {
            Ok(Some(msg)) => {
                if let Some(err) = msg.get("error") {
                    let text = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("MCP HTTP error");
                    return Err(text.to_owned());
                }
                Ok(msg.get("result").cloned().unwrap_or(Value::Null))
            }
            Ok(None) => Err(format!("empty HTTP MCP response for {method}")),
            Err(e) => {
                if request_sent && cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    let _ = self.notify_cancellable(
                        "notifications/cancelled",
                        json!({ "requestId": id, "reason": "Cancelled by user" }),
                        Duration::from_millis(500),
                        None,
                    );
                }
                Err(e)
            }
        }
    }

    fn post_json_cancellable(
        &self,
        payload: &Value,
        expected_id: Option<i64>,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> (Result<Option<Value>, String>, bool) {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return (Err("MCP request cancelled".to_owned()), false);
        }
        if let Some((host, port, path)) = parse_plain_http_url(&self.url) {
            self.post_plain_http(&host, port, &path, payload, expected_id, timeout, cancel)
        } else {
            self.post_https_ureq(payload, expected_id, timeout, cancel)
        }
    }

    /// Direct cancellable HTTP/1.1 POST over `TcpStream`: interruptible DNS (S13) + nonblocking
    /// dual-stack dial (R3-2) + bounded reads (R3-6) + complete header verification (R3-5).
    /// Returns `(result, request_was_transmitted)`.
    #[allow(clippy::too_many_arguments)]
    fn post_plain_http(
        &self,
        host: &str,
        port: u16,
        path: &str,
        payload: &Value,
        expected_id: Option<i64>,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> (Result<Option<Value>, String>, bool) {
        let deadline = Instant::now() + timeout;
        let connect_deadline = Instant::now() + timeout.min(Duration::from_secs(5));
        let addrs = match resolve_addrs_cancellable(host, port, connect_deadline, cancel) {
            Ok(a) => a,
            Err(e) => return (Err(format!("resolve HTTP MCP {host}:{port}: {e}")), false),
        };
        if addrs.is_empty() {
            return (Err(format!("no address for HTTP MCP {host}:{port}")), false);
        }

        let mut stream = match connect_any_addr(&addrs, connect_deadline, cancel) {
            Ok(s) => s,
            Err(e) => return (Err(format!("connect HTTP MCP {}: {e}", self.url)), false),
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
        let Some(write_rem) = deadline.checked_duration_since(Instant::now()) else {
            return (Err("HTTP MCP request timed out".to_owned()), false);
        };
        let _ = stream.set_write_timeout(Some(write_rem.min(Duration::from_secs(5))));

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return (Err("MCP request cancelled".to_owned()), false);
        }

        let body = match serde_json::to_vec(payload) {
            Ok(b) => b,
            Err(e) => return (Err(format!("encode HTTP MCP: {e}")), false),
        };
        let host_hdr = if host.contains(':') {
            format!("[{host}]:{port}")
        } else {
            format!("{host}:{port}")
        };
        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {host_hdr}\r\n\
             Content-Type: application/json\r\n\
             Accept: application/json, text/event-stream\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n",
            body.len()
        );
        if let Some(sid) = self.current_session_id() {
            req_head.push_str(&format!("Mcp-Session-Id: {sid}\r\n"));
        }
        for (k, v) in &self.headers {
            req_head.push_str(&format!("{k}: {v}\r\n"));
        }
        req_head.push_str("\r\n");

        // Interruptible nonblocking request write so cancelling a backpressured upload aborts in
        // <=20ms and closes the TCP socket before the peer receives the full body (S13).
        if let Err(e) = write_tcp_cancellable(&mut stream, req_head.as_bytes(), cancel, deadline)
            .and_then(|()| write_tcp_cancellable(&mut stream, &body, cancel, deadline))
        {
            let _ = stream.shutdown(Shutdown::Both);
            return (Err(e), false);
        }

        let res = (|| -> Result<Option<Value>, String> {
            let mut reader = BufReader::new(stream);
            let status_line = read_http_line_cancellable(&mut reader, cancel, deadline)?;
            if status_line.is_empty() || !status_line.ends_with('\n') {
                return Err("HTTP MCP response closed before complete status line".to_owned());
            }
            let status_code = status_line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(0);

            let mut content_type = String::new();
            let mut is_chunked = false;
            let mut content_length: Option<usize> = None;
            let mut staged_session_id: Option<String> = None;
            let mut header_lines = 0usize;
            let mut saw_header_end = false;
            loop {
                let line = read_http_line_cancellable(&mut reader, cancel, deadline)?;
                if line.is_empty() {
                    break;
                }
                if line == "\r\n" || line == "\n" {
                    saw_header_end = true;
                    break;
                }
                if !line.ends_with('\n') {
                    return Err("HTTP MCP response closed mid-header line".to_owned());
                }
                header_lines += 1;
                if header_lines > 256 {
                    return Err("HTTP MCP response exceeded 256 header lines".to_owned());
                }
                if let Some((k, v)) = line.split_once(':') {
                    let kl = k.trim().to_ascii_lowercase();
                    let val = v.trim();
                    if kl == "mcp-session-id" && !val.is_empty() {
                        if HeaderValue::from_str(val).is_ok() {
                            // Stage session ID until full response validation succeeds (R3-5).
                            staged_session_id = Some(val.to_owned());
                        }
                    } else if kl == "content-type" {
                        content_type = val.to_ascii_lowercase();
                    } else if kl == "transfer-encoding"
                        && val.to_ascii_lowercase().contains("chunked")
                    {
                        is_chunked = true;
                    } else if kl == "content-length" {
                        let parsed = val
                            .parse::<usize>()
                            .map_err(|_| format!("invalid HTTP MCP Content-Length '{val}'"))?;
                        if let Some(prev) = content_length {
                            if prev != parsed {
                                return Err("conflicting HTTP MCP Content-Length headers".to_owned());
                            }
                        }
                        content_length = Some(parsed);
                    }
                }
            }
            if !saw_header_end {
                return Err("HTTP MCP response closed before end of headers".to_owned());
            }

            if status_code < 200 || status_code >= 300 {
                let err_text = read_http_body_cancellable(
                    &mut reader,
                    is_chunked,
                    content_length,
                    cancel,
                    deadline,
                )
                .unwrap_or_default();
                return Err(format!("HTTP MCP status {status_code}: {}", err_text.trim()));
            }

            let check_active = || -> Result<(), String> {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err("MCP request cancelled".to_owned());
                }
                if Instant::now() >= deadline {
                    return Err("HTTP MCP request timed out".to_owned());
                }
                Ok(())
            };

            let Some(want_id) = expected_id else {
                // Consume notification body to its framing boundary (chunk terminator, Content-Length,
                // or close-delimited EOF) under deadline/size cap before committing session ID (R3-5).
                if status_code != 204 && status_code != 304 {
                    let _ = read_http_body_cancellable(
                        &mut reader,
                        is_chunked,
                        content_length,
                        cancel,
                        deadline,
                    )?;
                }
                // Recheck cancellation and deadline after draining final bytes/EOF (R3-5b).
                check_active()?;
                if let Some(sid) = staged_session_id {
                    self.set_session_id(sid);
                }
                return Ok(None);
            };

            if content_type.contains("text/event-stream") {
                let val = parse_sse_jsonrpc_cancellable(
                    &mut reader,
                    is_chunked,
                    want_id,
                    cancel,
                    deadline,
                )?;
                check_active()?;
                // Commit session ID ONLY when a matching JSON-RPC result/error arrived (R3-5).
                if val.is_some() {
                    if let Some(sid) = staged_session_id {
                        self.set_session_id(sid);
                    }
                }
                return Ok(val);
            }

            let text = read_http_body_cancellable(
                &mut reader,
                is_chunked,
                content_length,
                cancel,
                deadline,
            )?;
            check_active()?;
            if text.trim().is_empty() {
                // Request expected a JSON-RPC reply: empty 200 is a failure, do NOT commit session ID (R3-5).
                return Ok(None);
            }
            let parsed: Value =
                serde_json::from_str(&text).map_err(|e| format!("parse HTTP MCP JSON: {e}"))?;
            if parsed.get("id").and_then(Value::as_i64) != Some(want_id) {
                return Err(format!(
                    "HTTP MCP response id mismatch (expected {want_id}, got {:?})",
                    parsed.get("id")
                ));
            }
            if parsed.get("result").is_none() && parsed.get("error").is_none() {
                return Err("HTTP MCP response missing result or error field".to_owned());
            }
            check_active()?;
            if let Some(sid) = staged_session_id {
                self.set_session_id(sid);
            }
            Ok(Some(parsed))
        })();
        (res, true)
    }

    /// Fully interruptible HTTPS request via custom `ureq` Resolver + Connector + TxTracker:
    /// - DNS resolution interrupts in <=20ms on cancel/timeout (S13).
    /// - TCP connect uses nonblocking `connect_any_addr` interrupting in <=20ms (R3-2, S13).
    /// - TLS handshake and response reads abort immediately via `agent.shutdown()` + `abort_flag`,
    ///   and `worker_handle` is ALWAYS joined before returning (S13).
    /// - `request_sent` tracks exact post-TLS HTTP request transmission for THIS request only (S13).
    fn post_https_ureq(
        &self,
        payload: &Value,
        expected_id: Option<i64>,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> (Result<Option<Value>, String>, bool) {
        let url = self.url.clone();
        let headers = self.headers.clone();
        let sid_in = self.current_session_id();
        let body = match serde_json::to_vec(payload) {
            Ok(b) => b,
            Err(e) => return (Err(format!("encode HTTPS MCP: {e}")), false),
        };

        let deadline = Instant::now() + timeout;
        let abort_flag = Arc::new(AtomicBool::new(false));
        let request_sent = Arc::new(AtomicBool::new(false));
        let transport_eof = Arc::new(AtomicBool::new(false));

        let origin_uri: Uri = match url.parse() {
            Ok(u) => u,
            Err(e) => return (Err(format!("invalid HTTPS MCP URL '{url}': {e}")), false),
        };
        #[allow(unused_mut)]
        let mut cfg_builder = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .timeout_connect(Some(timeout.min(Duration::from_secs(5))))
            .timeout_resolve(Some(timeout.min(Duration::from_secs(5))));
        #[cfg(test)]
        if let Some(ref pem) = self.test_root_pem {
            let cert = match ureq::tls::Certificate::from_pem(pem) {
                Ok(c) => c,
                Err(e) => return (Err(format!("invalid test TLS cert: {e}")), false),
            };
            cfg_builder = cfg_builder.tls_config(
                ureq::tls::TlsConfig::builder()
                    .root_certs(ureq::tls::RootCerts::new_with_certs(&[cert]))
                    .build(),
            );
        }
        let config = cfg_builder.build();
        let resolver = CancellableResolver {
            cancel: Arc::clone(&abort_flag),
            deadline,
        };
        let connector = ConnectProxyConnector::default()
            .chain(CancellableTcpConnector {
                cancel: Arc::clone(&abort_flag),
                deadline,
            })
            .chain(RustlsConnector::default())
            .chain(TxTrackConnector {
                origin_uri,
                cancel: Arc::clone(&abort_flag),
                request_sent: Arc::clone(&request_sent),
                transport_eof: Arc::clone(&transport_eof),
            });
        let agent = ureq::Agent::with_parts(config, connector, resolver);
        let worker_agent = agent.clone();
        let worker_eof = Arc::clone(&transport_eof);

        let (tx, rx) = mpsc::sync_channel(1);
        let worker_handle = match thread::Builder::new()
            .name("m3tis-https-mcp-req".to_owned())
            .spawn(move || {
                let mut req = worker_agent
                    .post(&url)
                    .header("Content-Type", "application/json")
                    .header("Accept", "application/json, text/event-stream");
                if let Some(ref sid) = sid_in {
                    req = req.header("Mcp-Session-Id", sid);
                }
                for (k, v) in &headers {
                    req = req.header(k.as_str(), v.as_str());
                }
                let res = (|| -> Result<(Option<Value>, Option<String>), String> {
                    let mut resp = req
                        .send(body.as_slice())
                        .map_err(|e| format!("HTTPS MCP POST {url}: {e}"))?;
                    // Reject non-2xx responses such as 304 Not Modified before reading headers/body (R3-5c).
                    if !resp.status().is_success() {
                        return Err(format!("HTTPS MCP status {}", resp.status()));
                    }
                    // Clear any transport EOF from prior redirects before reading this response's body (R3-5a).
                    worker_eof.store(false, Ordering::Release);
                    let is_chunked = resp
                        .headers()
                        .get_all("transfer-encoding")
                        .iter()
                        .filter_map(|v| v.to_str().ok())
                        .any(|v| v.to_ascii_lowercase().contains("chunked"));
                    let new_sid = resp
                        .headers()
                        .get("mcp-session-id")
                        .and_then(|v| v.to_str().ok())
                        .map(str::trim)
                        .filter(|s| !s.is_empty() && HeaderValue::from_str(s).is_ok())
                        .map(str::to_owned);
                    let Some(want_id) = expected_id else {
                        // Drain notification response body to its framing boundary before committing session ID (R3-5).
                        let _ = resp
                            .body_mut()
                            .with_config()
                            .limit(MAX_HTTP_MCP_BODY_BYTES as u64)
                            .read_to_vec()
                            .map_err(|e| format!("read HTTPS MCP notification body: {e}"))?;
                        // Reject premature transport EOF on chunked notifications (ureq tolerates EOF after `0\r\n`, R3-5a).
                        if is_chunked && worker_eof.load(Ordering::Acquire) {
                            return Err(
                                "HTTPS MCP chunked notification closed before final trailer CRLF"
                                    .to_owned(),
                            );
                        }
                        return Ok((None, new_sid));
                    };
                    let ct = resp
                        .headers()
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if ct.contains("text/event-stream") {
                        let reader = BufReader::new(resp.into_body().into_reader());
                        let v = parse_sse_jsonrpc_strict(reader, want_id)?;
                        if is_chunked && worker_eof.load(Ordering::Acquire) {
                            return Err(
                                "HTTPS MCP chunked SSE response closed before final trailer CRLF"
                                    .to_owned(),
                            );
                        }
                        return Ok((v, new_sid));
                    }
                    let text = resp
                        .body_mut()
                        .with_config()
                        .limit(MAX_HTTP_MCP_BODY_BYTES as u64)
                        .read_to_string()
                        .map_err(|e| format!("read HTTPS MCP body: {e}"))?;
                    if is_chunked && worker_eof.load(Ordering::Acquire) {
                        return Err(
                            "HTTPS MCP chunked response closed before final trailer CRLF"
                                .to_owned(),
                        );
                    }
                    if text.trim().is_empty() {
                        return Ok((None, new_sid));
                    }
                    let parsed: Value = serde_json::from_str(&text)
                        .map_err(|e| format!("parse HTTPS MCP JSON: {e}"))?;
                    if parsed.get("id").and_then(Value::as_i64) != Some(want_id) {
                        return Err(format!(
                            "HTTPS MCP response id mismatch (expected {want_id})"
                        ));
                    }
                    if parsed.get("result").is_none() && parsed.get("error").is_none() {
                        return Err("HTTPS MCP response missing result or error field".to_owned());
                    }
                    Ok((Some(parsed), new_sid))
                })();
                let _ = tx.send(res);
            }) {
            Ok(h) => h,
            Err(e) => return (Err(format!("spawn HTTPS MCP worker: {e}")), false),
        };

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                abort_flag.store(true, Ordering::Release);
                agent.shutdown();
                let _ = worker_handle.join();
                return (
                    Err("MCP request cancelled".to_owned()),
                    request_sent.load(Ordering::Acquire),
                );
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                abort_flag.store(true, Ordering::Release);
                agent.shutdown();
                let _ = worker_handle.join();
                return (
                    Err("HTTPS MCP request timed out".to_owned()),
                    request_sent.load(Ordering::Acquire),
                );
            };
            match rx.recv_timeout(rem.min(Duration::from_millis(10))) {
                Ok(Ok((val, new_sid))) => {
                    let _ = worker_handle.join();
                    // Recheck cancellation and deadline after worker completion so a completion
                    // landing inside the polling window never commits Mcp-Session-Id (R3-5b).
                    if cancel.is_some_and(|c| c.load(Ordering::Acquire))
                        || abort_flag.load(Ordering::Acquire)
                    {
                        return (
                            Err("MCP request cancelled".to_owned()),
                            request_sent.load(Ordering::Acquire),
                        );
                    }
                    if Instant::now() >= deadline {
                        return (
                            Err("HTTPS MCP request timed out".to_owned()),
                            request_sent.load(Ordering::Acquire),
                        );
                    }
                    // Commit session ID for notifications (expected_id=None) or requests with a matching reply (R3-5).
                    if expected_id.is_none() || val.is_some() {
                        if let Some(sid) = new_sid {
                            self.set_session_id(sid);
                        }
                    }
                    return (Ok(val), request_sent.load(Ordering::Acquire));
                }
                Ok(Err(e)) => {
                    let _ = worker_handle.join();
                    return (Err(e), request_sent.load(Ordering::Acquire));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    abort_flag.store(true, Ordering::Release);
                    agent.shutdown();
                    let _ = worker_handle.join();
                    return (
                        Err("HTTPS MCP worker disconnected".to_owned()),
                        request_sent.load(Ordering::Acquire),
                    );
                }
            }
        }
    }
}

#[derive(Debug)]
struct CancellableResolver {
    cancel: Arc<AtomicBool>,
    deadline: Instant,
}

impl Resolver for CancellableResolver {
    fn resolve(
        &self,
        uri: &Uri,
        _config: &ureq::config::Config,
        _timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(ureq::Error::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "MCP request cancelled",
            )));
        }
        let authority = uri
            .authority()
            .ok_or_else(|| ureq::Error::HostNotFound)?;
        let raw_host = authority.host();
        let host = raw_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_host);
        let default_port = if uri.scheme_str() == Some("https") {
            443
        } else {
            80
        };
        let port = authority.port_u16().unwrap_or(default_port);
        let resolve_deadline = (Instant::now() + Duration::from_secs(5)).min(self.deadline);
        let addrs = resolve_addrs_cancellable(host, port, resolve_deadline, Some(&self.cancel))
            .map_err(|e| {
                if self.cancel.load(Ordering::Acquire) {
                    ureq::Error::Io(io::Error::new(io::ErrorKind::Interrupted, e))
                } else if e.contains("timed out") {
                    ureq::Error::Timeout(ureq::Timeout::Resolve)
                } else {
                    ureq::Error::HostNotFound
                }
            })?;
        let mut out = self.empty();
        for addr in addrs.into_iter().take(16) {
            out.push(addr);
        }
        if out.is_empty() {
            return Err(ureq::Error::HostNotFound);
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct TcpShutdown(Arc<TcpStream>);

impl ShutdownHandle for TcpShutdown {
    fn shutdown(&self) {
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

struct CancellableTcpTransport {
    stream: Arc<TcpStream>,
    _shutdown_keep: Arc<TcpShutdown>,
    buffers: LazyBuffers,
    cancel: Arc<AtomicBool>,
    deadline: Instant,
}

impl fmt::Debug for CancellableTcpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancellableTcpTransport").finish()
    }
}

impl Transport for CancellableTcpTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, _timeout: NextTimeout) -> Result<(), ureq::Error> {
        let mut off = 0usize;
        while off < amount {
            if self.cancel.load(Ordering::Acquire) {
                return Err(ureq::Error::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "MCP request cancelled",
                )));
            }
            if Instant::now() >= self.deadline {
                return Err(ureq::Error::Timeout(ureq::Timeout::Global));
            }
            let end = (off + 16 * 1024).min(amount);
            let slice = &self.buffers.output()[off..end];
            match (&*self.stream).write(slice) {
                Ok(0) => {
                    return Err(ureq::Error::Io(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "write zero on HTTPS MCP socket",
                    )));
                }
                Ok(n) => off += n,
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(ureq::Error::Io(e)),
            }
        }
        Ok(())
    }

    fn await_input(&mut self, _timeout: NextTimeout) -> Result<bool, ureq::Error> {
        loop {
            if self.cancel.load(Ordering::Acquire) {
                return Err(ureq::Error::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "MCP request cancelled",
                )));
            }
            if Instant::now() >= self.deadline {
                return Err(ureq::Error::Timeout(ureq::Timeout::Global));
            }
            let buf = self.buffers.input_append_buf();
            match (&*self.stream).read(buf) {
                Ok(n) => {
                    self.buffers.input_appended(n);
                    return Ok(n > 0);
                }
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(ureq::Error::Io(e)),
            }
        }
    }

    fn is_open(&mut self) -> bool {
        !self.cancel.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct CancellableTcpConnector {
    cancel: Arc<AtomicBool>,
    deadline: Instant,
}

impl<In: Transport> Connector<In> for CancellableTcpConnector {
    type Out = Either<In, CancellableTcpTransport>;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        if let Some(prev) = chained {
            return Ok(Some(Either::A(prev)));
        }
        let connect_deadline = (Instant::now() + Duration::from_secs(5)).min(self.deadline);
        let stream = connect_any_addr(&details.addrs, connect_deadline, Some(&self.cancel))
            .map_err(|e| {
                if self.cancel.load(Ordering::Acquire) {
                    ureq::Error::Io(io::Error::new(io::ErrorKind::Interrupted, e))
                } else if e.contains("timed out") {
                    ureq::Error::Timeout(ureq::Timeout::Connect)
                } else {
                    ureq::Error::Io(io::Error::new(io::ErrorKind::ConnectionRefused, e))
                }
            })?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(25)));
        let shared = Arc::new(stream);
        let shutdown_handle = Arc::new(TcpShutdown(Arc::clone(&shared)));
        let weak: Weak<dyn ShutdownHandle> =
            Arc::downgrade(&(Arc::clone(&shutdown_handle) as Arc<dyn ShutdownHandle>));
        (details.register_shutdown)(weak)?;
        let buffers = LazyBuffers::new(
            details.config.input_buffer_size(),
            details.config.output_buffer_size(),
        );
        Ok(Some(Either::B(CancellableTcpTransport {
            stream: shared,
            _shutdown_keep: shutdown_handle,
            buffers,
            cancel: Arc::clone(&self.cancel),
            deadline: self.deadline,
        })))
    }
}

#[derive(Debug)]
struct TxTrackConnector {
    origin_uri: Uri,
    cancel: Arc<AtomicBool>,
    request_sent: Arc<AtomicBool>,
    transport_eof: Arc<AtomicBool>,
}

struct TxTrackTransport<T: Transport> {
    inner: T,
    cancel: Arc<AtomicBool>,
    request_sent: Arc<AtomicBool>,
    transport_eof: Arc<AtomicBool>,
    track: bool,
}

impl<T: Transport> fmt::Debug for TxTrackTransport<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TxTrackTransport").finish()
    }
}

impl<T: Transport> Transport for TxTrackTransport<T> {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.inner.buffers()
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(ureq::Error::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "MCP request cancelled",
            )));
        }
        self.inner.transmit_output(amount, timeout)?;
        if self.track && amount > 0 {
            self.request_sent.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        match self.inner.await_input(timeout) {
            Ok(false) => {
                self.transport_eof.store(true, Ordering::Release);
                Ok(false)
            }
            Err(ureq::Error::Io(e))
                if matches!(
                    e.kind(),
                    io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::ConnectionReset
                ) =>
            {
                self.transport_eof.store(true, Ordering::Release);
                Err(ureq::Error::Io(e))
            }
            other => other,
        }
    }

    fn is_open(&mut self) -> bool {
        self.inner.is_open()
    }

    fn is_tls(&self) -> bool {
        self.inner.is_tls()
    }
}

impl<In: Transport> Connector<In> for TxTrackConnector {
    type Out = TxTrackTransport<In>;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        let Some(inner) = chained else {
            return Ok(None);
        };
        // Only track transmission of the origin HTTPS request (not proxy CONNECT tunnels, S13).
        let norm_target = |u: &Uri| {
            let scheme = u.scheme_str().unwrap_or("");
            let default_port = if scheme.eq_ignore_ascii_case("https") {
                443
            } else {
                80
            };
            (
                scheme.to_ascii_lowercase(),
                u.host().unwrap_or("").to_ascii_lowercase(),
                u.port_u16().unwrap_or(default_port),
            )
        };
        let is_origin = norm_target(details.uri) == norm_target(&self.origin_uri)
            && (!details.needs_tls() || inner.is_tls());
        Ok(Some(TxTrackTransport {
            inner,
            cancel: Arc::clone(&self.cancel),
            request_sent: Arc::clone(&self.request_sent),
            transport_eof: Arc::clone(&self.transport_eof),
            track: is_origin,
        }))
    }
}

/// Write `bytes` to `stream` in nonblocking <=16 KiB slices with `poll(POLLOUT, 20ms)`,
/// rechecking `cancel` and `deadline` before and after `poll` so backpressured plain HTTP
/// uploads abort immediately on cancellation (S13).
fn write_tcp_cancellable(
    stream: &mut TcpStream,
    bytes: &[u8],
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let _ = stream.set_nonblocking(true);
    let res = (|| -> Result<(), String> {
        let mut written = 0usize;
        while written < bytes.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err("MCP request cancelled".to_owned());
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return Err("HTTP MCP write timed out".to_owned());
            };
            let step = rem.min(Duration::from_millis(20));
            let ts = Timespec {
                tv_sec: step.as_secs() as i64,
                tv_nsec: step.subsec_nanos() as i64,
            };
            let mut fds = [PollFd::new(&*stream, PollFlags::OUT)];
            match poll(&mut fds, Some(&ts)) {
                Ok(0) => continue,
                Ok(_) => {}
                Err(e) if e == rustix::io::Errno::INTR => continue,
                Err(e) => return Err(format!("poll HTTP MCP write: {e}")),
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err("MCP request cancelled".to_owned());
            }
            if Instant::now() >= deadline {
                return Err("HTTP MCP write timed out".to_owned());
            }
            let end = (written + 16 * 1024).min(bytes.len());
            match stream.write(&bytes[written..end]) {
                Ok(0) => return Err("HTTP MCP socket closed during write".to_owned()),
                Ok(n) => written += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("write HTTP MCP: {e}")),
            }
        }
        Ok(())
    })();
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    res
}

fn parse_plain_http_url(url: &str) -> Option<(String, u16, String)> {
    let rest = url.strip_prefix("http://")?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = if let Some(h_rest) = authority.strip_prefix('[') {
        let (h, tail) = h_rest.split_once(']')?;
        let p = tail
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(80);
        (h.to_owned(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        (h.to_owned(), ps.parse::<u16>().ok()?)
    } else {
        (authority.to_owned(), 80)
    };
    Some((host, port, path.to_owned()))
}

fn read_http_line_cancellable<R: BufRead>(
    reader: &mut R,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<String, String> {
    let mut buf = Vec::new();
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("MCP request cancelled".to_owned());
        }
        if Instant::now() >= deadline {
            return Err("HTTP MCP request timed out".to_owned());
        }
        match reader.fill_buf() {
            Ok(&[]) => return Ok(String::from_utf8_lossy(&buf).into_owned()),
            Ok(avail) => {
                let (take, found_nl) = match avail.iter().position(|&b| b == b'\n') {
                    Some(pos) => (pos + 1, true),
                    None => (avail.len(), false),
                };
                if buf.len().saturating_add(take) > MAX_SSE_EVENT_BYTES {
                    return Err("HTTP MCP line exceeded 16 MiB limit".to_owned());
                }
                buf.extend_from_slice(&avail[..take]);
                reader.consume(take);
                if found_nl {
                    return Ok(String::from_utf8_lossy(&buf).into_owned());
                }
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read HTTP MCP stream: {e}")),
        }
    }
}

/// Read up to `exact_len` bytes using fixed 8 KiB chunks (never allocating from untrusted
/// peer-supplied sizes up front, R3-6), checking `cancel` and `deadline`.
fn read_bounded_exact_cancellable<R: Read>(
    reader: &mut R,
    exact_len: usize,
    out: &mut Vec<u8>,
    max_total: usize,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<(), String> {
    if exact_len > max_total || out.len().saturating_add(exact_len) > max_total {
        return Err(format!("HTTP MCP response exceeded {max_total} byte limit"));
    }
    let mut rem = exact_len;
    let mut scratch = [0u8; 8192];
    while rem > 0 {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("MCP request cancelled".to_owned());
        }
        if Instant::now() >= deadline {
            return Err("HTTP MCP request timed out".to_owned());
        }
        let want = rem.min(scratch.len());
        match reader.read(&mut scratch[..want]) {
            Ok(0) => return Err("unexpected EOF in HTTP MCP body".to_owned()),
            Ok(n) => {
                out.extend_from_slice(&scratch[..n]);
                rem -= n;
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read HTTP MCP body: {e}")),
        }
    }
    Ok(())
}

fn read_exact_crlf_cancellable<R: Read>(
    reader: &mut R,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<(), String> {
    let mut tmp = Vec::with_capacity(2);
    read_bounded_exact_cancellable(reader, 2, &mut tmp, 2, cancel, deadline)?;
    if tmp != b"\r\n" {
        return Err("invalid HTTP MCP chunk terminator (expected CRLF)".to_owned());
    }
    Ok(())
}

fn read_http_body_cancellable<R: BufRead>(
    reader: &mut R,
    is_chunked: bool,
    content_length: Option<usize>,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<String, String> {
    let mut bytes = Vec::new();
    if is_chunked {
        let mut saw_zero_chunk = false;
        loop {
            let size_line = read_http_line_cancellable(reader, cancel, deadline)?;
            if size_line.is_empty() {
                break;
            }
            if !size_line.ends_with("\r\n") {
                return Err("chunked HTTP MCP response ended before complete chunk size CRLF".to_owned());
            }
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid HTTP MCP chunk size '{hex}'"))?;
            if size == 0 {
                // RFC 9112 §7.1: require strict CRLF on every trailer line and terminating empty line (R3-5).
                let mut saw_final_empty = false;
                loop {
                    let trailer = read_http_line_cancellable(reader, cancel, deadline)?;
                    if trailer.is_empty() {
                        break;
                    }
                    if trailer == "\r\n" {
                        saw_final_empty = true;
                        break;
                    }
                    if !trailer.ends_with("\r\n") {
                        break;
                    }
                }
                if !saw_final_empty {
                    return Err("chunked HTTP MCP response ended before final trailer CRLF".to_owned());
                }
                saw_zero_chunk = true;
                break;
            }
            read_bounded_exact_cancellable(
                reader,
                size,
                &mut bytes,
                MAX_HTTP_MCP_BODY_BYTES,
                cancel,
                deadline,
            )?;
            read_exact_crlf_cancellable(reader, cancel, deadline)?;
        }
        if !saw_zero_chunk {
            return Err("chunked HTTP MCP response ended before terminating 0-length chunk".to_owned());
        }
    } else if let Some(len) = content_length {
        read_bounded_exact_cancellable(
            reader,
            len,
            &mut bytes,
            MAX_HTTP_MCP_BODY_BYTES,
            cancel,
            deadline,
        )?;
    } else {
        let mut chunk = [0u8; 8192];
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err("MCP request cancelled".to_owned());
            }
            if Instant::now() >= deadline {
                return Err("HTTP MCP request timed out".to_owned());
            }
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if bytes.len().saturating_add(n) > MAX_HTTP_MCP_BODY_BYTES {
                        return Err(format!(
                            "HTTP MCP response exceeded {MAX_HTTP_MCP_BODY_BYTES} byte limit"
                        ));
                    }
                    bytes.extend_from_slice(&chunk[..n]);
                }
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("read HTTP MCP body: {e}")),
            }
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_sse_jsonrpc_cancellable<R: BufRead>(
    reader: &mut R,
    is_chunked: bool,
    expected_id: i64,
    cancel: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<Option<Value>, String> {
    let mut event_data: Vec<String> = Vec::new();
    let mut event_bytes = 0usize;
    let flush_event = |data_lines: &mut Vec<String>, ev_bytes: &mut usize| -> Option<Value> {
        *ev_bytes = 0;
        if data_lines.is_empty() {
            return None;
        }
        let joined = data_lines.join("\n");
        data_lines.clear();
        let trimmed = joined.trim();
        if trimmed.is_empty() {
            return None;
        }
        let val = serde_json::from_str::<Value>(trimmed).ok()?;
        let has_result_or_err = val.get("result").is_some() || val.get("error").is_some();
        if has_result_or_err && val.get("id").and_then(Value::as_i64) == Some(expected_id) {
            return Some(val);
        }
        None
    };

    let mut feed_line = |raw: &str| -> Result<Option<Value>, String> {
        let trimmed_end = raw.trim_end_matches(['\r', '\n']);
        if trimmed_end.is_empty() {
            return Ok(flush_event(&mut event_data, &mut event_bytes));
        }
        if trimmed_end.starts_with(':') {
            return Ok(None);
        }
        if let Some(rest) = trimmed_end.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            event_bytes = event_bytes.saturating_add(payload.len() + 1);
            if event_bytes > MAX_SSE_EVENT_BYTES {
                return Err(format!(
                    "HTTP MCP SSE event exceeded {MAX_SSE_EVENT_BYTES} byte limit"
                ));
            }
            event_data.push(payload.to_owned());
        }
        Ok(None)
    };

    if is_chunked {
        let mut pending: Vec<u8> = Vec::new();
        let mut total_stream_bytes = 0usize;
        let mut scratch = [0u8; 8192];
        let mut saw_zero_chunk = false;
        loop {
            let size_line = read_http_line_cancellable(reader, cancel, deadline)?;
            if size_line.is_empty() {
                break;
            }
            if !size_line.ends_with("\r\n") {
                return Err(
                    "chunked HTTP MCP SSE response ended before complete chunk size CRLF".to_owned(),
                );
            }
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let mut rem = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid HTTP MCP SSE chunk size '{hex}'"))?;
            if rem == 0 {
                // RFC 9112 §7.1: require strict CRLF on every trailer line and terminating empty line (R3-5a).
                let mut saw_final_empty = false;
                loop {
                    let trailer = read_http_line_cancellable(reader, cancel, deadline)?;
                    if trailer.is_empty() {
                        break;
                    }
                    if trailer == "\r\n" {
                        saw_final_empty = true;
                        break;
                    }
                    if !trailer.ends_with("\r\n") {
                        break;
                    }
                }
                if !saw_final_empty {
                    return Err(
                        "chunked HTTP MCP SSE response ended before final trailer CRLF".to_owned(),
                    );
                }
                saw_zero_chunk = true;
                break;
            }
            while rem > 0 {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err("MCP request cancelled".to_owned());
                }
                if Instant::now() >= deadline {
                    return Err("HTTP MCP request timed out".to_owned());
                }
                let want = rem.min(scratch.len());
                match reader.read(&mut scratch[..want]) {
                    Ok(0) => return Err("unexpected EOF in HTTP MCP SSE chunk".to_owned()),
                    Ok(n) => {
                        rem -= n;
                        // Charge decoded stream bytes strictly as lines/fragments are consumed so
                        // trailing bytes arriving after a completed event never trip the 64 MiB
                        // stream cap across chunk boundaries (R3-6).
                        let mut slice = &scratch[..n];
                        while !slice.is_empty() {
                            match slice.iter().position(|&b| b == b'\n') {
                                Some(pos) => {
                                    let take = pos + 1;
                                    total_stream_bytes = total_stream_bytes.saturating_add(take);
                                    if total_stream_bytes > MAX_SSE_STREAM_BYTES {
                                        return Err(
                                            "HTTP MCP SSE stream exceeded 64 MiB limit".to_owned(),
                                        );
                                    }
                                    if pending.len().saturating_add(take) > MAX_SSE_EVENT_BYTES {
                                        return Err(
                                            "HTTP MCP SSE line exceeded 16 MiB limit".to_owned(),
                                        );
                                    }
                                    pending.extend_from_slice(&slice[..take]);
                                    slice = &slice[take..];
                                    let line = String::from_utf8_lossy(&pending);
                                    let found = feed_line(&line)?;
                                    pending.clear();
                                    if let Some(found) = found {
                                        return Ok(Some(found));
                                    }
                                }
                                None => {
                                    total_stream_bytes =
                                        total_stream_bytes.saturating_add(slice.len());
                                    if total_stream_bytes > MAX_SSE_STREAM_BYTES {
                                        return Err(
                                            "HTTP MCP SSE stream exceeded 64 MiB limit".to_owned(),
                                        );
                                    }
                                    if pending.len().saturating_add(slice.len())
                                        > MAX_SSE_EVENT_BYTES
                                    {
                                        return Err(
                                            "HTTP MCP SSE line exceeded 16 MiB limit".to_owned(),
                                        );
                                    }
                                    pending.extend_from_slice(slice);
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                        continue;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("read HTTP MCP SSE chunk: {e}")),
                }
            }
            read_exact_crlf_cancellable(reader, cancel, deadline)?;
        }
        if !saw_zero_chunk {
            return Err(
                "chunked HTTP MCP SSE response ended before terminating 0-length chunk".to_owned(),
            );
        }
        if !pending.is_empty() {
            let line = String::from_utf8_lossy(&pending);
            if let Some(found) = feed_line(&line)? {
                return Ok(Some(found));
            }
        }
        return Ok(flush_event(&mut event_data, &mut event_bytes));
    }

    let mut total_stream_bytes = 0usize;
    loop {
        let line = read_http_line_cancellable(reader, cancel, deadline)?;
        if line.is_empty() {
            return Ok(flush_event(&mut event_data, &mut event_bytes));
        }
        total_stream_bytes = total_stream_bytes.saturating_add(line.len());
        if total_stream_bytes > MAX_SSE_STREAM_BYTES {
            return Err("HTTP MCP SSE stream exceeded 64 MiB limit".to_owned());
        }
        if let Some(found) = feed_line(&line)? {
            return Ok(Some(found));
        }
    }
}

/// Strict SSE parser for HTTPS/ureq responses: bounded and NEVER returns mismatched-ID frames (S18, R3-6).
fn parse_sse_jsonrpc_strict<R: BufRead>(
    mut reader: R,
    expected_id: i64,
) -> Result<Option<Value>, String> {
    let mut event_data: Vec<String> = Vec::new();
    let mut event_bytes = 0usize;
    let mut line_buf = Vec::new();
    let flush_event = |data_lines: &mut Vec<String>, ev_bytes: &mut usize| -> Option<Value> {
        *ev_bytes = 0;
        if data_lines.is_empty() {
            return None;
        }
        let joined = data_lines.join("\n");
        data_lines.clear();
        let trimmed = joined.trim();
        if trimmed.is_empty() {
            return None;
        }
        let val = serde_json::from_str::<Value>(trimmed).ok()?;
        let has_result_or_err = val.get("result").is_some() || val.get("error").is_some();
        if has_result_or_err && val.get("id").and_then(Value::as_i64) == Some(expected_id) {
            return Some(val);
        }
        None
    };

    let mut total_stream_bytes = 0usize;
    loop {
        line_buf.clear();
        loop {
            match reader.fill_buf() {
                Ok(&[]) => break,
                Ok(avail) => {
                    let (take, found_nl) = match avail.iter().position(|&b| b == b'\n') {
                        Some(pos) => (pos + 1, true),
                        None => (avail.len(), false),
                    };
                    if line_buf.len().saturating_add(take) > MAX_SSE_EVENT_BYTES {
                        return Err("HTTPS MCP SSE line exceeded 16 MiB limit".to_owned());
                    }
                    line_buf.extend_from_slice(&avail[..take]);
                    reader.consume(take);
                    if found_nl {
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("read HTTPS MCP SSE: {e}")),
            }
        }
        if line_buf.is_empty() {
            return Ok(flush_event(&mut event_data, &mut event_bytes));
        }
        total_stream_bytes = total_stream_bytes.saturating_add(line_buf.len());
        if total_stream_bytes > MAX_SSE_STREAM_BYTES {
            return Err("HTTPS MCP SSE stream exceeded 64 MiB limit".to_owned());
        }
        let line = String::from_utf8_lossy(&line_buf);
        let trimmed_end = line.trim_end_matches(['\r', '\n']);
        if trimmed_end.is_empty() {
            if let Some(found) = flush_event(&mut event_data, &mut event_bytes) {
                return Ok(Some(found));
            }
            continue;
        }
        if trimmed_end.starts_with(':') {
            continue;
        }
        if let Some(rest) = trimmed_end.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            event_bytes = event_bytes.saturating_add(payload.len() + 1);
            if event_bytes > MAX_SSE_EVENT_BYTES {
                return Err("HTTPS MCP SSE event exceeded 16 MiB limit".to_owned());
            }
            event_data.push(payload.to_owned());
        }
    }
}

struct HubState {
    session_id: String,
    /// Indexed by `McpToolEntry::server_idx` so duplicate server names NEVER cross-route (S21).
    servers: Vec<Arc<McpTransport>>,
    tools: Vec<McpToolEntry>,
    transport: AcpTransport,
    permissions: Arc<Mutex<PermissionState>>,
    active_cancel: Mutex<Arc<AtomicBool>>,
    in_flight: Mutex<usize>,
    in_flight_cv: Condvar,
}

impl HubState {
    fn current_cancel(&self) -> Arc<AtomicBool> {
        self.active_cancel
            .lock()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|_| Arc::new(AtomicBool::new(true)))
    }
}

struct InFlightGuard<'a> {
    state: &'a HubState,
}

impl<'a> InFlightGuard<'a> {
    fn enter(state: &'a HubState) -> Self {
        if let Ok(mut n) = state.in_flight.lock() {
            *n += 1;
        }
        Self { state }
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut n) = self.state.in_flight.lock() {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.state.in_flight_cv.notify_all();
            }
        }
    }
}

/// Active per-session MCP hub + Unix domain socket server + `m3tis-tool` shim directory.
pub struct McpHub {
    state: Arc<HubState>,
    runtime_dir: PathBuf,
    sock_path: PathBuf,
    bin_dir: PathBuf,
    spill_dir: PathBuf,
    server_names: Vec<String>,
    warnings: Vec<String>,
    shutdown: Arc<AtomicBool>,
    listener_thread: Option<thread::JoinHandle<()>>,
}

impl McpHub {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        session_id: String,
        cwd: &Path,
        m3tis_bin: &Path,
        specs: &[McpServerSpec],
        transport: AcpTransport,
        permissions: Arc<Mutex<PermissionState>>,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let mut servers: Vec<Arc<McpTransport>> = Vec::new();
        let mut tools: Vec<McpToolEntry> = Vec::new();
        let mut used_canonical: HashSet<String> = HashSet::new();
        let mut server_names = Vec::new();
        let mut warnings = Vec::new();

        for spec in specs {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            let server_idx = servers.len();
            match connect_and_discover(spec, server_idx, cwd, &mut used_canonical, Some(&cancel)) {
                Ok((client, discovered)) => {
                    server_names.push(spec.name().to_owned());
                    servers.push(Arc::new(client));
                    tools.extend(discovered);
                }
                Err(e) => {
                    let msg = format!("MCP server '{}' unavailable: {e}", spec.name());
                    eprintln!("m3tis-acp: {msg}");
                    warnings.push(msg);
                }
            }
        }

        // Exclusively create a mode-0700 session runtime directory (never adopt a pre-existing dir).
        let runtime_dir = create_exclusive_private_dir("m3tis-acp")?;
        let bin_dir = runtime_dir.join("bin");
        create_private_subdir(&bin_dir)?;
        let spill_dir = runtime_dir.join("spills");
        create_private_subdir(&spill_dir)?;
        write_tool_shim(&bin_dir, m3tis_bin)?;

        let sock_path = runtime_dir.join("tool.sock");
        let listener = UnixListener::bind(&sock_path)
            .map_err(|e| format!("bind tool socket {}: {e}", sock_path.display()))?;
        fs::set_permissions(&sock_path, Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod 0600 {}: {e}", sock_path.display()))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking {}: {e}", sock_path.display()))?;

        let state = Arc::new(HubState {
            session_id,
            servers,
            tools,
            transport,
            permissions,
            active_cancel: Mutex::new(cancel),
            in_flight: Mutex::new(0),
            in_flight_cv: Condvar::new(),
        });
        let shutdown = Arc::new(AtomicBool::new(false));
        let t_state = Arc::clone(&state);
        let t_shutdown = Arc::clone(&shutdown);
        let listener_thread = thread::Builder::new()
            .name("m3tis-tool-sock".to_owned())
            .spawn(move || socket_accept_loop(listener, t_state, t_shutdown))
            .map_err(|e| format!("spawn tool socket thread: {e}"))?;

        Ok(Self {
            state,
            runtime_dir,
            sock_path,
            bin_dir,
            spill_dir,
            server_names,
            warnings,
            shutdown,
            listener_thread: Some(listener_thread),
        })
    }

    /// Bind a new per-turn cancellation flag to the hub before starting a prompt turn.
    pub fn set_turn_cancel(&self, flag: Arc<AtomicBool>) {
        if let Ok(mut g) = self.state.active_cancel.lock() {
            *g = flag;
        }
    }

    /// Wait until all in-flight MCP tool calls have emitted their terminal ACP update.
    pub fn wait_in_flight_settled(&self, timeout: Duration) {
        let Ok(mut guard) = self.state.in_flight.lock() else {
            return;
        };
        let deadline = Instant::now() + timeout;
        while *guard > 0 {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            match self.state.in_flight_cv.wait_timeout(guard, rem) {
                Ok((g, _)) => guard = g,
                Err(_) => break,
            }
        }
    }

    pub fn sock_path(&self) -> &Path {
        &self.sock_path
    }

    pub fn bin_dir(&self) -> &Path {
        &self.bin_dir
    }

    pub fn spill_dir(&self) -> &Path {
        &self.spill_dir
    }

    pub fn server_names(&self) -> &[String] {
        &self.server_names
    }

    pub fn tool_count(&self) -> usize {
        self.state.tools.len()
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }
}

impl Drop for McpHub {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.state.current_cancel().store(true, Ordering::Release);
        let _ = UnixStream::connect(&self.sock_path);
        if let Some(handle) = self.listener_thread.take() {
            let _ = handle.join();
        }
        self.wait_in_flight_settled(Duration::from_secs(2));
        let _ = fs::remove_dir_all(&self.runtime_dir);
    }
}

fn create_exclusive_private_dir(prefix: &str) -> Result<PathBuf, String> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for attempt in 0..64u64 {
        let seq = HUB_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let candidate = base.join(format!("{prefix}-{pid}-{seq}-{nanos:09x}-{attempt}"));
        match rustix::fs::mkdir(&candidate, Mode::from_raw_mode(0o700)) {
            Ok(()) => {
                fs::set_permissions(&candidate, Permissions::from_mode(0o700))
                    .map_err(|e| format!("chmod 0700 {}: {e}", candidate.display()))?;
                return Ok(candidate);
            }
            Err(e) if e == rustix::io::Errno::EXIST => continue,
            Err(e) => return Err(format!("mkdir {}: {e}", candidate.display())),
        }
    }
    Err("failed to create exclusive session runtime directory after 64 attempts".to_owned())
}

fn create_private_subdir(path: &Path) -> Result<(), String> {
    rustix::fs::mkdir(path, Mode::from_raw_mode(0o700))
        .map_err(|e| format!("mkdir {}: {e}", path.display()))?;
    fs::set_permissions(path, Permissions::from_mode(0o700))
        .map_err(|e| format!("chmod 0700 {}: {e}", path.display()))?;
    Ok(())
}

fn write_tool_shim(bin_dir: &Path, m3tis_bin: &Path) -> Result<(), String> {
    let quoted = shell_single_quote(&m3tis_bin.display().to_string());
    let script = format!("#!/bin/sh\nexec {quoted} tool \"$@\"\n");
    let shim_path = bin_dir.join("m3tis-tool");
    fs::write(&shim_path, script)
        .map_err(|e| format!("write shim {}: {e}", shim_path.display()))?;
    fs::set_permissions(&shim_path, Permissions::from_mode(0o700))
        .map_err(|e| format!("chmod shim {}: {e}", shim_path.display()))?;
    Ok(())
}

fn shell_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "tool".to_owned()
    } else {
        out
    }
}

fn allocate_unique_canonical_name(
    used: &mut HashSet<String>,
    server: &str,
    raw_tool: &str,
) -> String {
    let base = format!("mcp__{}__{}", sanitize_ident(server), sanitize_ident(raw_tool));
    let base_low = base.to_ascii_lowercase();
    if used.insert(base_low) {
        return base;
    }
    for n in 2usize.. {
        let candidate = format!("{base}__{n}");
        if used.insert(candidate.to_ascii_lowercase()) {
            return candidate;
        }
    }
    unreachable!()
}

fn make_perm_key(server_idx: usize, server: &str, raw_tool: &str) -> String {
    format!(
        "mcp:{server_idx}:{}:{}:{}:{}",
        server.len(),
        server,
        raw_tool.len(),
        raw_tool
    )
}

fn connect_and_discover(
    spec: &McpServerSpec,
    server_idx: usize,
    cwd: &Path,
    used_canonical: &mut HashSet<String>,
    cancel: Option<&AtomicBool>,
) -> Result<(McpTransport, Vec<McpToolEntry>), String> {
    let transport = match spec {
        McpServerSpec::Stdio {
            command, args, env, ..
        } => McpTransport::Stdio(StdioMcpClient::spawn(command, args, env, cwd)?),
        McpServerSpec::Http { url, headers, .. } => {
            McpTransport::Http(HttpMcpClient::new(url.clone(), headers.clone())?)
        }
    };

    let deadline = Instant::now() + MCP_DISCOVERY_TIMEOUT;
    let remaining = || {
        deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| format!("MCP discovery timed out for '{}'", spec.name()))
    };

    let _init = transport.request_cancellable(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {
                "name": "m3tis-acp",
                "version": env!("CARGO_PKG_VERSION"),
            }
        }),
        remaining()?,
        cancel,
    )?;
    // Propagate initialized notification errors/cancellation and stop BEFORE tools/list (R3-5).
    transport.notify_cancellable("notifications/initialized", json!({}), remaining()?, cancel)?;
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("MCP discovery cancelled".to_owned());
    }

    let mut entries = Vec::new();
    let mut cursor: Option<String> = None;
    let sname = spec.name();
    for _ in 0..32 {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let res = transport.request_cancellable("tools/list", params, remaining()?, cancel)?;
        if let Some(arr) = res.get("tools").and_then(Value::as_array) {
            for t in arr {
                let Some(raw_name) = t.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let description = t
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let input_schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                let canonical_name =
                    allocate_unique_canonical_name(used_canonical, sname, raw_name);
                let perm_key = make_perm_key(server_idx, sname, raw_name);
                entries.push(McpToolEntry {
                    server_idx,
                    canonical_name,
                    perm_key,
                    server_name: sname.to_owned(),
                    raw_name: raw_name.to_owned(),
                    description,
                    input_schema,
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if cursor.is_none() {
            break;
        }
    }
    Ok((transport, entries))
}

fn socket_accept_loop(
    listener: UnixListener,
    state: Arc<HubState>,
    shutdown: Arc<AtomicBool>,
) {
    let _poller_guard = crate::tools::HubPollerGuard::enter(state.session_id.clone());
    while !shutdown.load(Ordering::Acquire) {
        let _ = crate::tools::poll_tracked_bash_run_files();
        match listener.accept() {
            Ok((stream, _)) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                let s = Arc::clone(&state);
                let _ = thread::Builder::new()
                    .name("m3tis-tool-req".to_owned())
                    .spawn(move || handle_socket_client(stream, &s));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => break,
        }
    }
}

fn handle_socket_client(stream: UnixStream, state: &HubState) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let Ok(n) = reader.read_line(&mut line) else {
        return;
    };
    if n == 0 {
        return;
    }
    let resp = match serde_json::from_str::<Value>(line.trim()) {
        Ok(req) => dispatch_tool_op(&req, state),
        Err(e) => json!({ "ok": false, "error": format!("invalid request JSON: {e}") }),
    };
    if let Ok(mut out) = serde_json::to_string(&resp) {
        out.push('\n');
        let _ = writer.write_all(out.as_bytes());
        let _ = writer.flush();
    }
}

fn dispatch_tool_op(req: &Value, state: &HubState) -> Value {
    let op = req.get("op").and_then(Value::as_str).unwrap_or("");
    match op {
        "list" => {
            let server_filter = req.get("server").and_then(Value::as_str);
            let items: Vec<Value> = state
                .tools
                .iter()
                .filter(|t| server_filter.is_none_or(|s| t.server_name.eq_ignore_ascii_case(s)))
                .map(|t| {
                    json!({
                        "name": t.canonical_name,
                        "server": t.server_name,
                        "tool": t.raw_name,
                        "description": first_line(&t.description, 140),
                    })
                })
                .collect();
            json!({ "ok": true, "tools": items })
        }
        "search" => {
            let query = req.get("query").and_then(Value::as_str).unwrap_or("");
            let limit = req
                .get("limit")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(10)
                .clamp(1, 50);
            let results = search_tools(&state.tools, query, limit);
            json!({ "ok": true, "tools": results })
        }
        "schema" => {
            let name = req.get("name").and_then(Value::as_str).unwrap_or("");
            match resolve_tool(&state.tools, name) {
                Ok(entry) => json!({
                    "ok": true,
                    "name": entry.canonical_name,
                    "server": entry.server_name,
                    "tool": entry.raw_name,
                    "description": entry.description,
                    "inputSchema": entry.input_schema,
                }),
                Err(e) => json!({ "ok": false, "error": e }),
            }
        }
        "call" => {
            let name = req.get("name").and_then(Value::as_str).unwrap_or("");
            let args = req
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            handle_mcp_call(state, name, args)
        }
        _ => json!({ "ok": false, "error": format!("unknown op '{op}'") }),
    }
}

fn handle_mcp_call(state: &HubState, name: &str, args: Value) -> Value {
    let _guard = InFlightGuard::enter(state);
    let turn_cancel = state.current_cancel();
    if turn_cancel.load(Ordering::Acquire) {
        return json!({ "ok": false, "error": "MCP tool call cancelled" });
    }

    let entry = match resolve_tool(&state.tools, name) {
        Ok(e) => e,
        Err(e) => return json!({ "ok": false, "error": e }),
    };
    let Some(client) = state.servers.get(entry.server_idx) else {
        return json!({
            "ok": false,
            "error": format!("MCP server '{}' is not connected", entry.server_name)
        });
    };

    let call_seq = MCP_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let acp_call_id = format!("mcp_call_{call_seq}");
    let title = format!("MCP: {}", entry.canonical_name);

    let ui_raw_input = summarize_raw_input(&args);
    state.transport.send_tool_call(
        &state.session_id,
        &acp_call_id,
        &entry.canonical_name,
        &title,
        "other",
        "pending",
        ui_raw_input,
        Vec::new(),
    );

    let decision = check_mcp_permission(
        state,
        &acp_call_id,
        &title,
        &entry.perm_key,
        &args,
        &turn_cancel,
    );
    if !decision.is_allowed() || turn_cancel.load(Ordering::Acquire) {
        let msg = if decision == PermissionDecision::Cancelled || turn_cancel.load(Ordering::Acquire)
        {
            "MCP tool call cancelled".to_owned()
        } else {
            format!("Permission denied for MCP tool '{}'", entry.canonical_name)
        };
        state.transport.send_tool_call_update(
            &state.session_id,
            &acp_call_id,
            "failed",
            vec![tool_text_content(&msg)],
            None,
        );
        return json!({ "ok": false, "error": msg });
    }

    state.transport.send_tool_call_update(
        &state.session_id,
        &acp_call_id,
        "in_progress",
        Vec::new(),
        None,
    );

    let res = client.request_cancellable(
        "tools/call",
        json!({
            "name": entry.raw_name,
            "arguments": args,
        }),
        MCP_CALL_TIMEOUT,
        Some(&turn_cancel),
    );

    if turn_cancel.load(Ordering::Acquire) {
        let msg = "MCP tool call cancelled".to_owned();
        state.transport.send_tool_call_update(
            &state.session_id,
            &acp_call_id,
            "failed",
            vec![tool_text_content(&msg)],
            None,
        );
        return json!({ "ok": false, "error": msg });
    }

    match res {
        Ok(val) => {
            let is_error = val.get("isError").and_then(Value::as_bool).unwrap_or(false);
            let text = extract_mcp_result_text(&val);
            let status = if is_error { "failed" } else { "completed" };
            let preview = truncate_preview(&text, 4000);
            state.transport.send_tool_call_update(
                &state.session_id,
                &acp_call_id,
                status,
                vec![tool_text_content(preview)],
                Some(val.clone()),
            );
            json!({
                "ok": !is_error,
                "is_error": is_error,
                "text": text,
                "raw": val,
            })
        }
        Err(e) => {
            state.transport.send_tool_call_update(
                &state.session_id,
                &acp_call_id,
                "failed",
                vec![tool_text_content(&e)],
                None,
            );
            json!({ "ok": false, "error": e })
        }
    }
}

fn check_mcp_permission(
    state: &HubState,
    acp_call_id: &str,
    title: &str,
    perm_key: &str,
    args: &Value,
    cancel: &AtomicBool,
) -> PermissionDecision {
    {
        if let Ok(g) = state.permissions.lock() {
            if g.mode == PermissionMode::Yolo || g.allowed_always.contains(perm_key) {
                return PermissionDecision::AllowAlways;
            }
            if g.rejected_always.contains(perm_key) {
                return PermissionDecision::RejectAlways;
            }
        }
    }
    let choices = default_permission_choices();
    let decision = state.transport.request_permission(
        &state.session_id,
        json!({
            "toolCallId": acp_call_id,
            "title": title,
            "kind": "other",
            "status": "pending",
            "rawInput": args,
        }),
        &choices,
        Some(cancel),
    );
    if let Ok(mut g) = state.permissions.lock() {
        match decision {
            PermissionDecision::AllowAlways => {
                g.allowed_always.insert(perm_key.to_owned());
            }
            PermissionDecision::RejectAlways => {
                g.rejected_always.insert(perm_key.to_owned());
            }
            _ => {}
        }
    }
    decision
}

fn extract_mcp_result_text(res: &Value) -> String {
    if let Some(arr) = res.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(Value::as_str) {
                parts.push(t.to_owned());
            } else if let Some(uri) = item
                .get("resource")
                .and_then(|r| r.get("text"))
                .and_then(Value::as_str)
            {
                parts.push(uri.to_owned());
            } else {
                parts.push(item.to_string());
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    if let Some(structured) = res.get("structuredContent") {
        return structured.to_string();
    }
    res.to_string()
}

fn resolve_tool<'a>(tools: &'a [McpToolEntry], name: &str) -> Result<&'a McpToolEntry, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("missing tool name".to_owned());
    }
    if let Some(t) = tools.iter().find(|t| t.canonical_name == trimmed) {
        return Ok(t);
    }
    let exact_srv: Vec<&McpToolEntry> = tools
        .iter()
        .filter(|t| format!("{}/{}", t.server_name, t.raw_name) == trimmed)
        .collect();
    if exact_srv.len() == 1 {
        return Ok(exact_srv[0]);
    }
    if exact_srv.len() > 1 {
        let names: Vec<&str> = exact_srv.iter().map(|m| m.canonical_name.as_str()).collect();
        return Err(format!(
            "ambiguous tool name '{trimmed}'; use one of: {}",
            names.join(", ")
        ));
    }
    let ci_matches: Vec<&McpToolEntry> = tools
        .iter()
        .filter(|t| {
            t.canonical_name.eq_ignore_ascii_case(trimmed)
                || format!("{}/{}", t.server_name, t.raw_name).eq_ignore_ascii_case(trimmed)
        })
        .collect();
    if ci_matches.len() == 1 {
        return Ok(ci_matches[0]);
    }
    let raw_matches: Vec<&McpToolEntry> = tools.iter().filter(|t| t.raw_name == trimmed).collect();
    if raw_matches.len() == 1 {
        return Ok(raw_matches[0]);
    }
    let matches: Vec<&McpToolEntry> = if !raw_matches.is_empty() {
        raw_matches
    } else {
        tools
            .iter()
            .filter(|t| t.raw_name.eq_ignore_ascii_case(trimmed))
            .collect()
    };
    match matches.len() {
        1 => Ok(matches[0]),
        0 => Err(format!(
            "tool '{trimmed}' not found. Run `m3tis-tool search <query>` or `m3tis-tool list`."
        )),
        _ => {
            let names: Vec<&str> = matches.iter().map(|m| m.canonical_name.as_str()).collect();
            Err(format!(
                "ambiguous tool name '{trimmed}'; use one of: {}",
                names.join(", ")
            ))
        }
    }
}

fn search_tools(tools: &[McpToolEntry], query: &str, limit: usize) -> Vec<Value> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let mut scored: Vec<(usize, &McpToolEntry)> = tools
        .iter()
        .filter_map(|t| {
            if tokens.is_empty() {
                return Some((1, t));
            }
            let name_l = t.canonical_name.to_ascii_lowercase();
            let raw_l = t.raw_name.to_ascii_lowercase();
            let server_l = t.server_name.to_ascii_lowercase();
            let desc_l = t.description.to_ascii_lowercase();
            let props_l = t
                .input_schema
                .get("properties")
                .and_then(Value::as_object)
                .map(|m| {
                    m.keys()
                        .map(|k| k.to_ascii_lowercase())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default();

            let mut score = 0usize;
            for tok in &tokens {
                if raw_l == *tok || name_l == *tok {
                    score += 12;
                } else if raw_l.contains(tok) {
                    score += 6;
                } else if name_l.contains(tok) || server_l.contains(tok) {
                    score += 4;
                }
                if desc_l.contains(tok) {
                    score += 2;
                }
                if props_l.contains(tok) {
                    score += 2;
                }
            }
            (score > 0).then_some((score, t))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.canonical_name.cmp(&b.1.canonical_name))
    });
    scored
        .into_iter()
        .take(limit)
        .map(|(score, t)| {
            json!({
                "name": t.canonical_name,
                "server": t.server_name,
                "tool": t.raw_name,
                "score": score,
                "description": first_line(&t.description, 160),
            })
        })
        .collect()
}

fn summarize_raw_input(args: &Value) -> Value {
    const MAX_UI_RAW_INPUT_BYTES: usize = 32 * 1024;
    if let Ok(s) = serde_json::to_string(args) {
        if s.len() > MAX_UI_RAW_INPUT_BYTES {
            let mut cut = 512.min(s.len());
            while cut > 0 && !s.is_char_boundary(cut) {
                cut -= 1;
            }
            return json!({
                "_truncated": true,
                "bytes": s.len(),
                "preview": &s[..cut],
            });
        }
    }
    args.clone()
}

fn first_line(s: &str, max_chars: usize) -> String {
    let line = s.lines().next().unwrap_or("").trim();
    if line.chars().count() <= max_chars {
        line.to_owned()
    } else {
        let mut out: String = line.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn truncate_preview(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n... [truncated {} bytes]",
        &s[..end],
        s.len().saturating_sub(end)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn http_mcp_notification_drains_body_before_committing_session_id_r3_5() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let t_stop = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            let mut idx = 0usize;
            while !t_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut cl = 0usize;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                break;
                            }
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    cl = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        let mut body = vec![0u8; cl];
                        if cl > 0 {
                            let _ = reader.read_exact(&mut body);
                        }
                        idx += 1;
                        match idx {
                            1 => {
                                // Truncated chunked 202: must FAIL and NOT commit poison-chunked.
                                let _ = stream.write_all(
                                    b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-chunked\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nab",
                                );
                                let _ = stream.flush();
                            }
                            2 => {
                                // Truncated Content-Length 202: must FAIL and NOT commit poison-cl.
                                let _ = stream.write_all(
                                    b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-cl\r\nContent-Length: 10\r\nConnection: close\r\n\r\nabc",
                                );
                                let _ = stream.flush();
                            }
                            3 => {
                                // Close-delimited 202 that stalls past client timeout: must FAIL and NOT commit poison-stall.
                                let _ = stream.write_all(
                                    b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-stall\r\nConnection: close\r\n\r\n",
                                );
                                let _ = stream.flush();
                                thread::sleep(Duration::from_millis(400));
                            }
                            4 => {
                                // Close-delimited 202 that closes cleanly after 120ms: must wait for EOF and commit sid-eof.
                                let _ = stream.write_all(
                                    b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: sid-eof\r\nConnection: close\r\n\r\n",
                                );
                                let _ = stream.flush();
                                thread::sleep(Duration::from_millis(120));
                            }
                            _ => {
                                // 204 No Content: no body to drain, commits sid-204 immediately.
                                let _ = stream.write_all(
                                    b"HTTP/1.1 204 No Content\r\nMcp-Session-Id: sid-204\r\nConnection: close\r\n\r\n",
                                );
                                let _ = stream.flush();
                            }
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let client = HttpMcpClient::new(format!("http://127.0.0.1:{port}/mcp"), Vec::new()).unwrap();
        client.set_session_id("initial-sid".to_owned());

        // 1. Truncated chunked 202 -> Err, session ID unchanged.
        assert!(client
            .notify_cancellable("notifications/initialized", json!({}), Duration::from_secs(2), None)
            .is_err());
        assert_eq!(client.current_session_id().as_deref(), Some("initial-sid"));

        // 2. Truncated Content-Length 202 -> Err, session ID unchanged.
        assert!(client
            .notify_cancellable("notifications/initialized", json!({}), Duration::from_secs(2), None)
            .is_err());
        assert_eq!(client.current_session_id().as_deref(), Some("initial-sid"));

        // 3. Stalled close-delimited 202 -> timeout Err, session ID unchanged.
        assert!(client
            .notify_cancellable("notifications/initialized", json!({}), Duration::from_millis(120), None)
            .is_err());
        assert_eq!(client.current_session_id().as_deref(), Some("initial-sid"));

        // 4. Clean close-delimited 202 after 120ms -> waits until EOF, then commits sid-eof.
        let t0 = Instant::now();
        client
            .notify_cancellable("notifications/initialized", json!({}), Duration::from_secs(2), None)
            .unwrap();
        assert!(
            t0.elapsed() >= Duration::from_millis(90),
            "expected client to drain close-delimited 202 to EOF, elapsed={:?}",
            t0.elapsed()
        );
        assert_eq!(client.current_session_id().as_deref(), Some("sid-eof"));

        // 5. 204 No Content -> commits sid-204 immediately.
        client
            .notify_cancellable("notifications/initialized", json!({}), Duration::from_secs(2), None)
            .unwrap();
        assert_eq!(client.current_session_id().as_deref(), Some("sid-204"));

        stop.store(true, Ordering::Release);
        let _ = srv.join();
    }

    #[test]
    fn http_mcp_cancel_and_deadline_during_final_read_do_not_commit_sid_r3_5b() {
        // Case A (close-delimited EOF) and Case B (Content-Length final bytes) arriving right
        // after `cancel` flips while the client is inside its blocking read().
        for (case_name, head, tail) in [
            (
                "close-delimited",
                "HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-eof-cancel\r\nConnection: close\r\n\r\n",
                "",
            ),
            (
                "content-length",
                "HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-cl-cancel\r\nContent-Length: 4\r\nConnection: close\r\n\r\nab",
                "cd",
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let (hdr_tx, hdr_rx) = mpsc::sync_channel::<()>(1);
            let (rel_tx, rel_rx) = mpsc::sync_channel::<()>(1);
            let srv = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut cl = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            cl = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; cl];
                if cl > 0 {
                    let _ = reader.read_exact(&mut body);
                }
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.flush();
                let _ = hdr_tx.send(());
                let _ = rel_rx.recv_timeout(Duration::from_secs(2));
                if !tail.is_empty() {
                    let _ = stream.write_all(tail.as_bytes());
                    let _ = stream.flush();
                }
                // Drop stream immediately to deliver EOF while read() is active.
            });

            let client =
                HttpMcpClient::new(format!("http://127.0.0.1:{port}/mcp"), Vec::new()).unwrap();
            client.set_session_id("initial-sid".to_owned());
            let cancel = Arc::new(AtomicBool::new(false));
            let c_bg = Arc::clone(&cancel);
            let trigger = thread::spawn(move || {
                hdr_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                // Wait briefly so client enters the final body read, then cancel right before EOF/tail.
                thread::sleep(Duration::from_millis(10));
                c_bg.store(true, Ordering::Release);
                let _ = rel_tx.send(());
            });
            let res = client.notify_cancellable(
                "notifications/initialized",
                json!({}),
                Duration::from_secs(2),
                Some(&cancel),
            );
            trigger.join().unwrap();
            srv.join().unwrap();
            assert!(res.is_err(), "R3-5b ({case_name}): expected cancel error, got {res:?}");
            assert_eq!(
                client.current_session_id().as_deref(),
                Some("initial-sid"),
                "R3-5b ({case_name}): cancelled final read committed session ID"
            );
        }

        // Case C: Deadline expires while final Content-Length bytes are delivered during read().
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut cl = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        cl = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body = vec![0u8; cl];
            if cl > 0 {
                let _ = reader.read_exact(&mut body);
            }
            let _ = stream.write_all(
                b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-deadline\r\nContent-Length: 4\r\nConnection: close\r\n\r\nab",
            );
            let _ = stream.flush();
            // Sleep past the 75ms deadline, inside the second 50ms socket read window, then send final bytes.
            thread::sleep(Duration::from_millis(85));
            let _ = stream.write_all(b"cd");
            let _ = stream.flush();
        });
        let client =
            HttpMcpClient::new(format!("http://127.0.0.1:{port}/mcp"), Vec::new()).unwrap();
        client.set_session_id("initial-sid".to_owned());
        let res = client.notify_cancellable(
            "notifications/initialized",
            json!({}),
            Duration::from_millis(75),
            None,
        );
        srv.join().unwrap();
        assert!(res.is_err(), "R3-5b (deadline): expected timeout error, got {res:?}");
        assert_eq!(client.current_session_id().as_deref(), Some("initial-sid"));
    }

    #[test]
    fn https_mcp_chunked_trailers_304_and_cancel_race_r3_5() {
        let tmp = tempfile::tempdir().unwrap();
        let ca_key = tmp.path().join("ca.key");
        let ca_cert = tmp.path().join("ca.pem");
        let key_path = tmp.path().join("leaf.key");
        let csr_path = tmp.path().join("leaf.csr");
        let ext_path = tmp.path().join("leaf.ext");
        let cert_path = tmp.path().join("leaf.pem");
        assert!(Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                ca_key.to_str().unwrap(),
                "-out",
                ca_cert.to_str().unwrap(),
                "-days",
                "1",
                "-subj",
                "/CN=m3tis-test-ca",
                "-addext",
                "basicConstraints=critical,CA:TRUE",
                "-addext",
                "keyUsage=critical,keyCertSign,cRLSign",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("generate test CA")
            .success());
        assert!(Command::new("openssl")
            .args([
                "req",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                key_path.to_str().unwrap(),
                "-out",
                csr_path.to_str().unwrap(),
                "-subj",
                "/CN=127.0.0.1",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("generate leaf CSR")
            .success());
        std::fs::write(
            &ext_path,
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=IP:127.0.0.1\n",
        )
        .unwrap();
        assert!(Command::new("openssl")
            .args([
                "x509",
                "-req",
                "-in",
                csr_path.to_str().unwrap(),
                "-CA",
                ca_cert.to_str().unwrap(),
                "-CAkey",
                ca_key.to_str().unwrap(),
                "-CAcreateserial",
                "-out",
                cert_path.to_str().unwrap(),
                "-days",
                "1",
                "-extfile",
                ext_path.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("sign leaf cert")
            .success());
        let cert_pem = std::fs::read(&ca_cert).unwrap();

        let ready_file = tmp.path().join("cancel_ready");
        let go_file = tmp.path().join("cancel_go");
        let py_script = tmp.path().join("tls_mcp_srv.py");
        std::fs::write(
            &py_script,
            r#"import json, os, socket, ssl, sys, time
cert, key, ready_f, go_f = sys.argv[1:5]
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile=cert, keyfile=key)
ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
ls.bind(("127.0.0.1", 0))
ls.listen(16)
print(ls.getsockname()[1], flush=True)

def read_req(s):
    buf = b""
    while b"\r\n\r\n" not in buf:
        c = s.recv(4096)
        if not c:
            return None, b""
        buf += c
    head, rest = buf.split(b"\r\n\r\n", 1)
    lines = head.decode("latin1").split("\r\n")
    path = lines[0].split(" ")[1]
    cl = 0
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            if k.strip().lower() == "content-length":
                cl = int(v.strip())
    while len(rest) < cl:
        c = s.recv(4096)
        if not c:
            break
        rest += c
    return path, rest[:cl]

while True:
    raw, _ = ls.accept()
    try:
        s = ctx.wrap_socket(raw, server_side=True)
    except Exception:
        raw.close()
        continue
    try:
        path, body = read_req(s)
        if path is None:
            s.close()
            continue
        req = json.loads(body.decode("utf-8")) if body else {}
        rid = req.get("id")
        abrupt = False
        if path == "/trunc-zero-clean":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-zero\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n")
        elif path == "/trunc-trailer-clean":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-trailer\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\nX-Foo: bar\r\n")
        elif path == "/trunc-zero-abrupt":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-abrupt\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n")
            abrupt = True
        elif path == "/status-304":
            s.sendall(b"HTTP/1.1 304 Not Modified\r\nMcp-Session-Id: poison-304\r\nConnection: close\r\n\r\n")
        elif path == "/trunc-json-req":
            jb = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}).encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: poison-json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(jb):x}\r\n".encode() + jb + b"\r\n0\r\n")
        elif path == "/ok-zero":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: sid-zero-ok\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n")
        elif path == "/ok-trailer":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: sid-trailer-ok\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\nX-Foo: bar\r\n\r\n")
        elif path == "/ok-close":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: sid-close-ok\r\nConnection: close\r\n\r\n")
        elif path == "/ok-json-chunked":
            jb = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}).encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-json-ok\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(jb):x}\r\n".encode() + jb + b"\r\n0\r\n\r\n")
        elif path == "/trunc-sse-zero":
            ev = f"data: {json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}})}\n".encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-sse-zero\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(ev):x}\r\n".encode() + ev + b"\r\n0\r\n")
        elif path == "/trunc-sse-trailer":
            ev = f"data: {json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}})}\n".encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-sse-trailer\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(ev):x}\r\n".encode() + ev + b"\r\n0\r\nX-Foo: bar\r\n")
        elif path == "/trunc-sse-abrupt":
            ev = f"data: {json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}})}\n".encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-sse-abrupt\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(ev):x}\r\n".encode() + ev + b"\r\n0\r\n")
            abrupt = True
        elif path == "/ok-sse-eof":
            ev = f"data: {json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}})}\n".encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sid-sse-eof-ok\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(ev):x}\r\n".encode() + ev + b"\r\n0\r\n\r\n")
        elif path == "/ok-sse-live":
            ev = f"data: {json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}})}\n\n".encode()
            s.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sid-sse-live-ok\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len(ev):x}\r\n".encode() + ev + b"\r\n")
            time.sleep(0.2)
        elif path == "/cancel-race":
            s.sendall(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-cancel\r\nContent-Length: 4\r\nConnection: close\r\n\r\nab")
            with open(ready_f, "w") as f:
                f.write("1")
            deadline = time.time() + 2.0
            while not os.path.exists(go_f) and time.time() < deadline:
                time.sleep(0.001)
            s.sendall(b"cd")
        if not abrupt:
            try:
                s.unwrap()
            except Exception:
                pass
        s.close()
    except Exception:
        try:
            s.close()
        except Exception:
            pass
"#,
        )
        .unwrap();

        let mut child = Command::new("python3")
            .args([
                py_script.to_str().unwrap(),
                cert_path.to_str().unwrap(),
                key_path.to_str().unwrap(),
                ready_file.to_str().unwrap(),
                go_file.to_str().unwrap(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn python3 TLS MCP test server");
        let mut port_line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut port_line)
            .unwrap();
        let port: u16 = port_line.trim().parse().expect("parse TLS server port");

        let mk_client = |path: &str| {
            let c = HttpMcpClient::new(format!("https://127.0.0.1:{port}{path}"), Vec::new())
                .unwrap()
                .with_test_root_pem(cert_pem.clone());
            c.set_session_id("init-tls".to_owned());
            c
        };

        // R3-5a: truncated chunked notifications (clean EOF & abrupt EOF) and 304 (R3-5c) MUST fail with exact reason without committing SID.
        for (path, want_err) in [
            ("/trunc-zero-clean", "final trailer CRLF"),
            ("/trunc-trailer-clean", "final trailer CRLF"),
            ("/trunc-zero-abrupt", "final trailer CRLF"),
            ("/status-304", "HTTPS MCP status 304"),
        ] {
            let c = mk_client(path);
            let err = c
                .notify_cancellable(
                    "notifications/initialized",
                    json!({}),
                    Duration::from_secs(3),
                    None,
                )
                .expect_err(&format!("R3-5 ({path}): expected error"));
            assert!(
                err.contains(want_err),
                "R3-5 ({path}): expected error containing '{want_err}', got '{err}'"
            );
            assert_eq!(
                c.current_session_id().as_deref(),
                Some("init-tls"),
                "R3-5 ({path}): poisoned session ID!"
            );
        }

        // R3-5a: truncated chunked JSON request MUST also fail without committing SID.
        let c_bad_json = mk_client("/trunc-json-req");
        let err_bad_json = c_bad_json
            .request_cancellable("tools/list", json!({}), Duration::from_secs(3), None)
            .expect_err("expected truncated JSON chunked request error");
        assert!(
            err_bad_json.contains("final trailer CRLF"),
            "unexpected error for /trunc-json-req: {err_bad_json}"
        );
        assert_eq!(c_bad_json.current_session_id().as_deref(), Some("init-tls"));

        // Valid HTTPS framing cases MUST succeed and commit their session IDs.
        for (path, want_sid) in [
            ("/ok-zero", "sid-zero-ok"),
            ("/ok-trailer", "sid-trailer-ok"),
            ("/ok-close", "sid-close-ok"),
        ] {
            let c = mk_client(path);
            c.notify_cancellable(
                "notifications/initialized",
                json!({}),
                Duration::from_secs(3),
                None,
            )
            .unwrap_or_else(|e| panic!("valid HTTPS case {path} failed: {e}"));
            assert_eq!(c.current_session_id().as_deref(), Some(want_sid));
        }

        let c_ok_json = mk_client("/ok-json-chunked");
        let r_ok_json = c_ok_json
            .request_cancellable("tools/list", json!({}), Duration::from_secs(3), None)
            .unwrap();
        assert_eq!(r_ok_json["ok"], true);
        assert_eq!(c_ok_json.current_session_id().as_deref(), Some("sid-json-ok"));

        // R3-5a (HTTPS SSE): matching SSE event without terminating blank line + truncated chunk
        // trailers MUST fail without committing SID, while complete EOF and live SSE succeed.
        for path in ["/trunc-sse-zero", "/trunc-sse-trailer", "/trunc-sse-abrupt"] {
            let c = mk_client(path);
            let err = c
                .request_cancellable("tools/list", json!({}), Duration::from_secs(3), None)
                .expect_err(&format!("R3-5a ({path}): expected truncated chunked SSE error"));
            assert!(
                err.contains("final trailer CRLF"),
                "R3-5a ({path}): unexpected error '{err}'"
            );
            assert_eq!(
                c.current_session_id().as_deref(),
                Some("init-tls"),
                "R3-5a ({path}): poisoned session ID!"
            );
        }
        for (path, want_sid) in [
            ("/ok-sse-eof", "sid-sse-eof-ok"),
            ("/ok-sse-live", "sid-sse-live-ok"),
        ] {
            let c = mk_client(path);
            let r = c
                .request_cancellable("tools/list", json!({}), Duration::from_secs(3), None)
                .unwrap_or_else(|e| panic!("valid HTTPS SSE case {path} failed: {e}"));
            assert_eq!(r["ok"], true);
            assert_eq!(c.current_session_id().as_deref(), Some(want_sid));
        }

        // R3-5b: HTTPS cancel right as final bytes complete inside the 10ms worker poll window
        // MUST reject and never commit `poison-cancel`.
        let c_race = mk_client("/cancel-race");
        let cancel = Arc::new(AtomicBool::new(false));
        let c_bg = Arc::clone(&cancel);
        let rf = ready_file.clone();
        let gf = go_file.clone();
        let trigger = thread::spawn(move || {
            let dl = Instant::now() + Duration::from_secs(3);
            while !rf.exists() && Instant::now() < dl {
                thread::sleep(Duration::from_millis(1));
            }
            assert!(rf.exists(), "TLS server never reached /cancel-race");
            c_bg.store(true, Ordering::Release);
            std::fs::write(&gf, b"1").unwrap();
        });
        let r_race = c_race.notify_cancellable(
            "notifications/initialized",
            json!({}),
            Duration::from_secs(3),
            Some(&cancel),
        );
        trigger.join().unwrap();
        assert!(r_race.is_err(), "R3-5b (HTTPS cancel race): expected error, got {r_race:?}");
        assert_eq!(
            c_race.current_session_id().as_deref(),
            Some("init-tls"),
            "R3-5b (HTTPS cancel race): committed poisoned session ID"
        );

        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn http_mcp_chunked_sse_requires_complete_trailer_on_eof_flush_r3_5a() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let t_stop = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            let mut idx = 0usize;
            while !t_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut cl = 0usize;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                break;
                            }
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    cl = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        let mut body = vec![0u8; cl];
                        if cl > 0 {
                            let _ = reader.read_exact(&mut body);
                        }
                        let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                        let id = req.get("id").and_then(Value::as_i64).unwrap_or(0);
                        let ev = format!(
                            "data: {}\n",
                            json!({"jsonrpc":"2.0","id":id,"result":{"ok":true}})
                        );
                        idx += 1;
                        let resp = match idx {
                            1 => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-no-zero\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n",
                                ev.len()
                            ),
                            2 => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-zero\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n0\r\n",
                                ev.len()
                            ),
                            3 => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-trailer\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n0\r\nX-Foo: bar\r\n",
                                ev.len()
                            ),
                            4 => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-lf-zero\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n0\n\r\n",
                                ev.len()
                            ),
                            5 => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-lf-end\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n0\r\n\n",
                                ev.len()
                            ),
                            6 => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-lf-trailer\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n0\r\nX-Foo: bar\n\r\n",
                                ev.len()
                            ),
                            _ => format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sid-http-sse-ok\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{ev}\r\n0\r\nX-Foo: bar\r\n\r\n",
                                ev.len()
                            ),
                        };
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let client = HttpMcpClient::new(format!("http://127.0.0.1:{port}/mcp"), Vec::new()).unwrap();
        client.set_session_id("init-http".to_owned());
        for case in [
            "no-zero",
            "trunc-zero",
            "trunc-trailer",
            "bare-lf-zero",
            "bare-lf-end",
            "bare-lf-trailer",
        ] {
            let res = client.request_cancellable("tools/list", json!({}), Duration::from_secs(2), None);
            assert!(res.is_err(), "R3-5a HTTP SSE ({case}): expected error, got {res:?}");
            assert_eq!(client.current_session_id().as_deref(), Some("init-http"));
        }
        let ok = client
            .request_cancellable("tools/list", json!({}), Duration::from_secs(2), None)
            .unwrap();
        assert_eq!(ok["ok"], true);
        assert_eq!(client.current_session_id().as_deref(), Some("sid-http-sse-ok"));

        stop.store(true, Ordering::Release);
        let _ = srv.join();
    }
}
