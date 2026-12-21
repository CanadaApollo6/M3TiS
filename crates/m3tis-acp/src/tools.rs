//! Explicit built-in coding tools (`read_file`, `edit_file`, `write_file`, `bash`, `python`).
//!
//! Safety invariants:
//! - Workspace authorization walks the original path component-by-component against pinned
//!   directory descriptors (`openat(..., O_DIRECTORY | O_NOFOLLOW)`) resolving ancestor
//!   symlinks via `readlinkat` without pre-collapsing `..` across symlinks, rejects symlink
//!   destinations, authorizes BEFORE mutation, and mutates strictly through the pinned dirfd.
//! - Concurrent `edit_file` and `write_file` serialize via cancellable `flock` + `(dev, ino)`
//!   revalidation, and fresh file creation uses `RENAME_NOREPLACE` (retrying through the locked
//!   existing-file path on `EEXIST`) so concurrent writers never silently overwrite or lose edits.
//! - New files respect the process umask (read thread-safely from `/proc/self/status`); atomic
//!   temp files and output spills use exclusive `0600` creation inside pinned/private directories.
//! - `bash` enforces deadline/cancel through output collection without blocking on detached
//!   descendants that hold pipes open.

use crate::acp::{
    AcpTransport, PermissionDecision, default_permission_choices, tool_diff_content,
    tool_text_content,
};
use crate::mcp_hub::PermissionState;
use crate::repl::{PythonRepl, ReplHostBridge};
use crate::{PermissionMode, RuntimeMode};
use rustix::fd::{AsFd, OwnedFd};
use rustix::fs::{
    AtFlags, CWD, FileType, FlockOperation, Mode, OFlags, RenameFlags, fchmod, flock, fstat,
    ftruncate, mkdirat, openat, readlinkat, renameat, renameat_with, statat, unlinkat,
};
use rustix::process::{Pid, Signal, kill_process_group};
use serde_json::{Map, Value, json};
use std::collections::{HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_READ_LINES: usize = 250;
const MAX_READ_BYTES: usize = 32 * 1024;
const READ_FOOTER_RESERVE: usize = 160;
const MAX_IMAGE_READ_BYTES: usize = 16 * 1024 * 1024;
const MAX_IMAGE_DIM: u32 = 16_384;
const MAX_IMAGE_PIXELS: u64 = 64_000_000;
const MAX_TOOL_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_SPILL_BYTES: usize = 64 * 1024 * 1024;
const BASH_BG_TRUNCATE_BYTES: u64 = 4 * 1024 * 1024;
const BASH_INLINE_SCAN_MAX_BYTES: u64 = 512 * 1024;
const BASH_PREVIEW_READ_BYTES: usize = 128 * 1024;
const BASH_KILL_GRACE_MS: u64 = 2_000;
const BASH_SLOW_NOTE_SECS: u64 = 30;
const EDIT_DIFF_MAX_CHARS: usize = 3_000;
const DEFAULT_EXEC_TIMEOUT_SECS: u64 = 120;
const MAX_EXEC_TIMEOUT_SECS: u64 = 600;
const MAX_SYMLINK_HOPS: usize = 40;

static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);
static ACTIVE_HUB_POLLERS: AtomicUsize = AtomicUsize::new(0);
static FALLBACK_REAPER_RUNNING: AtomicBool = AtomicBool::new(false);

struct TrackedRunFile {
    session_id: String,
    pgid: i32,
    file: File,
    last_size: u64,
    last_growth: Instant,
    last_liveness_check: Instant,
}

fn tracked_run_files() -> &'static Mutex<Vec<TrackedRunFile>> {
    static CELL: OnceLock<Mutex<Vec<TrackedRunFile>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(Vec::new()))
}

/// RAII guard registered by `McpHub::socket_accept_loop` so background run-file truncation rides on
/// the hub's existing 10ms poll loop without spawning any extra threads.
pub(crate) struct HubPollerGuard {
    session_id: String,
}

impl HubPollerGuard {
    pub(crate) fn enter(session_id: String) -> Self {
        ACTIVE_HUB_POLLERS.fetch_add(1, Ordering::AcqRel);
        Self { session_id }
    }
}

impl Drop for HubPollerGuard {
    fn drop(&mut self) {
        ACTIVE_HUB_POLLERS.fetch_sub(1, Ordering::AcqRel);
        cleanup_session_bash_run_files(&self.session_id);
    }
}

/// O(1) Linux kernel check asking whether ANY other open file description (`struct file`) refers
/// to `file`'s inode — catches `&`, `nohup`, AND `setsid` background jobs even while sleeping,
/// without scanning `/proc`. Returns `None` if leases are unavailable on the filesystem or arch.
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "arm",
        target_arch = "riscv64"
    )
))]
fn has_external_fd_holders(file: &File) -> Option<bool> {
    use std::os::fd::AsRawFd;
    const F_SETLEASE: std::ffi::c_int = 1024;
    const F_WRLCK: std::ffi::c_int = 1;
    const F_UNLCK: std::ffi::c_int = 2;
    unsafe extern "C" {
        fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int;
    }
    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid open regular file owned by `file`; F_SETLEASE takes one c_int arg.
    let rc = unsafe { fcntl(fd, F_SETLEASE, F_WRLCK) };
    if rc == 0 {
        let _ = unsafe { fcntl(fd, F_SETLEASE, F_UNLCK) };
        Some(false)
    } else if std::io::Error::last_os_error().raw_os_error()
        == Some(rustix::io::Errno::AGAIN.raw_os_error())
    {
        Some(true)
    } else {
        None
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "arm",
        target_arch = "riscv64"
    )
)))]
fn has_external_fd_holders(_file: &File) -> Option<bool> {
    None
}

/// Collect all non-zombie process group IDs in a single `/proc` scan (fallback when `F_SETLEASE`
/// is unavailable on the filesystem; never called inside per-entry loops).
fn collect_live_pgrps() -> HashSet<i32> {
    let mut live = HashSet::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return live;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        let Ok(pid_num) = s.parse::<i32>() else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid_num}/stat")) else {
            continue;
        };
        let Some(rparen) = stat.rfind(')') else {
            continue;
        };
        let mut fields = stat[rparen + 1..].split_whitespace();
        let Some(state) = fields.next() else {
            continue;
        };
        if state == "Z" {
            continue;
        }
        let _ppid = fields.next();
        if let Some(pg) = fields.next().and_then(|v| v.parse::<i32>().ok()) {
            live.insert(pg);
        }
    }
    live
}

/// Truncate any unlinked bash run file still held open by a surviving background job whenever it
/// grows past `BASH_BG_TRUNCATE_BYTES`, preventing unbounded tmpfs/RAM growth (`yes &` and
/// unredirected `setsid`). Uses O(1) `F_SETLEASE` checks so even 70+ live jobs add <0.1ms lag.
pub(crate) fn poll_tracked_bash_run_files() -> bool {
    let Ok(mut guard) = tracked_run_files().lock() else {
        return false;
    };
    if guard.is_empty() {
        return false;
    }
    let now = Instant::now();
    // Lazily populate a single `/proc` scan only if any entry actually hits the lease fallback.
    let mut fallback_live_pgrps: Option<HashSet<i32>> = None;
    guard.retain_mut(|entry| {
        let sz = fstat(&entry.file)
            .map(|s| s.st_size.max(0) as u64)
            .unwrap_or(0);
        if sz > BASH_BG_TRUNCATE_BYTES {
            let _ = ftruncate(&entry.file, 0);
            entry.last_size = 0;
            entry.last_growth = now;
            return true;
        }
        if sz != entry.last_size {
            entry.last_size = sz;
            entry.last_growth = now;
            return true;
        }
        if sz > 0 && now.duration_since(entry.last_growth) >= Duration::from_millis(500) {
            let _ = ftruncate(&entry.file, 0);
            entry.last_size = 0;
            entry.last_growth = now;
            return true;
        }
        if now.duration_since(entry.last_liveness_check) < Duration::from_millis(500) {
            return true;
        }
        entry.last_liveness_check = now;
        match has_external_fd_holders(&entry.file) {
            Some(true) => true,
            Some(false) => {
                let _ = ftruncate(&entry.file, 0);
                false
            }
            None => {
                let live = fallback_live_pgrps.get_or_insert_with(collect_live_pgrps);
                if live.contains(&entry.pgid)
                    || now.duration_since(entry.last_growth) < Duration::from_millis(500)
                {
                    true
                } else {
                    let _ = ftruncate(&entry.file, 0);
                    false
                }
            }
        }
    });
    !guard.is_empty()
}

/// Tear down ONLY the closing session's tracked background process groups (`&` / `nohup` jobs)
/// and run files, leaving other active sessions' entries intact. If an unredirected `setsid`
/// daemon still holds a run file open after the session's process group dies, keep truncating it
/// under detached tracking until the daemon closes the fd.
fn cleanup_session_bash_run_files(session_id: &str) {
    let mut session_entries = Vec::new();
    let mut other_remaining = false;
    if let Ok(mut guard) = tracked_run_files().lock() {
        let mut i = 0;
        while i < guard.len() {
            if guard[i].session_id == session_id {
                session_entries.push(guard.swap_remove(i));
            } else {
                i += 1;
            }
        }
        other_remaining = !guard.is_empty();
    }

    // Kill every surviving process group belonging to this closing session first.
    for entry in &session_entries {
        kill_group(entry.pgid);
        let _ = ftruncate(&entry.file, 0);
    }

    // Brief reap check so normal `&` jobs finish closing their fds, while any unredirected
    // `setsid` process that intentionally escaped the process group stays bounded in tmpfs.
    let mut detached_still_held = Vec::new();
    if !session_entries.is_empty() {
        let deadline = Instant::now() + Duration::from_millis(80);
        for mut entry in session_entries {
            loop {
                match has_external_fd_holders(&entry.file) {
                    Some(false) => {
                        let _ = ftruncate(&entry.file, 0);
                        break;
                    }
                    Some(true) => {
                        if Instant::now() >= deadline {
                            // Still held by an out-of-group process (e.g. unredirected `setsid`):
                            // keep truncating it until it exits.
                            let _ = ftruncate(&entry.file, 0);
                            entry.session_id.clear();
                            entry.last_size = 0;
                            entry.last_growth = Instant::now();
                            entry.last_liveness_check = Instant::now();
                            detached_still_held.push(entry);
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    None => {
                        let _ = ftruncate(&entry.file, 0);
                        break;
                    }
                }
            }
        }
    }

    let has_detached = !detached_still_held.is_empty();
    if has_detached {
        if let Ok(mut guard) = tracked_run_files().lock() {
            guard.extend(detached_still_held);
        }
    }
    if (other_remaining || has_detached) && ACTIVE_HUB_POLLERS.load(Ordering::Acquire) == 0 {
        ensure_fallback_reaper_running();
    }
}

/// Ensure a single self-terminating fallback reaper is running whenever tracked files exist and
/// no `McpHub` accept loop is active. Uses a post-clear recheck to avoid missed wakeups.
fn ensure_fallback_reaper_running() {
    if ACTIVE_HUB_POLLERS.load(Ordering::Acquire) > 0 {
        return;
    }
    if FALLBACK_REAPER_RUNNING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    if thread::Builder::new()
        .name("m3tis-bash-run-cap".to_owned())
        .spawn(|| loop {
            while poll_tracked_bash_run_files() {
                if ACTIVE_HUB_POLLERS.load(Ordering::Acquire) > 0 {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            FALLBACK_REAPER_RUNNING.store(false, Ordering::Release);
            let still_needed = ACTIVE_HUB_POLLERS.load(Ordering::Acquire) == 0
                && tracked_run_files()
                    .lock()
                    .map(|g| !g.is_empty())
                    .unwrap_or(false);
            if !still_needed {
                break;
            }
            if FALLBACK_REAPER_RUNNING
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                break;
            }
        })
        .is_err()
    {
        FALLBACK_REAPER_RUNNING.store(false, Ordering::Release);
    }
}

fn track_bash_run_file_if_active(session_id: &str, run_file: File, pgid: i32) {
    let still_held = match has_external_fd_holders(&run_file) {
        Some(held) => held,
        None => {
            let growing_now = fstat(&run_file)
                .map(|s| s.st_size.max(0) as u64 > 0)
                .unwrap_or(false);
            growing_now || collect_live_pgrps().contains(&pgid)
        }
    };
    if !still_held {
        return;
    }
    let now = Instant::now();
    if let Ok(mut guard) = tracked_run_files().lock() {
        // Reclaim dead entries before appending; never evict a run file still held open.
        if guard.len() >= 64 {
            let mut fallback_live: Option<HashSet<i32>> = None;
            guard.retain(|e| match has_external_fd_holders(&e.file) {
                Some(true) => true,
                Some(false) => {
                    let _ = ftruncate(&e.file, 0);
                    false
                }
                None => {
                    let sz = fstat(&e.file)
                        .map(|s| s.st_size.max(0) as u64)
                        .unwrap_or(0);
                    let live = fallback_live.get_or_insert_with(collect_live_pgrps);
                    if sz > 0 || live.contains(&e.pgid) {
                        true
                    } else {
                        let _ = ftruncate(&e.file, 0);
                        false
                    }
                }
            });
        }
        guard.push(TrackedRunFile {
            session_id: session_id.to_owned(),
            pgid,
            file: run_file,
            last_size: 0,
            last_growth: now,
            last_liveness_check: now,
        });
    }
    ensure_fallback_reaper_running();
}

/// Context passed into built-in tool execution.
pub struct ToolExecCtx<'a> {
    pub session_id: &'a str,
    pub cwd: &'a Path,
    pub sock_path: &'a Path,
    pub bin_dir: &'a Path,
    pub spill_dir: &'a Path,
    pub runtime: RuntimeMode,
    pub transport: &'a AcpTransport,
    pub permissions: &'a Arc<Mutex<PermissionState>>,
    pub repl: &'a Arc<Mutex<PythonRepl>>,
    pub cancel: &'a AtomicBool,
}

/// Optional multimodal image returned by `read_file` when reading an image file.
#[derive(Debug, Clone)]
pub struct ToolImageAttachment {
    pub path: String,
    pub mime: String,
    pub data_url: String,
}

/// Outcome of executing one built-in tool call.
#[derive(Debug)]
pub struct ToolOutcome {
    pub ok: bool,
    /// Text fed back into the LLM `role: "tool"` message.
    pub model_output: String,
    /// Structured ACP `ToolCallContent` blocks rendered in the editor/T3 UI.
    pub acp_content: Vec<Value>,
    /// Optional image attachment for vision-capable models (`read_file` on an image).
    pub image_attachment: Option<ToolImageAttachment>,
}

struct PinnedTarget {
    dir_fd: OwnedFd,
    file_name: String,
    canonical_path: PathBuf,
}

enum LockExistingErr {
    Cancelled,
    Msg(String),
}

enum AtomicWriteErr {
    AlreadyExists,
    Cancelled,
    Msg(String),
}

#[derive(Debug, Clone)]
enum PathStep {
    Root,
    Cur,
    Parent,
    Normal(String),
}

/// Static OpenAI function tool definitions for the given `RuntimeMode`.
/// Kept strictly stable across turns to maximize M3TiS KV prefix cache hit rate.
pub fn tool_definitions(runtime: RuntimeMode) -> Vec<Value> {
    let mut defs = vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 text file with 1-indexed line numbers, or inspect an image file (PNG, JPEG, BMP, PPM/PGM). Prefer targeted line ranges for large text files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file (relative to workspace cwd or absolute)."
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "1-indexed start line (default 1)."
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "1-indexed end line inclusive (default start_line + 249)."
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Optional max number of lines to read starting at start_line (ignored if end_line is given)."
                        }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Make targeted exact-text edits in an existing file. Prefer flat top-level old_text + new_text for a single edit; pass edits: [{old_text, new_text}, ...] only when applying several non-overlapping changes to the same file atomically. Returns a compact diff of the changed lines.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the existing file."
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text to replace (single-edit mode), including surrounding lines if needed to make it unique."
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text (single-edit mode)."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence in single-edit mode instead of requiring a unique match (default false)."
                        },
                        "edits": {
                            "type": "array",
                            "description": "Non-overlapping exact-text edits applied atomically against the current file.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "old_text": { "type": "string" },
                                    "new_text": { "type": "string" }
                                },
                                "required": ["old_text", "new_text"]
                            }
                        }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create a new file or overwrite an existing UTF-8 text file with complete contents. Parent directories are created automatically.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file to create or overwrite."
                        },
                        "content": {
                            "type": "string",
                            "description": "Full file contents."
                        }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
    ];

    if runtime.has_bash() {
        defs.push(json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command in a fresh bash -lc shell in the workspace (default timeout 120s, max 600s; exceeding 64 MiB output stops the command's process group). Background jobs (&, nohup) survive normal return until the session closes; detach persistent daemons with `setsid CMD > /tmp/NAME.log 2>&1 < /dev/null &` so they also survive timeouts and session exit. Long outputs keep start and end and save full output to a file. Use `m3tis-tool list|search|schema|call [--json]` for external MCP tools.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute."
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (default 120, max 600)."
                        }
                    },
                    "required": ["command"]
                }
            }
        }));
    }

    if runtime.has_python() {
        defs.push(json!({
            "type": "function",
            "function": {
                "name": "python",
                "description": "Execute code in a persistent per-session Python REPL (top-level await supported). Variables, imports, and functions persist across calls. Preloaded `tools` provides MCP access (tools.list/search/schema/call); preloaded `rlm` provides rlm.spawn/collect/run_subagent, rlm.compact, rlm.vars/snapshot/restore, rlm.harness.*, rlm.goal/progress, and rlm.attach_image; `emit(data)` emits structured output.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code cell to run in the persistent session."
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (default 120, max 600)."
                        },
                        "reset": {
                            "type": "boolean",
                            "description": "Reset the persistent Python interpreter before running code (default false)."
                        }
                    },
                    "required": ["code"]
                }
            }
        }));
    }

    defs
}

const PATH_ALIASES: &[(&str, &str)] = &[
    ("file_path", "path"),
    ("filePath", "path"),
    ("filename", "path"),
    ("file", "path"),
    ("absolute_path", "path"),
];

const EDIT_FIELD_ALIASES: &[(&str, &str)] = &[
    ("old_string", "old_text"),
    ("oldText", "old_text"),
    ("old_str", "old_text"),
    ("old", "old_text"),
    ("new_string", "new_text"),
    ("newText", "new_text"),
    ("new_str", "new_text"),
    ("new", "new_text"),
    ("replaceAll", "replace_all"),
];

const TIMEOUT_ALIASES: &[(&str, &str)] = &[
    ("timeout", "timeout_secs"),
    ("timeout_seconds", "timeout_secs"),
    ("timeoutSeconds", "timeout_secs"),
    ("timeout_sec", "timeout_secs"),
];

fn apply_aliases(map: &mut Map<String, Value>, aliases: &[(&str, &str)]) {
    for &(from, to) in aliases {
        if let Some(val) = map.remove(from) {
            let missing_target = match map.get(to) {
                None | Some(Value::Null) => true,
                _ => false,
            };
            if missing_target {
                map.insert(to.to_owned(), val);
            }
        }
    }
}

fn coerce_positive_u64_string(map: &mut Map<String, Value>, key: &str) {
    if let Some(Value::String(s)) = map.get(key) {
        if let Ok(n) = s.trim().parse::<u64>() {
            map.insert(key.to_owned(), json!(n));
        }
    }
}

fn coerce_bool_string(map: &mut Map<String, Value>, key: &str) {
    if let Some(Value::String(s)) = map.get(key) {
        match s.trim().to_ascii_lowercase().as_str() {
            "true" => {
                map.insert(key.to_owned(), Value::Bool(true));
            }
            "false" => {
                map.insert(key.to_owned(), Value::Bool(false));
            }
            _ => {}
        }
    }
}

/// Normalize common cross-harness argument aliases and stringified numeric/boolean fields so models
/// trained on other coding-agent harnesses (e.g., `file_path`, `old_string`, `cmd`, `offset`)
/// succeed without burning turns on validation retries. Idempotent.
pub fn normalize_tool_args(name: &str, args: &Value) -> Value {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let mut map = obj.clone();
    match name {
        "read_file" => {
            apply_aliases(&mut map, PATH_ALIASES);
            apply_aliases(
                &mut map,
                &[
                    ("offset", "start_line"),
                    ("line", "start_line"),
                    ("lines", "limit"),
                    ("max_lines", "limit"),
                ],
            );
            coerce_positive_u64_string(&mut map, "start_line");
            coerce_positive_u64_string(&mut map, "end_line");
            coerce_positive_u64_string(&mut map, "limit");
        }
        "edit_file" => {
            apply_aliases(&mut map, PATH_ALIASES);
            apply_aliases(&mut map, EDIT_FIELD_ALIASES);
            coerce_bool_string(&mut map, "replace_all");
            if let Some(Value::String(s)) = map.get("edits") {
                if let Ok(Value::Array(parsed)) = serde_json::from_str::<Value>(s.trim()) {
                    map.insert("edits".to_owned(), Value::Array(parsed));
                }
            }
            if let Some(Value::Array(edits)) = map.get_mut("edits") {
                for entry in edits.iter_mut() {
                    if let Some(e_map) = entry.as_object_mut() {
                        apply_aliases(e_map, EDIT_FIELD_ALIASES);
                    }
                }
            }
        }
        "write_file" => {
            apply_aliases(&mut map, PATH_ALIASES);
            apply_aliases(
                &mut map,
                &[
                    ("contents", "content"),
                    ("text", "content"),
                    ("data", "content"),
                ],
            );
        }
        "bash" => {
            apply_aliases(&mut map, &[("cmd", "command"), ("script", "command")]);
            apply_aliases(&mut map, TIMEOUT_ALIASES);
            coerce_positive_u64_string(&mut map, "timeout_secs");
        }
        "python" => {
            apply_aliases(&mut map, &[("script", "code"), ("source", "code")]);
            apply_aliases(&mut map, TIMEOUT_ALIASES);
            coerce_positive_u64_string(&mut map, "timeout_secs");
            coerce_bool_string(&mut map, "reset");
        }
        _ => {}
    }
    Value::Object(map)
}

fn format_schema_error(
    tool: &str,
    missing: &[&str],
    given: &Map<String, Value>,
    known: &[(&str, &str, bool)],
    extra_note: Option<&str>,
) -> String {
    let mut unknown: Vec<&str> = given
        .keys()
        .map(String::as_str)
        .filter(|k| !known.iter().any(|(name, _, _)| name == k))
        .collect();
    unknown.sort_unstable();
    let expected: Vec<String> = known
        .iter()
        .map(|(n, ty, req)| {
            format!(
                "{n} ({ty}, {})",
                if *req { "required" } else { "optional" }
            )
        })
        .collect();
    let mut msg = format!("{tool}: ");
    if !missing.is_empty() {
        let joined = missing
            .iter()
            .map(|m| format!("\"{m}\""))
            .collect::<Vec<_>>()
            .join(", ");
        msg.push_str(&format!("missing required argument {joined}."));
    }
    if let Some(note) = extra_note {
        if !missing.is_empty() {
            msg.push(' ');
        }
        msg.push_str(note);
    }
    if !unknown.is_empty() {
        let joined = unknown
            .iter()
            .map(|u| format!("\"{u}\""))
            .collect::<Vec<_>>()
            .join(", ");
        msg.push_str(&format!(" Unknown argument {joined}."));
    }
    msg.push_str(&format!(" {tool} takes: {}.", expected.join(", ")));
    msg
}

fn validate_timeout_arg(tool: &str, map: &Map<String, Value>) -> Result<(), String> {
    if let Some(v) = map.get("timeout_secs") {
        if v.is_null() {
            return Ok(());
        }
        match v.as_u64() {
            Some(n) if n >= 1 => Ok(()),
            _ => Err(format!(
                "{tool}: 'timeout_secs' must be a positive integer (got {v}; values above {MAX_EXEC_TIMEOUT_SECS}s are clamped to {MAX_EXEC_TIMEOUT_SECS}s)."
            )),
        }
    } else {
        Ok(())
    }
}

fn validate_tool_args(name: &str, args: &Value) -> Result<(), String> {
    let Some(map) = args.as_object() else {
        return Err(format!("{name}: arguments must be a JSON object."));
    };
    match name {
        "read_file" => {
            let known = &[
                ("path", "string", true),
                ("start_line", "integer", false),
                ("end_line", "integer", false),
                ("limit", "integer", false),
            ];
            if !map.get("path").is_some_and(Value::is_string) {
                return Err(format_schema_error("read_file", &["path"], map, known, None));
            }
            if let Some(lim) = map.get("limit") {
                if !lim.is_null() && lim.as_u64().is_none_or(|n| n == 0) {
                    return Err(format!(
                        "read_file: 'limit' must be a positive integer (got {lim})."
                    ));
                }
            }
            Ok(())
        }
        "edit_file" => {
            let known = &[
                ("path", "string", true),
                ("old_text", "string", false),
                ("new_text", "string", false),
                ("replace_all", "boolean", false),
                ("edits", "array of {old_text, new_text}", false),
            ];
            let has_path = map.get("path").is_some_and(Value::is_string);
            let edits_val = map.get("edits").filter(|v| !v.is_null());
            let has_edits = edits_val.is_some();
            let has_old_non_null = map.get("old_text").is_some_and(|v| !v.is_null());
            let has_new_non_null = map.get("new_text").is_some_and(|v| !v.is_null());
            let has_old = map.get("old_text").is_some_and(Value::is_string);
            let has_new = map.get("new_text").is_some_and(Value::is_string);
            if has_edits && (has_old_non_null || has_new_non_null) {
                return Err(format_schema_error(
                    "edit_file",
                    &[],
                    map,
                    known,
                    Some("pass either 'edits' or 'old_text'/'new_text', not both."),
                ));
            }
            if let Some(ev) = edits_val {
                if !ev.is_array() {
                    return Err(format_schema_error(
                        "edit_file",
                        &[],
                        map,
                        known,
                        Some("'edits' must be a JSON array of {old_text, new_text} objects."),
                    ));
                }
            }
            let mut missing = Vec::new();
            if !has_path {
                missing.push("path");
            }
            if !has_edits {
                if !has_old {
                    missing.push("old_text");
                }
                if !has_new {
                    missing.push("new_text");
                }
            }
            if !missing.is_empty() {
                let note = if !has_edits && (!has_old || !has_new) {
                    Some("Provide old_text + new_text for a single edit, or edits: [{old_text, new_text}, ...] for multi-edit.")
                } else {
                    None
                };
                return Err(format_schema_error("edit_file", &missing, map, known, note));
            }
            Ok(())
        }
        "write_file" => {
            let known = &[("path", "string", true), ("content", "string", true)];
            let mut missing = Vec::new();
            if !map.get("path").is_some_and(Value::is_string) {
                missing.push("path");
            }
            if !map.get("content").is_some_and(Value::is_string) {
                missing.push("content");
            }
            if !missing.is_empty() {
                return Err(format_schema_error("write_file", &missing, map, known, None));
            }
            Ok(())
        }
        "bash" => {
            let known = &[
                ("command", "string", true),
                ("timeout_secs", "integer", false),
            ];
            if !map.get("command").is_some_and(Value::is_string) {
                return Err(format_schema_error("bash", &["command"], map, known, None));
            }
            validate_timeout_arg("bash", map)
        }
        "python" => {
            let known = &[
                ("code", "string", true),
                ("timeout_secs", "integer", false),
                ("reset", "boolean", false),
            ];
            if !map.get("code").is_some_and(Value::is_string) {
                return Err(format_schema_error("python", &["code"], map, known, None));
            }
            validate_timeout_arg("python", map)
        }
        _ => Ok(()),
    }
}

/// Human-readable ACP tool metadata `(kind, title, locations)` emitted before execution.
pub fn describe_tool_call(name: &str, args: &Value, cwd: &Path) -> (&'static str, String, Vec<Value>) {
    let norm = normalize_tool_args(name, args);
    match name {
        "read_file" => {
            let p = norm.get("path").and_then(Value::as_str).unwrap_or("");
            let line = norm.get("start_line").and_then(Value::as_u64);
            let abs = join_path(cwd, p);
            let mut loc = json!({ "path": abs.display().to_string() });
            if let Some(l) = line {
                loc["line"] = json!(l);
            }
            ("read", format!("Read {}", compact_path(p)), vec![loc])
        }
        "edit_file" => {
            let p = norm.get("path").and_then(Value::as_str).unwrap_or("");
            let abs = join_path(cwd, p);
            (
                "edit",
                format!("Edit {}", compact_path(p)),
                vec![json!({ "path": abs.display().to_string() })],
            )
        }
        "write_file" => {
            let p = norm.get("path").and_then(Value::as_str).unwrap_or("");
            let abs = join_path(cwd, p);
            (
                "edit",
                format!("Write {}", compact_path(p)),
                vec![json!({ "path": abs.display().to_string() })],
            )
        }
        "bash" => {
            let cmd = norm.get("command").and_then(Value::as_str).unwrap_or("");
            let first = cmd.lines().next().unwrap_or("").trim();
            let short = truncate_chars(first, 72);
            ("execute", format!("$ {short}"), Vec::new())
        }
        "python" => {
            let code = norm.get("code").and_then(Value::as_str).unwrap_or("");
            let first = code
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with('#'))
                .unwrap_or("python");
            ("execute", format!("py> {}", truncate_chars(first, 68)), Vec::new())
        }
        other => ("other", format!("Tool: {other}"), Vec::new()),
    }
}

/// Execute a built-in tool call, checking permissions when required.
pub fn execute_tool(
    ctx: &ToolExecCtx<'_>,
    tool_call_id: &str,
    name: &str,
    args: &Value,
) -> ToolOutcome {
    execute_tool_with_host(ctx, tool_call_id, name, args, None)
}

/// Execute a built-in tool call with an optional bidirectional Python REPL host bridge.
pub fn execute_tool_with_host(
    ctx: &ToolExecCtx<'_>,
    tool_call_id: &str,
    name: &str,
    args: &Value,
    host: Option<&mut dyn ReplHostBridge>,
) -> ToolOutcome {
    if ctx.cancel.load(Ordering::Acquire) {
        return err_outcome("Cancelled.");
    }
    let norm = normalize_tool_args(name, args);
    match name {
        "read_file" => {
            if let Err(e) = validate_tool_args(name, &norm) {
                return err_outcome(&e);
            }
            exec_read_file(ctx.cwd, &norm)
        }
        "edit_file" => {
            if let Err(e) = validate_tool_args(name, &norm) {
                return err_outcome(&e);
            }
            let path_str = norm.get("path").and_then(Value::as_str).unwrap_or("");
            let pinned = match resolve_authorize_and_pin(
                ctx,
                tool_call_id,
                "edit_file",
                &format!("Edit {}", compact_path(path_str)),
                path_str,
                &norm,
                false,
            ) {
                Ok(p) => p,
                Err(outcome) => return outcome,
            };
            exec_edit_file(&pinned, &norm, ctx.cancel)
        }
        "write_file" => {
            if let Err(e) = validate_tool_args(name, &norm) {
                return err_outcome(&e);
            }
            let path_str = norm.get("path").and_then(Value::as_str).unwrap_or("");
            let pinned = match resolve_authorize_and_pin(
                ctx,
                tool_call_id,
                "write_file",
                &format!("Write {}", compact_path(path_str)),
                path_str,
                &norm,
                true,
            ) {
                Ok(p) => p,
                Err(outcome) => return outcome,
            };
            exec_write_file(&pinned, &norm, ctx.cancel)
        }
        "bash" => {
            if !ctx.runtime.has_bash() {
                return err_outcome("Tool 'bash' is disabled in the current runtime mode (switch runtime to 'bash' or 'both').");
            }
            if let Err(e) = validate_tool_args(name, &norm) {
                return err_outcome(&e);
            }
            let cmd = norm.get("command").and_then(Value::as_str).unwrap_or("");
            if let Some(denied) = check_local_permission(
                ctx,
                tool_call_id,
                "execute",
                &format!("Run bash: {}", truncate_chars(cmd.lines().next().unwrap_or(""), 64)),
                "bash",
                &norm,
                true,
            ) {
                return denied;
            }
            exec_bash(ctx, &norm)
        }
        "python" => {
            if !ctx.runtime.has_python() {
                return err_outcome("Tool 'python' is disabled in the current runtime mode (switch runtime to 'python' or 'both').");
            }
            if let Err(e) = validate_tool_args(name, &norm) {
                return err_outcome(&e);
            }
            if let Some(denied) = check_local_permission(
                ctx,
                tool_call_id,
                "execute",
                "Run persistent Python cell",
                "python",
                &norm,
                true,
            ) {
                return denied;
            }
            exec_python(ctx, &norm, host)
        }
        other => err_outcome(&format!("Unknown tool '{other}'.")),
    }
}

fn parse_steps(p: &Path) -> Result<Vec<PathStep>, String> {
    let mut out = Vec::new();
    for comp in p.components() {
        match comp {
            Component::RootDir => out.push(PathStep::Root),
            Component::CurDir => out.push(PathStep::Cur),
            Component::ParentDir => out.push(PathStep::Parent),
            Component::Normal(s) => {
                let s_str = s
                    .to_str()
                    .ok_or_else(|| format!("non-UTF-8 path component in '{}'", p.display()))?;
                out.push(PathStep::Normal(s_str.to_owned()));
            }
            Component::Prefix(_) => return Err("unsupported path prefix".to_owned()),
        }
    }
    Ok(out)
}

fn open_root_dir() -> Result<OwnedFd, String> {
    openat(
        CWD,
        "/",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|e| format!("open '/': {e}"))
}

fn stack_path(stack: &[(OwnedFd, String)]) -> PathBuf {
    let mut p = PathBuf::from("/");
    for (_, seg) in stack.iter().skip(1) {
        p.push(seg);
    }
    p
}

/// Walk an existing directory path component-by-component from `/` using `O_DIRECTORY | O_NOFOLLOW`
/// and explicit `readlinkat`, returning the pinned directory descriptor stack.
fn walk_existing_dir_stack(dir: &Path) -> Result<Vec<(OwnedFd, String)>, String> {
    let abs = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("current_dir: {e}"))?
            .join(dir)
    };
    let mut stack: Vec<(OwnedFd, String)> = vec![(open_root_dir()?, "/".to_owned())];
    let mut queue: VecDeque<PathStep> = parse_steps(&abs)?.into();
    let mut hops = 0usize;

    while let Some(step) = queue.pop_front() {
        match step {
            PathStep::Root => stack.truncate(1),
            PathStep::Cur => {}
            PathStep::Parent => {
                if stack.len() > 1 {
                    stack.pop();
                }
            }
            PathStep::Normal(seg) => {
                let top_fd = &stack.last().unwrap().0;
                match openat(
                    top_fd,
                    &seg,
                    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                    Mode::empty(),
                ) {
                    Ok(child_fd) => stack.push((child_fd, seg)),
                    Err(e) if e == rustix::io::Errno::LOOP || e == rustix::io::Errno::NOTDIR => {
                        let st = statat(top_fd, &seg, AtFlags::SYMLINK_NOFOLLOW)
                            .map_err(|se| format!("stat '{seg}': {se}"))?;
                        if FileType::from_raw_mode(st.st_mode) != FileType::Symlink {
                            return Err(format!("'{seg}' is not a directory"));
                        }
                        hops += 1;
                        if hops > MAX_SYMLINK_HOPS {
                            return Err("too many levels of symbolic links".to_owned());
                        }
                        let target = readlinkat(top_fd, &seg, Vec::new())
                            .map_err(|re| format!("readlink '{seg}': {re}"))?;
                        let target_str = target
                            .to_str()
                            .map_err(|_| "non-UTF-8 symlink target".to_owned())?;
                        let target_steps = parse_steps(Path::new(target_str))?;
                        for ts in target_steps.into_iter().rev() {
                            queue.push_front(ts);
                        }
                    }
                    Err(e) => return Err(format!("open directory '{seg}': {e}")),
                }
            }
        }
    }
    Ok(stack)
}

/// Resolve `raw_path` relative to `cwd` by walking every existing component through pinned
/// `O_DIRECTORY | O_NOFOLLOW` descriptors (resolving intermediate symlinks BEFORE `..`, never
/// reopening canonical pathnames), rejecting symlink targets, authorizing BEFORE any filesystem
/// mutation, and then creating/pinning missing parent directories with `O_NOFOLLOW` (S1).
fn resolve_authorize_and_pin(
    ctx: &ToolExecCtx<'_>,
    tool_call_id: &str,
    tool_key: &str,
    title: &str,
    raw_path: &str,
    args: &Value,
    create_parents: bool,
) -> Result<PinnedTarget, ToolOutcome> {
    if raw_path.trim().is_empty() {
        return Err(err_outcome(&format!("{tool_key}: 'path' cannot be empty")));
    }
    // Reject trailing directory indicators before `Path::components()` normalizes away `/.` (R3-1).
    if raw_path.ends_with('/')
        || raw_path == "."
        || raw_path == ".."
        || raw_path.ends_with("/.")
        || raw_path.ends_with("/..")
    {
        return Err(err_outcome(&format!(
            "{tool_key}: target path '{raw_path}' refers to a directory"
        )));
    }

    let cwd_stack = walk_existing_dir_stack(ctx.cwd).map_err(|e| {
        err_outcome(&format!(
            "{tool_key}: failed to pin workspace {}: {e}",
            ctx.cwd.display()
        ))
    })?;
    let canon_cwd = stack_path(&cwd_stack);

    let steps = parse_steps(Path::new(raw_path))
        .map_err(|e| err_outcome(&format!("{tool_key}: {e}")))?;
    if steps.is_empty() {
        return Err(err_outcome(&format!("{tool_key}: invalid empty path")));
    }

    let mut stack: Vec<(OwnedFd, String)> = if matches!(steps.first(), Some(PathStep::Root)) {
        let root_fd = open_root_dir().map_err(|e| err_outcome(&format!("{tool_key}: {e}")))?;
        vec![(root_fd, "/".to_owned())]
    } else {
        cwd_stack
    };

    let mut queue: VecDeque<PathStep> = steps.into();
    let mut missing_dirs: Vec<String> = Vec::new();
    let mut hops = 0usize;
    let file_name: String;

    loop {
        let Some(step) = queue.pop_front() else {
            return Err(err_outcome(&format!(
                "{tool_key}: invalid target path '{raw_path}'"
            )));
        };

        // Final component (nothing remaining in queue).
        if queue.is_empty() {
            match step {
                PathStep::Normal(seg) => {
                    file_name = seg;
                    break;
                }
                PathStep::Root | PathStep::Cur | PathStep::Parent => {
                    return Err(err_outcome(&format!(
                        "{tool_key}: target path '{raw_path}' must name a file, not a directory"
                    )));
                }
            }
        }

        // Intermediate directory component.
        if missing_dirs.is_empty() {
            match step {
                PathStep::Root => stack.truncate(1),
                PathStep::Cur => {}
                PathStep::Parent => {
                    if stack.len() > 1 {
                        stack.pop();
                    }
                }
                PathStep::Normal(seg) => {
                    let top_fd = &stack.last().unwrap().0;
                    match openat(
                        top_fd,
                        &seg,
                        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                        Mode::empty(),
                    ) {
                        Ok(child_fd) => stack.push((child_fd, seg)),
                        Err(e) if e == rustix::io::Errno::NOENT => {
                            missing_dirs.push(seg);
                        }
                        Err(e) if e == rustix::io::Errno::LOOP || e == rustix::io::Errno::NOTDIR => {
                            let st = statat(top_fd, &seg, AtFlags::SYMLINK_NOFOLLOW).map_err(
                                |se| err_outcome(&format!("{tool_key}: stat '{seg}': {se}")),
                            )?;
                            if FileType::from_raw_mode(st.st_mode) != FileType::Symlink {
                                return Err(err_outcome(&format!(
                                    "{tool_key}: '{seg}' is not a directory"
                                )));
                            }
                            hops += 1;
                            if hops > MAX_SYMLINK_HOPS {
                                return Err(err_outcome(&format!(
                                    "{tool_key}: too many levels of symbolic links in '{raw_path}'"
                                )));
                            }
                            let target = readlinkat(top_fd, &seg, Vec::new()).map_err(|re| {
                                err_outcome(&format!("{tool_key}: readlink '{seg}': {re}"))
                            })?;
                            let target_str = target.to_str().map_err(|_| {
                                err_outcome(&format!("{tool_key}: non-UTF-8 symlink target"))
                            })?;
                            let target_steps = parse_steps(Path::new(target_str))
                                .map_err(|pe| err_outcome(&format!("{tool_key}: {pe}")))?;
                            for ts in target_steps.into_iter().rev() {
                                queue.push_front(ts);
                            }
                        }
                        Err(e) => {
                            return Err(err_outcome(&format!(
                                "{tool_key}: failed to open directory '{seg}': {e}"
                            )));
                        }
                    }
                }
            }
        } else {
            // Already past the deepest existing directory.
            match step {
                PathStep::Cur => {}
                PathStep::Normal(seg) => missing_dirs.push(seg),
                PathStep::Parent | PathStep::Root => {
                    return Err(err_outcome(&format!(
                        "{tool_key}: cannot traverse '..' through non-existent directory in '{raw_path}'"
                    )));
                }
            }
        }
    }

    let mut canon_dest = stack_path(&stack);
    for seg in &missing_dirs {
        canon_dest.push(seg);
    }
    canon_dest.push(&file_name);

    let mut dir_fd = stack.pop().unwrap().0;
    drop(stack);

    // Inspect destination before authorization or mutation when parent already exists.
    if missing_dirs.is_empty() {
        if let Ok(st) = statat(&dir_fd, &file_name, AtFlags::SYMLINK_NOFOLLOW) {
            let ftype = FileType::from_raw_mode(st.st_mode);
            if ftype == FileType::Symlink {
                return Err(err_outcome(&format!(
                    "{tool_key}: refusing to modify symlink '{}'; edit the real target path directly",
                    canon_dest.display()
                )));
            }
            if ftype == FileType::Directory {
                return Err(err_outcome(&format!(
                    "{tool_key}: '{}' is a directory",
                    canon_dest.display()
                )));
            }
        }
    } else if !create_parents {
        return Err(err_outcome(&format!(
            "{tool_key}: parent directory of '{}' does not exist",
            canon_dest.display()
        )));
    }

    let inside_workspace = canon_dest.starts_with(&canon_cwd);
    if let Some(denied) = check_local_permission(
        ctx,
        tool_call_id,
        "edit",
        title,
        tool_key,
        args,
        inside_workspace,
    ) {
        return Err(denied);
    }

    // Create and walk missing parent directories strictly relative to pinned `dir_fd` with O_NOFOLLOW.
    for seg in &missing_dirs {
        if ctx.cancel.load(Ordering::Acquire) {
            return Err(err_outcome("Tool execution cancelled."));
        }
        match mkdirat(&dir_fd, seg, Mode::from_raw_mode(0o755)) {
            Ok(()) => {}
            Err(e) if e == rustix::io::Errno::EXIST => {}
            Err(e) => {
                return Err(err_outcome(&format!(
                    "{tool_key}: failed to create directory '{seg}': {e}"
                )));
            }
        }
        dir_fd = openat(
            &dir_fd,
            seg,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|e| {
            err_outcome(&format!(
                "{tool_key}: failed to open directory '{seg}' without following symlinks: {e}"
            ))
        })?;
    }

    Ok(PinnedTarget {
        dir_fd,
        file_name,
        canonical_path: canon_dest,
    })
}

fn check_local_permission(
    ctx: &ToolExecCtx<'_>,
    tool_call_id: &str,
    kind: &str,
    title: &str,
    tool_key: &str,
    args: &Value,
    inside_workspace: bool,
) -> Option<ToolOutcome> {
    let perm_key = if inside_workspace {
        format!("local:{tool_key}")
    } else {
        format!("external:{tool_key}")
    };
    {
        if let Ok(g) = ctx.permissions.lock() {
            match g.mode {
                PermissionMode::Yolo => return None,
                PermissionMode::Code if inside_workspace => return None,
                _ => {}
            }
            if g.allowed_always.contains(&perm_key) {
                return None;
            }
            if g.rejected_always.contains(&perm_key) {
                return Some(err_outcome(&format!("Permission denied for {tool_key}.")));
            }
        }
    }

    let choices = default_permission_choices();
    let decision = ctx.transport.request_permission(
        ctx.session_id,
        json!({
            "toolCallId": tool_call_id,
            "title": title,
            "kind": kind,
            "status": "pending",
            "rawInput": args,
        }),
        &choices,
        Some(ctx.cancel),
    );
    if let Ok(mut g) = ctx.permissions.lock() {
        match decision {
            PermissionDecision::AllowAlways => {
                g.allowed_always.insert(perm_key);
            }
            PermissionDecision::RejectAlways => {
                g.rejected_always.insert(perm_key);
            }
            _ => {}
        }
    }
    if decision.is_allowed() {
        None
    } else if decision == PermissionDecision::Cancelled {
        Some(err_outcome("Tool execution cancelled."))
    } else {
        Some(err_outcome(&format!("User rejected {title}.")))
    }
}

fn read_file_header(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

fn is_m3tis_vision_mime(mime: &str) -> bool {
    matches!(
        mime,
        "image/png"
            | "image/jpeg"
            | "image/bmp"
            | "image/x-portable-pixmap"
            | "image/x-portable-graymap"
    )
}

fn detect_image_mime(header: &[u8], path: &Path) -> Option<&'static str> {
    if header.len() >= 8 && &header[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("image/png");
    }
    if header.len() >= 3 && header[0] == 0xFF && header[1] == 0xD8 && header[2] == 0xFF {
        return Some("image/jpeg");
    }
    if header.len() >= 14 && (&header[..6] == b"GIF87a" || &header[..6] == b"GIF89a") {
        let w = u16::from_le_bytes([header[6], header[7]]);
        let h = u16::from_le_bytes([header[8], header[9]]);
        let ext_is_gif = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gif"));
        let looks_binary = header[6..14].iter().any(|&b| b < 0x20 || b >= 0x7F);
        if w > 0 && h > 0 && (ext_is_gif || looks_binary) {
            return Some("image/gif");
        }
    }
    if header.len() >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if header.len() >= 26 && &header[..2] == b"BM" {
        let dib_size = u32::from_le_bytes([header[14], header[15], header[16], header[17]]);
        if matches!(dib_size, 12 | 40 | 52 | 56 | 108 | 124) {
            return Some("image/bmp");
        }
    }
    if header.len() >= 3 && header[2].is_ascii_whitespace() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        if &header[..2] == b"P6" && ext.as_deref() == Some("ppm") {
            return Some("image/x-portable-pixmap");
        }
        if &header[..2] == b"P5" && ext.as_deref() == Some("pgm") {
            return Some("image/x-portable-graymap");
        }
    }
    None
}

fn parse_image_dimensions(mime: &str, data: &[u8]) -> Option<(u32, u32)> {
    match mime {
        "image/png" => {
            if data.len() >= 24 && &data[12..16] == b"IHDR" {
                let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
                let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
                return Some((w, h));
            }
            None
        }
        "image/gif" => {
            if data.len() >= 10 {
                let w = u16::from_le_bytes([data[6], data[7]]) as u32;
                let h = u16::from_le_bytes([data[8], data[9]]) as u32;
                return Some((w, h));
            }
            None
        }
        "image/bmp" => {
            if data.len() >= 26 {
                let w = i32::from_le_bytes([data[18], data[19], data[20], data[21]]).unsigned_abs();
                let h = i32::from_le_bytes([data[22], data[23], data[24], data[25]]).unsigned_abs();
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            None
        }
        "image/jpeg" => {
            let mut i = 2usize;
            while i + 4 <= data.len() {
                if data[i] != 0xFF {
                    i += 1;
                    continue;
                }
                while i < data.len() && data[i] == 0xFF {
                    i += 1;
                }
                if i >= data.len() {
                    break;
                }
                let marker = data[i];
                i += 1;
                if marker == 0xD9 || marker == 0xDA {
                    break;
                }
                if (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
                    continue;
                }
                if i + 2 > data.len() {
                    break;
                }
                let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                if seg_len < 2 || i + seg_len > data.len() {
                    break;
                }
                let is_sof = matches!(
                    marker,
                    0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
                );
                if is_sof && seg_len >= 7 {
                    let h = u16::from_be_bytes([data[i + 3], data[i + 4]]) as u32;
                    let w = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                    return Some((w, h));
                }
                i += seg_len;
            }
            None
        }
        "image/webp" => {
            if data.len() >= 30 && &data[12..16] == b"VP8X" {
                let w = 1 + (data[24] as u32 | ((data[25] as u32) << 8) | ((data[26] as u32) << 16));
                let h = 1 + (data[27] as u32 | ((data[28] as u32) << 8) | ((data[29] as u32) << 16));
                return Some((w, h));
            }
            if data.len() >= 30 && &data[12..16] == b"VP8 " && &data[23..26] == b"\x9d\x01\x2a" {
                let w = (u16::from_le_bytes([data[26], data[27]]) & 0x3FFF) as u32;
                let h = (u16::from_le_bytes([data[28], data[29]]) & 0x3FFF) as u32;
                return Some((w, h));
            }
            if data.len() >= 25 && &data[12..16] == b"VP8L" && data[20] == 0x2F {
                let b = u32::from_le_bytes([data[21], data[22], data[23], data[24]]);
                let w = (b & 0x3FFF) + 1;
                let h = ((b >> 14) & 0x3FFF) + 1;
                return Some((w, h));
            }
            None
        }
        "image/x-portable-pixmap" | "image/x-portable-graymap" => {
            let mut tokens = Vec::with_capacity(3);
            let mut i = 2usize;
            while i < data.len() && tokens.len() < 2 {
                while i < data.len() && data[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i < data.len() && data[i] == b'#' {
                    while i < data.len() && data[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                let start = i;
                while i < data.len() && !data[i].is_ascii_whitespace() && data[i] != b'#' {
                    i += 1;
                }
                if i > start {
                    if let Ok(tok) = std::str::from_utf8(&data[start..i]) {
                        if let Ok(val) = tok.parse::<u32>() {
                            tokens.push(val);
                            continue;
                        }
                    }
                    return None;
                }
            }
            if tokens.len() == 2 {
                Some((tokens[0], tokens[1]))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for c in &mut chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Validate and load an image file using the exact same format, size, and pixel-dimension
/// checks as `read_file` (shared by `rlm.attach_image`).
pub(crate) fn load_image_attachment(
    cwd: &Path,
    path_str: &str,
) -> Result<(String, Option<ToolImageAttachment>), String> {
    if path_str.trim().is_empty() {
        return Err("attach_image: 'path' cannot be empty".to_owned());
    }
    let abs = join_path(cwd, path_str);
    let mut file = File::open(&abs)
        .map_err(|e| format!("attach_image '{}': {e}", abs.display()))?;
    let file_len = match file.metadata() {
        Ok(m) if m.is_dir() => {
            return Err(format!("attach_image '{}': Is a directory", abs.display()));
        }
        Ok(m) => m.len(),
        Err(e) => return Err(format!("attach_image '{}': {e}", abs.display())),
    };
    let mut header = [0u8; 32];
    let hdr_len = read_file_header(&mut file, &mut header)
        .map_err(|e| format!("attach_image '{}': {e}", abs.display()))?;
    let Some(mime) = detect_image_mime(&header[..hdr_len], &abs) else {
        return Err(format!(
            "attach_image '{}': not a recognized image file (supported: PNG, JPEG, BMP, PPM/PGM)",
            abs.display()
        ));
    };
    if file_len as usize > MAX_IMAGE_READ_BYTES {
        return Err(format!(
            "attach_image '{}': image size ({file_len} bytes) exceeds {} MiB limit",
            abs.display(),
            MAX_IMAGE_READ_BYTES / (1024 * 1024)
        ));
    }
    let max_rest = (MAX_IMAGE_READ_BYTES as u64)
        .saturating_sub(hdr_len as u64)
        .saturating_add(1);
    let mut raw = Vec::with_capacity((file_len as usize).min(MAX_IMAGE_READ_BYTES));
    raw.extend_from_slice(&header[..hdr_len]);
    file.take(max_rest)
        .read_to_end(&mut raw)
        .map_err(|e| format!("attach_image '{}': {e}", abs.display()))?;
    if raw.len() > MAX_IMAGE_READ_BYTES {
        return Err(format!(
            "attach_image '{}': image size exceeds {} MiB limit",
            abs.display(),
            MAX_IMAGE_READ_BYTES / (1024 * 1024)
        ));
    }
    let parsed_dims = parse_image_dimensions(mime, &raw);
    let dims = parsed_dims
        .map(|(w, h)| format!("{w}x{h}, "))
        .unwrap_or_default();
    let mut label = format!("Image {} [{mime}, {dims}{} bytes]", abs.display(), raw.len());
    let dims_exceed_limit = parsed_dims.is_some_and(|(w, h)| {
        w == 0
            || h == 0
            || w > MAX_IMAGE_DIM
            || h > MAX_IMAGE_DIM
            || (w as u64).saturating_mul(h as u64) > MAX_IMAGE_PIXELS
    });
    let attachment = if !is_m3tis_vision_mime(mime) {
        label.push_str(&format!(
            "\n[note: image format {mime} is not supported by M3TiS vision (supported: PNG, JPEG, BMP, PPM/PGM); image pixels were not attached]"
        ));
        None
    } else if dims_exceed_limit {
        let (w, h) = parsed_dims.unwrap();
        label.push_str(&format!(
            "\n[note: image dimensions {w}x{h} exceed M3TiS vision limits (max {MAX_IMAGE_DIM}px per side, {MAX_IMAGE_PIXELS} pixels); image pixels were not attached]"
        ));
        None
    } else {
        let b64 = encode_base64(&raw);
        let data_url = format!("data:{mime};base64,{b64}");
        Some(ToolImageAttachment {
            path: abs.display().to_string(),
            mime: mime.to_owned(),
            data_url,
        })
    };
    Ok((label, attachment))
}

fn exec_read_file(cwd: &Path, args: &Value) -> ToolOutcome {
    let Some(path_str) = args.get("path").and_then(Value::as_str) else {
        return err_outcome("read_file: missing required 'path' string");
    };
    if path_str.trim().is_empty() {
        return err_outcome("read_file: 'path' cannot be empty");
    }
    let abs = join_path(cwd, path_str);
    let mut file = match File::open(&abs) {
        Ok(f) => f,
        Err(e) => return err_outcome(&format!("read_file '{}': {e}", abs.display())),
    };
    let file_len = match file.metadata() {
        Ok(m) if m.is_dir() => {
            return err_outcome(&format!("read_file '{}': Is a directory", abs.display()));
        }
        Ok(m) => m.len(),
        Err(e) => return err_outcome(&format!("read_file '{}': {e}", abs.display())),
    };

    let mut header = [0u8; 32];
    let hdr_len = match read_file_header(&mut file, &mut header) {
        Ok(n) => n,
        Err(e) => return err_outcome(&format!("read_file '{}': {e}", abs.display())),
    };

    if let Some(mime) = detect_image_mime(&header[..hdr_len], &abs) {
        if file_len as usize > MAX_IMAGE_READ_BYTES {
            return err_outcome(&format!(
                "read_file '{}': image size ({file_len} bytes) exceeds {} MiB limit",
                abs.display(),
                MAX_IMAGE_READ_BYTES / (1024 * 1024)
            ));
        }
        let max_rest = (MAX_IMAGE_READ_BYTES as u64)
            .saturating_sub(hdr_len as u64)
            .saturating_add(1);
        let mut raw = Vec::with_capacity((file_len as usize).min(MAX_IMAGE_READ_BYTES));
        raw.extend_from_slice(&header[..hdr_len]);
        if let Err(e) = file.take(max_rest).read_to_end(&mut raw) {
            return err_outcome(&format!("read_file '{}': {e}", abs.display()));
        }
        if raw.len() > MAX_IMAGE_READ_BYTES {
            return err_outcome(&format!(
                "read_file '{}': image size exceeds {} MiB limit",
                abs.display(),
                MAX_IMAGE_READ_BYTES / (1024 * 1024)
            ));
        }
        let parsed_dims = parse_image_dimensions(mime, &raw);
        let dims = parsed_dims
            .map(|(w, h)| format!("{w}x{h}, "))
            .unwrap_or_default();
        let mut label = format!("Image {} [{mime}, {dims}{} bytes]", abs.display(), raw.len());
        let dims_exceed_limit = parsed_dims.is_some_and(|(w, h)| {
            w == 0
                || h == 0
                || w > MAX_IMAGE_DIM
                || h > MAX_IMAGE_DIM
                || (w as u64).saturating_mul(h as u64) > MAX_IMAGE_PIXELS
        });
        let attachment = if !is_m3tis_vision_mime(mime) {
            label.push_str(&format!(
                "\n[note: image format {mime} is not supported by M3TiS vision (supported: PNG, JPEG, BMP, PPM/PGM); image pixels were not attached]"
            ));
            None
        } else if dims_exceed_limit {
            let (w, h) = parsed_dims.unwrap();
            label.push_str(&format!(
                "\n[note: image dimensions {w}x{h} exceed M3TiS vision limits (max {MAX_IMAGE_DIM}px per side, {MAX_IMAGE_PIXELS} pixels); image pixels were not attached]"
            ));
            None
        } else {
            let b64 = encode_base64(&raw);
            let data_url = format!("data:{mime};base64,{b64}");
            Some(ToolImageAttachment {
                path: abs.display().to_string(),
                mime: mime.to_owned(),
                data_url,
            })
        };
        return ToolOutcome {
            ok: true,
            model_output: label.clone(),
            acp_content: vec![tool_text_content(label)],
            image_attachment: attachment,
        };
    }

    let mut raw = Vec::with_capacity(file_len.min(1024 * 1024) as usize);
    raw.extend_from_slice(&header[..hdr_len]);
    if let Err(e) = file.read_to_end(&mut raw) {
        return err_outcome(&format!("read_file '{}': {e}", abs.display()));
    }
    let text = match String::from_utf8(raw) {
        Ok(s) => s,
        Err(e) => return err_outcome(&format!("read_file '{}': {e}", abs.display())),
    };

    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();
    if total_lines == 0 {
        let msg = format!("{} (empty file, 0 lines)", abs.display());
        return ok_outcome(msg);
    }

    let start = args
        .get("start_line")
        .and_then(Value::as_u64)
        .map(|n| n.max(1) as usize)
        .unwrap_or(1);
    if start > total_lines {
        return err_outcome(&format!(
            "read_file '{}': start_line {start} exceeds file length ({total_lines} lines)",
            abs.display()
        ));
    }
    let default_end = match args.get("limit").and_then(Value::as_u64) {
        Some(lim) if lim >= 1 => start.saturating_add((lim as usize).saturating_sub(1)).min(total_lines),
        _ => (start + DEFAULT_READ_LINES - 1).min(total_lines),
    };
    let end = args
        .get("end_line")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(start, total_lines))
        .unwrap_or(default_end);

    // Reserve space for the footer in every branch so total output never exceeds MAX_READ_BYTES (S23).
    let content_budget = MAX_READ_BYTES.saturating_sub(READ_FOOTER_RESERVE);
    let mut out = String::new();
    let mut shown_end = start - 1;
    let mut byte_truncated = false;
    let mut first_line_truncated = false;
    for idx in (start - 1)..end {
        let line_no = idx + 1;
        let formatted = format!("{line_no:>5}| {}\n", lines[idx]);
        if out.len() + formatted.len() > content_budget {
            if shown_end < start {
                let mut cut = content_budget.min(formatted.len());
                while cut > 0 && !formatted.is_char_boundary(cut) {
                    cut -= 1;
                }
                out.push_str(&formatted[..cut]);
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                shown_end = line_no;
                first_line_truncated = true;
            }
            byte_truncated = true;
            break;
        }
        out.push_str(&formatted);
        shown_end = line_no;
    }

    if first_line_truncated {
        out.push_str(&format!(
            "\n[line {shown_end} truncated at 32 KiB limit ({total_lines} total lines)]"
        ));
    } else if shown_end < total_lines {
        let reason = if byte_truncated { " (32 KiB limit)" } else { "" };
        out.push_str(&format!(
            "\n[showing lines {start}-{shown_end} of {total_lines}{reason}; call read_file with start_line={} to continue]",
            shown_end + 1
        ));
    } else {
        out.push_str(&format!("\n[lines {start}-{shown_end} of {total_lines}]"));
    }

    ok_outcome(out)
}

/// Acquire a cancellable exclusive `flock` on the current inode of `(dir_fd, file_name)`,
/// retrying if a concurrent writer atomically replaced the inode while waiting (S2, R2-1).
fn open_locked_existing(
    dir_fd: &OwnedFd,
    file_name: &str,
    cancel: &AtomicBool,
) -> Result<Option<(File, u32)>, LockExistingErr> {
    for _ in 0..64 {
        if cancel.load(Ordering::Acquire) {
            return Err(LockExistingErr::Cancelled);
        }
        let fd = match openat(
            dir_fd,
            file_name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => fd,
            Err(e) if e == rustix::io::Errno::NOENT => return Ok(None),
            Err(e) if e == rustix::io::Errno::LOOP => {
                return Err(LockExistingErr::Msg(format!(
                    "refusing to modify symlink '{file_name}'"
                )));
            }
            Err(e) => return Err(LockExistingErr::Msg(format!("open '{file_name}': {e}"))),
        };
        let file = File::from(fd);

        // Cancellable non-blocking flock poll loop (R2-1).
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(LockExistingErr::Cancelled);
            }
            match flock(&file, FlockOperation::NonBlockingLockExclusive) {
                Ok(()) => break,
                Err(e) if e == rustix::io::Errno::WOULDBLOCK || e == rustix::io::Errno::INTR => {
                    thread::sleep(Duration::from_millis(20));
                }
                Err(e) => return Err(LockExistingErr::Msg(format!("flock '{file_name}': {e}"))),
            }
        }
        if cancel.load(Ordering::Acquire) {
            return Err(LockExistingErr::Cancelled);
        }

        let st_fd =
            fstat(&file).map_err(|e| LockExistingErr::Msg(format!("fstat '{file_name}': {e}")))?;
        if FileType::from_raw_mode(st_fd.st_mode) != FileType::RegularFile {
            return Err(LockExistingErr::Msg(format!(
                "'{file_name}' is not a regular file"
            )));
        }
        let st_dir = match statat(dir_fd, file_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(s) => s,
            Err(e) if e == rustix::io::Errno::NOENT => continue,
            Err(e) => return Err(LockExistingErr::Msg(format!("stat '{file_name}': {e}"))),
        };
        if st_fd.st_dev == st_dir.st_dev && st_fd.st_ino == st_dir.st_ino {
            return Ok(Some((file, st_fd.st_mode & 0o7777)));
        }
    }
    Err(LockExistingErr::Msg(format!(
        "too much concurrent contention editing '{file_name}'; retry"
    )))
}

struct EditSpan<'a> {
    start: usize,
    end: usize,
    replacement: &'a str,
    orig_idx: usize,
}

fn split_lines_exact(s: &str) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    let trimmed = s.strip_suffix('\n').unwrap_or(s);
    trimmed.split('\n').collect()
}

fn compute_line_ranges(s: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            ranges.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < bytes.len() {
        ranges.push((start, bytes.len()));
    }
    ranges
}

/// Format compact unified-style changed lines for `edit_file`'s `model_output`, capped at
/// `max_chars` so the model immediately sees what actually changed without a follow-up `read_file`.
fn format_edit_diff_snippet(
    old_full: &str,
    spans: &[EditSpan<'_>],
    max_chars: usize,
) -> (String, usize, usize) {
    let ranges = compute_line_ranges(old_full);
    if ranges.is_empty() || spans.is_empty() {
        return (String::new(), 0, 0);
    }
    let n_lines = ranges.len();
    let line_of_byte = |pos: usize| -> usize {
        ranges
            .partition_point(|&(s, _)| s <= pos)
            .saturating_sub(1)
            .min(n_lines - 1)
    };

    // Map each span to its inclusive old line range and group nearby spans into hunks.
    let mut span_lines: Vec<(usize, usize, usize)> = Vec::with_capacity(spans.len());
    for (idx, sp) in spans.iter().enumerate() {
        let l0 = line_of_byte(sp.start);
        let mut l1 = line_of_byte(sp.end.saturating_sub(1));
        if sp.end > sp.start
            && old_full.as_bytes()[sp.end - 1] == b'\n'
            && !sp.replacement.ends_with('\n')
            && l1 + 1 < n_lines
        {
            l1 += 1;
        }
        span_lines.push((l0, l1, idx));
    }

    let mut hunks: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (l0, l1, s_idx) in span_lines {
        if let Some(last) = hunks.last_mut() {
            if l0 <= last.1.saturating_add(4) {
                last.1 = last.1.max(l1);
                last.2.push(s_idx);
                continue;
            }
        }
        hunks.push((l0, l1, vec![s_idx]));
    }

    let mut diff = String::new();
    let mut total_removed = 0usize;
    let mut total_added = 0usize;
    let mut line_delta: isize = 0;

    for (h0, h1, s_indices) in hunks {
        let ctx0 = h0.saturating_sub(2);
        let ctx1 = (h1 + 2).min(n_lines - 1);
        let byte0 = ranges[ctx0].0;
        let byte1 = ranges[ctx1].1;
        let old_chunk = &old_full[byte0..byte1];

        let mut new_chunk = String::with_capacity(old_chunk.len());
        let mut cursor = byte0;
        for &si in &s_indices {
            let sp = &spans[si];
            new_chunk.push_str(&old_full[cursor..sp.start]);
            new_chunk.push_str(sp.replacement);
            cursor = sp.end;
        }
        new_chunk.push_str(&old_full[cursor..byte1]);

        let old_lines = split_lines_exact(old_chunk);
        let new_lines = split_lines_exact(&new_chunk);

        let mut pre = 0usize;
        while pre < old_lines.len() && pre < new_lines.len() && old_lines[pre] == new_lines[pre] {
            pre += 1;
        }
        let mut suf = 0usize;
        while suf < old_lines.len() - pre
            && suf < new_lines.len() - pre
            && old_lines[old_lines.len() - 1 - suf] == new_lines[new_lines.len() - 1 - suf]
        {
            suf += 1;
        }

        let rem_cnt = old_lines.len() - pre - suf;
        let add_cnt = new_lines.len() - pre - suf;
        let eof_nl_only = rem_cnt == 0
            && add_cnt == 0
            && old_chunk.ends_with('\n') != new_chunk.ends_with('\n')
            && !old_lines.is_empty();
        if eof_nl_only {
            total_removed += 1;
            total_added += 1;
            let last_idx = old_lines.len() - 1;
            let view_start = last_idx.saturating_sub(2);
            let old_start_no = ctx0 + view_start + 1;
            let new_start_no = ((ctx0 + view_start) as isize + line_delta + 1).max(1) as usize;
            let view_len = old_lines.len() - view_start;
            if !diff.is_empty() {
                diff.push('\n');
            }
            diff.push_str(&format!(
                "@@ -{},{} +{},{} @@\n",
                old_start_no, view_len, new_start_no, view_len
            ));
            for i in view_start..last_idx {
                diff.push_str(&format!(" {:>4}   {}\n", ctx0 + i + 1, old_lines[i]));
            }
            let old_ln = ctx0 + last_idx + 1;
            let new_ln = ((ctx0 + last_idx) as isize + line_delta + 1).max(1) as usize;
            let old_tag = if old_chunk.ends_with('\n') { "" } else { "  (no trailing newline)" };
            let new_tag = if new_chunk.ends_with('\n') { "" } else { "  (no trailing newline)" };
            diff.push_str(&format!("-{:>4} - {}{old_tag}\n", old_ln, old_lines[last_idx]));
            diff.push_str(&format!("+{:>4} + {}{new_tag}\n", new_ln, new_lines[last_idx]));
            continue;
        }
        total_removed += rem_cnt;
        total_added += add_cnt;

        let keep_pre = pre.min(2);
        let keep_suf = suf.min(2);
        let old_view_start = pre - keep_pre;
        let old_view_end = old_lines.len() - (suf - keep_suf);
        let new_view_start = pre - keep_pre;
        let new_view_end = new_lines.len() - (suf - keep_suf);

        let old_start_no = ctx0 + old_view_start + 1;
        let new_start_no = ((ctx0 + new_view_start) as isize + line_delta + 1).max(1) as usize;

        if !diff.is_empty() {
            diff.push('\n');
        }
        diff.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            old_start_no,
            old_view_end - old_view_start,
            new_start_no,
            new_view_end - new_view_start
        ));

        for i in old_view_start..pre {
            diff.push_str(&format!(" {:>4}   {}\n", ctx0 + i + 1, old_lines[i]));
        }
        for i in pre..(old_lines.len() - suf) {
            diff.push_str(&format!("-{:>4} - {}\n", ctx0 + i + 1, old_lines[i]));
        }
        for i in pre..(new_lines.len() - suf) {
            let n_ln = ((ctx0 + i) as isize + line_delta + 1).max(1) as usize;
            diff.push_str(&format!("+{:>4} + {}\n", n_ln, new_lines[i]));
        }
        for i in (old_lines.len() - suf)..old_view_end {
            diff.push_str(&format!(" {:>4}   {}\n", ctx0 + i + 1, old_lines[i]));
        }

        line_delta += new_lines.len() as isize - old_lines.len() as isize;
    }

    let trimmed = diff.trim_end_matches('\n');
    if trimmed.len() <= max_chars {
        return (trimmed.to_owned(), total_removed, total_added);
    }

    let suffix = "\n[... diff truncated; call read_file to inspect the rest]";
    let budget = max_chars.saturating_sub(suffix.len());
    let mut cut = budget.min(trimmed.len());
    while cut > 0 && !trimmed.is_char_boundary(cut) {
        cut -= 1;
    }
    if let Some(nl) = trimmed[..cut].rfind('\n') {
        if nl >= budget / 2 {
            cut = nl;
        }
    }
    (format!("{}{suffix}", &trimmed[..cut]), total_removed, total_added)
}

fn exec_edit_file(pinned: &PinnedTarget, args: &Value, cancel: &AtomicBool) -> ToolOutcome {
    let has_edits_arr = args.get("edits").is_some_and(|v| !v.is_null());
    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    enum EditPlan<'a> {
        Single {
            old_text: &'a str,
            new_text: &'a str,
            replace_all: bool,
        },
        Multi(Vec<(&'a str, &'a str)>),
    }

    let plan = if has_edits_arr {
        if replace_all {
            return err_outcome(
                "edit_file: 'replace_all' is only supported with single-edit 'old_text'/'new_text'",
            );
        }
        let Some(arr) = args.get("edits").and_then(Value::as_array) else {
            return err_outcome("edit_file: 'edits' must be an array of {old_text, new_text} objects");
        };
        if arr.is_empty() {
            return err_outcome("edit_file: 'edits' array must be non-empty");
        }
        let mut pairs = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let Some(obj) = item.as_object() else {
                return err_outcome(&format!(
                    "edit_file: edits[{i}] must be an object with 'old_text' and 'new_text'"
                ));
            };
            let Some(old) = obj.get("old_text").and_then(Value::as_str) else {
                return err_outcome(&format!(
                    "edit_file: edits[{i}] is missing required string 'old_text'"
                ));
            };
            let Some(new) = obj.get("new_text").and_then(Value::as_str) else {
                return err_outcome(&format!(
                    "edit_file: edits[{i}] is missing required string 'new_text'"
                ));
            };
            if old.is_empty() {
                return err_outcome(&format!(
                    "edit_file: edits[{i}].old_text must be non-empty"
                ));
            }
            pairs.push((old, new));
        }
        EditPlan::Multi(pairs)
    } else {
        let Some(old_text) = args.get("old_text").and_then(Value::as_str) else {
            return err_outcome("edit_file: missing required 'old_text' string");
        };
        let Some(new_text) = args.get("new_text").and_then(Value::as_str) else {
            return err_outcome("edit_file: missing required 'new_text' string");
        };
        if old_text.is_empty() {
            return err_outcome("edit_file: 'old_text' must be non-empty (use write_file to create or replace an entire file)");
        }
        EditPlan::Single {
            old_text,
            new_text,
            replace_all,
        }
    };

    let (mut locked_file, orig_mode) =
        match open_locked_existing(&pinned.dir_fd, &pinned.file_name, cancel) {
            Ok(Some(v)) => v,
            Ok(None) => {
                return err_outcome(&format!(
                    "edit_file '{}': file does not exist",
                    pinned.canonical_path.display()
                ));
            }
            Err(LockExistingErr::Cancelled) => return err_outcome("Tool execution cancelled."),
            Err(LockExistingErr::Msg(e)) => {
                return err_outcome(&format!(
                    "edit_file '{}': {e}",
                    pinned.canonical_path.display()
                ));
            }
        };

    let mut raw_bytes = Vec::new();
    if let Err(e) = locked_file.read_to_end(&mut raw_bytes) {
        return err_outcome(&format!(
            "edit_file '{}': {e}",
            pinned.canonical_path.display()
        ));
    }
    let old_full = match String::from_utf8(raw_bytes) {
        Ok(s) => s,
        Err(_) => {
            return err_outcome(&format!(
                "edit_file '{}': file is not valid UTF-8",
                pinned.canonical_path.display()
            ));
        }
    };

    let mut spans: Vec<EditSpan<'_>> = Vec::new();
    match plan {
        EditPlan::Single {
            old_text,
            new_text,
            replace_all,
        } => {
            let matches: Vec<usize> = old_full.match_indices(old_text).map(|(i, _)| i).collect();
            if matches.is_empty() {
                return err_outcome(&format!(
                    "edit_file '{}': 'old_text' was not found. Call read_file to check exact whitespace and indentation.",
                    pinned.canonical_path.display()
                ));
            }
            if matches.len() > 1 && !replace_all {
                return err_outcome(&format!(
                    "edit_file '{}': 'old_text' matched {} locations. Include more surrounding lines to make it unique, or set replace_all=true.",
                    pinned.canonical_path.display(),
                    matches.len()
                ));
            }
            for (idx, start) in matches.into_iter().enumerate() {
                spans.push(EditSpan {
                    start,
                    end: start + old_text.len(),
                    replacement: new_text,
                    orig_idx: idx,
                });
            }
        }
        EditPlan::Multi(pairs) => {
            for (i, (old, new)) in pairs.into_iter().enumerate() {
                let mut iter = old_full.match_indices(old);
                let Some((first_start, _)) = iter.next() else {
                    return err_outcome(&format!(
                        "edit_file '{}': edits[{i}].old_text was not found. Call read_file to check exact whitespace and indentation. No changes were written.",
                        pinned.canonical_path.display()
                    ));
                };
                if iter.next().is_some() {
                    let count = old_full.matches(old).count();
                    return err_outcome(&format!(
                        "edit_file '{}': edits[{i}].old_text matched {count} locations. Include more surrounding lines to make it unique. No changes were written.",
                        pinned.canonical_path.display()
                    ));
                }
                spans.push(EditSpan {
                    start: first_start,
                    end: first_start + old.len(),
                    replacement: new,
                    orig_idx: i,
                });
            }
            spans.sort_by_key(|s| (s.start, s.end));
            for w in spans.windows(2) {
                if w[0].end > w[1].start {
                    return err_outcome(&format!(
                        "edit_file '{}': edits[{}] and edits[{}] overlap; combine neighboring changes into one edit. No changes were written.",
                        pinned.canonical_path.display(),
                        w[0].orig_idx,
                        w[1].orig_idx
                    ));
                }
            }
        }
    }

    // Recheck cancellation right before publishing the replacement (R2-1).
    if cancel.load(Ordering::Acquire) {
        return err_outcome("Tool execution cancelled.");
    }

    let first_line = old_full[..spans[0].start]
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        + 1;
    let mut new_full = String::with_capacity(old_full.len());
    let mut cursor = 0usize;
    for sp in &spans {
        new_full.push_str(&old_full[cursor..sp.start]);
        new_full.push_str(sp.replacement);
        cursor = sp.end;
    }
    new_full.push_str(&old_full[cursor..]);

    match write_file_atomic_pinned(
        &pinned.dir_fd,
        &pinned.file_name,
        new_full.as_bytes(),
        Some(orig_mode),
        false,
        cancel,
    ) {
        Ok(()) => {}
        Err(AtomicWriteErr::Cancelled) => return err_outcome("Tool execution cancelled."),
        Err(AtomicWriteErr::Msg(e)) => {
            return err_outcome(&format!(
                "edit_file '{}': {e}",
                pinned.canonical_path.display()
            ));
        }
        Err(AtomicWriteErr::AlreadyExists) => unreachable!(),
    }
    drop(locked_file);

    let (diff_snippet, removed_lines, added_lines) =
        format_edit_diff_snippet(&old_full, &spans, EDIT_DIFF_MAX_CHARS);
    let replaced_n = spans.len();
    let header = format!(
        "Updated {} ({replaced_n} replacement{}, -{removed_lines}/+{added_lines} lines around line {first_line}).",
        pinned.canonical_path.display(),
        if replaced_n == 1 { "" } else { "s" }
    );
    let model_output = if diff_snippet.is_empty() {
        header.clone()
    } else {
        format!("{header}\n{diff_snippet}")
    };
    ToolOutcome {
        ok: true,
        model_output,
        acp_content: vec![
            tool_diff_content(
                &pinned.canonical_path.display().to_string(),
                Some(&old_full),
                &new_full,
            ),
            tool_text_content(header),
        ],
        image_attachment: None,
    }
}

fn exec_write_file(pinned: &PinnedTarget, args: &Value, cancel: &AtomicBool) -> ToolOutcome {
    let Some(content) = args.get("content").and_then(Value::as_str) else {
        return err_outcome("write_file: missing required 'content' string");
    };

    // Retry on concurrent fresh-file creation race (`RENAME_NOREPLACE` -> `EEXIST`, R2-2).
    for _ in 0..64 {
        if cancel.load(Ordering::Acquire) {
            return err_outcome("Tool execution cancelled.");
        }
        let existing = match open_locked_existing(&pinned.dir_fd, &pinned.file_name, cancel) {
            Ok(v) => v,
            Err(LockExistingErr::Cancelled) => return err_outcome("Tool execution cancelled."),
            Err(LockExistingErr::Msg(e)) => {
                return err_outcome(&format!(
                    "write_file '{}': {e}",
                    pinned.canonical_path.display()
                ));
            }
        };

        let (old_full, target_mode, no_replace, _guard) = match existing {
            Some((mut locked_file, orig_mode)) => {
                let mut raw = Vec::new();
                if let Err(e) = locked_file.read_to_end(&mut raw) {
                    return err_outcome(&format!(
                        "write_file '{}': failed to read existing file: {e}",
                        pinned.canonical_path.display()
                    ));
                }
                let text = match String::from_utf8(raw) {
                    Ok(s) => s,
                    Err(_) => {
                        return err_outcome(&format!(
                            "write_file '{}': existing file is not valid UTF-8 and cannot be represented in a text diff",
                            pinned.canonical_path.display()
                        ));
                    }
                };
                (Some(text), Some(orig_mode), false, Some(locked_file))
            }
            None => (None, None, true, None),
        };

        if cancel.load(Ordering::Acquire) {
            return err_outcome("Tool execution cancelled.");
        }

        match write_file_atomic_pinned(
            &pinned.dir_fd,
            &pinned.file_name,
            content.as_bytes(),
            target_mode,
            no_replace,
            cancel,
        ) {
            Ok(()) => {
                let lines = content.lines().count();
                let action = if old_full.is_some() {
                    "Overwrote"
                } else {
                    "Created"
                };
                let summary = format!(
                    "{action} {} ({lines} lines, {} bytes).",
                    pinned.canonical_path.display(),
                    content.len()
                );
                return ToolOutcome {
                    ok: true,
                    model_output: summary.clone(),
                    acp_content: vec![
                        tool_diff_content(
                            &pinned.canonical_path.display().to_string(),
                            old_full.as_deref(),
                            content,
                        ),
                        tool_text_content(summary),
                    ],
                    image_attachment: None,
                };
            }
            Err(AtomicWriteErr::AlreadyExists) => {
                // Another writer created the file concurrently; retry through the locked existing-file path.
                continue;
            }
            Err(AtomicWriteErr::Cancelled) => return err_outcome("Tool execution cancelled."),
            Err(AtomicWriteErr::Msg(e)) => {
                return err_outcome(&format!(
                    "write_file '{}': {e}",
                    pinned.canonical_path.display()
                ));
            }
        }
    }

    err_outcome(&format!(
        "write_file '{}': too much concurrent creation contention; retry",
        pinned.canonical_path.display()
    ))
}

/// Read the process umask thread-safely from Linux `/proc/self/status` and return `0o666 & !umask`.
/// Falls back to `0o600` if unreadable (R2-3).
fn default_new_file_mode() -> u32 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0o600;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Umask:") {
            if let Ok(mask) = u32::from_str_radix(rest.trim(), 8) {
                return 0o666 & !mask;
            }
        }
    }
    0o600
}

/// Atomically create or replace `(dir_fd, file_name)` via an exclusively created (`O_CREAT | O_EXCL`,
/// `0600`) temporary file inside the pinned directory.
/// - Checks `cancel` during staged writes and immediately before `renameat` (R2-1).
/// - Applies `final_mode` unconditionally via `fchmod` (so restrictive umasks like `0277` cannot
///   narrow an existing `0600` file to `0400`, R3-8).
/// - Uses `RENAME_NOREPLACE` when `no_replace` is true so concurrent creations never silently clobber.
fn write_file_atomic_pinned(
    dir_fd: &OwnedFd,
    file_name: &str,
    bytes: &[u8],
    existing_mode: Option<u32>,
    no_replace: bool,
    cancel: &AtomicBool,
) -> Result<(), AtomicWriteErr> {
    if cancel.load(Ordering::Acquire) {
        return Err(AtomicWriteErr::Cancelled);
    }
    let pid = std::process::id();
    let mut created: Option<(String, File)> = None;
    for attempt in 0..64u64 {
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let tmp_name = format!(".{file_name}.m3tis-tmp-{pid}-{seq}-{nanos:09x}-{attempt}");
        match openat(
            dir_fd,
            &tmp_name,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        ) {
            Ok(fd) => {
                created = Some((tmp_name, File::from(fd)));
                break;
            }
            Err(e) if e == rustix::io::Errno::EXIST => continue,
            Err(e) => return Err(AtomicWriteErr::Msg(format!("create temp file: {e}"))),
        }
    }
    let (tmp_name, mut tmp_file) =
        created.ok_or_else(|| AtomicWriteErr::Msg("failed to allocate unique temp file name".to_owned()))?;

    let final_mode = existing_mode
        .map(|m| m & 0o777)
        .unwrap_or_else(default_new_file_mode);

    let write_res = (|| -> Result<(), AtomicWriteErr> {
        for chunk in bytes.chunks(64 * 1024) {
            if cancel.load(Ordering::Acquire) {
                return Err(AtomicWriteErr::Cancelled);
            }
            tmp_file
                .write_all(chunk)
                .map_err(|e| AtomicWriteErr::Msg(format!("write temp file: {e}")))?;
        }
        tmp_file
            .flush()
            .map_err(|e| AtomicWriteErr::Msg(format!("flush temp file: {e}")))?;
        // Always apply final_mode explicitly so umask narrowing on openat cannot alter existing mode (R3-8).
        fchmod(tmp_file.as_fd(), Mode::from_raw_mode(final_mode))
            .map_err(|e| AtomicWriteErr::Msg(format!("fchmod temp file: {e}")))?;
        drop(tmp_file);
        // Final cancellation gate immediately before publishing the replacement (R2-1).
        if cancel.load(Ordering::Acquire) {
            return Err(AtomicWriteErr::Cancelled);
        }
        if no_replace {
            match renameat_with(dir_fd, &tmp_name, dir_fd, file_name, RenameFlags::NOREPLACE) {
                Ok(()) => Ok(()),
                Err(e) if e == rustix::io::Errno::EXIST => Err(AtomicWriteErr::AlreadyExists),
                Err(e) => Err(AtomicWriteErr::Msg(format!("rename into '{file_name}': {e}"))),
            }
        } else {
            renameat(dir_fd, &tmp_name, dir_fd, file_name)
                .map_err(|e| AtomicWriteErr::Msg(format!("rename into '{file_name}': {e}")))
        }
    })();

    if write_res.is_err() {
        let _ = unlinkat(dir_fd, &tmp_name, AtFlags::empty());
    }
    write_res
}

/// Collapse terminal carriage-return progress bars (`foo 10%\rfoo 100%`) so each line
/// keeps only what a terminal would display while preserving `\r\n` line endings cleanly.
fn collapse_carriage_returns(text: &str) -> String {
    if !text.contains('\r') {
        return text.to_owned();
    }
    let normalized = text.replace("\r\n", "\n");
    if !normalized.contains('\r') {
        return normalized;
    }
    let trailing_nl = normalized.ends_with('\n');
    let body = normalized.strip_suffix('\n').unwrap_or(&normalized);
    let mut out = String::with_capacity(normalized.len());
    for (idx, line) in body.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if line.contains('\r') {
            let kept = line.rsplit('\r').find(|seg| !seg.is_empty()).unwrap_or("");
            out.push_str(kept);
        } else {
            out.push_str(line);
        }
    }
    if trailing_nl {
        out.push('\n');
    }
    out
}

fn count_text_lines(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let nls = text.bytes().filter(|&b| b == b'\n').count();
    if text.ends_with('\n') { nls } else { nls + 1 }
}

fn truncate_utf8_head_lines(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    if let Some(nl) = s[..end].rfind('\n') {
        if nl >= max_bytes / 2 {
            return &s[..=nl];
        }
    }
    &s[..end]
}

fn truncate_utf8_tail_lines(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    if let Some(rel) = s[start..].find('\n') {
        if rel <= max_bytes / 2 && start + rel + 1 < s.len() {
            return &s[start + rel + 1..];
        }
    }
    &s[start..]
}

fn format_spill_marker_note(
    total_bytes: u64,
    total_lines: usize,
    lines_capped: bool,
    spill_written: u64,
    discarded_bytes: u64,
    spill_path: Option<&Path>,
    spill_err: Option<&str>,
    read_err: Option<&str>,
) -> String {
    let lines_label = if lines_capped {
        format!("{total_lines}+ lines")
    } else {
        format!("{total_lines} lines")
    };
    let read_suffix = read_err
        .map(|e| format!("; read error: {e}"))
        .unwrap_or_default();
    match spill_path {
        Some(path) => {
            let p = path.display();
            if discarded_bytes == 0 && read_err.is_none() {
                format!(
                    "Full output ({total_bytes} bytes, {lines_label}) saved to: {p}. Search with `rg -n PATTERN {p}` or inspect a range with `sed -n 'START,ENDp' {p}`"
                )
            } else {
                format!(
                    "First {spill_written} of {total_bytes} bytes ({lines_label}) saved to: {p} (discarded {discarded_bytes} bytes past {} MiB cap{read_suffix}). Search with `rg -n PATTERN {p}` or `sed -n 'START,ENDp' {p}`",
                    MAX_SPILL_BYTES / (1024 * 1024)
                )
            }
        }
        None => format!(
            "Output truncated from {total_bytes} bytes ({lines_label}; spill error: {}{read_suffix})",
            spill_err.unwrap_or("unknown")
        ),
    }
}

fn format_head_tail_preview(
    head_text: &str,
    tail_text: &str,
    display_total_bytes: Option<u64>,
    spill_note: &str,
    max_bytes: usize,
) -> String {
    let sep_template = format!("\n\n... [preview truncated; {spill_note}] ...\n\n");
    let text_budget = max_bytes.saturating_sub(sep_template.len() + 32);
    let head_budget = text_budget / 3;
    let head_slice = truncate_utf8_head_lines(head_text, head_budget);
    let tail_budget = text_budget.saturating_sub(head_slice.len());
    let tail_slice = truncate_utf8_tail_lines(tail_text, tail_budget);
    let shown = (head_slice.len() + tail_slice.len()) as u64;
    let sep = match display_total_bytes {
        Some(total) if total > shown => {
            format!("\n\n... [omitted {} bytes; {spill_note}] ...\n\n", total - shown)
        }
        _ => format!("\n\n... [preview truncated for output budget; {spill_note}] ...\n\n"),
    };
    let head_clean = head_slice.strip_suffix('\n').unwrap_or(head_slice);
    let tail_clean = tail_slice.strip_prefix('\n').unwrap_or(tail_slice);
    format!("{head_clean}{sep}{tail_clean}")
}

fn read_exact_at(file: &File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; len];
    let mut done = 0usize;
    while done < len {
        match file.read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => {
                buf.truncate(done);
                break;
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read_at: {e}")),
        }
    }
    Ok(buf)
}

fn open_exclusive_bash_run_file(spill_dir: &Path) -> Result<(PathBuf, File), String> {
    let pid = std::process::id();
    for attempt in 0..32u64 {
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let path = spill_dir.join(format!("bash-run-{pid}-{seq}-{nanos:09x}-{attempt}.log"));
        match OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(f) => return Ok((path, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("open bash run log: {e}")),
        }
    }
    Err("failed to allocate unique bash run file".to_owned())
}

/// Snapshot `[0..min(file_size, MAX_SPILL_BYTES)]` of the bash output file via `pread`, read the
/// final 128 KiB tail in O(1) time, unlink and `ftruncate(0)` the live run file (immediately
/// freeing tmpfs pages even if a background job still holds the fd), collapse `\r` progress bars,
/// and spill an immutable `0600` snapshot when over budget.
fn finalize_bash_run_file(run_file: &File, run_path: &Path, spill_dir: &Path) -> String {
    let file_size = fstat(run_file)
        .map(|s| s.st_size.max(0) as u64)
        .unwrap_or(0);
    if file_size == 0 {
        let _ = fs::remove_file(run_path);
        return String::new();
    }

    if file_size <= BASH_INLINE_SCAN_MAX_BYTES {
        let raw = match read_exact_at(run_file, 0, file_size as usize) {
            Ok(b) => b,
            Err(e) => {
                let _ = ftruncate(run_file, 0);
                let _ = fs::remove_file(run_path);
                return format!("[failed to read command output: {e}]");
            }
        };
        let _ = ftruncate(run_file, 0);
        let _ = fs::remove_file(run_path);

        let lossy = String::from_utf8_lossy(&raw);
        let collapsed = collapse_carriage_returns(&lossy);
        if collapsed.len() <= MAX_TOOL_OUTPUT_BYTES {
            return collapsed;
        }

        let total_lines = count_text_lines(&collapsed);
        let (spill_path, spill_err) = match create_exclusive_spill(spill_dir, "bash", &raw) {
            Ok(p) => (Some(p), None),
            Err(e) => (None, Some(e)),
        };
        let note = format_spill_marker_note(
            raw.len() as u64,
            total_lines,
            false,
            raw.len() as u64,
            0,
            spill_path.as_deref(),
            spill_err.as_deref(),
            None,
        );
        return format_head_tail_preview(
            &collapsed,
            &collapsed,
            Some(collapsed.len() as u64),
            &note,
            MAX_TOOL_OUTPUT_BYTES,
        );
    }

    // Large output (> 512 KiB): stream ONLY up to MAX_SPILL_BYTES (64 MiB) in O(1) RAM into an
    // immutable 0600 spill file so runaway writers cannot stall finalize, read bounded head & tail
    // windows directly via pread, then ftruncate(0) + unlink run_path.
    let copy_limit = file_size.min(MAX_SPILL_BYTES as u64);
    let mut spill_file_pair = open_exclusive_spill_file(spill_dir, "bash");
    let mut spill_written = 0u64;
    let mut write_discarded = 0u64;
    let mut spill_err: Option<String> = None;
    let mut read_err: Option<String> = None;
    let mut newline_count = 0usize;
    let mut last_byte = 0u8;
    let mut offset = 0u64;
    let mut chunk = vec![0u8; 64 * 1024];

    while offset < copy_limit {
        let want = ((copy_limit - offset) as usize).min(chunk.len());
        let n = match run_file.read_at(&mut chunk[..want], offset) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                read_err = Some(format!("read_at offset {offset}: {e}"));
                break;
            }
        };
        let slice = &chunk[..n];
        newline_count += slice.iter().filter(|&&b| b == b'\n').count();
        last_byte = slice[n - 1];
        offset += n as u64;

        let mut failed_spill: Option<(PathBuf, String)> = None;
        match &mut spill_file_pair {
            Ok((path, f)) => {
                if let Err(e) = f.write_all(slice) {
                    failed_spill = Some((path.clone(), format!("write spill: {e}")));
                } else {
                    spill_written += n as u64;
                }
            }
            Err(e) => {
                if spill_err.is_none() {
                    spill_err = Some(e.clone());
                }
                write_discarded = write_discarded.saturating_add(n as u64);
            }
        }
        if let Some((bad_path, msg)) = failed_spill {
            spill_file_pair = Err(msg.clone());
            let _ = fs::remove_file(&bad_path);
            spill_err = Some(msg);
            write_discarded = write_discarded.saturating_add(spill_written + n as u64);
            spill_written = 0;
        }
    }

    let lines_capped = file_size > copy_limit || read_err.is_some();
    let discarded_bytes = file_size
        .saturating_sub(copy_limit)
        .saturating_add(write_discarded);

    let head_len = BASH_PREVIEW_READ_BYTES.min(offset as usize);
    let head_raw = read_exact_at(run_file, 0, head_len).unwrap_or_default();
    let tail_end = if read_err.is_some() { offset } else { file_size };
    let tail_len = BASH_PREVIEW_READ_BYTES.min(tail_end as usize);
    let tail_offset = tail_end.saturating_sub(tail_len as u64);
    let tail_raw = read_exact_at(run_file, tail_offset, tail_len).unwrap_or_default();

    let _ = ftruncate(run_file, 0);
    let _ = fs::remove_file(run_path);

    let spill_path = match spill_file_pair {
        Ok((path, mut f)) => {
            if let Err(e) = f.flush() {
                drop(f);
                let _ = fs::remove_file(&path);
                spill_err = Some(format!("flush spill: {e}"));
                None
            } else {
                Some(path)
            }
        }
        Err(_) => None,
    };

    let total_lines = if offset == 0 {
        0
    } else if last_byte == b'\n' {
        newline_count
    } else {
        newline_count + 1
    };
    let head_collapsed = collapse_carriage_returns(&String::from_utf8_lossy(&head_raw));
    let tail_collapsed = collapse_carriage_returns(&String::from_utf8_lossy(&tail_raw));
    let note = format_spill_marker_note(
        file_size,
        total_lines,
        lines_capped,
        spill_written,
        discarded_bytes,
        spill_path.as_deref(),
        spill_err.as_deref(),
        read_err.as_deref(),
    );
    format_head_tail_preview(&head_collapsed, &tail_collapsed, None, &note, MAX_TOOL_OUTPUT_BYTES)
}

fn format_elapsed(d: Duration) -> String {
    let secs = d.as_secs_f64();
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let total = d.as_secs();
        format!("{}m{:02}s", total / 60, total % 60)
    }
}

fn send_group_signal(pgid: i32, sig: Signal) {
    if let Some(pid) = Pid::from_raw(pgid) {
        let _ = kill_process_group(pid, sig);
    }
}

fn exec_bash(ctx: &ToolExecCtx<'_>, args: &Value) -> ToolOutcome {
    let Some(command) = args.get("command").and_then(Value::as_str) else {
        return err_outcome("bash: missing required 'command' string");
    };
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_EXEC_TIMEOUT_SECS)
        .clamp(1, MAX_EXEC_TIMEOUT_SECS);

    let _ = poll_tracked_bash_run_files();

    let (run_path, run_file) = match open_exclusive_bash_run_file(ctx.spill_dir) {
        Ok(v) => v,
        Err(e) => return err_outcome(&format!("bash: {e}")),
    };
    // Open a SEPARATE open file description (`struct file`) for the child's stdout/stderr so
    // `F_SETLEASE(F_WRLCK)` on `run_file` detects with O(1) kernel accuracy whether ANY child or
    // `setsid` descendant still holds the output file open after bash exits.
    let child_stdout = match openat(
        CWD,
        &run_path,
        OFlags::WRONLY | OFlags::APPEND | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => {
            let f = File::from(fd);
            let same_inode = match (fstat(&run_file), fstat(&f)) {
                (Ok(a), Ok(b)) => a.st_dev == b.st_dev && a.st_ino == b.st_ino,
                _ => false,
            };
            if !same_inode {
                let _ = fs::remove_file(&run_path);
                return err_outcome("bash: output run file inode changed before spawn");
            }
            f
        }
        Err(e) => {
            let _ = fs::remove_file(&run_path);
            return err_outcome(&format!("bash: reopen child output fd: {e}"));
        }
    };
    let child_stderr = match child_stdout.try_clone() {
        Ok(b) => b,
        Err(e) => {
            let _ = fs::remove_file(&run_path);
            return err_outcome(&format!("bash: dup child stderr fd: {e}"));
        }
    };

    let path_env = match std::env::var("PATH") {
        Ok(existing) if !existing.is_empty() => format!("{}:{existing}", ctx.bin_dir.display()),
        _ => ctx.bin_dir.display().to_string(),
    };

    let mut cmd = Command::new("bash");
    cmd.arg("-lc")
        .arg(command)
        .current_dir(ctx.cwd)
        .env("M3TIS_TOOL_SOCK", ctx.sock_path)
        .env("PATH", path_env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(child_stdout))
        .stderr(Stdio::from(child_stderr))
        .process_group(0);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            drop(cmd);
            let _ = fs::remove_file(&run_path);
            return err_outcome(&format!("bash: failed to spawn: {e}"));
        }
    };
    // Close the parent's copies of child_stdout/child_stderr immediately so ONLY the spawned
    // process tree holds the child open file description.
    drop(cmd);
    let pgid = child.id() as i32;

    let started = Instant::now();
    let deadline = started + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let mut cancelled = false;
    let mut output_exceeded = false;
    let mut exit_status = None;

    // Wait on the shell leader only: stdout/stderr go to a file, so background jobs (&, nohup,
    // setsid) neither block return nor receive SIGPIPE, and zero drainer threads are spawned.
    // Enforce the 64 MiB output ceiling live so runaway writers (`yes`) cannot fill tmpfs.
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                exit_status = Some(st);
                break;
            }
            Ok(None) => {}
            Err(_) => {
                exit_status = child.wait().ok();
                break;
            }
        }
        if ctx.cancel.load(Ordering::Acquire) {
            cancelled = true;
            kill_group(pgid);
            let _ = child.kill();
            exit_status = child.wait().ok();
            break;
        }
        if let Ok(st) = fstat(&run_file) {
            if st.st_size.max(0) as u64 > MAX_SPILL_BYTES as u64 {
                output_exceeded = true;
                kill_group(pgid);
                let _ = child.kill();
                exit_status = child.wait().ok();
                break;
            }
        }
        if Instant::now() >= deadline {
            timed_out = true;
            // Deterministic POSIX timeout: SIGINT -> 2s grace -> SIGKILL entire process group.
            // Only `setsid` daemons (separate process group) survive timeouts; `&` jobs survive
            // normal command returns cleanly without blocking on stdout.
            send_group_signal(pgid, Signal::INT);
            let grace_deadline = Instant::now() + Duration::from_millis(BASH_KILL_GRACE_MS);
            while Instant::now() < grace_deadline {
                match child.try_wait() {
                    Ok(Some(st)) => {
                        exit_status = Some(st);
                        break;
                    }
                    Ok(None) => {}
                    Err(_) => break,
                }
                if ctx.cancel.load(Ordering::Acquire) {
                    cancelled = true;
                    break;
                }
                if let Ok(st) = fstat(&run_file) {
                    if st.st_size.max(0) as u64 > MAX_SPILL_BYTES as u64 {
                        output_exceeded = true;
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(10));
            }
            kill_group(pgid);
            if exit_status.is_none() {
                let _ = child.kill();
                exit_status = child.wait().ok();
            }
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }

    let elapsed = started.elapsed();
    let bounded = finalize_bash_run_file(&run_file, &run_path, ctx.spill_dir);
    // Keep any surviving background writer bounded in tmpfs by tracking & truncating this fd.
    track_bash_run_file_if_active(ctx.session_id, run_file, pgid);

    let code = exit_status.and_then(|s| s.code()).unwrap_or(-1);
    let mut ok =
        !timed_out && !cancelled && !output_exceeded && exit_status.is_some_and(|s| s.success());

    let mut final_text = String::new();
    if cancelled {
        final_text.push_str("[command cancelled]\n");
        ok = false;
    } else if output_exceeded {
        final_text.push_str(&format!(
            "[command stopped: output exceeded {} MiB limit]\n",
            MAX_SPILL_BYTES / (1024 * 1024)
        ));
        ok = false;
    } else if timed_out {
        final_text.push_str(&format!("[command timed out after {timeout_secs}s]\n"));
        ok = false;
    }
    if !bounded.is_empty() {
        final_text.push_str(&bounded);
    } else if ok {
        final_text.push_str("(no output)");
    }
    if timed_out && !cancelled && !output_exceeded {
        if !final_text.ends_with('\n') && !final_text.is_empty() {
            final_text.push('\n');
        }
        final_text.push_str(&format!(
            "[command timed out and its process group was stopped; retry with a larger timeout_secs (up to {MAX_EXEC_TIMEOUT_SECS}) or start persistent daemons with: setsid CMD > /tmp/NAME.log 2>&1 < /dev/null &]"
        ));
    } else if !ok && !cancelled && !output_exceeded {
        if !final_text.ends_with('\n') && !final_text.is_empty() {
            final_text.push('\n');
        }
        final_text.push_str(&format!("[exit code {code}]"));
    }
    if !timed_out && !cancelled && !output_exceeded && elapsed.as_secs() >= BASH_SLOW_NOTE_SECS {
        if !final_text.ends_with('\n') && !final_text.is_empty() {
            final_text.push('\n');
        }
        final_text.push_str(&format!("[took {}]", format_elapsed(elapsed)));
    }

    ToolOutcome {
        ok,
        model_output: final_text.clone(),
        acp_content: vec![tool_text_content(final_text)],
        image_attachment: None,
    }
}

fn exec_python(
    ctx: &ToolExecCtx<'_>,
    args: &Value,
    host: Option<&mut dyn ReplHostBridge>,
) -> ToolOutcome {
    let Some(code) = args.get("code").and_then(Value::as_str) else {
        return err_outcome("python: missing required 'code' string");
    };
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_EXEC_TIMEOUT_SECS)
        .clamp(1, MAX_EXEC_TIMEOUT_SECS);
    let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);

    let mut repl = match ctx.repl.lock() {
        Ok(g) => g,
        Err(_) => return err_outcome("python: REPL lock poisoned"),
    };
    if reset {
        repl.reset();
    }
    match repl.execute_with_host(code, Duration::from_secs(timeout_secs), Some(ctx.cancel), host) {
        Ok(res) => {
            let mut combined = String::new();
            if !res.stdout.is_empty() {
                combined.push_str(&res.stdout);
            }
            if !res.display.is_empty() {
                for item in &res.display {
                    if !combined.is_empty() && !combined.ends_with('\n') {
                        combined.push('\n');
                    }
                    let rendered = match item {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    combined.push_str("[display] ");
                    combined.push_str(&rendered);
                    combined.push('\n');
                }
            }
            if let Some(ref val) = res.result {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(val);
                combined.push('\n');
            }
            if !res.stderr.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str("[stderr]\n");
                combined.push_str(&res.stderr);
            }
            let bounded =
                bound_and_spill_output(ctx.spill_dir, "python", &combined, MAX_TOOL_OUTPUT_BYTES);
            let final_text = if bounded.is_empty() {
                format!("(ok; {} REPL, no output)", res.backend)
            } else {
                bounded
            };
            ToolOutcome {
                ok: res.ok,
                model_output: final_text.clone(),
                acp_content: vec![tool_text_content(final_text)],
                image_attachment: None,
            }
        }
        Err(e) => err_outcome(&e),
    }
}

fn kill_group(pgid: i32) {
    send_group_signal(pgid, Signal::KILL);
}

/// Write oversized output exclusively at mode 0600 inside the session's private `0700` spill dir.
fn bound_and_spill_output(spill_dir: &Path, prefix: &str, text: &str, max_bytes: usize) -> String {
    let collapsed = collapse_carriage_returns(text);
    if collapsed.len() <= max_bytes {
        return collapsed;
    }
    let total_lines = count_text_lines(&collapsed);
    let (spill_path, spill_err) = match create_exclusive_spill(spill_dir, prefix, text.as_bytes()) {
        Ok(p) => (Some(p), None),
        Err(e) => (None, Some(e)),
    };
    let spill_note = format_spill_marker_note(
        text.len() as u64,
        total_lines,
        false,
        text.len() as u64,
        0,
        spill_path.as_deref(),
        spill_err.as_deref(),
        None,
    );
    format_head_tail_preview(
        &collapsed,
        &collapsed,
        Some(collapsed.len() as u64),
        &spill_note,
        max_bytes,
    )
}

fn open_exclusive_spill_file(spill_dir: &Path, prefix: &str) -> Result<(PathBuf, File), String> {
    let pid = std::process::id();
    for attempt in 0..32u64 {
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let path = spill_dir.join(format!("{prefix}-{pid}-{seq}-{nanos:09x}-{attempt}.log"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(f) => return Ok((path, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("open spill: {e}")),
        }
    }
    Err("failed to allocate unique spill file".to_owned())
}

pub(crate) fn create_exclusive_spill_with_ext(
    spill_dir: &Path,
    prefix: &str,
    ext: &str,
    data: &[u8],
) -> Result<PathBuf, String> {
    let pid = std::process::id();
    for attempt in 0..32u64 {
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let path = spill_dir.join(format!("{prefix}-{pid}-{seq}-{nanos:09x}-{attempt}.{ext}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(mut f) => {
                if let Err(e) = f.write_all(data).and_then(|_| f.flush()) {
                    let _ = fs::remove_file(&path);
                    return Err(format!("write {prefix}: {e}"));
                }
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("open {prefix}: {e}")),
        }
    }
    Err(format!("failed to allocate unique {prefix} file"))
}

fn create_exclusive_spill(spill_dir: &Path, prefix: &str, data: &[u8]) -> Result<PathBuf, String> {
    create_exclusive_spill_with_ext(spill_dir, prefix, "log", data)
}

fn join_path(cwd: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

fn compact_path(p: &str) -> &str {
    if p.len() <= 60 {
        p
    } else {
        p.rsplit('/').next().unwrap_or(p)
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn ok_outcome(text: String) -> ToolOutcome {
    ToolOutcome {
        ok: true,
        model_output: text.clone(),
        acp_content: vec![tool_text_content(text)],
        image_attachment: None,
    }
}

fn err_outcome(msg: &str) -> ToolOutcome {
    ToolOutcome {
        ok: false,
        model_output: format!("Error: {msg}"),
        acp_content: vec![tool_text_content(format!("Error: {msg}"))],
        image_attachment: None,
    }
}
