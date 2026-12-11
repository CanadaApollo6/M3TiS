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
use crate::repl::PythonRepl;
use crate::{PermissionMode, RuntimeMode};
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fd::{AsFd, OwnedFd};
use rustix::fs::{
    AtFlags, CWD, FileType, FlockOperation, Mode, OFlags, RenameFlags, fchmod, fcntl_getfl,
    fcntl_setfl, flock, fstat, mkdirat, openat, readlinkat, renameat, renameat_with, statat,
    unlinkat,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_READ_LINES: usize = 250;
const MAX_READ_BYTES: usize = 32 * 1024;
const READ_FOOTER_RESERVE: usize = 160;
const MAX_TOOL_OUTPUT_BYTES: usize = 24 * 1024;
const MAX_SPILL_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_EXEC_TIMEOUT_SECS: u64 = 120;
const MAX_EXEC_TIMEOUT_SECS: u64 = 600;
const MAX_SYMLINK_HOPS: usize = 40;

static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);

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

/// Outcome of executing one built-in tool call.
#[derive(Debug)]
pub struct ToolOutcome {
    pub ok: bool,
    /// Text fed back into the LLM `role: "tool"` message.
    pub model_output: String,
    /// Structured ACP `ToolCallContent` blocks rendered in the editor/T3 UI.
    pub acp_content: Vec<Value>,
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
                "description": "Read a UTF-8 text file with 1-indexed line numbers. Prefer reading targeted line ranges for large files.",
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
                "description": "Make a targeted edit by replacing an exact string in an existing file. Fails if old_text is missing or ambiguous (unless replace_all is true).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the existing file."
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text to replace, including surrounding lines if needed to make it unique."
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence instead of requiring a unique match (default false)."
                        }
                    },
                    "required": ["path", "old_text", "new_text"]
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
                "description": "Run a shell command in the workspace via bash -lc. Use rg/git/cargo/jq/python3 and `m3tis-tool list|search|schema|call` for external MCP tools.",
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
                "description": "Execute code in a persistent per-session Python/IPython REPL. Variables, imports, and functions persist across calls. Preloaded `tools` object provides tools.list(), tools.search(q), tools.schema(name), tools.call(name, **kwargs).",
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

/// Human-readable ACP tool metadata `(kind, title, locations)` emitted before execution.
pub fn describe_tool_call(name: &str, args: &Value, cwd: &Path) -> (&'static str, String, Vec<Value>) {
    match name {
        "read_file" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            let line = args.get("start_line").and_then(Value::as_u64);
            let abs = join_path(cwd, p);
            let mut loc = json!({ "path": abs.display().to_string() });
            if let Some(l) = line {
                loc["line"] = json!(l);
            }
            ("read", format!("Read {}", compact_path(p)), vec![loc])
        }
        "edit_file" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            let abs = join_path(cwd, p);
            (
                "edit",
                format!("Edit {}", compact_path(p)),
                vec![json!({ "path": abs.display().to_string() })],
            )
        }
        "write_file" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            let abs = join_path(cwd, p);
            (
                "edit",
                format!("Write {}", compact_path(p)),
                vec![json!({ "path": abs.display().to_string() })],
            )
        }
        "bash" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            let first = cmd.lines().next().unwrap_or("").trim();
            let short = truncate_chars(first, 72);
            ("execute", format!("$ {short}"), Vec::new())
        }
        "python" => {
            let code = args.get("code").and_then(Value::as_str).unwrap_or("");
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
    if ctx.cancel.load(Ordering::Acquire) {
        return err_outcome("Cancelled.");
    }
    match name {
        "read_file" => exec_read_file(ctx.cwd, args),
        "edit_file" => {
            let Some(path_str) = args.get("path").and_then(Value::as_str) else {
                return err_outcome("edit_file: missing required 'path' string");
            };
            let pinned = match resolve_authorize_and_pin(
                ctx,
                tool_call_id,
                "edit_file",
                &format!("Edit {}", compact_path(path_str)),
                path_str,
                args,
                false,
            ) {
                Ok(p) => p,
                Err(outcome) => return outcome,
            };
            exec_edit_file(&pinned, args, ctx.cancel)
        }
        "write_file" => {
            let Some(path_str) = args.get("path").and_then(Value::as_str) else {
                return err_outcome("write_file: missing required 'path' string");
            };
            let pinned = match resolve_authorize_and_pin(
                ctx,
                tool_call_id,
                "write_file",
                &format!("Write {}", compact_path(path_str)),
                path_str,
                args,
                true,
            ) {
                Ok(p) => p,
                Err(outcome) => return outcome,
            };
            exec_write_file(&pinned, args, ctx.cancel)
        }
        "bash" => {
            if !ctx.runtime.has_bash() {
                return err_outcome("Tool 'bash' is disabled in the current runtime mode (switch runtime to 'bash' or 'both').");
            }
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            if let Some(denied) = check_local_permission(
                ctx,
                tool_call_id,
                "execute",
                &format!("Run bash: {}", truncate_chars(cmd.lines().next().unwrap_or(""), 64)),
                "bash",
                args,
                true,
            ) {
                return denied;
            }
            exec_bash(ctx, args)
        }
        "python" => {
            if !ctx.runtime.has_python() {
                return err_outcome("Tool 'python' is disabled in the current runtime mode (switch runtime to 'python' or 'both').");
            }
            if let Some(denied) = check_local_permission(
                ctx,
                tool_call_id,
                "execute",
                "Run persistent Python cell",
                "python",
                args,
                true,
            ) {
                return denied;
            }
            exec_python(ctx, args)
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

fn exec_read_file(cwd: &Path, args: &Value) -> ToolOutcome {
    let Some(path_str) = args.get("path").and_then(Value::as_str) else {
        return err_outcome("read_file: missing required 'path' string");
    };
    if path_str.trim().is_empty() {
        return err_outcome("read_file: 'path' cannot be empty");
    }
    let abs = join_path(cwd, path_str);
    let text = match fs::read_to_string(&abs) {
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
    let default_end = (start + DEFAULT_READ_LINES - 1).min(total_lines);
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

fn exec_edit_file(pinned: &PinnedTarget, args: &Value, cancel: &AtomicBool) -> ToolOutcome {
    let Some(old_text) = args.get("old_text").and_then(Value::as_str) else {
        return err_outcome("edit_file: missing required 'old_text' string");
    };
    let Some(new_text) = args.get("new_text").and_then(Value::as_str) else {
        return err_outcome("edit_file: missing required 'new_text' string");
    };
    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if old_text.is_empty() {
        return err_outcome("edit_file: 'old_text' must be non-empty (use write_file to create or replace an entire file)");
    }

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

    let count = old_full.matches(old_text).count();
    if count == 0 {
        return err_outcome(&format!(
            "edit_file '{}': 'old_text' was not found. Call read_file to check exact whitespace and indentation.",
            pinned.canonical_path.display()
        ));
    }
    if count > 1 && !replace_all {
        return err_outcome(&format!(
            "edit_file '{}': 'old_text' matched {count} locations. Include more surrounding lines to make it unique, or set replace_all=true.",
            pinned.canonical_path.display()
        ));
    }

    // Recheck cancellation right before publishing the replacement (R2-1).
    if cancel.load(Ordering::Acquire) {
        return err_outcome("Tool execution cancelled.");
    }

    let first_byte = old_full.find(old_text).unwrap_or(0);
    let first_line = old_full[..first_byte].bytes().filter(|&b| b == b'\n').count() + 1;
    let new_full = if replace_all {
        old_full.replace(old_text, new_text)
    } else {
        old_full.replacen(old_text, new_text, 1)
    };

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

    let old_lines = old_text.lines().count();
    let new_lines = new_text.lines().count();
    let replaced_n = if replace_all { count } else { 1 };
    let summary = format!(
        "Updated {} ({replaced_n} replacement{}, ~-{old_lines}/+{new_lines} lines around line {first_line}).",
        pinned.canonical_path.display(),
        if replaced_n == 1 { "" } else { "s" }
    );
    ToolOutcome {
        ok: true,
        model_output: summary.clone(),
        acp_content: vec![
            tool_diff_content(
                &pinned.canonical_path.display().to_string(),
                Some(&old_full),
                &new_full,
            ),
            tool_text_content(summary),
        ],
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

/// Streaming bounded output collector: keeps normal outputs purely in memory, streams overflow
/// into an exclusive `0600` spill file up to `MAX_SPILL_BYTES`, preserves both head and rolling
/// tail (so trailing markers like `END_OF_LOG` are never lost), and reports any bytes discarded
/// past the spill cap (R3-3).
struct SpillCollector {
    spill_dir: PathBuf,
    prefix: &'static str,
    inline_buf: Vec<u8>,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    head_limit: usize,
    tail_limit: usize,
    spill: Option<(PathBuf, File)>,
    spill_failed: Option<String>,
    total_bytes: usize,
    spill_written: usize,
    discarded_bytes: usize,
}

impl SpillCollector {
    fn new(spill_dir: PathBuf, prefix: &'static str) -> Self {
        let head_limit = (MAX_TOOL_OUTPUT_BYTES / 3).min(8192);
        let tail_limit = MAX_TOOL_OUTPUT_BYTES.saturating_sub(head_limit + 512);
        Self {
            spill_dir,
            prefix,
            inline_buf: Vec::new(),
            head: Vec::new(),
            tail: VecDeque::new(),
            head_limit,
            tail_limit,
            spill: None,
            spill_failed: None,
            total_bytes: 0,
            spill_written: 0,
            discarded_bytes: 0,
        }
    }

    fn push(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(data.len());

        // Maintain bounded head preview.
        if self.head.len() < self.head_limit {
            let take = (self.head_limit - self.head.len()).min(data.len());
            self.head.extend_from_slice(&data[..take]);
        }

        // Maintain bounded rolling tail preview so trailing markers survive arbitrarily huge output.
        if data.len() >= self.tail_limit {
            self.tail.clear();
            self.tail
                .extend(&data[data.len() - self.tail_limit..]);
        } else {
            let overflow = (self.tail.len() + data.len()).saturating_sub(self.tail_limit);
            for _ in 0..overflow {
                self.tail.pop_front();
            }
            self.tail.extend(data);
        }

        if self.spill.is_none()
            && self.spill_failed.is_none()
            && self.inline_buf.len() + data.len() <= MAX_TOOL_OUTPUT_BYTES
        {
            self.inline_buf.extend_from_slice(data);
            return;
        }

        // Overflowed inline budget: lazily open exclusive 0600 spill file and stream into it.
        if self.spill.is_none() && self.spill_failed.is_none() {
            match open_exclusive_spill_file(&self.spill_dir, self.prefix) {
                Ok((path, mut f)) => {
                    let mut flush_ok = true;
                    if !self.inline_buf.is_empty() {
                        if let Err(e) = f.write_all(&self.inline_buf) {
                            self.spill_failed = Some(format!("write spill: {e}"));
                            self.discarded_bytes = self
                                .discarded_bytes
                                .saturating_add(self.inline_buf.len());
                            flush_ok = false;
                        } else {
                            self.spill_written += self.inline_buf.len();
                        }
                        self.inline_buf.clear();
                    }
                    if flush_ok {
                        self.spill = Some((path, f));
                    }
                }
                Err(e) => {
                    self.discarded_bytes = self
                        .discarded_bytes
                        .saturating_add(self.inline_buf.len());
                    self.inline_buf.clear();
                    self.spill_failed = Some(e);
                }
            }
        }

        if let Some((_, ref mut f)) = self.spill {
            let room = MAX_SPILL_BYTES.saturating_sub(self.spill_written);
            if room == 0 {
                self.discarded_bytes = self.discarded_bytes.saturating_add(data.len());
            } else {
                let to_write = data.len().min(room);
                match f.write_all(&data[..to_write]) {
                    Ok(()) => {
                        self.spill_written += to_write;
                        if to_write < data.len() {
                            self.discarded_bytes =
                                self.discarded_bytes.saturating_add(data.len() - to_write);
                        }
                    }
                    Err(e) => {
                        self.discarded_bytes = self.discarded_bytes.saturating_add(data.len());
                        self.spill_failed = Some(format!("write spill: {e}"));
                        self.spill = None;
                    }
                }
            }
        } else {
            self.discarded_bytes = self.discarded_bytes.saturating_add(data.len());
        }
    }

    fn finish(mut self) -> String {
        if self.spill.is_none() && self.spill_failed.is_none() {
            let lossy = String::from_utf8_lossy(&self.inline_buf);
            if lossy.len() <= MAX_TOOL_OUTPUT_BYTES {
                return lossy.into_owned();
            }
            // Encoded UTF-8 preview exceeded budget (e.g. binary stdout expanding into U+FFFD):
            // spill the exact raw bytes before emitting a bounded UTF-8 preview (R3-3).
            match open_exclusive_spill_file(&self.spill_dir, self.prefix) {
                Ok((path, mut f)) => {
                    if let Err(e) = f.write_all(&self.inline_buf) {
                        self.discarded_bytes = self
                            .discarded_bytes
                            .saturating_add(self.inline_buf.len());
                        self.spill_failed = Some(format!("write spill: {e}"));
                    } else {
                        self.spill_written = self.inline_buf.len();
                        self.spill = Some((path, f));
                    }
                }
                Err(e) => {
                    self.discarded_bytes = self
                        .discarded_bytes
                        .saturating_add(self.inline_buf.len());
                    self.spill_failed = Some(e);
                }
            }
            self.inline_buf.clear();
        }
        let spill_note = match self.spill.take() {
            Some((path, mut f)) => {
                let _ = f.flush();
                if self.discarded_bytes == 0 {
                    format!(
                        "Full output ({} bytes) saved to: {}",
                        self.total_bytes,
                        path.display()
                    )
                } else {
                    format!(
                        "First {} of {} bytes saved to: {} (discarded {} bytes past {} MiB cap)",
                        self.spill_written,
                        self.total_bytes,
                        path.display(),
                        self.discarded_bytes,
                        MAX_SPILL_BYTES / (1024 * 1024)
                    )
                }
            }
            None => format!(
                "Output truncated from {} bytes ({} discarded; spill error: {})",
                self.total_bytes,
                self.discarded_bytes,
                self.spill_failed.as_deref().unwrap_or("unknown")
            ),
        };

        let head_lossy = String::from_utf8_lossy(&self.head);
        let tail_vec: Vec<u8> = self.tail.into_iter().collect();
        let tail_lossy = String::from_utf8_lossy(&tail_vec);
        let raw_omitted = self
            .total_bytes
            .saturating_sub(self.head.len().saturating_add(tail_vec.len()));
        let sep = if raw_omitted > 0 {
            format!("\n\n... [omitted {raw_omitted} bytes; {spill_note}] ...\n\n")
        } else {
            format!("\n\n... [preview truncated for UTF-8 budget; {spill_note}] ...\n\n")
        };
        let text_budget = MAX_TOOL_OUTPUT_BYTES.saturating_sub(sep.len());
        let head_budget = self.head_limit.min(text_budget / 3);
        let head_slice = truncate_utf8_head(&head_lossy, head_budget);
        let tail_budget = text_budget.saturating_sub(head_slice.len());
        let tail_slice = truncate_utf8_tail(&tail_lossy, tail_budget);
        format!("{head_slice}{sep}{tail_slice}")
    }
}

fn truncate_utf8_head(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn truncate_utf8_tail(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Spawn a non-blocking, poll-driven pipe drainer that exits within <=20ms when `stop` is set,
/// so `exec_bash` can ALWAYS join both drainer threads before returning (R3-4).
fn spawn_interruptible_pipe_drainer<R: Read + AsFd + Send + 'static>(
    pipe: Option<R>,
    sink: Arc<Mutex<SpillCollector>>,
    stop: Arc<AtomicBool>,
    prefix_tag: Option<&'static [u8]>,
) -> (Arc<AtomicBool>, thread::JoinHandle<()>) {
    let done = Arc::new(AtomicBool::new(false));
    let t_done = Arc::clone(&done);
    let handle = thread::spawn(move || {
        if let Some(mut p) = pipe {
            if let Ok(flags) = fcntl_getfl(&p) {
                let _ = fcntl_setfl(&p, flags | OFlags::NONBLOCK);
            }
            let mut chunk = [0u8; 8192];
            let mut tagged = false;
            let poll_ts = Timespec {
                tv_sec: 0,
                tv_nsec: 20_000_000,
            };
            'outer: loop {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let mut fds = [PollFd::new(&p, PollFlags::IN)];
                match poll(&mut fds, Some(&poll_ts)) {
                    Ok(0) => continue,
                    Ok(_) => {}
                    Err(e) if e == rustix::io::Errno::INTR => continue,
                    Err(_) => break,
                }
                loop {
                    match p.read(&mut chunk) {
                        Ok(0) => break 'outer,
                        Ok(n) => {
                            if let Ok(mut g) = sink.lock() {
                                if let Some(tag) = prefix_tag {
                                    if !tagged && g.total_bytes > 0 {
                                        g.push(tag);
                                    }
                                    tagged = true;
                                }
                                g.push(&chunk[..n]);
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break 'outer,
                    }
                    if stop.load(Ordering::Acquire) {
                        break 'outer;
                    }
                }
            }
        }
        t_done.store(true, Ordering::Release);
    });
    (done, handle)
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
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return err_outcome(&format!("bash: failed to spawn: {e}")),
    };
    let pgid = child.id() as i32;

    let sink = Arc::new(Mutex::new(SpillCollector::new(
        ctx.spill_dir.to_path_buf(),
        "bash",
    )));
    let stop_drain = Arc::new(AtomicBool::new(false));
    let (out_done, out_thread) = spawn_interruptible_pipe_drainer(
        child.stdout.take(),
        Arc::clone(&sink),
        Arc::clone(&stop_drain),
        None,
    );
    let (err_done, err_thread) = spawn_interruptible_pipe_drainer(
        child.stderr.take(),
        Arc::clone(&sink),
        Arc::clone(&stop_drain),
        Some(b"\n[stderr]\n"),
    );

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let mut cancelled = false;
    let mut exit_status = None;

    // Supervise BOTH the shell leader AND descendant pipe holders through EOF (S15).
    loop {
        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(st)) => exit_status = Some(st),
                Ok(None) => {}
                Err(_) => exit_status = child.wait().ok(),
            }
        }
        let pipes_finished = out_done.load(Ordering::Acquire) && err_done.load(Ordering::Acquire);
        if exit_status.is_some() && pipes_finished {
            break;
        }
        if ctx.cancel.load(Ordering::Acquire) {
            cancelled = true;
            kill_group(pgid);
            let _ = child.kill();
            if exit_status.is_none() {
                exit_status = child.wait().ok();
            }
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            kill_group(pgid);
            let _ = child.kill();
            if exit_status.is_none() {
                exit_status = child.wait().ok();
            }
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    if timed_out || cancelled {
        // Brief grace window for flushed bytes, then interrupt and ALWAYS join both drainers (R3-4).
        let grace = Instant::now() + Duration::from_millis(40);
        while Instant::now() < grace
            && !(out_done.load(Ordering::Acquire) && err_done.load(Ordering::Acquire))
        {
            thread::sleep(Duration::from_millis(10));
        }
        stop_drain.store(true, Ordering::Release);
    }
    let _ = out_thread.join();
    let _ = err_thread.join();

    let bounded = match Arc::try_unwrap(sink) {
        Ok(m) => m
            .into_inner()
            .map(SpillCollector::finish)
            .unwrap_or_default(),
        Err(arc) => {
            let _ = arc;
            String::new()
        }
    };

    let code = exit_status.and_then(|s| s.code()).unwrap_or(-1);
    let mut ok = !timed_out && !cancelled && exit_status.is_some_and(|s| s.success());

    let mut final_text = String::new();
    if cancelled {
        final_text.push_str("[command cancelled]\n");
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
    if !ok && !timed_out && !cancelled {
        if !final_text.ends_with('\n') && !final_text.is_empty() {
            final_text.push('\n');
        }
        final_text.push_str(&format!("[exit code {code}]"));
    }

    ToolOutcome {
        ok,
        model_output: final_text.clone(),
        acp_content: vec![tool_text_content(final_text)],
    }
}

fn exec_python(ctx: &ToolExecCtx<'_>, args: &Value) -> ToolOutcome {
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
    match repl.execute(code, Duration::from_secs(timeout_secs), Some(ctx.cancel)) {
        Ok(res) => {
            let mut combined = String::new();
            if !res.stdout.is_empty() {
                combined.push_str(&res.stdout);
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
            }
        }
        Err(e) => err_outcome(&e),
    }
}

fn kill_group(pgid: i32) {
    if let Some(pid) = rustix::process::Pid::from_raw(pgid) {
        let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
    }
}

/// Write oversized output exclusively at mode 0600 inside the session's private `0700` spill dir.
fn bound_and_spill_output(spill_dir: &Path, prefix: &str, text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let spill_note = match create_exclusive_spill(spill_dir, prefix, text.as_bytes()) {
        Ok(path) => format!(
            "Full output ({} bytes) saved to: {}",
            text.len(),
            path.display()
        ),
        Err(e) => format!("Output truncated from {} bytes (spill failed: {e})", text.len()),
    };

    let head_budget = (max_bytes / 3).min(8192);
    let tail_budget = max_bytes.saturating_sub(head_budget + 512);
    let mut head_end = head_budget.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(tail_budget);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    format!(
        "{}\n\n... [omitted {} bytes; {spill_note}] ...\n\n{}",
        &text[..head_end],
        tail_start.saturating_sub(head_end),
        &text[tail_start..]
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

fn create_exclusive_spill(spill_dir: &Path, prefix: &str, data: &[u8]) -> Result<PathBuf, String> {
    let (path, mut f) = open_exclusive_spill_file(spill_dir, prefix)?;
    f.write_all(data)
        .and_then(|_| f.flush())
        .map_err(|e| format!("write spill: {e}"))?;
    Ok(path)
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
    }
}

fn err_outcome(msg: &str) -> ToolOutcome {
    ToolOutcome {
        ok: false,
        model_output: format!("Error: {msg}"),
        acp_content: vec![tool_text_content(format!("Error: {msg}"))],
    }
}
