//! Programmatic local recursive subagents (`rlm.spawn` / `rlm.collect`) backed by `m3tis serve`.
//!
//! Multiple concurrent subagents share a standardized static system prompt and tool schema prefix
//! so `m3tis serve` can lockstep-batch them (`B=2..4`) and hit the `M3TISPFX` KV prefix cache.
//!
//! Safety invariants:
//! - Bounded recursion depth (`MAX_SUBAGENT_DEPTH = 2`), active concurrency (`MAX_CONCURRENT = 4`),
//!   and per-session spawn budget (`MAX_TOTAL_PER_SESSION = 32`).
//! - Child subagents NEVER lock the parent's `PythonRepl`; each child gets its own lazy
//!   `PythonRepl` only when recursion depth permits and the child actually invokes `python`.
//! - Parent cancellation and `SubagentManager::cancel_and_join_all` propagate immediately to every
//!   active child's SSE socket and tool execution.

use crate::RuntimeMode;
use crate::acp::AcpTransport;
use crate::harness::ContinualHarness;
use crate::llm::{ChatRequest, stream_chat_completion};
use crate::loop_guard::ToolLoopGuard;
use crate::mcp_hub::{McpHub, PermissionState};
use crate::repl::{PythonRepl, ReplHostBridge};
use crate::tools::{ToolExecCtx, execute_tool_with_host, normalize_tool_args, tool_definitions};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const MAX_SUBAGENT_DEPTH: usize = 2;
pub const MAX_CONCURRENT_SUBAGENTS: usize = 4;
pub const MAX_TOTAL_SUBAGENTS_PER_SESSION: usize = 32;
pub const DEFAULT_SUBAGENT_MAX_ROUNDS: usize = 12;
pub const MAX_SUBAGENT_ROUNDS: usize = 24;
pub const MIN_SUBAGENT_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_SUBAGENT_TIMEOUT_SECS: u64 = 180;
pub const MAX_SUBAGENT_TIMEOUT_SECS: u64 = 600;
const MAX_SUBAGENT_CONTENT_BYTES: usize = 64 * 1024;

/// Shared execution environment provided by the active parent prompt turn.
#[derive(Clone)]
pub struct SubagentRuntimeEnv {
    pub session_id: String,
    pub cwd: PathBuf,
    pub base_url: String,
    pub default_model: String,
    pub max_ctx: usize,
    pub max_output_tokens: usize,
    pub llm_timeout_secs: u64,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    pub parent_runtime: RuntimeMode,
    pub harness: Arc<Mutex<ContinualHarness>>,
    pub mcp_hub: Arc<McpHub>,
    pub permissions: Arc<Mutex<PermissionState>>,
    pub transport: AcpTransport,
    pub parent_cancel: Arc<AtomicBool>,
}

/// Parameters for spawning one local subagent.
#[derive(Debug, Clone)]
pub struct SubagentSpawnRequest {
    pub task: String,
    pub system: Option<String>,
    pub model: Option<String>,
    pub read_only: bool,
    pub max_rounds: usize,
    pub timeout_secs: u64,
    pub depth: usize,
    pub parent_id: Option<String>,
}

/// Shared `subagent_spawn` RPC parser & blueprint resolver used by BOTH the top-level session
/// REPL (depth 1) and nested subagent REPLs (depth 2+), guaranteeing consistent blueprint
/// inheritance and `read_only` enforcement across depths (S2).
pub fn parse_spawn_request_with_harness(
    payload: &Value,
    harness: &Arc<Mutex<ContinualHarness>>,
    depth: usize,
    parent_id: Option<String>,
) -> Result<SubagentSpawnRequest, String> {
    let task = payload
        .get("task")
        .and_then(Value::as_str)
        .ok_or_else(|| "subagent_spawn requires string 'task'".to_owned())?;
    let blueprint_name = payload
        .get("blueprint")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let bp = if let Some(name) = blueprint_name {
        let mut h = harness
            .lock()
            .map_err(|_| "harness lock poisoned".to_owned())?;
        let _ = h.reload();
        Some(
            h.state()
                .blueprints
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unknown harness blueprint '{name}'"))?,
        )
    } else {
        None
    };

    let explicit_system = payload
        .get("system")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let system = match (bp.as_ref().map(|b| b.system_prompt.as_str()), explicit_system) {
        (Some(bs), Some(es)) if !bs.trim().is_empty() => Some(format!("{bs}\n\n{es}")),
        (Some(bs), None) if !bs.trim().is_empty() => Some(bs.to_owned()),
        (_, es) => es,
    };
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| bp.as_ref().and_then(|b| b.model.clone()));
    let read_only = match payload.get("read_only") {
        None | Some(Value::Null) => bp.as_ref().is_some_and(|b| b.read_only),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "subagent_spawn 'read_only' must be a boolean".to_owned())?,
    };
    let max_rounds = match payload.get("max_rounds") {
        None | Some(Value::Null) => bp
            .as_ref()
            .map_or(DEFAULT_SUBAGENT_MAX_ROUNDS, |b| b.max_rounds),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                "subagent_spawn 'max_rounds' must be a positive integer".to_owned()
            })?;
            if n == 0 {
                return Err("subagent_spawn 'max_rounds' must be >= 1".to_owned());
            }
            n as usize
        }
    };
    let timeout_secs = match payload.get("timeout_secs") {
        None | Some(Value::Null) => DEFAULT_SUBAGENT_TIMEOUT_SECS,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                "subagent_spawn 'timeout_secs' must be a positive integer".to_owned()
            })?;
            if n == 0 {
                return Err("subagent_spawn 'timeout_secs' must be >= 1".to_owned());
            }
            n
        }
    };

    Ok(SubagentSpawnRequest {
        task: task.to_owned(),
        system,
        model,
        read_only,
        max_rounds,
        timeout_secs,
        depth,
        parent_id,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
    TimedOut,
}

impl SubagentStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::TimedOut => "timed_out",
        }
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Running)
    }
}

#[derive(Debug, Clone)]
pub struct SubagentSnapshot {
    pub id: String,
    pub depth: usize,
    pub read_only: bool,
    pub task_preview: String,
    pub status: SubagentStatus,
    pub content: String,
    pub rounds: usize,
    pub tool_calls: usize,
    pub error: Option<String>,
    pub elapsed_ms: u64,
}

impl SubagentSnapshot {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "depth": self.depth,
            "read_only": self.read_only,
            "task": self.task_preview,
            "status": self.status.as_str(),
            "content": self.content,
            "rounds": self.rounds,
            "tool_calls": self.tool_calls,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        })
    }
}

struct SubagentEntry {
    id: String,
    parent_id: Option<String>,
    depth: usize,
    read_only: bool,
    task_preview: String,
    started_at: Instant,
    cancel: Arc<AtomicBool>,
    status: SubagentStatus,
    content: String,
    rounds: usize,
    tool_calls: usize,
    error: Option<String>,
    finished_elapsed_ms: Option<u64>,
    handle: Option<thread::JoinHandle<()>>,
}

impl SubagentEntry {
    fn snapshot(&self) -> SubagentSnapshot {
        let elapsed_ms = self
            .finished_elapsed_ms
            .unwrap_or_else(|| self.started_at.elapsed().as_millis() as u64);
        SubagentSnapshot {
            id: self.id.clone(),
            depth: self.depth,
            read_only: self.read_only,
            task_preview: self.task_preview.clone(),
            status: self.status.clone(),
            content: self.content.clone(),
            rounds: self.rounds,
            tool_calls: self.tool_calls,
            error: self.error.clone(),
            elapsed_ms,
        }
    }
}

struct ManagerState {
    entries: HashMap<String, SubagentEntry>,
    order: Vec<String>,
    total_spawned: usize,
    active_count: usize,
}

/// Manages bounded local subagents for a single ACP session.
pub struct SubagentManager {
    next_id: AtomicU64,
    max_depth: usize,
    max_concurrent: usize,
    max_total: usize,
    state: Mutex<ManagerState>,
    done_cv: Condvar,
}

impl SubagentManager {
    pub fn new() -> Arc<Self> {
        Self::with_limits(
            MAX_SUBAGENT_DEPTH,
            MAX_CONCURRENT_SUBAGENTS,
            MAX_TOTAL_SUBAGENTS_PER_SESSION,
        )
    }

    pub fn with_limits(max_depth: usize, max_concurrent: usize, max_total: usize) -> Arc<Self> {
        Arc::new(Self {
            next_id: AtomicU64::new(1),
            max_depth,
            max_concurrent: max_concurrent.max(1),
            max_total: max_total.max(1),
            state: Mutex::new(ManagerState {
                entries: HashMap::new(),
                order: Vec::new(),
                total_spawned: 0,
                active_count: 0,
            }),
            done_cv: Condvar::new(),
        })
    }

    pub fn spawn(
        self: &Arc<Self>,
        env: SubagentRuntimeEnv,
        req: SubagentSpawnRequest,
    ) -> Result<Value, String> {
        let task = req.task.trim();
        if task.is_empty() {
            return Err("subagent task cannot be empty".to_owned());
        }
        if env.parent_cancel.load(Ordering::Acquire) {
            return Err("cannot spawn subagent: parent turn is cancelled".to_owned());
        }
        if req.depth > self.max_depth {
            return Err(format!(
                "subagent recursion depth {} exceeds maximum depth {}",
                req.depth, self.max_depth
            ));
        }

        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("sa_{seq}");
        let child_cancel = Arc::new(AtomicBool::new(false));
        let task_preview = truncate_preview(task, 120);
        let max_rounds = req.max_rounds.clamp(1, MAX_SUBAGENT_ROUNDS);
        let timeout_secs = req
            .timeout_secs
            .clamp(MIN_SUBAGENT_TIMEOUT_SECS, MAX_SUBAGENT_TIMEOUT_SECS);

        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| "subagent manager lock poisoned".to_owned())?;
            if st.total_spawned >= self.max_total {
                return Err(format!(
                    "session subagent spawn limit ({}) reached",
                    self.max_total
                ));
            }
            if st.active_count >= self.max_concurrent {
                return Err(format!(
                    "maximum concurrent subagents ({}) already running; call rlm.collect() first",
                    self.max_concurrent
                ));
            }
            st.total_spawned += 1;
            st.active_count += 1;
            st.order.push(id.clone());
            st.entries.insert(
                id.clone(),
                SubagentEntry {
                    id: id.clone(),
                    parent_id: req.parent_id.clone(),
                    depth: req.depth,
                    read_only: req.read_only,
                    task_preview: task_preview.clone(),
                    started_at: Instant::now(),
                    cancel: Arc::clone(&child_cancel),
                    status: SubagentStatus::Running,
                    content: String::new(),
                    rounds: 0,
                    tool_calls: 0,
                    error: None,
                    finished_elapsed_ms: None,
                    handle: None,
                },
            );
        }

        let mode_tag = if req.read_only { "read-only" } else { "rw" };
        env.transport.send_thought_chunk(
            &env.session_id,
            &format!("[subagent {id} started ({mode_tag}, d{}): {task_preview}]\n", req.depth),
        );

        let mgr = Arc::clone(self);
        let child_id = id.clone();
        let child_req = SubagentSpawnRequest {
            task: task.to_owned(),
            system: req.system,
            model: req.model,
            read_only: req.read_only,
            max_rounds,
            timeout_secs,
            depth: req.depth,
            parent_id: req.parent_id,
        };
        let thread_cancel = Arc::clone(&child_cancel);
        let spawn_res = thread::Builder::new()
            .name(format!("m3tis-subagent-{child_id}"))
            .spawn(move || {
                run_subagent_worker(mgr, child_id, env, child_req, thread_cancel);
            });

        match spawn_res {
            Ok(join_handle) => {
                if let Ok(mut st) = self.state.lock() {
                    if let Some(entry) = st.entries.get_mut(&id) {
                        entry.handle = Some(join_handle);
                    }
                }
                Ok(json!({
                    "id": id,
                    "status": "running",
                    "depth": req.depth,
                    "read_only": req.read_only,
                }))
            }
            Err(e) => {
                if let Ok(mut st) = self.state.lock() {
                    st.active_count = st.active_count.saturating_sub(1);
                    if let Some(entry) = st.entries.get_mut(&id) {
                        entry.status = SubagentStatus::Failed;
                        entry.error = Some(format!("failed to spawn thread: {e}"));
                        entry.finished_elapsed_ms = Some(entry.started_at.elapsed().as_millis() as u64);
                    }
                    self.done_cv.notify_all();
                }
                Err(format!("failed to spawn subagent thread: {e}"))
            }
        }
    }

    pub fn collect(
        &self,
        ids: &[String],
        timeout: Duration,
        parent_cancel: Option<&AtomicBool>,
    ) -> Result<Vec<Value>, String> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let deadline = Instant::now() + timeout;
        let mut st = self
            .state
            .lock()
            .map_err(|_| "subagent manager lock poisoned".to_owned())?;

        for id in ids {
            if !st.entries.contains_key(id) {
                return Err(format!("unknown subagent handle '{id}'"));
            }
        }

        loop {
            if parent_cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                for id in ids {
                    cancel_tree_locked(&st, id);
                }
                return Err("subagent collect cancelled".to_owned());
            }

            let all_done = ids.iter().all(|id| {
                st.entries
                    .get(id)
                    .is_some_and(|e| e.status.is_terminal())
            });
            if all_done {
                let mut joins = Vec::new();
                let mut results = Vec::with_capacity(ids.len());
                for id in ids {
                    if let Some(entry) = st.entries.get_mut(id) {
                        if let Some(h) = entry.handle.take() {
                            joins.push(h);
                        }
                        results.push(entry.snapshot().to_json());
                    }
                }
                drop(st);
                for h in joins {
                    let _ = h.join();
                }
                return Ok(results);
            }

            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                // Cancel still-running requested subagents and their descendants on timeout (S8).
                for id in ids {
                    cancel_tree_locked(&st, id);
                }
                return Err(format!(
                    "timed out after {}s waiting for subagents {:?}",
                    timeout.as_secs(),
                    ids
                ));
            };
            let wait_step = rem.min(Duration::from_millis(25));
            let (guard, _) = self
                .done_cv
                .wait_timeout(st, wait_step)
                .map_err(|_| "subagent manager condvar lock poisoned".to_owned())?;
            st = guard;
        }
    }

    pub fn list(&self) -> Result<Vec<Value>, String> {
        let st = self
            .state
            .lock()
            .map_err(|_| "subagent manager lock poisoned".to_owned())?;
        let mut out = Vec::with_capacity(st.order.len());
        for id in &st.order {
            if let Some(entry) = st.entries.get(id) {
                out.push(entry.snapshot().to_json());
            }
        }
        Ok(out)
    }

    pub fn cancel(&self, id: &str) -> Result<Value, String> {
        let st = self
            .state
            .lock()
            .map_err(|_| "subagent manager lock poisoned".to_owned())?;
        let Some(entry) = st.entries.get(id) else {
            return Err(format!("unknown subagent handle '{id}'"));
        };
        cancel_tree_locked(&st, id);
        Ok(json!({
            "id": id,
            "cancel_requested": true,
            "status": entry.status.as_str(),
        }))
    }

    pub fn delete(&self, id: &str) -> Result<Value, String> {
        let join = {
            let mut st = self
                .state
                .lock()
                .map_err(|_| "subagent manager lock poisoned".to_owned())?;
            let Some(entry) = st.entries.get(id) else {
                return Err(format!("unknown subagent handle '{id}'"));
            };
            if !entry.status.is_terminal() {
                return Err(format!(
                    "cannot delete running subagent '{id}'; cancel or collect it first"
                ));
            }
            let removed = st.entries.remove(id);
            st.order.retain(|x| x != id);
            removed.and_then(|mut e| e.handle.take())
        };
        if let Some(h) = join {
            let _ = h.join();
        }
        Ok(json!({ "id": id, "deleted": true }))
    }

    /// Signal every running subagent to cancel and join all worker threads cleanly.
    pub fn cancel_and_join_all(&self) {
        let joins: Vec<thread::JoinHandle<()>> = {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            let mut handles = Vec::new();
            for entry in st.entries.values_mut() {
                if !entry.status.is_terminal() {
                    entry.cancel.store(true, Ordering::Release);
                }
                if let Some(h) = entry.handle.take() {
                    handles.push(h);
                }
            }
            handles
        };
        for h in joins {
            let _ = h.join();
        }
    }
}

/// Cancel `root_id` and every transitive descendant spawned underneath it (S8).
fn cancel_tree_locked(st: &ManagerState, root_id: &str) {
    let mut stack = vec![root_id.to_owned()];
    let mut visited = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        if let Some(entry) = st.entries.get(&cur) {
            if !entry.status.is_terminal() {
                entry.cancel.store(true, Ordering::Release);
            }
        }
        for (cid, entry) in &st.entries {
            if entry.parent_id.as_deref() == Some(cur.as_str()) {
                stack.push(cid.clone());
            }
        }
    }
}

/// Cancel only descendants of `parent_id` (used when a worker exits, S8).
fn cancel_descendants_locked(st: &ManagerState, parent_id: &str) {
    let direct: Vec<String> = st
        .entries
        .iter()
        .filter_map(|(cid, e)| (e.parent_id.as_deref() == Some(parent_id)).then(|| cid.clone()))
        .collect();
    for child in direct {
        cancel_tree_locked(st, &child);
    }
}

/// Child host bridge enabling bounded nested `rlm.spawn` / `rlm.collect` from depth-1 subagents.
struct ChildReplHostBridge {
    mgr: Arc<SubagentManager>,
    env: SubagentRuntimeEnv,
    child_id: String,
    child_depth: usize,
    child_cancel: Arc<AtomicBool>,
}

impl ReplHostBridge for ChildReplHostBridge {
    fn handle(&mut self, op: &str, payload: &Value) -> Result<Value, String> {
        match op {
            "subagent_spawn" => {
                let req = parse_spawn_request_with_harness(
                    payload,
                    &self.env.harness,
                    self.child_depth + 1,
                    Some(self.child_id.clone()),
                )?;
                let mut child_env = self.env.clone();
                child_env.parent_cancel = Arc::clone(&self.child_cancel);
                self.mgr.spawn(child_env, req)
            }
            "subagent_collect" => {
                let ids: Vec<String> = payload
                    .get("ids")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "subagent_collect requires 'ids' array".to_owned())?
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                let timeout_secs = payload
                    .get("timeout_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or(DEFAULT_SUBAGENT_TIMEOUT_SECS)
                    .clamp(1, MAX_SUBAGENT_TIMEOUT_SECS);
                let items = self.mgr.collect(
                    &ids,
                    Duration::from_secs(timeout_secs),
                    Some(&self.child_cancel),
                )?;
                Ok(Value::Array(items))
            }
            "subagent_list" => Ok(Value::Array(self.mgr.list()?)),
            "subagent_cancel" => {
                let id = payload
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "subagent_cancel requires string 'id'".to_owned())?;
                self.mgr.cancel(id)
            }
            "subagent_delete" => {
                let id = payload
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "subagent_delete requires string 'id'".to_owned())?;
                self.mgr.delete(id)
            }
            other => Err(format!(
                "subagent REPL does not support host operation '{other}'"
            )),
        }
    }
}

fn build_subagent_system_prompt(cwd: &PathBuf, read_only: bool, extra_system: Option<&str>) -> String {
    // Standardized base prefix shared across parallel subagents so `m3tis serve` hits the
    // KV prefix cache and lockstep-batches concurrent subagents cleanly.
    let mut base = if read_only {
        format!(
            "You are a focused read-only M3TiS subagent working in {}.\n\
             You may only inspect files with `read_file`. Return a concise, factual answer with exact file paths, line numbers, and findings.",
            cwd.display()
        )
    } else {
        format!(
            "You are a focused M3TiS subagent working in {}.\n\
             Complete the delegated task concisely, verify your work, and report exact paths, commands, and results.",
            cwd.display()
        )
    };
    if let Some(extra) = extra_system.map(str::trim).filter(|s| !s.is_empty()) {
        base.push_str("\n\nAdditional role instructions:\n");
        base.push_str(extra);
    }
    base
}

fn build_subagent_tools(read_only: bool, runtime: RuntimeMode) -> Vec<Value> {
    if read_only {
        tool_definitions(RuntimeMode::Bash)
            .into_iter()
            .filter(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some("read_file")
            })
            .collect()
    } else {
        tool_definitions(runtime)
    }
}

fn run_subagent_worker(
    mgr: Arc<SubagentManager>,
    id: String,
    env: SubagentRuntimeEnv,
    req: SubagentSpawnRequest,
    child_cancel: Arc<AtomicBool>,
) {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(req.timeout_secs);
    let model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&env.default_model)
        .to_owned();

    let child_runtime = if req.read_only {
        RuntimeMode::Bash
    } else if req.depth < mgr.max_depth && env.parent_runtime.has_python() {
        RuntimeMode::Both
    } else {
        RuntimeMode::Bash
    };
    let tools_schema = build_subagent_tools(req.read_only, child_runtime);
    let sys_prompt = build_subagent_system_prompt(&env.cwd, req.read_only, req.system.as_deref());

    let mut messages = vec![
        json!({ "role": "system", "content": sys_prompt }),
        json!({ "role": "user", "content": req.task }),
    ];

    // Dedicated lazy REPL for this subagent so it never contends with the parent's REPL mutex.
    let child_repl = Arc::new(Mutex::new(PythonRepl::new(
        env.cwd.clone(),
        env.mcp_hub.sock_path().to_path_buf(),
        env.mcp_hub.bin_dir().to_path_buf(),
    )));
    let mut loop_guard = ToolLoopGuard::new();

    // Propagate parent cancellation into `child_cancel` on a tiny helper link via periodic check
    // AND dedicated watcher only while this child is alive? Simpler & zero extra threads:
    // check `env.parent_cancel` before every blocking op, AND parent's `collect` / `cancel_and_join_all`
    // immediately sets `child_cancel` directly.
    let is_cancelled = || {
        if env.parent_cancel.load(Ordering::Acquire) {
            child_cancel.store(true, Ordering::Release);
        }
        child_cancel.load(Ordering::Acquire)
    };

    let mut rounds_done = 0usize;
    let mut tool_calls_done = 0usize;
    let mut final_content = String::new();
    let mut final_status = SubagentStatus::Completed;
    let mut final_error: Option<String> = None;

    for round in 0..req.max_rounds {
        if is_cancelled() {
            final_status = SubagentStatus::Cancelled;
            final_error = Some("subagent cancelled".to_owned());
            break;
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            final_status = SubagentStatus::TimedOut;
            final_error = Some(format!("subagent timed out after {}s", req.timeout_secs));
            break;
        };

        rounds_done = round + 1;
        let per_call_timeout = rem.as_secs().max(1).min(env.llm_timeout_secs.max(30));
        let llm_req = ChatRequest {
            base_url: &env.base_url,
            model: &model,
            messages: &messages,
            tools: &tools_schema,
            enable_thinking: env.enable_thinking,
            reasoning_effort: env.reasoning_effort.as_deref(),
            temperature: 0.2,
            max_tokens: env.max_output_tokens.min(env.max_ctx / 2).max(512),
            timeout_secs: per_call_timeout,
            cache_ops: None,
        };

        let resp = match stream_chat_completion(&llm_req, Some(&child_cancel), |_| {}, |_| {}) {
            Ok(r) => r,
            Err(e) => {
                if is_cancelled() {
                    final_status = SubagentStatus::Cancelled;
                    final_error = Some("subagent cancelled".to_owned());
                } else if Instant::now() >= deadline {
                    final_status = SubagentStatus::TimedOut;
                    final_error = Some(format!("subagent timed out after {}s", req.timeout_secs));
                } else {
                    final_status = SubagentStatus::Failed;
                    final_error = Some(format!("LLM request failed: {e}"));
                }
                break;
            }
        };

        if resp.cancelled || is_cancelled() {
            final_status = SubagentStatus::Cancelled;
            final_error = Some("subagent cancelled".to_owned());
            break;
        }

        let mut assistant_msg = json!({
            "role": "assistant",
            "content": resp.content,
        });
        if !resp.reasoning.is_empty() {
            assistant_msg["reasoning_content"] = Value::String(resp.reasoning.clone());
        }
        if !resp.tool_calls.is_empty() {
            let tcs: Vec<Value> = resp
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            assistant_msg["tool_calls"] = Value::Array(tcs);
        }
        messages.push(assistant_msg);

        if resp.tool_calls.is_empty() {
            final_content = truncate_utf8_bytes(&resp.content, MAX_SUBAGENT_CONTENT_BYTES);
            if resp.finish_reason == "length" {
                final_status = SubagentStatus::Failed;
                final_error = Some("subagent hit max_tokens limit (output truncated)".to_owned());
            } else {
                final_status = SubagentStatus::Completed;
            }
            break;
        }

        let exec_ctx = ToolExecCtx {
            session_id: &env.session_id,
            cwd: &env.cwd,
            sock_path: env.mcp_hub.sock_path(),
            bin_dir: env.mcp_hub.bin_dir(),
            spill_dir: env.mcp_hub.spill_dir(),
            runtime: child_runtime,
            transport: &env.transport,
            permissions: &env.permissions,
            repl: &child_repl,
            cancel: &child_cancel,
        };
        let mut child_bridge = ChildReplHostBridge {
            mgr: Arc::clone(&mgr),
            env: env.clone(),
            child_id: id.clone(),
            child_depth: req.depth,
            child_cancel: Arc::clone(&child_cancel),
        };

        for tc in &resp.tool_calls {
            if is_cancelled() {
                final_status = SubagentStatus::Cancelled;
                final_error = Some("subagent cancelled".to_owned());
                break;
            }
            if Instant::now() >= deadline {
                final_status = SubagentStatus::TimedOut;
                final_error = Some(format!("subagent timed out after {}s", req.timeout_secs));
                break;
            }

            tool_calls_done += 1;
            let parsed_args = match serde_json::from_str::<Value>(&tc.arguments) {
                Ok(v) => normalize_tool_args(&tc.name, &v),
                Err(e) => {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": format!("Error: invalid JSON arguments for {}: {e}", tc.name),
                    }));
                    continue;
                }
            };

            let mut tool_output = if req.read_only && tc.name != "read_file" {
                format!(
                    "Error: read_only subagent may only call 'read_file' (attempted '{}').",
                    tc.name
                )
            } else {
                let scoped_call_id = format!("{id}_{}", tc.id);
                let outcome = execute_tool_with_host(
                    &exec_ctx,
                    &scoped_call_id,
                    &tc.name,
                    &parsed_args,
                    Some(&mut child_bridge),
                );
                outcome.model_output
            };

            if let Some(advisory) = loop_guard.record(&tc.name, &parsed_args) {
                tool_output.push_str("\n\n");
                tool_output.push_str(advisory.message());
            }

            messages.push(json!({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_output,
            }));
        }

        if final_status != SubagentStatus::Completed {
            break;
        }
        if round + 1 == req.max_rounds {
            final_status = SubagentStatus::Failed;
            final_error = Some(format!(
                "subagent reached max_rounds ({}) without final answer",
                req.max_rounds
            ));
            final_content = truncate_utf8_bytes(&resp.content, MAX_SUBAGENT_CONTENT_BYTES);
        }
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let status_label = final_status.as_str().to_owned();
    {
        if let Ok(mut st) = mgr.state.lock() {
            // Cancel any surviving grandchildren spawned by this worker before freeing our slot (S8).
            cancel_descendants_locked(&st, &id);
            st.active_count = st.active_count.saturating_sub(1);
            if let Some(entry) = st.entries.get_mut(&id) {
                entry.status = final_status;
                entry.content = final_content;
                entry.rounds = rounds_done;
                entry.tool_calls = tool_calls_done;
                entry.error = final_error;
                entry.finished_elapsed_ms = Some(elapsed_ms);
            }
            mgr.done_cv.notify_all();
        }
    }

    env.transport.send_thought_chunk(
        &env.session_id,
        &format!(
            "[subagent {id} {status_label}: {rounds_done} round(s), {tool_calls_done} tool call(s), {elapsed_ms}ms]\n"
        ),
    );
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let single_line: String = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if single_line.chars().count() <= max_chars {
        single_line
    } else {
        let mut out: String = single_line
            .chars()
            .take(max_chars.saturating_sub(3))
            .collect();
        out.push_str("...");
        out
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let suffix = "\n...[subagent output truncated]";
    let budget = max_bytes.saturating_sub(suffix.len());
    let mut end = budget.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{suffix}", &s[..end])
}
