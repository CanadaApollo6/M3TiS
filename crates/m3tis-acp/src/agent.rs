//! ACP v1 agent dispatcher, per-session state, static prompt builder, and agent loop.

use crate::acp::{AcpTransport, IncomingRpc};
use crate::daemon::{EngineManager, EngineSelection, HealthInfo};
use crate::harness::{
    ContinualHarness, SlashCommand, build_refine_prompt, format_harness_status_text,
    parse_slash_command,
};
use crate::llm::{AkvRequestCacheOps, ChatRequest, LlmResponse, stream_chat_completion};
use crate::loop_guard::ToolLoopGuard;
use crate::mcp_hub::{McpHub, McpServerSpec, PermissionState};
use crate::repl::{PythonRepl, ReplHostBridge, ReplVarInfo};
use crate::subagent::{
    DEFAULT_SUBAGENT_TIMEOUT_SECS, MAX_SUBAGENT_TIMEOUT_SECS, SubagentManager, SubagentRuntimeEnv,
    parse_spawn_request_with_harness,
};
use crate::tools::{
    ToolExecCtx, ToolImageAttachment, create_exclusive_spill_with_ext, describe_tool_call,
    execute_tool_with_host, load_image_attachment, normalize_tool_args, tool_definitions,
};
use crate::{AcpConfig, CatalogModelInfo, PermissionMode, RuntimeMode};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::error::Error;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const PROTOCOL_VERSION: u16 = 1;
const MAX_TOOL_ROUNDS: usize = 48;
/// Retain the latest 12 `role: "tool"` outputs verbatim on pure-attention models; older tool
/// outputs are dropped statelessly via AKV `cache_ops` without mutating `SessionState::messages`.
const AKV_KEEP_RECENT_TOOL_OUTPUTS: usize = 12;
/// Under high context pressure (>=80% of `max_ctx`), tighten the pure-attention AKV tool window
/// while still preserving the 4 most recent tool outputs and all non-tool turns, and trigger
/// prefix-reusing LLM summary compaction on hybrid/multimodal sessions.
const AKV_PRESSURE_KEEP_TOOL_OUTPUTS: usize = 4;
const CONTEXT_PRESSURE_PCT: usize = 80;
const SUMMARY_COMPACT_KEEP_TAIL: usize = 6;
const SUMMARY_COMPACT_FAILURE_COOLDOWN_ROUNDS: usize = 6;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThoughtLevel {
    On,
    Off,
    Low,
    Medium,
    High,
    Max,
}

impl ThoughtLevel {
    fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on" | "auto" | "true" => Some(Self::On),
            "off" | "none" | "false" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "max" | "xhigh" => Some(Self::Max),
            _ => None,
        }
    }

    fn to_llm_flags(self) -> (bool, Option<&'static str>) {
        match self {
            Self::On => (true, None),
            Self::Off => (false, None),
            Self::Low => (true, Some("low")),
            Self::Medium => (true, Some("medium")),
            Self::High => (true, Some("high")),
            Self::Max => (true, Some("max")),
        }
    }
}

struct SessionState {
    id: String,
    cwd: PathBuf,
    model_id: String,
    thought_level: ThoughtLevel,
    runtime: RuntimeMode,
    preset: String,
    ark_gdn: String,
    permissions: Arc<Mutex<PermissionState>>,
    mcp_hub: Arc<McpHub>,
    repl: Arc<Mutex<PythonRepl>>,
    harness: Arc<Mutex<ContinualHarness>>,
    last_emitted_harness_hash: u64,
    subagents: Arc<SubagentManager>,
    messages: Vec<Value>,
    akv_dropped_indices: Vec<usize>,
    /// True once AKV has statelessly dropped earlier tool outputs in this session, so
    /// `last_prompt_tokens` understates raw `messages` size until fallback compaction runs.
    akv_ever_dropped: bool,
    system_prompt_runtime: RuntimeMode,
    active_prompt: Arc<AtomicBool>,
    current_cancel: Arc<AtomicBool>,
    last_prompt_tokens: usize,
    last_max_ctx: usize,
    /// Rounds to wait before retrying LLM summary compaction after a failure/truncation or recent compaction.
    compaction_cooldown_rounds: usize,
}

impl SessionState {
    /// Ensure `messages[0]` holds the static system prompt.
    /// Once the first user turn has been recorded (`messages.len() > 1`), `messages[0]` is kept
    /// strictly immutable so mid-session runtime switches never invalidate the KV prefix cache.
    fn ensure_system_prompt(&mut self) {
        if self.messages.is_empty() {
            let prompt = build_static_system_prompt(
                &self.cwd,
                self.runtime,
                self.mcp_hub.server_names(),
                self.mcp_hub.tool_count(),
            );
            self.messages.push(json!({
                "role": "system",
                "content": prompt,
            }));
            self.system_prompt_runtime = self.runtime;
        } else if self.messages.len() == 1 && self.system_prompt_runtime != self.runtime {
            // No conversation turns have been sent yet; safe to update the initial system prompt.
            let prompt = build_static_system_prompt(
                &self.cwd,
                self.runtime,
                self.mcp_hub.server_names(),
                self.mcp_hub.tool_count(),
            );
            self.messages[0] = json!({
                "role": "system",
                "content": prompt,
            });
            self.system_prompt_runtime = self.runtime;
        }
    }

    /// Consume a pending mid-session runtime change as an append-only notice instead of mutating
    /// `messages[0]`, preserving the live KV prefix cache across runtime switches.
    fn take_runtime_switch_notice(&mut self) -> Option<String> {
        if self.messages.len() > 1 && self.system_prompt_runtime != self.runtime {
            self.system_prompt_runtime = self.runtime;
            Some(build_runtime_switch_notice(
                self.runtime,
                self.mcp_hub.tool_count(),
            ))
        } else {
            None
        }
    }

    fn config_options_json(
        &self,
        catalog: &[CatalogModelInfo],
        live_health: Option<&HealthInfo>,
    ) -> Value {
        let model_opts = build_model_options(catalog, live_health, &self.model_id);
        let mode_str = self
            .permissions
            .lock()
            .map(|g| g.mode.as_str())
            .unwrap_or("code");

        json!([
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": self.model_id,
                "options": model_opts,
            },
            {
                "id": "mode",
                "name": "Mode",
                "category": "mode",
                "type": "select",
                "currentValue": mode_str,
                "options": [
                    { "value": "code", "name": "Code (Auto workspace; ask MCP)" },
                    { "value": "ask", "name": "Ask (Confirm edits, shell, MCP)" },
                    { "value": "yolo", "name": "Auto-Approve All" }
                ]
            },
            {
                "id": "thought_level",
                "name": "Thinking",
                "category": "thought_level",
                "type": "select",
                "currentValue": self.thought_level.as_str(),
                "options": [
                    { "value": "on", "name": "On (Default)" },
                    { "value": "off", "name": "Off" },
                    { "value": "low", "name": "Low" },
                    { "value": "medium", "name": "Medium" },
                    { "value": "high", "name": "High" },
                    { "value": "max", "name": "Max" }
                ]
            },
            {
                "id": "runtime",
                "name": "Code Runtime",
                "category": "other",
                "type": "select",
                "currentValue": self.runtime.as_str(),
                "options": [
                    { "value": "bash", "name": "Bash + m3tis-tool" },
                    { "value": "python", "name": "Persistent Python/IPython REPL" },
                    { "value": "both", "name": "Both Bash + Python REPL" }
                ]
            },
            {
                "id": "preset",
                "name": "M3TiS Preset",
                "category": "speed",
                "type": "select",
                "currentValue": self.preset,
                "options": [
                    { "value": "auto", "name": "Auto (Model default)" },
                    { "value": "exact", "name": "Exact" },
                    { "value": "balanced", "name": "Balanced" },
                    { "value": "turbo", "name": "Turbo" },
                    { "value": "ludicrous", "name": "Ludicrous" },
                    { "value": "warp", "name": "Warp" }
                ]
            },
            {
                "id": "ark_gdn",
                "name": "Ark-GDN Context",
                "category": "model_config",
                "type": "select",
                "currentValue": self.ark_gdn,
                "options": [
                    { "value": "auto", "name": "Auto (Use adapter if present)" },
                    { "value": "off", "name": "Off (Dense KV)" }
                ]
            }
        ])
    }

    fn modes_json(&self) -> Value {
        let mode_str = self
            .permissions
            .lock()
            .map(|g| g.mode.as_str())
            .unwrap_or("code");
        json!({
            "currentModeId": mode_str,
            "availableModes": [
                { "id": "code", "name": "Code" },
                { "id": "ask", "name": "Ask" },
                { "id": "yolo", "name": "Auto-Approve" }
            ]
        })
    }

    fn legacy_models_json(
        &self,
        catalog: &[CatalogModelInfo],
        live_health: Option<&HealthInfo>,
    ) -> Value {
        let opts = build_model_options(catalog, live_health, &self.model_id);
        let available: Vec<Value> = opts
            .iter()
            .filter_map(|o| {
                Some(json!({
                    "modelId": o.get("value")?.as_str()?,
                    "name": o.get("name")?.as_str()?,
                }))
            })
            .collect();
        json!({
            "currentModelId": self.model_id,
            "availableModels": available,
        })
    }
}

/// Run the ACP agent on process `stdin` / `stdout`.
pub fn run_stdio_agent(cfg: AcpConfig) -> Result<(), Box<dyn Error>> {
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();
    run_agent_on_streams(cfg, stdin, stdout)
}

/// Run the ACP agent on arbitrary reader/writer streams (used by both stdio and tests).
pub fn run_agent_on_streams<R, W>(
    cfg: AcpConfig,
    reader: R,
    writer: W,
) -> Result<(), Box<dyn Error>>
where
    R: BufRead + Send + 'static,
    W: Write + Send + 'static,
{
    let engine = Arc::new(
        EngineManager::new(
            cfg.server_url.clone(),
            cfg.m3tis_bin.clone(),
            cfg.catalog.clone(),
            cfg.preflight_target.clone(),
            cfg.ark_gdn_dir.clone(),
            cfg.extra_serve_args.clone(),
            cfg.no_spawn,
            cfg.stop_on_exit,
            cfg.state_dir.clone(),
        )
        .map_err(|e| -> Box<dyn Error> { e.into() })?,
    );
    let (transport, incoming_rx, reader_handle) = AcpTransport::spawn(reader, writer);
    let sessions: Arc<Mutex<HashMap<String, Arc<Mutex<SessionState>>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let mut workers: Vec<thread::JoinHandle<()>> = Vec::new();

    for msg in incoming_rx {
        if transport.is_closed() {
            break;
        }
        handle_incoming(msg, &cfg, &engine, &transport, &sessions, &mut workers);
    }

    // Wait for any in-flight setup/prompt workers to finish cleanly after stdin EOF.
    for h in workers {
        let _ = h.join();
    }
    let _ = reader_handle.join();
    Ok(())
}

fn handle_incoming(
    msg: IncomingRpc,
    cfg: &AcpConfig,
    engine: &Arc<EngineManager>,
    transport: &AcpTransport,
    sessions: &Arc<Mutex<HashMap<String, Arc<Mutex<SessionState>>>>>,
    workers: &mut Vec<thread::JoinHandle<()>>,
) {
    workers.retain(|h| !h.is_finished());

    match msg.method.as_str() {
        "initialize" => {
            if let Some(id) = msg.id {
                let client_ver = msg
                    .params
                    .get("protocolVersion")
                    .and_then(Value::as_u64)
                    .map(|v| v.min(PROTOCOL_VERSION as u64) as u16)
                    .unwrap_or(PROTOCOL_VERSION);
                let _ = transport.send_response(
                    id,
                    json!({
                        "protocolVersion": client_ver.max(1),
                        "agentCapabilities": {
                            "loadSession": false,
                            "promptCapabilities": {
                                "image": true,
                                "audio": false,
                                "embeddedContext": true
                            },
                            "mcpCapabilities": {
                                "http": true,
                                "sse": false
                            },
                            "sessionCapabilities": {}
                        },
                        "authMethods": [],
                        "agentInfo": {
                            "name": "m3tis",
                            "title": "M3TiS Local Harness",
                            "version": env!("CARGO_PKG_VERSION"),
                        }
                    }),
                );
            }
        }
        "authenticate" => {
            if let Some(id) = msg.id {
                let _ = transport.send_response(id, json!({}));
            }
        }
        "session/new" => {
            let Some(id) = msg.id else {
                return;
            };
            if transport.is_closed() {
                return;
            }
            let cwd_str = msg
                .params
                .get("cwd")
                .and_then(Value::as_str)
                .unwrap_or(".");
            let cwd = PathBuf::from(cwd_str);
            if !cwd.is_dir() {
                let _ = transport.send_error(
                    id,
                    -32602,
                    format!("cwd does not exist or is not a directory: {}", cwd.display()),
                );
                return;
            }
            let mcp_specs = McpServerSpec::parse_list(msg.params.get("mcpServers"));

            // Run session creation + MCP discovery off the ACP dispatch thread so a slow MCP
            // server NEVER blocks unrelated ACP sessions (S17).
            let w_cfg = cfg.clone();
            let w_engine = Arc::clone(engine);
            let w_transport = transport.clone();
            let w_sessions = Arc::clone(sessions);
            let handle = thread::Builder::new()
                .name("m3tis-session-new".to_owned())
                .spawn(move || {
                    if w_transport.is_closed() {
                        return;
                    }
                    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
                    let session_id = format!("m3tis_sess_{}_{seq}", std::process::id());
                    let cancel = Arc::new(AtomicBool::new(false));
                    if !w_transport.register_cancel(&session_id, Arc::clone(&cancel)) {
                        return;
                    }
                    let permissions =
                        Arc::new(Mutex::new(PermissionState::new(w_cfg.default_mode)));

                    let mcp_hub = match McpHub::start(
                        session_id.clone(),
                        &cwd,
                        &w_cfg.m3tis_bin,
                        &mcp_specs,
                        w_transport.clone(),
                        Arc::clone(&permissions),
                        Arc::clone(&cancel),
                    ) {
                        Ok(h) => Arc::new(h),
                        Err(e) => {
                            w_transport.unregister_cancel(&session_id);
                            let _ = w_transport.send_error(
                                id,
                                -32000,
                                format!("failed to start MCP hub: {e}"),
                            );
                            return;
                        }
                    };
                    if w_transport.is_closed() {
                        w_transport.unregister_cancel(&session_id);
                        return;
                    }

                    let live_health = w_engine.probe_health();
                    let initial_model = pick_initial_model(&w_cfg, live_health.as_ref());
                    let initial_thinking = w_cfg
                        .catalog
                        .iter()
                        .find(|c| c.id.eq_ignore_ascii_case(&initial_model))
                        .map(|c| c.default_thinking)
                        .unwrap_or(true);
                    let repl = Arc::new(Mutex::new(PythonRepl::new(
                        cwd.clone(),
                        mcp_hub.sock_path().to_path_buf(),
                        mcp_hub.bin_dir().to_path_buf(),
                    )));
                    let harness = match ContinualHarness::open(&w_cfg.state_dir, &cwd) {
                        Ok(h) => Arc::new(Mutex::new(h)),
                        Err(e) => {
                            w_transport.unregister_cancel(&session_id);
                            let _ = w_transport.send_error(
                                id,
                                -32000,
                                format!("failed to open continual harness: {e}"),
                            );
                            return;
                        }
                    };
                    let subagents = SubagentManager::new();

                    let mut st = SessionState {
                        id: session_id.clone(),
                        cwd,
                        model_id: initial_model,
                        thought_level: if initial_thinking {
                            ThoughtLevel::On
                        } else {
                            ThoughtLevel::Off
                        },
                        runtime: w_cfg.default_runtime,
                        preset: w_cfg
                            .default_preset
                            .clone()
                            .unwrap_or_else(|| "auto".to_owned()),
                        ark_gdn: "auto".to_owned(),
                        permissions,
                        mcp_hub,
                        repl,
                        harness,
                        last_emitted_harness_hash: 0,
                        subagents,
                        messages: Vec::new(),
                        akv_dropped_indices: Vec::new(),
                        akv_ever_dropped: false,
                        system_prompt_runtime: w_cfg.default_runtime,
                        active_prompt: Arc::new(AtomicBool::new(false)),
                        current_cancel: cancel,
                        last_prompt_tokens: 0,
                        last_max_ctx: live_health.as_ref().map_or(65_536, |h| h.max_ctx),
                        compaction_cooldown_rounds: 0,
                    };
                    st.ensure_system_prompt();

                    let config_options =
                        st.config_options_json(&w_cfg.catalog, live_health.as_ref());
                    let modes = st.modes_json();
                    let models = st.legacy_models_json(&w_cfg.catalog, live_health.as_ref());

                    if let Ok(mut map) = w_sessions.lock() {
                        map.insert(session_id.clone(), Arc::new(Mutex::new(st)));
                    }

                    let _ = w_transport.send_response(
                        id,
                        json!({
                            "sessionId": session_id,
                            "modes": modes,
                            "models": models,
                            "configOptions": config_options,
                        }),
                    );
                    w_transport.send_available_commands_update(
                        &session_id,
                        json!([
                            {
                                "name": "harness",
                                "description": "Inspect, list, clear, or roll back the continual harness",
                                "input": { "hint": "[status|memories|prompts|skills|blueprints|snapshots|rollback [vN]|clear]" }
                            },
                            {
                                "name": "goal",
                                "description": "Show, set, or clear the active session goal",
                                "input": { "hint": "[clear|<goal text>]" }
                            },
                            {
                                "name": "compact",
                                "description": "Fold conversation history while preserving live Python REPL state",
                                "input": { "hint": "[focus instructions]" }
                            },
                            {
                                "name": "refine",
                                "description": "Review this session and update continual harness memories, skills, or blueprints",
                                "input": { "hint": "[focus]" }
                            }
                        ]),
                    );
                })
                .expect("spawn session/new worker");
            workers.push(handle);
        }
        "session/set_config_option" => {
            let Some(id) = msg.id else {
                return;
            };
            let Some(sid) = msg.params.get("sessionId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing sessionId");
                return;
            };
            let Some(config_id) = msg.params.get("configId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing configId");
                return;
            };
            let Some(val_str) = msg.params.get("value").and_then(|v| match v {
                Value::String(s) => Some(s.clone()),
                Value::Bool(b) => Some(if *b { "on".to_owned() } else { "off".to_owned() }),
                _ => None,
            }) else {
                let _ = transport.send_error(id, -32602, "missing or invalid value");
                return;
            };
            let sess = sessions.lock().ok().and_then(|m| m.get(sid).cloned());
            let Some(sess) = sess else {
                let _ = transport.send_error(id, -32602, format!("unknown sessionId '{sid}'"));
                return;
            };
            let Ok(mut st) = sess.lock() else {
                let _ = transport.send_error(id, -32000, "session lock poisoned");
                return;
            };

            if let Err(e) = apply_config_change(&mut st, config_id, &val_str) {
                let _ = transport.send_error(id, -32602, e);
                return;
            }
            let live_health = engine.probe_health();
            let config_options = st.config_options_json(&cfg.catalog, live_health.as_ref());
            if config_id == "mode" {
                let mode_str = st
                    .permissions
                    .lock()
                    .map(|g| g.mode.as_str())
                    .unwrap_or("code");
                transport.send_current_mode_update(sid, mode_str);
            }
            transport.send_config_options_update(sid, config_options.clone());
            let _ = transport.send_response(id, json!({ "configOptions": config_options }));
        }
        "session/set_model" => {
            let Some(id) = msg.id else {
                return;
            };
            let Some(sid) = msg.params.get("sessionId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing sessionId");
                return;
            };
            let Some(model_id) = msg.params.get("modelId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing modelId");
                return;
            };
            let sess = sessions.lock().ok().and_then(|m| m.get(sid).cloned());
            let Some(sess) = sess else {
                let _ = transport.send_error(id, -32602, format!("unknown sessionId '{sid}'"));
                return;
            };
            let Ok(mut st) = sess.lock() else {
                let _ = transport.send_error(id, -32000, "session lock poisoned");
                return;
            };
            if let Err(e) = apply_config_change(&mut st, "model", model_id) {
                let _ = transport.send_error(id, -32602, e);
                return;
            }
            let live_health = engine.probe_health();
            let config_options = st.config_options_json(&cfg.catalog, live_health.as_ref());
            transport.send_config_options_update(sid, config_options);
            let _ = transport.send_response(id, json!({}));
        }
        "session/set_mode" => {
            let Some(id) = msg.id else {
                return;
            };
            let Some(sid) = msg.params.get("sessionId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing sessionId");
                return;
            };
            let Some(mode_id) = msg.params.get("modeId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing modeId");
                return;
            };
            let sess = sessions.lock().ok().and_then(|m| m.get(sid).cloned());
            let Some(sess) = sess else {
                let _ = transport.send_error(id, -32602, format!("unknown sessionId '{sid}'"));
                return;
            };
            let Ok(mut st) = sess.lock() else {
                let _ = transport.send_error(id, -32000, "session lock poisoned");
                return;
            };
            if let Err(e) = apply_config_change(&mut st, "mode", mode_id) {
                let _ = transport.send_error(id, -32602, e);
                return;
            }
            let live_health = engine.probe_health();
            let config_options = st.config_options_json(&cfg.catalog, live_health.as_ref());
            let mode_str = st
                .permissions
                .lock()
                .map(|g| g.mode.as_str())
                .unwrap_or("code");
            transport.send_current_mode_update(sid, mode_str);
            transport.send_config_options_update(sid, config_options);
            let _ = transport.send_response(id, json!({}));
        }
        "session/cancel" => {
            if let Some(sid) = msg.params.get("sessionId").and_then(Value::as_str) {
                if let Some(sess) = sessions.lock().ok().and_then(|m| m.get(sid).cloned()) {
                    if let Ok(st) = sess.lock() {
                        st.current_cancel.store(true, Ordering::Release);
                    }
                }
            }
            if let Some(id) = msg.id {
                let _ = transport.send_response(id, json!({}));
            }
        }
        "session/prompt" => {
            let Some(id) = msg.id else {
                return;
            };
            // Refuse to admit queued prompts after client EOF (S12).
            if transport.is_closed() {
                return;
            }
            let Some(sid) = msg.params.get("sessionId").and_then(Value::as_str) else {
                let _ = transport.send_error(id, -32602, "missing sessionId");
                return;
            };
            let prompt_blocks = msg
                .params
                .get("prompt")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();

            let sess = sessions.lock().ok().and_then(|m| m.get(sid).cloned());
            let Some(sess) = sess else {
                let _ = transport.send_error(id, -32602, format!("unknown sessionId '{sid}'"));
                return;
            };

            // Allocate a fresh per-turn cancel flag and register it atomically against EOF (S12).
            let turn_cancel = Arc::new(AtomicBool::new(false));
            if !transport.register_cancel(sid, Arc::clone(&turn_cancel)) {
                return;
            }

            let active_flag = {
                let Ok(mut st) = sess.lock() else {
                    let _ = transport.send_error(id, -32000, "session lock poisoned");
                    return;
                };
                if st
                    .active_prompt
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    // Restore the active turn's cancel flag in the transport registry.
                    let _ = transport.register_cancel(sid, Arc::clone(&st.current_cancel));
                    let _ = transport.send_error(
                        id,
                        -32002,
                        "session already has an active prompt in progress",
                    );
                    return;
                }
                st.current_cancel = Arc::clone(&turn_cancel);
                st.mcp_hub.set_turn_cancel(Arc::clone(&turn_cancel));
                Arc::clone(&st.active_prompt)
            };

            let w_engine = Arc::clone(engine);
            let w_transport = transport.clone();
            let w_cfg = cfg.clone();
            let handle = thread::Builder::new()
                .name(format!("m3tis-prompt-{sid}"))
                .spawn(move || {
                    let res = run_prompt_turn(
                        &sess,
                        &prompt_blocks,
                        &turn_cancel,
                        &w_cfg,
                        &w_engine,
                        &w_transport,
                    );
                    active_flag.store(false, Ordering::Release);
                    if w_transport.is_closed() {
                        return;
                    }
                    match res {
                        Ok(stop_reason) => {
                            let _ = w_transport.send_response(
                                id,
                                json!({ "stopReason": stop_reason }),
                            );
                        }
                        Err(e) => {
                            let _ = w_transport.send_error(id, -32000, e);
                        }
                    }
                })
                .expect("spawn prompt worker");
            workers.push(handle);
        }
        other => {
            if let Some(id) = msg.id {
                let _ = transport.send_error(id, -32601, format!("method not found: {other}"));
            }
        }
    }
}

fn apply_config_change(st: &mut SessionState, config_id: &str, value: &str) -> Result<(), String> {
    match config_id {
        "model" => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err("model value cannot be empty".to_owned());
            }
            st.model_id = trimmed.to_owned();
            Ok(())
        }
        "mode" => {
            let mode = PermissionMode::parse(value)
                .ok_or_else(|| format!("invalid mode '{value}' (expected code|ask|yolo)"))?;
            if let Ok(mut g) = st.permissions.lock() {
                g.mode = mode;
            }
            Ok(())
        }
        "thought_level" => {
            let tl = ThoughtLevel::parse(value).ok_or_else(|| {
                format!("invalid thought_level '{value}' (expected on|off|low|medium|high|max)")
            })?;
            st.thought_level = tl;
            Ok(())
        }
        "runtime" => {
            let rt = RuntimeMode::parse(value)
                .ok_or_else(|| format!("invalid runtime '{value}' (expected bash|python|both)"))?;
            st.runtime = rt;
            // Before the first user turn, update messages[0] directly; once turns exist, keep
            // messages[0] immutable and emit an append-only notice on the next prompt/round.
            if st.messages.len() <= 1 {
                st.ensure_system_prompt();
            }
            Ok(())
        }
        "preset" => {
            let low = value.trim().to_ascii_lowercase();
            if !matches!(
                low.as_str(),
                "auto" | "exact" | "balanced" | "turbo" | "ludicrous" | "warp"
            ) {
                return Err(format!("invalid preset '{value}'"));
            }
            st.preset = low;
            Ok(())
        }
        "ark_gdn" => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err("ark_gdn value cannot be empty".to_owned());
            }
            st.ark_gdn = trimmed.to_owned();
            Ok(())
        }
        other => Err(format!("unknown configId '{other}'")),
    }
}

fn run_prompt_turn(
    sess_arc: &Arc<Mutex<SessionState>>,
    prompt_blocks: &[Value],
    cancel: &Arc<AtomicBool>,
    cfg: &AcpConfig,
    engine: &Arc<EngineManager>,
    transport: &AcpTransport,
) -> Result<&'static str, String> {
    if cancel.load(Ordering::Acquire) || transport.is_closed() {
        return Ok("cancelled");
    }

    let (session_id, sel, cwd, mcp_hub, permissions, repl, harness, subagents) = {
        let st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
        (
            st.id.clone(),
            EngineSelection {
                model_id: st.model_id.clone(),
                preset: st.preset.clone(),
                ark_gdn: st.ark_gdn.clone(),
            },
            st.cwd.clone(),
            Arc::clone(&st.mcp_hub),
            Arc::clone(&st.permissions),
            Arc::clone(&st.repl),
            Arc::clone(&st.harness),
            Arc::clone(&st.subagents),
        )
    };

    // Guarantee any subagents spawned during this turn are cancelled and joined before returning.
    struct SubagentTurnGuard(Arc<SubagentManager>);
    impl Drop for SubagentTurnGuard {
        fn drop(&mut self) {
            self.0.cancel_and_join_all();
        }
    }
    let _subagent_guard = SubagentTurnGuard(Arc::clone(&subagents));

    // 0. Intercept local slash commands (`/harness`, `/goal`, `/compact`, `/refine`).
    let mut refine_prompt_override: Option<String> = None;
    if let Some(cmd) = parse_slash_command(prompt_blocks) {
        match cmd {
            SlashCommand::HarnessStatus => {
                let text = harness
                    .lock()
                    .map_err(|_| "harness lock poisoned".to_owned())
                    .and_then(|mut h| {
                        h.reload()?;
                        Ok(format_harness_status_text(&h, None))
                    })?;
                transport.send_message_chunk(&session_id, &text);
                return Ok("end_turn");
            }
            SlashCommand::HarnessList { section } => {
                let text = harness
                    .lock()
                    .map_err(|_| "harness lock poisoned".to_owned())
                    .and_then(|mut h| {
                        h.reload()?;
                        Ok(format_harness_status_text(&h, Some(&section)))
                    })?;
                transport.send_message_chunk(&session_id, &text);
                return Ok("end_turn");
            }
            SlashCommand::HarnessRollback { version } => {
                let msg = {
                    let mut h = harness
                        .lock()
                        .map_err(|_| "harness lock poisoned".to_owned())?;
                    match h.rollback(version) {
                        Ok(new_v) => format!("Rolled back continual harness to new version v{new_v}."),
                        Err(e) => format!("Harness rollback failed: {e}"),
                    }
                };
                transport.send_message_chunk(&session_id, &msg);
                return Ok("end_turn");
            }
            SlashCommand::HarnessClear => {
                let msg = {
                    let mut h = harness
                        .lock()
                        .map_err(|_| "harness lock poisoned".to_owned())?;
                    match h.clear_all() {
                        Ok(v) => format!("Cleared continual harness (saved snapshot; now v{v})."),
                        Err(e) => format!("Failed to clear harness: {e}"),
                    }
                };
                transport.send_message_chunk(&session_id, &msg);
                return Ok("end_turn");
            }
            SlashCommand::GoalShow => {
                let msg = harness
                    .lock()
                    .map_err(|_| "harness lock poisoned".to_owned())
                    .and_then(|mut h| {
                        h.reload()?;
                        Ok(match h.state().goal.as_deref() {
                            Some(g) => format!("Current goal (harness v{}): {g}", h.version()),
                            None => "No active goal set. Use `/goal <text>` to set one.".to_owned(),
                        })
                    })?;
                transport.send_message_chunk(&session_id, &msg);
                return Ok("end_turn");
            }
            SlashCommand::GoalClear => {
                let msg = {
                    let mut h = harness
                        .lock()
                        .map_err(|_| "harness lock poisoned".to_owned())?;
                    match h.set_goal(None) {
                        Ok(v) => format!("Cleared active goal (harness v{v})."),
                        Err(e) => format!("Failed to clear goal: {e}"),
                    }
                };
                transport.send_message_chunk(&session_id, &msg);
                return Ok("end_turn");
            }
            SlashCommand::GoalSet(goal_text) => {
                let msg = {
                    let mut h = harness
                        .lock()
                        .map_err(|_| "harness lock poisoned".to_owned())?;
                    match h.set_goal(Some(goal_text.clone())) {
                        Ok(v) => format!("Updated goal (harness v{v}): {goal_text}"),
                        Err(e) => format!("Failed to set goal: {e}"),
                    }
                };
                transport.send_message_chunk(&session_id, &msg);
                return Ok("end_turn");
            }
            SlashCommand::Compact { focus } => {
                let (pre_messages, c_thought, c_max_ctx) = {
                    let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
                    st.ensure_system_prompt();
                    (st.messages.clone(), st.thought_level, st.last_max_ctx)
                };
                if pre_messages.len() < 3 {
                    transport.send_message_chunk(&session_id, "Nothing to compact yet.");
                    return Ok("end_turn");
                }
                let ready = match engine.ensure_ready(&sel, Some(cancel), &|status| {
                    transport.send_thought_chunk(&session_id, &format!("{status}\n"));
                }) {
                    Ok(r) => r,
                    Err(e) => {
                        if cancel.load(Ordering::Acquire) || transport.is_closed() {
                            return Ok("cancelled");
                        }
                        return Err(format!("M3TiS engine error: {e}"));
                    }
                };
                let session_tools_schema = tool_definitions(RuntimeMode::Both);
                let live_vars = query_live_repl_vars(&repl);
                let (c_thinking, c_effort) = c_thought.to_llm_flags();
                let pre_len = pre_messages.len();
                match run_prefix_reusing_summary_compaction(
                    &ready.base_url,
                    &ready.health.model,
                    &pre_messages,
                    &session_tools_schema,
                    c_thinking,
                    c_effort,
                    c_max_ctx.max(ready.health.max_ctx),
                    cfg.llm_timeout_secs,
                    mcp_hub.spill_dir(),
                    cancel,
                    focus.as_deref(),
                ) {
                    CompactionOutcome::Cancelled => return Ok("cancelled"),
                    CompactionOutcome::Compacted {
                        summary,
                        transcript_path,
                    } => {
                        let (harness_digest, harness_hash) = reload_harness_digest(&harness);
                        let new_len = {
                            let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
                            st.messages = rebuild_slash_compacted_messages(
                                &st.messages,
                                &summary,
                                Some(&transcript_path),
                                &live_vars,
                                harness_digest.as_deref(),
                            );
                            st.last_prompt_tokens = 0;
                            st.akv_dropped_indices.clear();
                            st.akv_ever_dropped = false;
                            st.compaction_cooldown_rounds = 2;
                            st.last_emitted_harness_hash = harness_hash;
                            st.messages.len()
                        };
                        let vars_note = if live_vars.is_empty() {
                            String::new()
                        } else {
                            format!("; {} live Python variable(s) preserved", live_vars.len())
                        };
                        transport.send_message_chunk(
                            &session_id,
                            &format!(
                                "Compacted conversation ({pre_len} -> {new_len} messages{vars_note}). Archived transcript: {}",
                                transcript_path.display()
                            ),
                        );
                        return Ok("end_turn");
                    }
                    CompactionOutcome::Fallback => {
                        transport.send_message_chunk(
                            &session_id,
                            "Compaction summary failed; conversation history left unchanged.",
                        );
                        return Ok("end_turn");
                    }
                }
            }
            SlashCommand::Refine { focus } => {
                let has_python = sess_arc
                    .lock()
                    .map(|st| st.runtime.has_python())
                    .unwrap_or(false);
                if !has_python {
                    transport.send_message_chunk(
                        &session_id,
                        "Switch runtime to `python` or `both` to run `/refine` via `rlm.harness.*`.",
                    );
                    return Ok("end_turn");
                }
                let (digest, _) = reload_harness_digest(&harness);
                refine_prompt_override = Some(build_refine_prompt(focus.as_deref(), digest.as_deref()));
            }
        }
    }

    // 1. Ensure m3tis serve is ready and hold a shared EngineLease for this prompt turn (S5).
    let ready = match engine.ensure_ready(&sel, Some(cancel), &|status| {
        transport.send_thought_chunk(&session_id, &format!("{status}\n"));
    }) {
        Ok(r) => r,
        Err(e) => {
            if cancel.load(Ordering::Acquire) || transport.is_closed() {
                return Ok("cancelled");
            }
            return Err(format!("M3TiS engine error: {e}"));
        }
    };

    // 2. Append the user's ACP content blocks as an OpenAI user message (including blob resources, S22).
    let (mut user_msg, resource_warnings) = if let Some(refine_text) = refine_prompt_override {
        (json!({ "role": "user", "content": refine_text }), Vec::new())
    } else {
        build_user_message(prompt_blocks, ready.health.vision)
    };
    for warn in resource_warnings {
        transport.send_thought_chunk(&session_id, &format!("[context note] {warn}\n"));
    }
    let stripped_for_non_vision = {
        let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
        st.last_max_ctx = ready.health.max_ctx;
        st.ensure_system_prompt();
        if let Some(notice) = st.take_runtime_switch_notice() {
            prepend_notice_to_user_msg(&mut user_msg, &notice);
        }
        let (harness_digest, cur_hash) = reload_harness_digest(&harness);
        if cur_hash != st.last_emitted_harness_hash {
            if let Some(digest) = harness_digest {
                prepend_notice_to_user_msg(&mut user_msg, &digest);
            } else if st.last_emitted_harness_hash != 0 {
                prepend_notice_to_user_msg(&mut user_msg, "[harness cleared]");
            }
            st.last_emitted_harness_hash = cur_hash;
        }
        st.messages.push(user_msg);
        if !ready.health.vision {
            strip_all_images_from_history(&mut st.messages)
        } else {
            0
        }
    };
    if stripped_for_non_vision > 0 {
        transport.send_thought_chunk(
            &session_id,
            &format!(
                "[context note] active model has no vision encoder; stripped {stripped_for_non_vision} earlier image message(s) from history\n"
            ),
        );
    }

    let max_output_tokens = cfg
        .catalog
        .iter()
        .find(|c| c.id.eq_ignore_ascii_case(&ready.health.model))
        .map(|c| c.max_output_tokens)
        .unwrap_or(16_384)
        .min(ready.health.max_ctx / 2)
        .max(1024);

    // Static session tool schema (all 5 built-in tools) so mid-session runtime switches never
    // mutate the `<tools>` prefix rendered at token 0 in Qwen/Mistral/Gemma chat templates.
    // `execute_tool` enforces the active `RuntimeMode`.
    let session_tools_schema = tool_definitions(RuntimeMode::Both);
    let mut loop_guard = ToolLoopGuard::new();

    // 3. Multi-step tool loop.
    for _round in 0..MAX_TOOL_ROUNDS {
        if cancel.load(Ordering::Acquire) {
            mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
            return Ok("cancelled");
        }

        // Check for hybrid/multimodal context pressure and run prefix-reusing LLM summary
        // compaction off-lock (preserving raw transcript to disk before compacting).
        let maybe_compact_job = {
            let mut st_guard = sess_arc.lock().map_err(|_| "session lock poisoned")?;
            let st = &mut *st_guard;
            st.ensure_system_prompt();
            if let Some(notice) = st.take_runtime_switch_notice() {
                if st
                    .messages
                    .last()
                    .and_then(|m| m.get("role"))
                    .and_then(Value::as_str)
                    == Some("user")
                {
                    prepend_notice_to_user_msg(st.messages.last_mut().unwrap(), &notice);
                } else {
                    st.messages.push(json!({
                        "role": "user",
                        "content": notice,
                    }));
                }
            }
            let high_pressure = st.last_prompt_tokens > 0
                && st.last_prompt_tokens * 100 >= st.last_max_ctx * CONTEXT_PRESSURE_PCT;
            let use_akv = ready.health.pure_attention && !messages_contain_images(&st.messages);
            let leaving_akv = !use_akv && (st.akv_ever_dropped || !st.akv_dropped_indices.is_empty());
            if st.compaction_cooldown_rounds > 0 {
                st.compaction_cooldown_rounds -= 1;
                None
            } else if !use_akv && high_pressure && !leaving_akv {
                find_safe_compaction_split(&st.messages, SUMMARY_COMPACT_KEEP_TAIL).map(|split| {
                    (
                        st.messages.clone(),
                        split,
                        st.thought_level,
                        st.last_max_ctx,
                    )
                })
            } else {
                None
            }
        };

        if let Some((pre_messages, split, c_thought, c_max_ctx)) = maybe_compact_job {
            let pre_len = pre_messages.len();
            let (c_thinking, c_effort) = c_thought.to_llm_flags();
            match run_prefix_reusing_summary_compaction(
                &ready.base_url,
                &ready.health.model,
                &pre_messages,
                &session_tools_schema,
                c_thinking,
                c_effort,
                c_max_ctx,
                cfg.llm_timeout_secs,
                mcp_hub.spill_dir(),
                cancel,
                None,
            ) {
                CompactionOutcome::Cancelled => {
                    mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
                    return Ok("cancelled");
                }
                CompactionOutcome::Compacted {
                    summary,
                    transcript_path,
                } => {
                    let (harness_digest, harness_hash) = reload_harness_digest(&harness);
                    let summary_with_harness = match harness_digest {
                        Some(d) => format!("{summary}\n\n{d}"),
                        None => summary,
                    };
                    let applied_new_len = {
                        let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
                        if st.messages.len() == pre_len {
                            st.messages = rebuild_compacted_messages(
                                &st.messages,
                                split,
                                &summary_with_harness,
                                Some(&transcript_path),
                            );
                            st.last_prompt_tokens = 0;
                            st.compaction_cooldown_rounds = 2;
                            st.akv_dropped_indices.clear();
                            st.akv_ever_dropped = false;
                            st.last_emitted_harness_hash = harness_hash;
                            Some(st.messages.len())
                        } else {
                            None
                        }
                    };
                    if let Some(new_len) = applied_new_len {
                        transport.send_thought_chunk(
                            &session_id,
                            &format!(
                                "[context compacted ({pre_len} -> {new_len} messages); raw transcript saved to {}]\n",
                                transcript_path.display()
                            ),
                        );
                    } else {
                        let _ = std::fs::remove_file(&transcript_path);
                    }
                }
                CompactionOutcome::Fallback => {
                    if let Ok(mut st) = sess_arc.lock() {
                        st.compaction_cooldown_rounds = SUMMARY_COMPACT_FAILURE_COOLDOWN_ROUNDS;
                        compact_old_tool_outputs(&mut st.messages);
                    }
                }
            }
        }

        let (messages_snapshot, cache_ops, runtime, thought_level, max_ctx) = {
            let mut st_guard = sess_arc.lock().map_err(|_| "session lock poisoned")?;
            let st = &mut *st_guard;
            st.ensure_system_prompt();
            let high_pressure = st.last_prompt_tokens > 0
                && st.last_prompt_tokens * 100 >= st.last_max_ctx * CONTEXT_PRESSURE_PCT;
            let use_akv = ready.health.pure_attention && !messages_contain_images(&st.messages);
            let cache_ops = prepare_turn_context_policy(
                &mut st.messages,
                &mut st.akv_dropped_indices,
                &mut st.akv_ever_dropped,
                use_akv,
                high_pressure,
            );
            (
                st.messages.clone(),
                cache_ops,
                st.runtime,
                st.thought_level,
                st.last_max_ctx,
            )
        };

        let (enable_thinking, reasoning_effort) = thought_level.to_llm_flags();
        let req = ChatRequest {
            base_url: &ready.base_url,
            model: &ready.health.model,
            messages: &messages_snapshot,
            tools: &session_tools_schema,
            enable_thinking,
            reasoning_effort,
            temperature: 0.2,
            max_tokens: max_output_tokens.min(max_ctx / 2).max(512),
            timeout_secs: cfg.llm_timeout_secs,
            cache_ops: cache_ops.as_ref(),
        };

        let sid_r = session_id.clone();
        let sid_c = session_id.clone();
        let tr_r = transport.clone();
        let tr_c = transport.clone();
        let emitted_any = Arc::new(AtomicBool::new(false));
        let ea_r = Arc::clone(&emitted_any);
        let ea_c = Arc::clone(&emitted_any);

        let llm_res = stream_chat_with_akv_fallback(
            &req,
            Some(cancel),
            move |chunk| {
                ea_r.store(true, Ordering::Release);
                tr_r.send_thought_chunk(&sid_r, chunk);
            },
            move |chunk| {
                ea_c.store(true, Ordering::Release);
                tr_c.send_message_chunk(&sid_c, chunk);
            },
        );

        let llm_res = match llm_res {
            Err(e)
                if !emitted_any.load(Ordering::Acquire)
                    && !cancel.load(Ordering::Acquire)
                    && messages_contain_images(&messages_snapshot)
                    && is_image_recoverable_rejection(&e) =>
            {
                // Server rejected a request containing images (context overflow, 413 body limit,
                // decoded RGBA budget, dimension/pixel limit, or decode failure). Strip all image
                // payloads from session history so the session never stays wedged, and retry once.
                let retry_snapshot = {
                    let mut st_guard = sess_arc.lock().map_err(|_| "session lock poisoned")?;
                    let st = &mut *st_guard;
                    if strip_all_images_from_history(&mut st.messages) > 0 {
                        let high_pressure = st.last_prompt_tokens > 0
                            && st.last_prompt_tokens * 100 >= st.last_max_ctx * CONTEXT_PRESSURE_PCT;
                        let use_akv =
                            ready.health.pure_attention && !messages_contain_images(&st.messages);
                        let retry_ops = prepare_turn_context_policy(
                            &mut st.messages,
                            &mut st.akv_dropped_indices,
                            &mut st.akv_ever_dropped,
                            use_akv,
                            high_pressure,
                        );
                        Some((st.messages.clone(), retry_ops))
                    } else {
                        None
                    }
                };
                if let Some((retry_msgs, retry_ops)) = retry_snapshot {
                    transport.send_thought_chunk(
                        &session_id,
                        &format!(
                            "[context note] server rejected image payload ({e}); stripped image pixels from history and retrying once\n"
                        ),
                    );
                    let retry_req = ChatRequest {
                        base_url: &ready.base_url,
                        model: &ready.health.model,
                        messages: &retry_msgs,
                        tools: &session_tools_schema,
                        enable_thinking,
                        reasoning_effort,
                        temperature: 0.2,
                        max_tokens: max_output_tokens.min(max_ctx / 2).max(512),
                        timeout_secs: cfg.llm_timeout_secs,
                        cache_ops: retry_ops.as_ref(),
                    };
                    let sid_r2 = session_id.clone();
                    let sid_c2 = session_id.clone();
                    let tr_r2 = transport.clone();
                    let tr_c2 = transport.clone();
                    stream_chat_with_akv_fallback(
                        &retry_req,
                        Some(cancel),
                        move |chunk| tr_r2.send_thought_chunk(&sid_r2, chunk),
                        move |chunk| tr_c2.send_message_chunk(&sid_c2, chunk),
                    )
                } else {
                    Err(e)
                }
            }
            other => other,
        };

        let resp = match llm_res {
            Ok(r) => r,
            Err(e) => {
                if cancel.load(Ordering::Acquire) {
                    mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
                    return Ok("cancelled");
                }
                return Err(format!("LLM request failed: {e}"));
            }
        };

        if resp.cancelled || cancel.load(Ordering::Acquire) {
            mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
            return Ok("cancelled");
        }

        // Record assistant turn into conversation history.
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
        {
            let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
            st.messages.push(assistant_msg);
            if let Some(ref u) = resp.usage {
                st.last_prompt_tokens = u.prompt_tokens;
            }
        }

        if resp.tool_calls.is_empty() {
            return Ok(if resp.finish_reason == "length" {
                "max_tokens"
            } else {
                "end_turn"
            });
        }

        // Execute every tool call requested in this assistant message, persisting results
        // incrementally and filling cancelled stubs for any unexecuted tool calls (S14).
        let exec_ctx = ToolExecCtx {
            session_id: &session_id,
            cwd: &cwd,
            sock_path: mcp_hub.sock_path(),
            bin_dir: mcp_hub.bin_dir(),
            spill_dir: mcp_hub.spill_dir(),
            runtime,
            transport,
            permissions: &permissions,
            repl: &repl,
            cancel,
        };

        let mut cancelled_mid_batch = false;
        let mut batch_images: Vec<ToolImageAttachment> = Vec::new();
        let mut pending_active_fold: Option<PendingActiveFold> = None;
        let subagent_env = SubagentRuntimeEnv {
            session_id: session_id.clone(),
            cwd: cwd.clone(),
            base_url: ready.base_url.clone(),
            default_model: ready.health.model.clone(),
            max_ctx,
            max_output_tokens,
            llm_timeout_secs: cfg.llm_timeout_secs,
            enable_thinking,
            reasoning_effort: reasoning_effort.map(str::to_owned),
            parent_runtime: runtime,
            harness: Arc::clone(&harness),
            mcp_hub: Arc::clone(&mcp_hub),
            permissions: Arc::clone(&permissions),
            transport: transport.clone(),
            parent_cancel: Arc::clone(cancel),
        };
        for (idx, tc) in resp.tool_calls.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                cancelled_mid_batch = true;
                // Record cancellation tool results for all remaining unexecuted calls (S14).
                if let Ok(mut st) = sess_arc.lock() {
                    for rem in &resp.tool_calls[idx..] {
                        st.messages.push(json!({
                            "role": "tool",
                            "tool_call_id": rem.id,
                            "content": "Error: Tool call cancelled by user.",
                        }));
                    }
                }
                break;
            }
            let parsed_args: Value = match serde_json::from_str(&tc.arguments) {
                Ok(v) => normalize_tool_args(&tc.name, &v),
                Err(e) => {
                    let err_msg = format!("Error: invalid JSON arguments for {}: {e}", tc.name);
                    transport.send_tool_call(
                        &session_id,
                        &tc.id,
                        &tc.name,
                        &format!("Invalid args: {}", tc.name),
                        "other",
                        "failed",
                        json!({ "raw": tc.arguments }),
                        Vec::new(),
                    );
                    if let Ok(mut st) = sess_arc.lock() {
                        st.messages.push(json!({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": err_msg,
                        }));
                    }
                    continue;
                }
            };

            let (kind, title, locations) = describe_tool_call(&tc.name, &parsed_args, &cwd);
            transport.send_tool_call(
                &session_id,
                &tc.id,
                &tc.name,
                &title,
                kind,
                "in_progress",
                parsed_args.clone(),
                locations,
            );

            let mut host_bridge = SessionReplHostBridge {
                cwd: &cwd,
                vision_supported: ready.health.vision,
                harness: &harness,
                subagents: &subagents,
                subagent_env: &subagent_env,
                cancel,
                pending_images: &mut batch_images,
                pending_fold: &mut pending_active_fold,
            };
            let outcome = execute_tool_with_host(
                &exec_ctx,
                &tc.id,
                &tc.name,
                &parsed_args,
                Some(&mut host_bridge),
            );
            let status = if outcome.ok { "completed" } else { "failed" };
            transport.send_tool_call_update(
                &session_id,
                &tc.id,
                status,
                outcome.acp_content,
                None,
            );

            let mut tool_content = outcome.model_output;
            if let Some(img) = outcome.image_attachment {
                if ready.health.vision && is_supported_m3tis_image_mime(&img.mime) {
                    batch_images.push(img);
                } else if !ready.health.vision {
                    tool_content.push_str(
                        "\n[note: active model has no vision encoder; image pixels were not attached]",
                    );
                } else {
                    tool_content.push_str(&format!(
                        "\n[note: image format {} is not supported by M3TiS vision (supported: PNG, JPEG, BMP, PPM/PGM); image pixels were not attached]",
                        img.mime
                    ));
                }
            }

            if let Some(advisory) = loop_guard.record(&tc.name, &parsed_args) {
                transport.send_thought_chunk(&session_id, &format!("{}\n", advisory.message()));
                tool_content.push_str("\n\n");
                tool_content.push_str(advisory.message());
            }

            if let Ok(mut st) = sess_arc.lock() {
                st.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_content,
                }));
            }
        }

        if cancelled_mid_batch || cancel.load(Ordering::Acquire) {
            // Settle all in-flight MCP updates BEFORE acknowledging cancellation (S13).
            mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
            return Ok("cancelled");
        }

        // Execute any active context fold requested by `rlm.compact(...)` cleanly after all
        // tool results in this batch are recorded, keeping strict role alternation, live REPL
        // vars, and any newly attached images from this batch.
        let mut folded_this_round = false;
        if let Some(fold_req) = pending_active_fold {
            let pre_messages = {
                let st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
                st.messages.clone()
            };
            let pre_len = pre_messages.len();
            // S4: If preserve_tail > 0 already covers the entire history (no safe split exists),
            // skip folding instead of dropping everything!
            let active_split = if fold_req.preserve_tail > 0 {
                match find_active_fold_split(&pre_messages, fold_req.preserve_tail) {
                    Some(split) => Some(split),
                    None => {
                        transport.send_thought_chunk(
                            &session_id,
                            &format!(
                                "[active context fold skipped: preserve_tail={} covers all {pre_len} message(s)]\n",
                                fold_req.preserve_tail
                            ),
                        );
                        None
                    }
                }
            } else {
                None
            };
            let should_fold = fold_req.preserve_tail == 0 || active_split.is_some();
            let raw_json = should_fold
                .then(|| serde_json::to_vec_pretty(&pre_messages).ok())
                .flatten();
            let direct_summary = fold_req
                .summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let outcome = if !should_fold {
                None
            } else if let Some(summary) = direct_summary {
                let transcript_path = raw_json
                    .as_deref()
                    .and_then(|b| {
                        create_exclusive_spill_with_ext(mcp_hub.spill_dir(), "transcript", "json", b)
                            .ok()
                    });
                Some((summary, transcript_path))
            } else {
                match run_prefix_reusing_summary_compaction(
                    &ready.base_url,
                    &ready.health.model,
                    &pre_messages,
                    &session_tools_schema,
                    enable_thinking,
                    reasoning_effort,
                    max_ctx,
                    cfg.llm_timeout_secs,
                    mcp_hub.spill_dir(),
                    cancel,
                    None,
                ) {
                    CompactionOutcome::Cancelled => {
                        mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
                        return Ok("cancelled");
                    }
                    CompactionOutcome::Compacted {
                        summary,
                        transcript_path,
                    } => Some((summary, Some(transcript_path))),
                    CompactionOutcome::Fallback => None,
                }
            };
            if let Some((summary, transcript_path)) = outcome {
                let live_vars = if fold_req.live_vars.is_empty() {
                    query_live_repl_vars(&repl)
                } else {
                    fold_req.live_vars
                };
                let (harness_digest, harness_hash) = reload_harness_digest(&harness);
                let new_len = {
                    let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
                    if let Some(rebuilt) = rebuild_active_folded_messages(
                        &st.messages,
                        fold_req.preserve_tail,
                        &summary,
                        transcript_path.as_deref(),
                        &live_vars,
                        harness_digest.as_deref(),
                        &batch_images,
                    ) {
                        st.messages = rebuilt;
                        st.last_prompt_tokens = 0;
                        st.compaction_cooldown_rounds = 2;
                        st.akv_dropped_indices.clear();
                        st.akv_ever_dropped = false;
                        st.last_emitted_harness_hash = harness_hash;
                        Some(st.messages.len())
                    } else {
                        None
                    }
                };
                if let Some(new_len) = new_len {
                    folded_this_round = true;
                    loop_guard.reset();
                    let archive_suffix = transcript_path
                        .as_ref()
                        .map(|p| format!("; transcript archived at {}", p.display()))
                        .unwrap_or_default();
                    transport.send_thought_chunk(
                        &session_id,
                        &format!(
                            "[active context fold ({pre_len} -> {new_len} messages; {} live REPL vars){archive_suffix}]\n",
                            live_vars.len()
                        ),
                    );
                } else if let Some(tp) = transcript_path {
                    let _ = std::fs::remove_file(tp);
                }
            }
        }

        if !folded_this_round && !batch_images.is_empty() {
            let mut parts: Vec<Value> = Vec::with_capacity(batch_images.len() * 2);
            for img in batch_images {
                parts.push(json!({ "type": "text", "text": format!("Image {}:", img.path) }));
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": img.data_url },
                }));
            }
            if let Ok(mut st) = sess_arc.lock() {
                st.messages.push(json!({
                    "role": "user",
                    "content": parts,
                }));
            }
        }
    }

    Ok("max_turn_requests")
}

/// Build a strictly static system prompt prefix (zero timestamps, zero MCP schemas)
/// so M3TiS KV prefix caching hits across every turn of the session, including mid-session
/// runtime switches.
fn build_static_system_prompt(
    cwd: &Path,
    runtime: RuntimeMode,
    mcp_servers: &[String],
    mcp_tool_count: usize,
) -> String {
    let active_desc = match runtime {
        RuntimeMode::Bash => "bash (python is currently disabled; call only enabled code tools)",
        RuntimeMode::Python => "python (bash is currently disabled; call only enabled code tools)",
        RuntimeMode::Both => "both bash and python",
    };
    let mut s = format!(
        "You are M3TiS, a local coding agent running in {}.\n\
         Be concise, direct, and verify changes before claiming they work.\n\
         Prefer the facts given by the task, files, and tool outputs (versions, paths, dates, data) over prior assumptions.\n\
         Active code runtime: {active_desc}.\n\n\
         Tools:\n\
         - read_file: view text files (targeted line ranges or offset/limit for large files) or image files (PNG, JPEG, BMP, PPM/PGM).\n\
         - edit_file: exact-text replacements in an existing file; prefer flat `old_text`/`new_text` for a single edit, or `edits` when batching multiple non-overlapping changes to one file.\n\
         - write_file: create or overwrite a file.\n\
         - bash: each call runs in a fresh shell in {} (`cd` does not carry over). Default timeout is 120s (pass `timeout_secs` up to 600; exceeding 64 MiB output stops the command's process group). Background jobs (`&`, `nohup`) survive normal return until the session closes; start persistent daemons with `setsid CMD > /tmp/NAME.log 2>&1 < /dev/null &` so they also survive timeouts and session exit. Long output keeps start and end and saves full output to a file. Prefer `rg` over `grep`.\n\
         - python: stateful exploration, data processing, and scripting in a persistent Python REPL (variables, imports, and top-level `await` persist across calls). Use preloaded `rlm` for parallel local subagents (`rlm.spawn`/`rlm.collect`/`rlm.run_subagent`), active context folding (`rlm.compact`), REPL state (`rlm.vars`/`snapshot`/`restore`), continual harness (`rlm.harness.*`, `rlm.goal`, `rlm.progress`), and `rlm.attach_image`.\n",
        cwd.display(),
        cwd.display()
    );

    if mcp_tool_count > 0 {
        let servers_list = mcp_servers.join(", ");
        s.push_str(&format!(
            "\nExternal MCP tools ({mcp_tool_count} tools across servers: {servers_list}) are exposed via the local control plane (kept out of this prompt to preserve context):\n\
             - In bash, use `m3tis-tool` (already on PATH):\n\
               `m3tis-tool list` | `m3tis-tool search <query>` | `m3tis-tool schema <name>` | `m3tis-tool call [--json] <name> '<json>'`\n\
               `m3tis-tool call` emits full untruncated output; filter or aggregate with `jq`, `rg`, or `python3` in one turn before returning results to context.\n\
             - In python, use the preloaded `tools` object:\n\
               `tools.list()`, `tools.search(q)`, `tools.schema(name)`, `tools.call(name, **kwargs)`.\n"
        ));
    }
    s
}

fn build_runtime_switch_notice(runtime: RuntimeMode, mcp_tool_count: usize) -> String {
    let mut parts = vec![format!("[Runtime switched to '{}'.", runtime.as_str())];
    match runtime {
        RuntimeMode::Bash => {
            parts.push("Active code tool: bash (python is disabled).".to_owned());
            if mcp_tool_count > 0 {
                parts.push("Use `m3tis-tool` in bash for external MCP tools.".to_owned());
            }
        }
        RuntimeMode::Python => {
            parts.push("Active code tool: python persistent REPL (bash is disabled).".to_owned());
            if mcp_tool_count > 0 {
                parts.push("Use the preloaded `tools` object in python for external MCP tools.".to_owned());
            }
        }
        RuntimeMode::Both => {
            parts.push("Active code tools: both bash and python persistent REPL.".to_owned());
            if mcp_tool_count > 0 {
                parts.push(
                    "Use `m3tis-tool` in bash or `tools` in python for external MCP tools."
                        .to_owned(),
                );
            }
        }
    }
    let mut joined = parts.join(" ");
    joined.push(']');
    joined
}

fn prepend_notice_to_user_msg(user_msg: &mut Value, notice: &str) {
    match user_msg.get_mut("content") {
        Some(Value::String(s)) => {
            if s.is_empty() {
                *s = notice.to_owned();
            } else {
                *s = format!("{notice}\n\n{s}");
            }
        }
        Some(Value::Array(parts)) => {
            parts.insert(0, json!({ "type": "text", "text": notice }));
        }
        _ => {
            user_msg["content"] = Value::String(notice.to_owned());
        }
    }
}

const MAX_REPL_ATTACHED_IMAGES_PER_BATCH: usize = 8;

struct PendingActiveFold {
    summary: Option<String>,
    preserve_tail: usize,
    live_vars: Vec<ReplVarInfo>,
}

struct SessionReplHostBridge<'a> {
    cwd: &'a Path,
    vision_supported: bool,
    harness: &'a Arc<Mutex<ContinualHarness>>,
    subagents: &'a Arc<SubagentManager>,
    subagent_env: &'a SubagentRuntimeEnv,
    cancel: &'a AtomicBool,
    pending_images: &'a mut Vec<ToolImageAttachment>,
    pending_fold: &'a mut Option<PendingActiveFold>,
}

impl ReplHostBridge for SessionReplHostBridge<'_> {
    fn handle(&mut self, op: &str, payload: &Value) -> Result<Value, String> {
        match op {
            "subagent_spawn" => {
                let req = parse_spawn_request_with_harness(payload, self.harness, 1, None)?;
                self.subagents.spawn(self.subagent_env.clone(), req)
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
                let items = self.subagents.collect(
                    &ids,
                    Duration::from_secs(timeout_secs),
                    Some(self.cancel),
                )?;
                Ok(Value::Array(items))
            }
            "subagent_list" => Ok(Value::Array(self.subagents.list()?)),
            "subagent_cancel" => {
                let id = payload
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "subagent_cancel requires string 'id'".to_owned())?;
                self.subagents.cancel(id)
            }
            "subagent_delete" => {
                let id = payload
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "subagent_delete requires string 'id'".to_owned())?;
                self.subagents.delete(id)
            }
            "harness" => {
                let mut h = self
                    .harness
                    .lock()
                    .map_err(|_| "harness lock poisoned".to_owned())?;
                h.handle_rpc(payload)
            }
            "goal" => {
                let mut h = self
                    .harness
                    .lock()
                    .map_err(|_| "harness lock poisoned".to_owned())?;
                if payload.get("clear").and_then(Value::as_bool) == Some(true) {
                    let version = h.set_goal(None)?;
                    return Ok(json!({ "goal": Value::Null, "version": version }));
                }
                match payload.get("text") {
                    None | Some(Value::Null) => {
                        let _ = h.reload();
                        Ok(json!({
                            "goal": h.state().goal,
                            "version": h.version(),
                        }))
                    }
                    Some(Value::String(s)) => {
                        let version = h.set_goal(Some(s.clone()))?;
                        Ok(json!({
                            "goal": h.state().goal,
                            "version": version,
                        }))
                    }
                    Some(_) => Err("goal 'text' must be a string or null".to_owned()),
                }
            }
            "progress" => {
                let note = payload
                    .get("note")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "progress requires string 'note'".to_owned())?;
                let mut h = self
                    .harness
                    .lock()
                    .map_err(|_| "harness lock poisoned".to_owned())?;
                let version = h.add_progress(note.to_owned())?;
                Ok(json!({
                    "version": version,
                    "count": h.state().progress_notes.len(),
                }))
            }
            "attach_image" => {
                let path = payload
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "attach_image requires string 'path'".to_owned())?;
                if self.pending_images.len() >= MAX_REPL_ATTACHED_IMAGES_PER_BATCH {
                    return Err(format!(
                        "attach_image limit reached (max {MAX_REPL_ATTACHED_IMAGES_PER_BATCH} images per tool batch)"
                    ));
                }
                let (label, maybe_att) = load_image_attachment(self.cwd, path)?;
                match maybe_att {
                    Some(att) if self.vision_supported && is_supported_m3tis_image_mime(&att.mime) => {
                        let mime = att.mime.clone();
                        self.pending_images.push(att);
                        Ok(json!({
                            "attached": true,
                            "label": label,
                            "mime": mime,
                        }))
                    }
                    Some(att) if !self.vision_supported => Ok(json!({
                        "attached": false,
                        "label": label,
                        "mime": att.mime,
                        "reason": "active model has no vision encoder",
                    })),
                    _ => Ok(json!({
                        "attached": false,
                        "label": label,
                        "reason": "image unsupported or exceeds M3TiS vision limits",
                    })),
                }
            }
            "compact" => {
                let summary = match payload.get("summary") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(_) => return Err("compact 'summary' must be a string or null".to_owned()),
                };
                let preserve_tail = match payload.get("preserve_tail") {
                    None | Some(Value::Null) => 0usize,
                    Some(v) => v
                        .as_u64()
                        .ok_or_else(|| "compact 'preserve_tail' must be a non-negative integer".to_owned())?
                        as usize,
                };
                let live_vars: Vec<ReplVarInfo> = payload
                    .get("live_vars")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                let live_var_count = live_vars.len();
                *self.pending_fold = Some(PendingActiveFold {
                    summary,
                    preserve_tail,
                    live_vars,
                });
                Ok(json!({
                    "queued": true,
                    "live_var_count": live_var_count,
                    "preserve_tail": preserve_tail,
                }))
            }
            other => Err(format!("unknown REPL host operation '{other}'")),
        }
    }
}

fn query_live_repl_vars(repl: &Arc<Mutex<PythonRepl>>) -> Vec<ReplVarInfo> {
    let Ok(mut guard) = repl.lock() else {
        return Vec::new();
    };
    if !guard.is_running() {
        return Vec::new();
    }
    guard.list_names().unwrap_or_default()
}

fn format_live_vars_note(vars: &[ReplVarInfo]) -> String {
    if vars.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n\n[Live Python REPL variables preserved across fold:]");
    for v in vars.iter().take(32) {
        out.push_str(&format!("\n- {} ({}): {}", v.name, v.type_name, v.preview));
    }
    if vars.len() > 32 {
        out.push_str(&format!("\n- ... ({} more variable(s))", vars.len() - 32));
    }
    out
}

/// End-of-turn `/compact` rebuild: preserves `messages[0]` and ends on `role: "assistant"`
/// so the user's next prompt maintains strict user/assistant role alternation.
fn rebuild_slash_compacted_messages(
    messages: &[Value],
    summary: &str,
    transcript_path: Option<&Path>,
    live_vars: &[ReplVarInfo],
    harness_digest: Option<&str>,
) -> Vec<Value> {
    let vars_note = format_live_vars_note(live_vars);
    let digest_note = harness_digest
        .map(|d| format!("\n\n{d}"))
        .unwrap_or_default();
    let archive_note = transcript_path
        .map(|p| format!("\n\n[Full pre-compaction transcript archived at: {}]", p.display()))
        .unwrap_or_default();
    let mut out = Vec::with_capacity(3);
    if let Some(sys) = messages.first() {
        out.push(sys.clone());
    }
    out.push(json!({
        "role": "user",
        "content": "[Context compacted] Summarize the progress, decisions, and state from the earlier conversation.",
    }));
    out.push(json!({
        "role": "assistant",
        "content": format!("{summary}{vars_note}{digest_note}{archive_note}"),
    }));
    out
}

fn reload_harness_digest(harness: &Arc<Mutex<ContinualHarness>>) -> (Option<String>, u64) {
    let Ok(mut h) = harness.lock() else {
        return (None, 0);
    };
    let _ = h.reload();
    let digest = h.render_digest();
    let hash = h.digest_hash();
    (digest, hash)
}

/// Find the nearest safe tail boundary `split >= 2` at or before `len - preserve_tail` for
/// active `rlm.compact(preserve_tail=N)` folding: picks the closest `assistant` OR genuine
/// `user` boundary (never detaching an image user message from its preceding tool batch, never
/// starting on a `tool` message), and returns `None` when `preserve_tail` already covers the
/// whole history so callers skip the fold instead of dropping everything (S4).
fn find_active_fold_split(messages: &[Value], preserve_tail: usize) -> Option<usize> {
    if preserve_tail == 0 || messages.len() <= preserve_tail + 2 {
        return None;
    }
    let target = messages
        .len()
        .saturating_sub(preserve_tail)
        .min(messages.len() - 1);
    let role_at = |i: usize| messages[i].get("role").and_then(Value::as_str);
    for i in (2..=target).rev() {
        let is_genuine_user = role_at(i) == Some("user") && role_at(i - 1) != Some("tool");
        let is_assistant = role_at(i) == Some("assistant");
        if is_genuine_user || is_assistant {
            return Some(i);
        }
    }
    None
}

/// Mid-turn `rlm.compact(...)` active fold: preserves `messages[0]` and ends ready for the
/// next assistant turn (preserving any images attached in the same tool batch). Returns `None`
/// when `preserve_tail > 0` already covers the entire history (S4).
fn rebuild_active_folded_messages(
    messages: &[Value],
    preserve_tail: usize,
    summary: &str,
    transcript_path: Option<&Path>,
    live_vars: &[ReplVarInfo],
    harness_digest: Option<&str>,
    batch_images: &[ToolImageAttachment],
) -> Option<Vec<Value>> {
    let vars_note = format_live_vars_note(live_vars);
    let digest_note = harness_digest
        .map(|d| format!("\n\n{d}"))
        .unwrap_or_default();
    let enriched_summary = format!("{summary}{vars_note}{digest_note}");

    if preserve_tail > 0 {
        let split = find_active_fold_split(messages, preserve_tail)?;
        let mut out =
            rebuild_compacted_messages(messages, split, &enriched_summary, transcript_path);
        if !batch_images.is_empty() {
            append_images_to_messages(&mut out, batch_images);
        }
        return Some(out);
    }

    let mut out = Vec::with_capacity(2);
    if let Some(sys) = messages.first() {
        out.push(sys.clone());
    }
    let archive_note = transcript_path
        .map(|p| format!("\n\n[Full pre-compaction transcript archived at: {}]", p.display()))
        .unwrap_or_default();
    let folded_text = format!(
        "[Context folded by agent]{archive_note}\n\nSummary of progress so far:\n{enriched_summary}\n\nContinue from this folded state."
    );
    if batch_images.is_empty() {
        out.push(json!({
            "role": "user",
            "content": folded_text,
        }));
    } else {
        let mut parts = vec![json!({ "type": "text", "text": folded_text })];
        for img in batch_images {
            parts.push(json!({ "type": "text", "text": format!("Image {}:", img.path) }));
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": img.data_url },
            }));
        }
        out.push(json!({
            "role": "user",
            "content": parts,
        }));
    }
    Some(out)
}

fn append_images_to_messages(messages: &mut Vec<Value>, batch_images: &[ToolImageAttachment]) {
    if batch_images.is_empty() {
        return;
    }
    let last_is_user = messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("user");
    if last_is_user {
        let last = messages.last_mut().unwrap();
        let mut parts = match last.get("content") {
            Some(Value::Array(arr)) => arr.clone(),
            Some(Value::String(s)) if !s.is_empty() => vec![json!({ "type": "text", "text": s })],
            _ => Vec::new(),
        };
        for img in batch_images {
            parts.push(json!({ "type": "text", "text": format!("Image {}:", img.path) }));
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": img.data_url },
            }));
        }
        last["content"] = Value::Array(parts);
    } else {
        let mut parts: Vec<Value> = Vec::with_capacity(batch_images.len() * 2);
        for img in batch_images {
            parts.push(json!({ "type": "text", "text": format!("Image {}:", img.path) }));
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": img.data_url },
            }));
        }
        messages.push(json!({
            "role": "user",
            "content": parts,
        }));
    }
}

enum CompactionOutcome {
    Compacted {
        summary: String,
        transcript_path: PathBuf,
    },
    Fallback,
    Cancelled,
}

/// Matches pre-stream server rejections that can be caused by attached images (all real
/// `m3tis serve` context/vision/body limits, every `m3tis-format/src/image.rs` codec/dimension/
/// aspect-ratio error, and generic OpenAI context/payload errors).
fn is_image_recoverable_rejection(err: &str) -> bool {
    let low = err.to_ascii_lowercase();
    low.contains("out of range 1..")
        || low.contains("max_ctx")
        || low.contains("request body exceeds")
        || low.contains("write chat request")
        || low.contains("http 413")
        || low.contains("payload too large")
        || low.contains("context length")
        || low.contains("maximum context")
        || low.contains("exceeds the context")
        || low.contains("prompt is too long")
        || low.contains("input is too long")
        || low.contains("vision")
        || low.contains("image")
        || low.contains("data uri")
        || low.contains("base64")
        || low.contains("smart_resize")
        || low.contains("rgba")
        || low.contains("png")
        || low.contains("jpeg")
        || low.contains("jpg")
        || low.contains("bmp")
        || low.contains("pnm")
        || low.contains("ppm")
        || low.contains("pgm")
        || low.contains("deflate")
        || low.contains("zlib")
        || low.contains("huffman")
        || low.contains("pixtral")
        || low.contains("muse-glimmer")
        || low.contains("deepseek-v4.1")
}

/// Strip ALL `image_url` parts across the entire session history, replacing each multimodal
/// message's image parts with a text-only note while preserving all text parts. Returns the count
/// of messages stripped.
fn strip_all_images_from_history(messages: &mut [Value]) -> usize {
    let mut stripped = 0usize;
    for msg in messages.iter_mut() {
        let Some(parts) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        if !parts
            .iter()
            .any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
        {
            continue;
        }
        let mut kept_text: Vec<String> = parts
            .iter()
            .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(str::to_owned)
            .collect();
        kept_text.push(
            "[Image pixels omitted: attached image payload exceeded server context, size, or vision limits. Resize or crop images via bash/python before reading again.]"
                .to_owned(),
        );
        msg["content"] = Value::String(kept_text.join("\n"));
        stripped += 1;
    }
    stripped
}

/// Find a safe tail boundary `split >= 2` in `messages` so that `messages[split..]` retains at
/// least `min_keep_tail` recent messages (when available) without EVER starting on an orphaned
/// `role: "tool"` message or detaching an injected `read_file` image message from its tool batch.
fn find_safe_compaction_split(messages: &[Value], min_keep_tail: usize) -> Option<usize> {
    if min_keep_tail == 0 || messages.len() <= min_keep_tail + 2 {
        return None;
    }
    let target = messages
        .len()
        .saturating_sub(min_keep_tail)
        .min(messages.len() - 1);
    let role_at = |i: usize| messages[i].get("role").and_then(Value::as_str);

    // Prefer splitting at a genuine `user` turn boundary (not an image message injected after a tool).
    for i in (2..=target).rev() {
        if role_at(i) == Some("user") && role_at(i - 1) != Some("tool") {
            return Some(i);
        }
    }
    // Single long turn with many tool rounds: split at an `assistant` turn boundary.
    for i in (2..=target).rev() {
        if role_at(i) == Some("assistant") {
            return Some(i);
        }
    }
    None
}

/// Rebuild a compacted conversation preserving `messages[0]` byte-identically, recording the
/// archived raw transcript path, and maintaining strict role alternation without orphaned tools.
fn rebuild_compacted_messages(
    messages: &[Value],
    split: usize,
    summary: &str,
    transcript_path: Option<&Path>,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len().saturating_sub(split) + 3);
    if let Some(sys) = messages.first() {
        out.push(sys.clone());
    }
    let archive_note = transcript_path
        .map(|p| format!("\n\n[Full pre-compaction transcript archived at: {}]", p.display()))
        .unwrap_or_default();
    let tail_role = messages
        .get(split)
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str);
    if tail_role == Some("user") {
        out.push(json!({
            "role": "user",
            "content": "[Context compacted] Summarize the progress, decisions, and state from the earlier conversation.",
        }));
        out.push(json!({
            "role": "assistant",
            "content": format!("{summary}{archive_note}"),
        }));
    } else {
        out.push(json!({
            "role": "user",
            "content": format!("[Context compacted from earlier steps of this turn]{archive_note}\n\nSummary of progress so far:\n{summary}"),
        }));
    }
    if split < messages.len() {
        out.extend_from_slice(&messages[split..]);
    }
    out
}

/// Archive the full pre-compaction message history to an exclusive `0600` file, then append ONE
/// summarization prompt onto the live cached prefix (keeping the exact same system prompt and tool
/// schema so `m3tis serve` reuses ~100% of its KV/recurrent prefix cache).
#[allow(clippy::too_many_arguments)]
fn run_prefix_reusing_summary_compaction(
    base_url: &str,
    model: &str,
    pre_messages: &[Value],
    tools: &[Value],
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    max_ctx: usize,
    timeout_secs: u64,
    spill_dir: &Path,
    cancel: &AtomicBool,
    focus: Option<&str>,
) -> CompactionOutcome {
    if cancel.load(Ordering::Acquire) {
        return CompactionOutcome::Cancelled;
    }
    // If the trailing message is the brand-new `user` message just appended for this turn,
    // summarize the exact already-cached prefix before it to avoid consecutive `user` messages
    // and maximize KV prefix reuse.
    let prefix_end = if pre_messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("user")
    {
        pre_messages.len().saturating_sub(1)
    } else {
        pre_messages.len()
    };
    if prefix_end < 2 {
        return CompactionOutcome::Fallback;
    }

    let raw_json = match serde_json::to_vec_pretty(pre_messages) {
        Ok(b) => b,
        Err(_) => return CompactionOutcome::Fallback,
    };
    let transcript_path = match create_exclusive_spill_with_ext(spill_dir, "transcript", "json", &raw_json)
    {
        Ok(p) => p,
        Err(_) => return CompactionOutcome::Fallback,
    };

    let focus_block = focus
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|f| format!("\nAdditional focus to preserve: {f}"))
        .unwrap_or_default();
    let mut compact_messages = pre_messages[..prefix_end].to_vec();
    compact_messages.push(json!({
        "role": "user",
        "content": format!(
            "The context window is nearing capacity. Write a concise, factual handoff summary of this session so far:\n\
             1. User goal, requirements, and constraints.\n\
             2. Files read or modified (exact paths and key changes).\n\
             3. Commands, tests, or checks run and their exact outcomes.\n\
             4. Open issues and concrete next steps.{focus_block}\n\
             Preserve exact file paths, symbol names, error messages, and numbers. Do not call any tools; reply in plain text only."
        ),
    }));

    let req = ChatRequest {
        base_url,
        model,
        messages: &compact_messages,
        tools,
        enable_thinking,
        reasoning_effort,
        temperature: 0.0,
        max_tokens: (max_ctx / 2).clamp(512, 4096),
        timeout_secs: timeout_secs.min(120),
        cache_ops: None,
    };

    match stream_chat_completion(&req, Some(cancel), |_| {}, |_| {}) {
        Ok(resp) if resp.cancelled || cancel.load(Ordering::Acquire) => {
            let _ = std::fs::remove_file(&transcript_path);
            CompactionOutcome::Cancelled
        }
        Ok(resp) => {
            let summary = resp.content.trim();
            if summary.is_empty() || resp.finish_reason == "length" {
                let _ = std::fs::remove_file(&transcript_path);
                CompactionOutcome::Fallback
            } else {
                CompactionOutcome::Compacted {
                    summary: summary.to_owned(),
                    transcript_path,
                }
            }
        }
        Err(_) => {
            let _ = std::fs::remove_file(&transcript_path);
            if cancel.load(Ordering::Acquire) {
                CompactionOutcome::Cancelled
            } else {
                CompactionOutcome::Fallback
            }
        }
    }
}

fn is_supported_m3tis_image_mime(mime: &str) -> bool {
    let base = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(
        base.as_str(),
        "image/png"
            | "image/jpeg"
            | "image/jpg"
            | "image/bmp"
            | "image/x-ms-bmp"
            | "image/x-portable-pixmap"
            | "image/x-portable-graymap"
    )
}

fn build_user_message(blocks: &[Value], supports_vision: bool) -> (Value, Vec<String>) {
    let mut text_parts: Vec<String> = Vec::new();
    let mut image_urls: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    for b in blocks {
        let kind = b.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_owned());
                }
            }
            "image" => {
                let mime = b
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("image/png");
                if let Some(data) = b.get("data").and_then(Value::as_str) {
                    if !supports_vision {
                        let note = format!(
                            "[attached {mime} image omitted: active model has no vision encoder]"
                        );
                        warnings.push(note.clone());
                        text_parts.push(note);
                    } else if !is_supported_m3tis_image_mime(mime) {
                        let note = format!(
                            "[attached {mime} image omitted: unsupported image format; M3TiS supports PNG, JPEG, BMP, and PPM/PGM]"
                        );
                        warnings.push(note.clone());
                        text_parts.push(note);
                    } else {
                        image_urls.push(format!("data:{mime};base64,{data}"));
                    }
                }
            }
            "resource" => {
                if let Some(res) = b.get("resource") {
                    let uri = res.get("uri").and_then(Value::as_str).unwrap_or("resource");
                    if let Some(t) = res.get("text").and_then(Value::as_str) {
                        text_parts.push(format!("<resource uri=\"{uri}\">\n{t}\n</resource>"));
                    } else if let Some(blob) = res.get("blob").and_then(Value::as_str) {
                        let mime = res
                            .get("mimeType")
                            .and_then(Value::as_str)
                            .unwrap_or("application/octet-stream");
                        if mime.to_ascii_lowercase().starts_with("image/") {
                            if !supports_vision {
                                let note = format!(
                                    "[embedded image resource {uri} ({mime}) omitted: active model has no vision encoder]"
                                );
                                warnings.push(note.clone());
                                text_parts.push(note);
                            } else if !is_supported_m3tis_image_mime(mime) {
                                let note = format!(
                                    "[embedded image resource {uri} ({mime}) omitted: unsupported image format; M3TiS supports PNG, JPEG, BMP, and PPM/PGM]"
                                );
                                warnings.push(note.clone());
                                text_parts.push(note);
                            } else {
                                image_urls.push(format!("data:{mime};base64,{blob}"));
                                text_parts.push(format!("[embedded image resource: {uri}]"));
                            }
                        } else {
                            let note = format!(
                                "[embedded binary resource {uri} ({mime}, {} base64 chars) omitted: unsupported blob MIME type]",
                                blob.len()
                            );
                            warnings.push(note.clone());
                            text_parts.push(note);
                        }
                    } else {
                        let note = format!("[embedded resource {uri} omitted: missing text or blob]");
                        warnings.push(note.clone());
                        text_parts.push(note);
                    }
                }
            }
            "resource_link" => {
                let name = b.get("name").and_then(Value::as_str).unwrap_or("resource");
                let uri = b.get("uri").and_then(Value::as_str).unwrap_or("");
                text_parts.push(format!("[resource_link: {name} ({uri})]"));
            }
            other if !other.is_empty() => {
                let note = format!("[unsupported prompt content block type '{other}' omitted]");
                warnings.push(note.clone());
                text_parts.push(note);
            }
            _ => {}
        }
    }

    let combined_text = text_parts.join("\n");
    let msg = if image_urls.is_empty() {
        json!({
            "role": "user",
            "content": combined_text,
        })
    } else {
        let mut parts: Vec<Value> = Vec::new();
        if !combined_text.is_empty() {
            parts.push(json!({ "type": "text", "text": combined_text }));
        }
        for url in image_urls {
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": url },
            }));
        }
        json!({
            "role": "user",
            "content": parts,
        })
    };
    (msg, warnings)
}

/// Returns `true` if any message in `messages` carries an `image_url` content part.
fn messages_contain_images(messages: &[Value]) -> bool {
    messages.iter().any(|msg| {
        msg.get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts
                    .iter()
                    .any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
            })
    })
}

/// Plan monotonic stateless AKV KV drops for pure-attention models: keeps `messages` append-only
/// (zero prefix mutation!), retains the latest `keep_recent` `role: "tool"` outputs and ALL
/// `system`/`user`/`assistant`/reasoning turns, and latches older dropped tool message indices so
/// the server's `op_seq_hash` stays monotonically extendable across subsequent turns.
fn plan_akv_tool_drops(
    messages: &[Value],
    latched: &mut Vec<usize>,
    keep_recent: usize,
) -> Option<AkvRequestCacheOps> {
    latched.retain(|&idx| {
        idx > 0
            && idx < messages.len()
            && messages[idx].get("role").and_then(Value::as_str) == Some("tool")
    });
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(idx, msg)| {
            if msg.get("role").and_then(Value::as_str) != Some("tool") {
                return None;
            }
            let non_empty = msg
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            non_empty.then_some(idx)
        })
        .collect();
    if tool_indices.len() > keep_recent {
        let drop_upto = tool_indices.len() - keep_recent;
        for &idx in &tool_indices[..drop_upto] {
            latched.push(idx);
        }
        latched.sort_unstable();
        latched.dedup();
    }
    if latched.is_empty() {
        None
    } else {
        Some(AkvRequestCacheOps {
            drop_message_indices: latched.clone(),
            repos: true,
        })
    }
}

fn is_akv_boundary_rejection(err: &str) -> bool {
    !err.starts_with("m3tis serve error:")
        && err.contains("cache_ops.drop_message_indices")
        && err.contains("crosses a BPE token boundary")
}

fn snapshot_with_emptied_payloads(messages: &[Value], drop_indices: &[usize]) -> Vec<Value> {
    let mut out = messages.to_vec();
    for &idx in drop_indices {
        if let Some(msg) = out.get_mut(idx) {
            if msg.get("role").and_then(Value::as_str) == Some("tool")
                || msg.get("content").is_some_and(Value::is_string)
            {
                msg["content"] = Value::String(String::new());
            }
            if msg.get("reasoning_content").is_some() {
                msg["reasoning_content"] = Value::String(String::new());
            }
        }
    }
    out
}

/// Stream a chat completion, retrying once without `cache_ops` and with the selected payloads
/// emptied in the outbound snapshot if the server rejects automatic AKV drops pre-inference
/// because a payload crosses a BPE token boundary (S8). Session history is never mutated.
fn stream_chat_with_akv_fallback(
    req: &ChatRequest<'_>,
    cancel: Option<&AtomicBool>,
    mut on_reasoning: impl FnMut(&str),
    mut on_content: impl FnMut(&str),
) -> Result<LlmResponse, String> {
    let emitted_any = AtomicBool::new(false);
    let first = stream_chat_completion(
        req,
        cancel,
        |chunk| {
            emitted_any.store(true, Ordering::Release);
            on_reasoning(chunk);
        },
        |chunk| {
            emitted_any.store(true, Ordering::Release);
            on_content(chunk);
        },
    );
    match first {
        Ok(resp) => Ok(resp),
        Err(err)
            if !emitted_any.load(Ordering::Acquire)
                && !cancel.is_some_and(|c| c.load(Ordering::Acquire))
                && req.cache_ops.is_some()
                && is_akv_boundary_rejection(&err) =>
        {
            let ops = req.cache_ops.unwrap();
            let fallback_messages =
                snapshot_with_emptied_payloads(req.messages, &ops.drop_message_indices);
            let mut retry_req = req.clone();
            retry_req.messages = &fallback_messages;
            retry_req.cache_ops = None;
            stream_chat_completion(&retry_req, cancel, on_reasoning, on_content)
        }
        Err(err) => Err(err),
    }
}

/// Apply per-turn context policy:
/// - Pure-attention text sessions (`use_akv == true`): keep `messages` append-only and plan
///   monotonically latched AKV tool-output drops, setting `*akv_ever_dropped = true` whenever
///   any earlier tool output is dropped.
/// - Hybrid or multimodal sessions (`use_akv == false`): never emit `cache_ops`. Compact any
///   previously AKV-dropped bulky tool outputs regardless of the recent-message tail cutoff,
///   plus older bulky tool outputs when under pressure or leaving AKV, before clearing the latch (S3).
fn prepare_turn_context_policy(
    messages: &mut [Value],
    latched: &mut Vec<usize>,
    akv_ever_dropped: &mut bool,
    use_akv: bool,
    high_pressure: bool,
) -> Option<AkvRequestCacheOps> {
    if use_akv {
        let keep = if high_pressure {
            AKV_PRESSURE_KEEP_TOOL_OUTPUTS
        } else {
            AKV_KEEP_RECENT_TOOL_OUTPUTS
        };
        let ops = plan_akv_tool_drops(messages, latched, keep);
        if ops.is_some() {
            *akv_ever_dropped = true;
        }
        ops
    } else {
        let leaving_akv = *akv_ever_dropped || !latched.is_empty();
        if leaving_akv {
            for &idx in latched.iter() {
                if let Some(msg) = messages.get_mut(idx) {
                    compact_bulky_tool_message(msg);
                }
            }
        }
        if high_pressure || leaving_akv {
            compact_old_tool_outputs(messages);
        }
        latched.clear();
        *akv_ever_dropped = false;
        None
    }
}

fn compact_bulky_tool_message(msg: &mut Value) {
    if msg.get("role").and_then(Value::as_str) != Some("tool") {
        return;
    }
    if let Some(text) = msg.get("content").and_then(Value::as_str) {
        if text.len() > 600 {
            let mut end = 400.min(text.len());
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            let compacted = format!(
                "{}\n... [compacted earlier tool output ({} bytes)]",
                &text[..end],
                text.len()
            );
            msg["content"] = Value::String(compacted);
        }
    }
}

/// Compact bulky older `role: "tool"` outputs when approaching the active model's context ceiling,
/// keeping the system prompt and recent 8 messages intact.
fn compact_old_tool_outputs(messages: &mut [Value]) {
    let keep_tail = 8usize;
    if messages.len() <= keep_tail + 1 {
        return;
    }
    let cutoff = messages.len() - keep_tail;
    for msg in &mut messages[1..cutoff] {
        compact_bulky_tool_message(msg);
    }
}

fn pick_initial_model(cfg: &AcpConfig, live_health: Option<&HealthInfo>) -> String {
    if let Some(ref explicit) = cfg.default_model {
        return explicit.clone();
    }
    if let Some(h) = live_health {
        return h.model.clone();
    }
    if let Some(m) = cfg.catalog.iter().find(|c| c.on_disk) {
        return m.id.clone();
    }
    if let Some(m) = cfg.catalog.first() {
        return m.id.clone();
    }
    "attached".to_owned()
}

fn build_model_options(
    catalog: &[CatalogModelInfo],
    live_health: Option<&HealthInfo>,
    current_model: &str,
) -> Vec<Value> {
    let mut opts = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    if let Some(h) = live_health {
        let in_cat = catalog.iter().any(|c| c.id.eq_ignore_ascii_case(&h.model));
        if !in_cat {
            opts.push(json!({
                "value": h.model,
                "name": format!("{} [running]", h.model),
            }));
            seen.push(h.model.to_ascii_lowercase());
        }
    }

    for c in catalog.iter().filter(|c| c.on_disk) {
        let running = live_health.is_some_and(|h| h.model.eq_ignore_ascii_case(&c.id));
        let tag = if running {
            "running"
        } else if c.ark_gdn_dir.is_some() {
            "on disk + Ark-GDN"
        } else {
            "on disk"
        };
        opts.push(json!({
            "value": c.id,
            "name": format!("{} [{tag}]", c.display_name),
        }));
        seen.push(c.id.to_ascii_lowercase());
    }

    for c in catalog.iter().filter(|c| !c.on_disk) {
        opts.push(json!({
            "value": c.id,
            "name": format!("{} [pull required]", c.display_name),
        }));
        seen.push(c.id.to_ascii_lowercase());
    }

    if !seen.iter().any(|s| s == &current_model.to_ascii_lowercase()) {
        opts.insert(
            0,
            json!({
                "value": current_model,
                "name": current_model,
            }),
        );
    }
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn akv_rolling_tool_drop_retains_latest_k_and_never_mutates_messages() {
        let mut msgs = vec![
            json!({"role": "system", "content": "You are a helpful coding assistant."}),
            json!({"role": "user", "content": "Inspect the codebase."}),
        ];
        let mut expected_tool_indices = Vec::new();
        for round in 0..16 {
            msgs.push(json!({
                "role": "assistant",
                "reasoning_content": format!("plan round {round}"),
                "content": "",
                "tool_calls": [{"id": format!("c{round}"), "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }));
            expected_tool_indices.push(msgs.len());
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": format!("c{round}"),
                "content": format!("tool output payload #{round} {}", "x".repeat(800)),
            }));
        }
        let original_snapshot = msgs.clone();
        let mut latched = Vec::new();

        // Keeping latest 12 drops only the oldest 4 tool outputs and never touches non-tool turns.
        let ops = plan_akv_tool_drops(&msgs, &mut latched, AKV_KEEP_RECENT_TOOL_OUTPUTS)
            .expect("16 tool outputs > 12 must emit AKV drops");
        assert!(ops.repos);
        assert_eq!(ops.drop_message_indices, expected_tool_indices[..4]);
        assert_eq!(msgs, original_snapshot, "AKV must never mutate append-only messages");
        for &idx in &ops.drop_message_indices {
            assert_eq!(msgs[idx]["role"], "tool");
        }

        // Next round appends another assistant + tool turn: dropped set grows monotonically by 1.
        msgs.push(json!({"role": "assistant", "reasoning_content": "next", "content": ""}));
        expected_tool_indices.push(msgs.len());
        msgs.push(json!({"role": "tool", "tool_call_id": "c16", "content": "payload #16"}));
        let ops2 = plan_akv_tool_drops(&msgs, &mut latched, AKV_KEEP_RECENT_TOOL_OUTPUTS).unwrap();
        assert_eq!(ops2.drop_message_indices, expected_tool_indices[..5]);

        // High context pressure tightens to latest 4 without mutating messages, and stays latched
        // even if a later turn drops back to normal keep_recent=12.
        let ops3 = plan_akv_tool_drops(&msgs, &mut latched, AKV_PRESSURE_KEEP_TOOL_OUTPUTS).unwrap();
        assert_eq!(ops3.drop_message_indices, expected_tool_indices[..13]);
        let ops4 = plan_akv_tool_drops(&msgs, &mut latched, AKV_KEEP_RECENT_TOOL_OUTPUTS).unwrap();
        assert_eq!(
            ops4.drop_message_indices,
            expected_tool_indices[..13],
            "previously dropped tool indices must stay latched for prefix stability"
        );
    }

    #[test]
    fn akv_detects_images_and_hybrid_compaction_fallback_still_works() {
        let mut msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}),
        ];
        assert!(messages_contain_images(&msgs));
        let big = "y".repeat(1200);
        msgs.push(json!({"role": "tool", "content": big}));
        for i in 0..10 {
            msgs.push(json!({"role": "user", "content": format!("u{i}")}));
        }
        compact_old_tool_outputs(&mut msgs);
        assert!(
            msgs[2]["content"]
                .as_str()
                .unwrap()
                .contains("[compacted earlier tool output"),
            "hybrid/image fallback compaction must still compact old bulky tool outputs"
        );
    }

    #[test]
    fn switching_from_akv_to_hybrid_or_pure_preserves_and_compacts_dropped_outputs_s3() {
        // Build a parallel 5-result tool batch where the oldest dropped result (index 3) sits
        // inside the last 8 messages (`messages.len() == 8`).
        let mut msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "read 5 files"}),
            json!({"role": "assistant", "content": "", "tool_calls": []}),
        ];
        for i in 0..5 {
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": format!("c{i}"),
                "content": format!("file-{i}-{}", "z".repeat(4000)),
            }));
        }
        assert_eq!(msgs.len(), 8);

        let (transport, _rx, reader_handle) = AcpTransport::spawn(io::empty(), io::sink());
        let permissions = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Code)));
        let cancel = Arc::new(AtomicBool::new(false));
        let mcp_hub = Arc::new(
            McpHub::start(
                format!("s3_test_{}", std::process::id()),
                Path::new("/tmp"),
                Path::new("/bin/true"),
                &[],
                transport,
                Arc::clone(&permissions),
                Arc::clone(&cancel),
            )
            .unwrap(),
        );
        let repl = Arc::new(Mutex::new(PythonRepl::new(
            PathBuf::from("/tmp"),
            mcp_hub.sock_path().to_path_buf(),
            mcp_hub.bin_dir().to_path_buf(),
        )));
        let _h_tmp = tempfile::tempdir().unwrap();
        let harness = Arc::new(Mutex::new(
            ContinualHarness::open(_h_tmp.path(), Path::new("/tmp")).unwrap(),
        ));

        let mut st = SessionState {
            id: "s-test".to_owned(),
            cwd: PathBuf::from("/tmp"),
            model_id: "qwen3-dense-a".to_owned(),
            thought_level: ThoughtLevel::On,
            runtime: RuntimeMode::Bash,
            preset: "auto".to_owned(),
            ark_gdn: "off".to_owned(),
            permissions,
            mcp_hub,
            repl,
            harness,
            last_emitted_harness_hash: 0,
            subagents: SubagentManager::new(),
            messages: msgs,
            akv_dropped_indices: Vec::new(),
            akv_ever_dropped: false,
            system_prompt_runtime: RuntimeMode::Bash,
            active_prompt: Arc::new(AtomicBool::new(false)),
            current_cancel: cancel,
            last_prompt_tokens: 7000,
            last_max_ctx: 8192,
            compaction_cooldown_rounds: 0,
        };

        // High-pressure pure-attention turn keeps 4 tool results -> latches index 3.
        let ops = prepare_turn_context_policy(
            &mut st.messages,
            &mut st.akv_dropped_indices,
            &mut st.akv_ever_dropped,
            true,
            true,
        )
        .expect("high-pressure 5-result batch must drop oldest tool index");
        assert_eq!(ops.drop_message_indices, vec![3]);
        assert!(st.akv_ever_dropped);
        assert!(st.messages[3]["content"].as_str().unwrap().len() > 4000);

        // Pure-to-pure model switch (and ark_gdn config change) must preserve latched drops so the
        // oversized message is NOT restored on the next turn even when high_pressure is now false.
        apply_config_change(&mut st, "model", "qwen3-dense-b").unwrap();
        assert_eq!(st.akv_dropped_indices, vec![3]);
        let ops_pure2 = prepare_turn_context_policy(
            &mut st.messages,
            &mut st.akv_dropped_indices,
            &mut st.akv_ever_dropped,
            true,
            false,
        )
        .expect("pure-to-pure model switch must retain latched drops");
        assert_eq!(ops_pure2.drop_message_indices, vec![3]);

        // Switching to a hybrid model (`use_akv = false`) must compact index 3 even though it lies
        // inside the last 8 messages (`messages.len() == 8`), and then clear the latch.
        apply_config_change(&mut st, "ark_gdn", "on").unwrap();
        assert_eq!(st.akv_dropped_indices, vec![3]);
        let hyb_ops = prepare_turn_context_policy(
            &mut st.messages,
            &mut st.akv_dropped_indices,
            &mut st.akv_ever_dropped,
            false,
            false,
        );
        assert!(hyb_ops.is_none());
        assert!(!st.akv_ever_dropped);
        assert!(st.akv_dropped_indices.is_empty());
        assert!(
            st.messages[3]["content"]
                .as_str()
                .unwrap()
                .contains("[compacted earlier tool output"),
            "leaving AKV for hybrid must compact previously dropped recent tool output regardless of 8-message cutoff"
        );
        // Untouched recent tool result (index 4) remains intact.
        assert!(st.messages[4]["content"].as_str().unwrap().len() > 4000);
        let _ = reader_handle.join();
    }

    #[test]
    fn akv_boundary_rejection_retries_once_with_emptied_payloads_and_preserves_history_s8() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_bodies);

        let srv = thread::spawn(move || {
            for attempt in 0..2 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let header_end;
                loop {
                    let n = sock.read(&mut buf).unwrap();
                    assert!(n > 0);
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = pos + 4;
                        break;
                    }
                }
                let hdr = String::from_utf8_lossy(&raw[..header_end]);
                let content_len: usize = hdr
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while raw.len() < header_end + content_len {
                    let n = sock.read(&mut buf).unwrap();
                    assert!(n > 0);
                    raw.extend_from_slice(&buf[..n]);
                }
                let body: Value =
                    serde_json::from_slice(&raw[header_end..header_end + content_len]).unwrap();
                seen_srv.lock().unwrap().push(body);

                if attempt == 0 {
                    let err_json = r#"{"error":{"message":"cache_ops.drop_message_indices[3]: payload span 12..88 crosses a BPE token boundary and cannot be dropped cleanly without damaging template framing","type":"invalid_request_error"}}"#;
                    let resp = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err_json.len(),
                        err_json
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                } else {
                    let sse = concat!(
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered ok\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1512,\"completion_tokens\":2,\"total_tokens\":1514}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                }
            }
        });

        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "read file"}),
            json!({"role": "assistant", "content": ""}),
            json!({"role": "tool", "tool_call_id": "c0", "content": "1: hello\n[1 lines shown]"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "recent tool output"}),
        ];
        let original_messages = messages.clone();
        let ops = AkvRequestCacheOps {
            drop_message_indices: vec![3],
            repos: true,
        };
        let base_url = format!("http://{addr}");
        let req = ChatRequest {
            base_url: &base_url,
            model: "qwen3-dense",
            messages: &messages,
            tools: &[],
            enable_thinking: true,
            reasoning_effort: None,
            temperature: 0.2,
            max_tokens: 512,
            timeout_secs: 15,
            cache_ops: Some(&ops),
        };

        let mut streamed = String::new();
        let resp =
            stream_chat_with_akv_fallback(&req, None, |_| {}, |chunk| streamed.push_str(chunk))
                .expect("BPE boundary rejection must recover via emptied-payload retry");
        srv.join().unwrap();

        assert_eq!(resp.content, "recovered ok");
        assert_eq!(streamed, "recovered ok");
        assert_eq!(
            messages, original_messages,
            "session messages must never be mutated by fallback retry"
        );

        let recorded = seen_bodies.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(
            recorded[0]["cache_ops"]["drop_message_indices"],
            json!([3]),
            "first attempt sends original cache_ops"
        );
        assert_eq!(
            recorded[0]["messages"][3]["content"],
            json!("1: hello\n[1 lines shown]")
        );
        assert!(
            recorded[1].get("cache_ops").is_none(),
            "fallback retry omits cache_ops"
        );
        assert_eq!(
            recorded[1]["messages"][3]["content"],
            json!(""),
            "fallback retry empties only the selected dropped payload"
        );
        assert_eq!(
            recorded[1]["messages"][4]["content"],
            json!("recent tool output"),
            "non-dropped payloads stay intact on fallback retry"
        );

        // Non-boundary errors and mid-stream errors must never trigger automatic retry.
        assert!(is_akv_boundary_rejection(
            "cache_ops.drop_message_indices[3]: payload span 12..88 crosses a BPE token boundary and cannot be dropped cleanly without damaging template framing"
        ));
        assert!(!is_akv_boundary_rejection(
            "m3tis serve error: cache_ops.drop_message_indices[3]: payload span 12..88 crosses a BPE token boundary"
        ));
        assert!(!is_akv_boundary_rejection(
            "effective prompt length 9000 exceeds max_ctx 8192"
        ));
    }

    #[test]
    fn runtime_switch_keeps_system_prompt_immutable_after_first_turn() {
        let (transport, _rx, reader_handle) = AcpTransport::spawn(io::empty(), io::sink());
        let permissions = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Code)));
        let cancel = Arc::new(AtomicBool::new(false));
        let mcp_hub = Arc::new(
            McpHub::start(
                format!("rt_prefix_{}", std::process::id()),
                Path::new("/tmp"),
                Path::new("/bin/true"),
                &[],
                transport,
                Arc::clone(&permissions),
                Arc::clone(&cancel),
            )
            .unwrap(),
        );
        let repl = Arc::new(Mutex::new(PythonRepl::new(
            PathBuf::from("/tmp"),
            mcp_hub.sock_path().to_path_buf(),
            mcp_hub.bin_dir().to_path_buf(),
        )));
        let _h_tmp = tempfile::tempdir().unwrap();
        let harness = Arc::new(Mutex::new(
            ContinualHarness::open(_h_tmp.path(), Path::new("/tmp")).unwrap(),
        ));

        let mut st = SessionState {
            id: "rt-test".to_owned(),
            cwd: PathBuf::from("/tmp"),
            model_id: "m".to_owned(),
            thought_level: ThoughtLevel::Max,
            runtime: RuntimeMode::Bash,
            preset: "auto".to_owned(),
            ark_gdn: "auto".to_owned(),
            permissions,
            mcp_hub,
            repl,
            harness,
            last_emitted_harness_hash: 0,
            subagents: SubagentManager::new(),
            messages: Vec::new(),
            akv_dropped_indices: Vec::new(),
            akv_ever_dropped: false,
            system_prompt_runtime: RuntimeMode::Bash,
            active_prompt: Arc::new(AtomicBool::new(false)),
            current_cancel: cancel,
            last_prompt_tokens: 0,
            last_max_ctx: 32_768,
            compaction_cooldown_rounds: 0,
        };
        st.ensure_system_prompt();
        assert_eq!(st.messages.len(), 1);
        assert!(
            st.messages[0]["content"]
                .as_str()
                .unwrap()
                .contains("Active code runtime: bash")
        );

        // Pre-turn-1 switch updates messages[0] cleanly with no pending notice.
        apply_config_change(&mut st, "runtime", "python").unwrap();
        assert!(
            st.messages[0]["content"]
                .as_str()
                .unwrap()
                .contains("Active code runtime: python")
        );
        assert!(st.take_runtime_switch_notice().is_none());

        // Record turn 1; messages[0] is now frozen for KV prefix cache reuse.
        let frozen_sys = st.messages[0].clone();
        st.messages.push(json!({"role": "user", "content": "turn 1"}));
        st.messages.push(json!({"role": "assistant", "content": "ok 1"}));

        // Toggling python -> bash -> python before turn 2 produces no notice and preserves messages[0].
        apply_config_change(&mut st, "runtime", "bash").unwrap();
        apply_config_change(&mut st, "runtime", "python").unwrap();
        assert_eq!(st.messages[0], frozen_sys);
        assert!(st.take_runtime_switch_notice().is_none());

        // Switching python -> both after turn 1 keeps messages[0] byte-identical and yields notice.
        apply_config_change(&mut st, "runtime", "both").unwrap();
        st.ensure_system_prompt();
        assert_eq!(st.messages[0], frozen_sys);
        let notice = st
            .take_runtime_switch_notice()
            .expect("mid-session runtime switch must emit append-only notice");
        assert!(notice.contains("Runtime switched to 'both'"));
        assert!(st.take_runtime_switch_notice().is_none());

        // ThoughtLevel::Max is exposed in config_options_json.
        let opts = st.config_options_json(&[], None);
        let tl_opts = opts
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["id"] == "thought_level")
            .unwrap()["options"]
            .as_array()
            .unwrap();
        assert!(tl_opts.iter().any(|o| o["value"] == "max"));

        let _ = reader_handle.join();
    }

    #[test]
    fn compaction_split_preserves_alternation_and_never_orphans_tools_or_images() {
        // Case 1: Multi-turn history with an injected read_file image user message right after a tool.
        let msgs = vec![
            json!({"role": "system", "content": "SYS"}),
            json!({"role": "user", "content": "turn 1"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": "Image a.png"}),
            json!({"role": "user", "content": [{"type": "text", "text": "Image a.png:"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}),
            json!({"role": "assistant", "content": "saw image"}),
            json!({"role": "user", "content": "turn 2"}),
            json!({"role": "assistant", "content": "ans 2"}),
            json!({"role": "user", "content": "turn 3"}),
            json!({"role": "assistant", "content": "ans 3"}),
            json!({"role": "user", "content": "turn 4"}),
        ];
        // min_keep_tail = 0 returns None safely without indexing out of bounds.
        assert_eq!(find_safe_compaction_split(&msgs, 0), None);

        // With min_keep_tail = 6 (target = 5), index 4 is an injected image message preceded by
        // `tool`, so split skips index 4 and lands on the assistant boundary at index 5.
        let split = find_safe_compaction_split(&msgs, 6).expect("split found");
        assert_eq!(split, 5);
        assert_ne!(split, 3, "must never split on tool message");
        assert_ne!(split, 4, "must never detach image message from its read_file tool result");

        // With min_keep_tail = 4 -> target = 7; lands cleanly on genuine user turn at index 6.
        let split_u = find_safe_compaction_split(&msgs, 4).expect("user split");
        assert_eq!(split_u, 6);
        let rebuilt = rebuild_compacted_messages(
            &msgs,
            split_u,
            "Summary of turn 1.",
            Some(Path::new("/tmp/transcript-1.json")),
        );
        assert_eq!(rebuilt[0], msgs[0]);
        assert_eq!(rebuilt[1]["role"], "user");
        assert_eq!(rebuilt[2]["role"], "assistant");
        assert!(
            rebuilt[2]["content"]
                .as_str()
                .unwrap()
                .contains("/tmp/transcript-1.json")
        );
        assert_eq!(rebuilt[3], msgs[6]);
        // Verify no consecutive user messages and no orphaned tool messages.
        for w in rebuilt.windows(2) {
            assert!(
                !(w[0]["role"] == "user" && w[1]["role"] == "user"),
                "consecutive user messages: {rebuilt:?}"
            );
        }

        // Case 2: Single huge turn with 1 user prompt and 6 tool rounds.
        let mut single = vec![
            json!({"role": "system", "content": "SYS"}),
            json!({"role": "user", "content": "big task"}),
        ];
        for i in 0..6 {
            single.push(json!({"role": "assistant", "content": "", "tool_calls": [{"id": format!("c{i}")}]}));
            single.push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": format!("out {i}")}));
        }
        let split_s = find_safe_compaction_split(&single, 4).expect("assistant split");
        assert_eq!(single[split_s]["role"], "assistant");
        let rebuilt_s = rebuild_compacted_messages(
            &single,
            split_s,
            "Completed steps 0..3.",
            Some(Path::new("/tmp/transcript-2.json")),
        );
        assert_eq!(rebuilt_s[0], single[0]);
        assert_eq!(rebuilt_s[1]["role"], "user");
        assert_eq!(rebuilt_s[2]["role"], "assistant");
        assert_eq!(rebuilt_s[3]["role"], "tool");
    }

    #[test]
    fn active_fold_preserve_tail_keeps_near_tail_and_skips_when_covering_history_s4() {
        // Multi-turn history: turn 1 (user+assistant), then turn 2 with 10 tool rounds (26 msgs total).
        let mut msgs = vec![
            json!({"role": "system", "content": "SYS"}),
            json!({"role": "user", "content": "turn 1"}),
            json!({"role": "assistant", "content": "ans 1"}),
            json!({"role": "user", "content": "turn 2"}),
        ];
        for i in 0..11 {
            msgs.push(json!({"role": "assistant", "content": "", "tool_calls": [{"id": format!("c{i}")}]}));
            msgs.push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": format!("out {i}")}));
        }
        assert_eq!(msgs.len(), 26);

        // S4: preserve_tail=2 must split at the nearest assistant boundary (index 24), NOT jump
        // back to turn 2's user message at index 3!
        let split = find_active_fold_split(&msgs, 2).expect("must find near-tail split");
        assert_eq!(split, 24);
        let folded = rebuild_active_folded_messages(
            &msgs,
            2,
            "Summary up to round 9.",
            None,
            &[],
            None,
            &[],
        )
        .expect("fold must succeed");
        assert_eq!(folded.len(), 4, "expected [sys, user(summary), assistant_10, tool_10], got {folded:?}");
        assert_eq!(folded[0], msgs[0]);
        assert_eq!(folded[1]["role"], "user");
        assert_eq!(folded[2], msgs[24]);
        assert_eq!(folded[3], msgs[25]);

        // S4: preserve_tail covering the whole history must return None (skip fold), NOT drop everything!
        assert!(find_active_fold_split(&msgs, 500).is_none());
        assert!(
            rebuild_active_folded_messages(&msgs, 500, "Summary", None, &[], None, &[]).is_none(),
            "preserve_tail >= len must skip folding rather than collapsing to 2 messages"
        );
    }

    #[test]
    fn image_recoverable_rejection_matches_real_m3tis_serve_errors_and_strips_all_images() {
        for real_err in [
            "prompt 70000 tokens out of range 1..65536",
            "images require at least 70000 tokens, exceeding max_ctx 65536",
            "m3tis serve error: effective prompt length 70000 exceeds max_ctx 65536",
            "request body exceeds 64 MiB",
            "write chat request: Connection reset by peer (os error 104)",
            "write chat request: Broken pipe (os error 32)",
            "HTTP 413: Payload Too Large",
            "this model does not have a vision encoder",
            "image aspect ratio 300.0 exceeds 200",
            "missing PNG IHDR or IDAT",
            "unsupported BMP compression 3 bpp=32 (only BI_RGB=0 supported)",
            "unsupported BMP bit depth 8 (expected 24 or 32)",
            "unsupported PNM maxval 65535 (expected 255)",
            "unsupported JPEG SOF marker 0xFFC9",
            "invalid deflate Huffman code",
            "invalid zlib header checksum",
            "truncated JPEG entropy stream",
            "decoded image 4000x4000 (64000000 bytes) exceeds remaining decoded-image budget (100 bytes)",
            "image has 100000000 pixels, exceeding 64000000 limit",
            "image dimensions 20000x100 out of range 1..=16384",
        ] {
            assert!(
                is_image_recoverable_rejection(real_err),
                "must match real server error: {real_err}"
            );
        }
        assert!(!is_image_recoverable_rejection("connection refused"));
        assert!(!is_image_recoverable_rejection("internal model panic"));

        // Verify EVERY Err(...) string literal in `crates/m3tis-format/src/image.rs` is matched!
        let image_rs_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../m3tis-format/src/image.rs");
        let image_src = std::fs::read_to_string(&image_rs_path)
            .expect("read m3tis-format/src/image.rs");
        let mut checked = 0usize;
        let bytes = image_src.as_bytes();
        let mut i = 0usize;
        while i + 4 < bytes.len() {
            if &bytes[i..i + 4] == b"Err(" {
                // Find the opening string literal inside this Err(...) call (within 64 bytes).
                let window_end = (i + 64).min(bytes.len());
                if let Some(q_rel) = bytes[i + 4..window_end].iter().position(|&b| b == b'"') {
                    let s_start = i + 4 + q_rel + 1;
                    let mut s_end = s_start;
                    while s_end < bytes.len() {
                        if bytes[s_end] == b'\\' && s_end + 1 < bytes.len() {
                            s_end += 2;
                            continue;
                        }
                        if bytes[s_end] == b'"' {
                            break;
                        }
                        s_end += 1;
                    }
                    let lit = &image_src[s_start..s_end];
                    // Skip I/O wrapper errors like "open {}: {e}" / "read {}: {e}" that only run on local files.
                    if !lit.starts_with("open ") && !lit.starts_with("read ") && !lit.starts_with("stat ") {
                        assert!(
                            is_image_recoverable_rejection(lit),
                            "unmatched error literal in m3tis-format/src/image.rs: {lit:?}"
                        );
                        checked += 1;
                    }
                    i = s_end + 1;
                    continue;
                }
            }
            i += 1;
        }
        assert!(
            checked >= 50,
            "expected >= 50 image.rs error literals checked, got {checked}"
        );

        let mut msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "Image a.png:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]}),
            json!({"role": "assistant", "content": "saw a"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "Image b.png:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB=="}},
            ]}),
            json!({"role": "user", "content": "follow up"}),
        ];
        assert_eq!(strip_all_images_from_history(&mut msgs), 2);
        assert!(!messages_contain_images(&msgs));
        assert!(msgs[1]["content"].as_str().unwrap().contains("Image a.png:"));
        assert!(msgs[3]["content"].as_str().unwrap().contains("Image b.png:"));
        assert_eq!(msgs[4]["content"], json!("follow up"));
    }
}
