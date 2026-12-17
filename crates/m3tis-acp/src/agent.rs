//! ACP v1 agent dispatcher, per-session state, static prompt builder, and agent loop.

use crate::acp::{AcpTransport, IncomingRpc};
use crate::daemon::{EngineManager, EngineSelection, HealthInfo};
use crate::llm::{AkvRequestCacheOps, ChatRequest, LlmResponse, stream_chat_completion};
use crate::mcp_hub::{McpHub, McpServerSpec, PermissionState};
use crate::repl::PythonRepl;
use crate::tools::{ToolExecCtx, describe_tool_call, execute_tool, tool_definitions};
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
/// Under high context pressure (>=82% of `max_ctx`), tighten the pure-attention AKV tool window
/// while still preserving the 4 most recent tool outputs and all non-tool turns.
const AKV_PRESSURE_KEEP_TOOL_OUTPUTS: usize = 4;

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
}

impl SessionState {
    fn ensure_system_prompt(&mut self) {
        let prompt = build_static_system_prompt(
            &self.cwd,
            self.runtime,
            self.mcp_hub.server_names(),
            self.mcp_hub.tool_count(),
        );
        if self.messages.is_empty() {
            self.messages.push(json!({
                "role": "system",
                "content": prompt,
            }));
            self.system_prompt_runtime = self.runtime;
        } else if self.system_prompt_runtime != self.runtime {
            self.messages[0] = json!({
                "role": "system",
                "content": prompt,
            });
            self.system_prompt_runtime = self.runtime;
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
                    { "value": "high", "name": "High" }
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
                        messages: Vec::new(),
                        akv_dropped_indices: Vec::new(),
                        akv_ever_dropped: false,
                        system_prompt_runtime: w_cfg.default_runtime,
                        active_prompt: Arc::new(AtomicBool::new(false)),
                        current_cancel: cancel,
                        last_prompt_tokens: 0,
                        last_max_ctx: live_health.as_ref().map_or(65_536, |h| h.max_ctx),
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
            st.ensure_system_prompt();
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

    let (session_id, sel, cwd, mcp_hub, permissions, repl) = {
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
        )
    };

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
    let (user_msg, resource_warnings) = build_user_message(prompt_blocks, ready.health.vision);
    for warn in resource_warnings {
        transport.send_thought_chunk(&session_id, &format!("[context note] {warn}\n"));
    }
    {
        let mut st = sess_arc.lock().map_err(|_| "session lock poisoned")?;
        st.last_max_ctx = ready.health.max_ctx;
        st.ensure_system_prompt();
        st.messages.push(user_msg);
    }

    let max_output_tokens = cfg
        .catalog
        .iter()
        .find(|c| c.id.eq_ignore_ascii_case(&ready.health.model))
        .map(|c| c.max_output_tokens)
        .unwrap_or(16_384)
        .min(ready.health.max_ctx / 2)
        .max(1024);

    // 3. Multi-step tool loop.
    for _round in 0..MAX_TOOL_ROUNDS {
        if cancel.load(Ordering::Acquire) {
            mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
            return Ok("cancelled");
        }

        let (messages_snapshot, cache_ops, runtime, thought_level, max_ctx) = {
            let mut st_guard = sess_arc.lock().map_err(|_| "session lock poisoned")?;
            let st = &mut *st_guard;
            st.ensure_system_prompt();
            let high_pressure =
                st.last_prompt_tokens > 0 && st.last_prompt_tokens * 100 >= st.last_max_ctx * 82;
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

        let tools_schema = tool_definitions(runtime);
        let (enable_thinking, reasoning_effort) = thought_level.to_llm_flags();
        let req = ChatRequest {
            base_url: &ready.base_url,
            model: &ready.health.model,
            messages: &messages_snapshot,
            tools: &tools_schema,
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

        let llm_res = stream_chat_with_akv_fallback(
            &req,
            Some(cancel),
            move |chunk| tr_r.send_thought_chunk(&sid_r, chunk),
            move |chunk| tr_c.send_message_chunk(&sid_c, chunk),
        );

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
                Ok(v) => v,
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

            let outcome = execute_tool(&exec_ctx, &tc.id, &tc.name, &parsed_args);
            let status = if outcome.ok { "completed" } else { "failed" };
            transport.send_tool_call_update(
                &session_id,
                &tc.id,
                status,
                outcome.acp_content,
                None,
            );

            if let Ok(mut st) = sess_arc.lock() {
                st.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": outcome.model_output,
                }));
            }
        }

        if cancelled_mid_batch || cancel.load(Ordering::Acquire) {
            // Settle all in-flight MCP updates BEFORE acknowledging cancellation (S13).
            mcp_hub.wait_in_flight_settled(Duration::from_secs(3));
            return Ok("cancelled");
        }
    }

    Ok("max_turn_requests")
}

/// Build a strictly static system prompt prefix (zero timestamps, zero MCP schemas)
/// so M3TiS KV prefix caching hits across every turn of the session.
fn build_static_system_prompt(
    cwd: &Path,
    runtime: RuntimeMode,
    mcp_servers: &[String],
    mcp_tool_count: usize,
) -> String {
    let mut s = format!(
        "You are M3TiS, a local coding agent running in {}.\n\
         Be concise, direct, and verify changes before claiming they work.\n\n\
         Tools:\n\
         - Use read_file, edit_file, and write_file for reading and editing files (edit_file requires an exact unique match unless replace_all=true).\n",
        cwd.display()
    );
    if runtime.has_bash() {
        s.push_str(
            "- Use bash for git, rg, builds, tests, and Unix pipelines. Prefer rg over grep.\n",
        );
    }
    if runtime.has_python() {
        s.push_str(
            "- Use python for stateful exploration, data processing, and scripting in a persistent Python/IPython REPL (variables and imports persist across calls).\n",
        );
    }

    if mcp_tool_count > 0 {
        let servers_list = mcp_servers.join(", ");
        s.push_str(&format!(
            "\nExternal MCP tools ({mcp_tool_count} tools across servers: {servers_list}) are exposed via the local control plane (kept out of this prompt to preserve context):\n"
        ));
        if runtime.has_bash() {
            s.push_str(
                "- In bash, use `m3tis-tool` (already on PATH):\n\
                   `m3tis-tool list` | `m3tis-tool search <query>` | `m3tis-tool schema <name>` | `m3tis-tool call <name> '<json>'`\n\
                   Pipe outputs freely through jq, rg, python3, or shell loops in a single turn.\n",
            );
        }
        if runtime.has_python() {
            s.push_str(
                "- In python, use the preloaded `tools` object:\n\
                   `tools.list()`, `tools.search(q)`, `tools.schema(name)`, `tools.call(name, **kwargs)`.\n",
            );
        }
    }
    s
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
            messages: msgs,
            akv_dropped_indices: Vec::new(),
            akv_ever_dropped: false,
            system_prompt_runtime: RuntimeMode::Bash,
            active_prompt: Arc::new(AtomicBool::new(false)),
            current_cancel: cancel,
            last_prompt_tokens: 7000,
            last_max_ctx: 8192,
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
}
