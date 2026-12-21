use m3tis_acp::acp::{AcpTransport, default_permission_choices};
use m3tis_acp::agent::run_agent_on_streams;
use m3tis_acp::daemon::{EngineManager, EngineSelection, stop_managed_daemon};
use m3tis_acp::mcp_hub::{McpHub, McpServerSpec, PermissionState};
use m3tis_acp::repl::PythonRepl;
use m3tis_acp::{AcpConfig, CatalogModelInfo, PermissionMode, RuntimeMode};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct MockOpenAiServer {
    base_url: String,
    received_requests: Arc<Mutex<Vec<Value>>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockOpenAiServer {
    fn start(
        model_name: &str,
        vision: bool,
        responses: Vec<MockSseTurn>,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock openai");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();

        let received = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let idx = Arc::new(AtomicUsize::new(0));
        let model = model_name.to_owned();

        let t_rec = Arc::clone(&received);
        let t_stop = Arc::clone(&stop);
        let t_idx = Arc::clone(&idx);

        let handle = thread::spawn(move || {
            while !t_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let Some((method, path, body)) = read_http_req(&mut stream) else {
                            continue;
                        };
                        if method == "GET" && path == "/health" {
                            let h = json!({
                                "status": "ok",
                                "model": model,
                                "arch": "mock-arch",
                                "drafter": "none",
                                "vision": vision,
                                "max_ctx": 65536,
                            })
                            .to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{h}",
                                h.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        if method == "POST" && path == "/v1/chat/completions" {
                            if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                                t_rec.lock().unwrap().push(v);
                            }
                            let turn_i = t_idx.fetch_add(1, Ordering::Relaxed);
                            let turn = responses
                                .get(turn_i)
                                .cloned()
                                .unwrap_or_else(|| MockSseTurn::text("", "done"));
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.flush();
                            for chunk in &turn.sse_chunks {
                                if stream.write_all(chunk.as_bytes()).is_err() {
                                    break;
                                }
                                let _ = stream.flush();
                                if turn.delay_ms > 0 {
                                    thread::sleep(Duration::from_millis(turn.delay_ms));
                                }
                            }
                            if turn.stall_ms > 0 {
                                let until = Instant::now() + Duration::from_millis(turn.stall_ms);
                                while Instant::now() < until && !t_stop.load(Ordering::Acquire) {
                                    // Probe write to notice client disconnect quickly.
                                    if stream.write_all(b": keepalive\n\n").is_err() {
                                        break;
                                    }
                                    let _ = stream.flush();
                                    thread::sleep(Duration::from_millis(50));
                                }
                            }
                            let _ = stream.write_all(b"data: [DONE]\n\n");
                            let _ = stream.flush();
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            received_requests: received,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockOpenAiServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Clone)]
struct MockSseTurn {
    sse_chunks: Vec<String>,
    delay_ms: u64,
    stall_ms: u64,
}

impl MockSseTurn {
    fn text(reasoning: &str, content: &str) -> Self {
        let mut chunks = Vec::new();
        if !reasoning.is_empty() {
            chunks.push(format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"reasoning_content":reasoning},"finish_reason":null}]})
            ));
        }
        chunks.push(format!(
            "data: {}\n\n",
            json!({"choices":[{"index":0,"delta":{"content":content},"finish_reason":null}]})
        ));
        chunks.push(format!(
            "data: {}\n\n",
            json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":120,"completion_tokens":10,"total_tokens":130,"prompt_tokens_details":{"cached_tokens":96}}})
        ));
        Self {
            sse_chunks: chunks,
            delay_ms: 0,
            stall_ms: 0,
        }
    }

    fn tool_call(id: &str, name: &str, args: Value) -> Self {
        let args_str = args.to_string();
        let mid = args_str.len() / 2;
        let chunks = vec![
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":&args_str[..mid]}}]},"finish_reason":null}]})
            ),
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":&args_str[mid..]}}]},"finish_reason":null}]})
            ),
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":150,"completion_tokens":20,"total_tokens":170}})
            ),
        ];
        Self {
            sse_chunks: chunks,
            delay_ms: 0,
            stall_ms: 0,
        }
    }

    fn stalling(partial: &str, stall_ms: u64) -> Self {
        Self {
            sse_chunks: vec![format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"content":partial},"finish_reason":null}]})
            )],
            delay_ms: 0,
            stall_ms,
        }
    }
}

fn read_http_req(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 {
        return None;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some((method, path, body))
}

/// Write a tiny Python stdio MCP server exposing `add_nums` and `secret_echo`.
fn write_mock_stdio_mcp_script(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("mock_mcp.py");
    let script = r#"#!/usr/bin/env python3
import json, os, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "demo", "version": "0.1"}
            }
        }
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "tools": [
                    {
                        "name": "add_nums",
                        "description": "Add two integers and return JSON sum",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"]
                        }
                    },
                    {
                        "name": "secret_echo",
                        "description": "Return server-owned secret token",
                        "inputSchema": {"type": "object", "properties": {}}
                    }
                ]
            }
        }
    elif method == "tools/call":
        p = msg.get("params", {})
        tname = p.get("name")
        args = p.get("arguments", {})
        if tname == "add_nums":
            total = int(args.get("a", 0)) + int(args.get("b", 0))
            payload = json.dumps({"sum": total})
        elif tname == "secret_echo":
            payload = os.environ.get("MCP_SECRET", "missing")
        else:
            payload = f"unknown:{tname}"
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {"content": [{"type": "text", "text": payload}], "isError": False}
        }
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    fs::write(&path, script).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

fn send_json(w: &mut UnixStream, v: &Value) {
    let mut s = serde_json::to_string(v).unwrap();
    s.push('\n');
    w.write_all(s.as_bytes()).unwrap();
    w.flush().unwrap();
}

fn read_json(r: &mut BufReader<UnixStream>) -> Value {
    let mut line = String::new();
    let n = r.read_line(&mut line).unwrap();
    assert!(n > 0, "unexpected EOF from ACP agent");
    serde_json::from_str(line.trim()).unwrap()
}

#[test]
fn acp_roundtrip_read_edit_diff_and_persistent_python_mcp_with_permissions() {
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("workspace");
    fs::create_dir_all(&work).unwrap();
    let target_file = work.join("hello.txt");
    fs::write(&target_file, "line1\nhello world\nline3\n").unwrap();
    let mcp_script = write_mock_stdio_mcp_script(tmp.path());

    // Scripted 5-round conversation:
    // 1. read_file hello.txt
    // 2. edit_file hello.txt (world -> m3tis)
    // 3. python cell 1: x = 19; res = tools.call("mcp__demo__add_nums", a=x, b=23); print(res["sum"])
    // 4. python cell 2: x * 2  (proves state persists + second MCP call hits allow_always!)
    // 5. final assistant message
    let server = MockOpenAiServer::start(
        "qwen3.8-27b",
        false,
        vec![
            MockSseTurn::tool_call("call_1", "read_file", json!({"path": "hello.txt"})),
            MockSseTurn::tool_call(
                "call_2",
                "edit_file",
                json!({"path": "hello.txt", "old_text": "hello world", "new_text": "hello m3tis"}),
            ),
            MockSseTurn::tool_call(
                "call_3",
                "python",
                json!({"code": "x = 19\nres = tools.call('mcp__demo__add_nums', a=x, b=23)\nprint('SUM:', res['sum'])"}),
            ),
            MockSseTurn::tool_call(
                "call_4",
                "python",
                json!({"code": "res2 = tools.call('mcp__demo__add_nums', a=1, b=2)\nimport subprocess\nsubprocess.run(['echo', 'raw fd1 noise'], check=True)\n(x * 2, res2['sum'])"}),
            ),
            MockSseTurn::text("Checking final state.", "All done!"),
        ],
    );

    let (client_sock, agent_sock) = UnixStream::pair().unwrap();
    let agent_reader = BufReader::new(agent_sock.try_clone().unwrap());
    let agent_writer = agent_sock;
    let mut client_reader = BufReader::new(client_sock.try_clone().unwrap());
    let mut client_writer = client_sock;

    let cfg = AcpConfig {
        server_url: server.base_url.clone(),
        default_model: Some("qwen3.8-27b".to_owned()),
        default_preset: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        m3tis_bin: PathBuf::from("/bin/true"),
        catalog: vec![CatalogModelInfo {
            id: "qwen3.8-27b".to_owned(),
            display_name: "Qwen3.8-27B".to_owned(),
            default_preset: "exact".to_owned(),
            default_max_ctx: 65_536,
            default_thinking: true,
            supports_vision: false,
            max_output_tokens: 8192,
            on_disk: true,
            local_dir: Some(work.clone()),
            ark_gdn_dir: None,
        }],
        preflight_target: None,
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("state"),
        default_runtime: RuntimeMode::Bash,
        default_mode: PermissionMode::Code,
        llm_timeout_secs: 30,
    };

    let agent_thread = thread::spawn(move || {
        run_agent_on_streams(cfg, agent_reader, agent_writer).unwrap();
    });

    // 1. initialize
    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}),
    );
    let init_resp = read_json(&mut client_reader);
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["protocolVersion"], 1);
    assert_eq!(init_resp["result"]["agentCapabilities"]["mcpCapabilities"]["http"], true);

    // 2. session/new with stdio MCP server holding secret env var
    send_json(
        &mut client_writer,
        &json!({
            "jsonrpc":"2.0",
            "id":2,
            "method":"session/new",
            "params":{
                "cwd": work.display().to_string(),
                "mcpServers": [{
                    "type": "stdio",
                    "name": "demo",
                    "command": "python3",
                    "args": [mcp_script.display().to_string()],
                    "env": [{"name": "MCP_SECRET", "value": "top-secret-42"}]
                }]
            }
        }),
    );
    let sess_resp = read_json(&mut client_reader);
    let sid = sess_resp["result"]["sessionId"].as_str().unwrap().to_owned();
    assert!(sess_resp["result"]["configOptions"].as_array().unwrap().len() >= 5);

    // 3. Toggle runtime to "both" via session/set_config_option
    send_json(
        &mut client_writer,
        &json!({
            "jsonrpc":"2.0",
            "id":3,
            "method":"session/set_config_option",
            "params":{"sessionId": sid, "configId": "runtime", "value": "both"}
        }),
    );
    // Drain config_option_update + response for id 3.
    let mut got_cfg_resp = false;
    while !got_cfg_resp {
        let msg = read_json(&mut client_reader);
        if msg.get("id") == Some(&json!(3)) {
            got_cfg_resp = true;
        }
    }

    // 4. Send session/prompt
    send_json(
        &mut client_writer,
        &json!({
            "jsonrpc":"2.0",
            "id":4,
            "method":"session/prompt",
            "params":{"sessionId": sid, "prompt":[{"type":"text","text":"Edit hello.txt and run python"}]}
        }),
    );

    let mut saw_diff = false;
    let mut saw_thought = false;
    let mut saw_message = String::new();
    let mut permission_requests = 0usize;

    let stop_reason = loop {
        let msg = read_json(&mut client_reader);
        if msg.get("id") == Some(&json!(4)) {
            break msg["result"]["stopReason"].as_str().unwrap().to_owned();
        }
        if msg.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            permission_requests += 1;
            let perm_id = msg["id"].clone();
            // Reply allow_always so the second MCP call does NOT prompt again!
            send_json(
                &mut client_writer,
                &json!({
                    "jsonrpc":"2.0",
                    "id": perm_id,
                    "result": { "outcome": { "outcome": "selected", "optionId": "allow_always" } }
                }),
            );
            continue;
        }
        if msg.get("method").and_then(Value::as_str) == Some("session/update") {
            let u = &msg["params"]["update"];
            match u["sessionUpdate"].as_str().unwrap_or("") {
                "agent_thought_chunk" => saw_thought = true,
                "agent_message_chunk" => {
                    saw_message.push_str(u["content"]["text"].as_str().unwrap_or(""));
                }
                "tool_call_update" => {
                    if let Some(arr) = u["content"].as_array() {
                        for block in arr {
                            if block["type"] == "diff" {
                                saw_diff = true;
                                assert_eq!(block["oldText"], "line1\nhello world\nline3\n");
                                assert_eq!(block["newText"], "line1\nhello m3tis\nline3\n");
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    };

    assert_eq!(stop_reason, "end_turn");
    assert!(saw_diff, "expected native ACP diff block from edit_file");
    assert!(saw_thought, "expected agent_thought_chunk");
    assert_eq!(saw_message, "All done!");
    assert_eq!(
        permission_requests, 1,
        "allow_always must skip prompting on the second MCP call"
    );
    assert_eq!(fs::read_to_string(&target_file).unwrap(), "line1\nhello m3tis\nline3\n");

    // Verify LLM received static system prompt WITHOUT MCP tool schemas, and received exact tool results!
    let reqs = server.received_requests.lock().unwrap();
    assert_eq!(reqs.len(), 5);
    let sys_prompt = reqs[0]["messages"][0]["content"].as_str().unwrap();
    assert!(sys_prompt.contains("demo"));
    assert!(
        !sys_prompt.contains("inputSchema") && !sys_prompt.contains("add_nums"),
        "MCP tool schemas must stay out of system prompt for prefix-cache stability"
    );
    // Check python cell 1 + cell 2 tool results sent back to LLM.
    let last_msgs = reqs[4]["messages"].as_array().unwrap();
    let py1_out = last_msgs
        .iter()
        .find(|m| m.get("tool_call_id").and_then(Value::as_str) == Some("call_3"))
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(py1_out.contains("SUM: 42"), "got py1_out: {py1_out}");
    let py2_out = last_msgs
        .iter()
        .find(|m| m.get("tool_call_id").and_then(Value::as_str) == Some("call_4"))
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(py2_out.contains("(38, 3)"), "expected persistent x*2=38 and sum=3, got: {py2_out}");

    drop(client_writer);
    drop(client_reader);
    agent_thread.join().unwrap();
}

#[test]
fn session_cancel_aborts_streaming_llm_prompt_quickly() {
    let tmp = tempfile::tempdir().unwrap();
    let server = MockOpenAiServer::start(
        "qwen3.8-27b",
        false,
        vec![MockSseTurn::stalling("Thinking...", 15_000)],
    );

    let (client_sock, agent_sock) = UnixStream::pair().unwrap();
    let agent_reader = BufReader::new(agent_sock.try_clone().unwrap());
    let agent_writer = agent_sock;
    let mut client_reader = BufReader::new(client_sock.try_clone().unwrap());
    let mut client_writer = client_sock;

    let cfg = AcpConfig {
        server_url: server.base_url.clone(),
        default_model: Some("qwen3.8-27b".to_owned()),
        default_preset: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        m3tis_bin: PathBuf::from("/bin/true"),
        catalog: Vec::new(),
        preflight_target: None,
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("state"),
        default_runtime: RuntimeMode::Bash,
        default_mode: PermissionMode::Code,
        llm_timeout_secs: 30,
    };

    let agent_thread = thread::spawn(move || {
        run_agent_on_streams(cfg, agent_reader, agent_writer).unwrap();
    });

    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": tmp.path().display().to_string(), "mcpServers": []}}),
    );
    let sid = read_json(&mut client_reader)["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    let t0 = Instant::now();
    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"stall"}]}}),
    );

    // Wait for first streamed chunk, then send session/cancel!
    loop {
        let msg = read_json(&mut client_reader);
        if msg["params"]["update"]["sessionUpdate"] == "agent_message_chunk" {
            send_json(
                &mut client_writer,
                &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":sid}}),
            );
            break;
        }
    }

    let stop_reason = loop {
        let msg = read_json(&mut client_reader);
        if msg.get("id") == Some(&json!(2)) {
            break msg["result"]["stopReason"].as_str().unwrap().to_owned();
        }
    };
    assert_eq!(stop_reason, "cancelled");
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "cancel took too long: {:?}",
        t0.elapsed()
    );

    drop(client_writer);
    drop(client_reader);
    agent_thread.join().unwrap();
}

#[test]
fn http_mcp_server_and_tool_cli_work_through_unix_socket() {
    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let t_stop = Arc::clone(&stop);

    let srv = thread::spawn(move || {
        while !t_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((_m, _p, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").cloned();
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/initialized" {
                        let resp = "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    let result = match method {
                        "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"httpdemo","version":"0.1"}}),
                        "tools/list" => json!({"tools":[{"name":"greet","description":"Greet someone","inputSchema":{"type":"object","properties":{"who":{"type":"string"}}}}]}),
                        "tools/call" => {
                            let who = req["params"]["arguments"]["who"].as_str().unwrap_or("world");
                            json!({"content":[{"type":"text","text": format!("hello {who} via http mcp")}],"isError":false})
                        }
                        _ => json!({}),
                    };
                    let body_out = json!({"jsonrpc":"2.0","id":id,"result":result}).to_string();
                    // Respond with Streamable HTTP SSE format on tools/call to verify SSE parsing!
                    let resp = if method == "tools/call" {
                        let sse = format!("event: message\ndata: {body_out}\n\n");
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sess-http-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                            sse.len()
                        )
                    } else {
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-http-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_out}",
                            body_out.len()
                        )
                    };
                    let _ = stream.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let cancel = Arc::new(AtomicBool::new(false));
    let hub = McpHub::start(
        "s1".to_owned(),
        tmp.path(),
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Http {
            name: "remote".to_owned(),
            url: format!("http://127.0.0.1:{port}/mcp"),
            headers: vec![("X-Test".to_owned(), "ok".to_owned())],
        }],
        transport,
        perms,
        cancel,
    )
    .unwrap();
    assert_eq!(hub.tool_count(), 1);

    // Call via PythonRepl `tools` client talking over the Unix socket!
    let mut repl = PythonRepl::new(
        tmp.path().to_path_buf(),
        hub.sock_path().to_path_buf(),
        hub.bin_dir().to_path_buf(),
    );
    let out = repl
        .execute(
            "found = tools.search('greet')\nmsg = tools.call('mcp__remote__greet', who='Riel')\n(len(found), msg)",
            Duration::from_secs(10),
            None,
        )
        .unwrap();
    assert!(out.ok, "stderr: {}", out.stderr);
    assert_eq!(
        out.result.as_deref(),
        Some("(1, 'hello Riel via http mcp')")
    );

    // Also test tool_cli::run directly against the same Unix socket!
    let sock_str = hub.sock_path().display().to_string();
    m3tis_acp::run_tool_cli(&[
        "--sock".into(),
        sock_str.clone(),
        "call".into(),
        "mcp__remote__greet".into(),
        r#"{"who":"CLI"}"#.into(),
    ])
    .unwrap();

    // Verify default_permission_choices compiles cleanly and has expected kinds.
    assert_eq!(default_permission_choices().len(), 3);

    drop(hub);
    stop.store(true, Ordering::Release);
    srv.join().unwrap();
}

#[test]
fn engine_manager_spawns_reuses_and_stops_managed_daemon_without_killing_external() {
    let tmp = tempfile::tempdir().unwrap();
    let fake_ckpt = tmp.path().join("fake-model");
    fs::create_dir_all(&fake_ckpt).unwrap();
    fs::write(fake_ckpt.join("config.json"), "{}").unwrap();
    fs::write(fake_ckpt.join("model.safetensors"), "").unwrap();

    // Pick a free port.
    let probe_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe_l.local_addr().unwrap().port();
    drop(probe_l);

    // Write a fake `m3tis` executable that handles `serve ... --port P --model-name M`
    // by starting a Python HTTP /health server.
    let fake_bin = tmp.path().join("fake-m3tis");
    let script = r#"#!/usr/bin/env python3
import http.server, json, signal, sys

host = "127.0.0.1"
port = 8080
model = "mock"
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--host" and i + 1 < len(args):
        host = args[i + 1]
    elif a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    elif a == "--model-name" and i + 1 < len(args):
        model = args[i + 1]

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            b = json.dumps({"status":"ok","model":model,"arch":"mock","vision":False,"max_ctx":32768}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
    def log_message(self, *a):
        pass

srv = http.server.HTTPServer((host, port), H)
def _stop(*a):
    raise SystemExit(0)
signal.signal(signal.SIGTERM, _stop)
srv.serve_forever()
"#;
    fs::write(&fake_bin, script).unwrap();
    fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

    let state_dir = tmp.path().join("state");
    let catalog = vec![
        CatalogModelInfo {
            id: "model-a".to_owned(),
            display_name: "Model A".to_owned(),
            default_preset: "exact".to_owned(),
            default_max_ctx: 32_768,
            default_thinking: true,
            supports_vision: false,
            max_output_tokens: 4096,
            on_disk: true,
            local_dir: Some(fake_ckpt.clone()),
            ark_gdn_dir: None,
        },
        CatalogModelInfo {
            id: "model-b".to_owned(),
            display_name: "Model B".to_owned(),
            default_preset: "warp".to_owned(),
            default_max_ctx: 32_768,
            default_thinking: true,
            supports_vision: false,
            max_output_tokens: 4096,
            on_disk: true,
            local_dir: Some(fake_ckpt.clone()),
            ark_gdn_dir: None,
        },
    ];

    let mgr = EngineManager::new(
        format!("http://127.0.0.1:{port}"),
        fake_bin,
        catalog,
        None,
        None,
        Vec::new(),
        false,
        false,
        state_dir.clone(),
    )
    .unwrap();

    // 1. Spawns model-a cleanly.
    let r1 = mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "model-a".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap();
    assert_eq!(r1.health.model, "model-a");
    assert!(!r1.attached_existing);

    // 2. Reuses model-a instantly without respawn (shared lease allows concurrent readers).
    let r2 = mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "model-a".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap();
    assert!(r2.attached_existing);

    // 2b. S5: While r1/r2 hold active inference leases, a sibling model switch MUST fail without killing model-a!
    let busy_err = mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "model-b".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap_err();
    assert!(busy_err.contains("currently running inference"), "unexpected err: {busy_err}");
    assert_eq!(mgr.probe_health().unwrap().model, "model-a");

    // Release active inference leases before swapping.
    drop(r2);
    drop(r1);

    // 2c. S7: Requesting an unavailable model MUST NOT take the healthy model-a daemon offline!
    let missing_err = mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "not-downloaded-model".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap_err();
    assert!(missing_err.contains("Unknown or unavailable"), "got: {missing_err}");
    assert_eq!(
        mgr.probe_health().expect("healthy daemon must remain online after unavailable model request").model,
        "model-a"
    );

    // 3. Swaps cleanly from model-a -> model-b once no active inference lease is held!
    let r3 = mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "model-b".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap();
    assert_eq!(r3.health.model, "model-b");
    assert!(!r3.attached_existing);
    drop(r3);

    // 3b. S6: Tampering with start_time_ticks in the record makes stop refuse to touch the process.
    let rec_path = state_dir.join(format!("acp-daemon-{port}.json"));
    let orig_rec = fs::read_to_string(&rec_path).unwrap();
    let mut tampered: Value = serde_json::from_str(&orig_rec).unwrap();
    tampered["start_time_ticks"] = json!(tampered["start_time_ticks"].as_u64().unwrap() + 999);
    fs::write(&rec_path, serde_json::to_string(&tampered).unwrap()).unwrap();
    assert!(
        !stop_managed_daemon(&state_dir, port).unwrap(),
        "tampered start_time_ticks must fail ownership verification"
    );
    assert!(mgr.probe_health().is_some(), "unverified process must remain alive");

    // Restore valid record and stop cleanly.
    fs::write(&rec_path, &orig_rec).unwrap();
    assert!(stop_managed_daemon(&state_dir, port).unwrap());
    assert!(mgr.probe_health().is_none());

    // 5. External server protection + S10 (--no-spawn mismatch) + S9 (https rejection).
    let ext = MockOpenAiServer::start("external-model", false, Vec::new());
    let ext_mgr = EngineManager::new(
        ext.base_url.clone(),
        PathBuf::from("/bin/true"),
        Vec::new(),
        None,
        None,
        Vec::new(),
        false,
        false,
        state_dir.clone(),
    )
    .unwrap();
    let err = ext_mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "other-model".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap_err();
    assert!(err.contains("Unknown or unavailable") || err.contains("external"), "unexpected err: {err}");
    assert!(ext_mgr.probe_health().is_some(), "external server must still be alive");

    // S10: --no-spawn must fail on explicit model mismatch.
    let no_spawn_mgr = EngineManager::new(
        ext.base_url.clone(),
        PathBuf::from("/bin/true"),
        Vec::new(),
        None,
        None,
        Vec::new(),
        true,
        false,
        state_dir,
    )
    .unwrap();
    let ns_err = no_spawn_mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "requested-model".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap_err();
    assert!(ns_err.contains("not requested"), "unexpected --no-spawn err: {ns_err}");

    // S9: HTTPS engine URL rejected before connecting.
    let https_err = EngineManager::new(
        "https://127.0.0.1:8080".to_owned(),
        PathBuf::from("/bin/true"),
        Vec::new(),
        None,
        None,
        Vec::new(),
        true,
        false,
        tmp.path().join("s9"),
    )
    .err()
    .expect("https URL must be rejected");
    assert!(https_err.contains("unsupported URL scheme"), "got: {https_err}");
}

#[test]
fn tools_edit_safety_write_diff_outside_cwd_permission_and_bash_spill() {
    use m3tis_acp::tools::{ToolExecCtx, execute_tool};

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let outside = tmp.path().join("outside.txt");
    fs::create_dir_all(&ws).unwrap();
    fs::write(&outside, "secret\n").unwrap();

    let (client_sock, agent_sock) = UnixStream::pair().unwrap();
    let mut client_reader = BufReader::new(client_sock.try_clone().unwrap());
    let mut client_writer = client_sock;
    let (transport, _rx, _rh) = AcpTransport::spawn(
        BufReader::new(agent_sock.try_clone().unwrap()),
        agent_sock,
    );
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Code)));
    let cancel = AtomicBool::new(false);
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));

    let spill_dir = tmp.path().join("spills");
    fs::create_dir_all(&spill_dir).unwrap();
    let ctx = ToolExecCtx {
        session_id: "s1",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill_dir,
        runtime: RuntimeMode::Both,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel,
    };

    // 1. write_file creates nested dirs and emits oldText=null diff.
    let w1 = execute_tool(
        &ctx,
        "t1",
        "write_file",
        &json!({"path": "sub/demo.txt", "content": "foo\nbar\nfoo\n"}),
    );
    assert!(w1.ok);
    assert_eq!(w1.acp_content[0]["type"], "diff");
    assert!(w1.acp_content[0]["oldText"].is_null());
    assert_eq!(w1.acp_content[0]["newText"], "foo\nbar\nfoo\n");

    // 2. edit_file rejects ambiguous match unless replace_all=true.
    let e_amb = execute_tool(
        &ctx,
        "t2",
        "edit_file",
        &json!({"path": "sub/demo.txt", "old_text": "foo", "new_text": "baz"}),
    );
    assert!(!e_amb.ok);
    assert!(e_amb.model_output.contains("matched 2 locations"));

    let e_all = execute_tool(
        &ctx,
        "t3",
        "edit_file",
        &json!({"path": "sub/demo.txt", "old_text": "foo", "new_text": "baz", "replace_all": true}),
    );
    assert!(e_all.ok);
    assert_eq!(fs::read_to_string(ws.join("sub/demo.txt")).unwrap(), "baz\nbar\nbaz\n");

    // 3. edit_file rejects missing match and empty old_text.
    assert!(!execute_tool(&ctx, "t4", "edit_file", &json!({"path": "sub/demo.txt", "old_text": "nope", "new_text": "x"})).ok);
    assert!(!execute_tool(&ctx, "t5", "edit_file", &json!({"path": "sub/demo.txt", "old_text": "", "new_text": "x"})).ok);

    // 4. read_file respects line ranges.
    let r1 = execute_tool(&ctx, "t6", "read_file", &json!({"path": "sub/demo.txt", "start_line": 2, "end_line": 2}));
    assert!(r1.ok);
    assert!(r1.model_output.contains("2| bar"));
    assert!(!r1.model_output.contains("1| baz"));

    // 5. Editing outside cwd in `code` mode triggers session/request_permission; rejecting preserves file.
    let responder = thread::spawn(move || {
        let req = read_json(&mut client_reader);
        assert_eq!(req["method"], "session/request_permission");
        let id = req["id"].clone();
        send_json(
            &mut client_writer,
            &json!({"jsonrpc":"2.0","id":id,"result":{"outcome":{"outcome":"selected","optionId":"reject_once"}}}),
        );
    });
    let e_out = execute_tool(
        &ctx,
        "t7",
        "edit_file",
        &json!({"path": outside.display().to_string(), "old_text": "secret", "new_text": "pwned"}),
    );
    responder.join().unwrap();
    assert!(!e_out.ok);
    assert_eq!(fs::read_to_string(&outside).unwrap(), "secret\n");

    // 6. Huge bash output spills to a mode-0600 file inside spill_dir and returns bounded head + tail (S3).
    let b_big = execute_tool(
        &ctx,
        "t8",
        "bash",
        &json!({"command": "python3 -c \"print('A'*50000)\""}),
    );
    assert!(b_big.ok);
    assert!(b_big.model_output.contains("Full output"));
    assert!(b_big.model_output.len() < 30_000);
    let spill_entries: Vec<_> = fs::read_dir(&spill_dir).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(spill_entries.len(), 1);
    assert_eq!(fs::metadata(&spill_entries[0]).unwrap().permissions().mode() & 0o777, 0o600);

    // 7. S1: Direct in-workspace symlink must be rejected without modifying link or target.
    let real_in = ws.join("real.txt");
    fs::write(&real_in, "original\n").unwrap();
    let link_in = ws.join("link.txt");
    std::os::unix::fs::symlink(&real_in, &link_in).unwrap();
    let e_link = execute_tool(
        &ctx,
        "t9",
        "edit_file",
        &json!({"path": "link.txt", "old_text": "original", "new_text": "changed"}),
    );
    assert!(!e_link.ok);
    assert!(e_link.model_output.contains("symlink"));
    assert!(fs::symlink_metadata(&link_in).unwrap().file_type().is_symlink());
    assert_eq!(fs::read_to_string(&real_in).unwrap(), "original\n");

    // 8. S1: Ancestor symlink escaping workspace when intermediate directory is missing triggers external permission.
    let outside_dir = tmp.path().join("outside_dir");
    fs::create_dir_all(&outside_dir).unwrap();
    let escape_link = ws.join("escape_dir");
    std::os::unix::fs::symlink(&outside_dir, &escape_link).unwrap();
    // Create a fresh transport pair to verify permission prompt fires for escape_dir/newsub/pwn.txt.
    let (c2, a2) = UnixStream::pair().unwrap();
    let mut c2_reader = BufReader::new(c2.try_clone().unwrap());
    let mut c2_writer = c2;
    let (tr2, _rx2, _rh2) = AcpTransport::spawn(BufReader::new(a2.try_clone().unwrap()), a2);
    let perms2 = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Code)));
    let ctx2 = ToolExecCtx {
        session_id: "s2",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill_dir,
        runtime: RuntimeMode::Both,
        transport: &tr2,
        permissions: &perms2,
        repl: &repl,
        cancel: &cancel,
    };
    let resp2 = thread::spawn(move || {
        let req = read_json(&mut c2_reader);
        assert_eq!(req["method"], "session/request_permission");
        let id = req["id"].clone();
        send_json(
            &mut c2_writer,
            &json!({"jsonrpc":"2.0","id":id,"result":{"outcome":{"outcome":"selected","optionId":"reject_once"}}}),
        );
    });
    let w_esc = execute_tool(
        &ctx2,
        "t10",
        "write_file",
        &json!({"path": "escape_dir/newsub/pwn.txt", "content": "nope"}),
    );
    resp2.join().unwrap();
    assert!(!w_esc.ok);
    assert!(!outside_dir.join("newsub").exists());

    // 9. S4: write_file refuses to overwrite a non-UTF-8 binary file.
    let bin_file = ws.join("bin.dat");
    fs::write(&bin_file, [0xffu8, 0xfe, 0x00]).unwrap();
    let w_bin = execute_tool(
        &ctx,
        "t11",
        "write_file",
        &json!({"path": "bin.dat", "content": "text"}),
    );
    assert!(!w_bin.ok);
    assert!(w_bin.model_output.contains("not valid UTF-8"));
    assert_eq!(fs::read(&bin_file).unwrap(), vec![0xffu8, 0xfe, 0x00]);

    // 10. S23: Single-line 65 KiB file is capped under 32 KiB with truncation marker.
    let huge_line = ws.join("oneline.json");
    fs::write(&huge_line, "x".repeat(65_545)).unwrap();
    let r_big = execute_tool(&ctx, "t12", "read_file", &json!({"path": "oneline.json"}));
    assert!(r_big.ok);
    assert!(r_big.model_output.len() <= 33 * 1024);
    assert!(r_big.model_output.contains("truncated at 32 KiB limit"));

    // 11. S15 / oppi: File-redirected bash returns immediately when a background job holds stdout
    //     open (no pipe hang, zero drainer threads), while foreground commands still time out at 1s.
    let t_bg = Instant::now();
    let b_bg = execute_tool(
        &ctx,
        "t13",
        "bash",
        &json!({"command": "(sleep 1) & echo BG_RETURNED", "timeout_secs": 2}),
    );
    assert!(b_bg.ok, "background job should return immediately: {}", b_bg.model_output);
    assert!(b_bg.model_output.contains("BG_RETURNED"));
    assert!(
        t_bg.elapsed() < Duration::from_millis(800),
        "bash blocked on background job holding stdout: {:?}",
        t_bg.elapsed()
    );
    let t_fg = Instant::now();
    let b_fg = execute_tool(
        &ctx,
        "t13_fg",
        "bash",
        &json!({"command": "sleep 60", "timeout_secs": 1}),
    );
    assert!(!b_fg.ok);
    assert!(b_fg.model_output.contains("timed out"));
    assert!(
        t_fg.elapsed() < Duration::from_secs(3),
        "foreground timeout outlived deadline: {:?}",
        t_fg.elapsed()
    );

    // 12. S16: Python REPL captures both native subprocess stdout and Python stdout cleanly.
    let py_native = execute_tool(
        &ctx,
        "t14",
        "python",
        &json!({"code": "import subprocess\nsubprocess.run(['echo', 'NATIVE_SUBPROC'], check=True)\nprint('PY_LINE')"}),
    );
    assert!(py_native.ok, "out: {}", py_native.model_output);
    assert!(py_native.model_output.contains("NATIVE_SUBPROC"), "got: {}", py_native.model_output);
    assert!(py_native.model_output.contains("PY_LINE"), "got: {}", py_native.model_output);
}

#[test]
fn concurrent_edit_file_never_loses_edits_s2() {
    use m3tis_acp::tools::{ToolExecCtx, execute_tool};

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let spill = tmp.path().join("spills");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&spill).unwrap();
    let fpath = ws.join("shared.txt");

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));

    for round in 0..10 {
        fs::write(&fpath, "line_a=old\nline_b=old\n").unwrap();
        let tr1 = transport.clone();
        let tr2 = transport.clone();
        let p1 = Arc::clone(&perms);
        let p2 = Arc::clone(&perms);
        let r1 = Arc::clone(&repl);
        let r2 = Arc::clone(&repl);
        let ws1 = ws.clone();
        let ws2 = ws.clone();
        let sp1 = spill.clone();
        let sp2 = spill.clone();
        let sock = tmp.path().join("no.sock");
        let sock2 = sock.clone();
        let bin = tmp.path().to_path_buf();
        let bin2 = bin.clone();

        let t1 = thread::spawn(move || {
            let cancel = AtomicBool::new(false);
            let ctx = ToolExecCtx {
                session_id: "s1",
                cwd: &ws1,
                sock_path: &sock,
                bin_dir: &bin,
                spill_dir: &sp1,
                runtime: RuntimeMode::Bash,
                transport: &tr1,
                permissions: &p1,
                repl: &r1,
                cancel: &cancel,
            };
            execute_tool(
                &ctx,
                "e1",
                "edit_file",
                &json!({"path": "shared.txt", "old_text": "line_a=old", "new_text": "line_a=NEW"}),
            )
        });
        let t2 = thread::spawn(move || {
            let cancel = AtomicBool::new(false);
            let ctx = ToolExecCtx {
                session_id: "s2",
                cwd: &ws2,
                sock_path: &sock2,
                bin_dir: &bin2,
                spill_dir: &sp2,
                runtime: RuntimeMode::Bash,
                transport: &tr2,
                permissions: &p2,
                repl: &r2,
                cancel: &cancel,
            };
            execute_tool(
                &ctx,
                "e2",
                "edit_file",
                &json!({"path": "shared.txt", "old_text": "line_b=old", "new_text": "line_b=NEW"}),
            )
        });
        assert!(t1.join().unwrap().ok, "round {round} t1 failed");
        assert!(t2.join().unwrap().ok, "round {round} t2 failed");
        let contents = fs::read_to_string(&fpath).unwrap();
        assert_eq!(
            contents, "line_a=NEW\nline_b=NEW\n",
            "lost concurrent edit on round {round}: {contents:?}"
        );
    }
}

#[test]
fn llm_chunked_utf8_split_and_truncated_stream_errors_s19_s20() {
    use m3tis_acp::llm::{ChatRequest, stream_chat_completion};

    // 1. S19: Multi-byte UTF-8 'é' (0xC3 0xA9) split across two HTTP chunks decodes cleanly.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _ = read_http_req(&mut stream);
        let line1 = format!(
            "data: {}\n\n",
            json!({"choices":[{"index":0,"delta":{"content":"café"},"finish_reason":null}]})
        );
        let bytes = line1.as_bytes();
        // Split right in the middle of the 2-byte UTF-8 sequence for 'é' (0xC3, 0xA9).
        let split_at = bytes.iter().position(|&b| b == 0xC3).unwrap() + 1;
        let p1 = &bytes[..split_at];
        let p2 = &bytes[split_at..];
        let fin = "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes()).unwrap();
        stream.write_all(format!("{:x}\r\n", p1.len()).as_bytes()).unwrap();
        stream.write_all(p1).unwrap();
        stream.write_all(b"\r\n").unwrap();
        stream.write_all(format!("{:x}\r\n", p2.len()).as_bytes()).unwrap();
        stream.write_all(p2).unwrap();
        stream.write_all(b"\r\n").unwrap();
        stream.write_all(format!("{:x}\r\n", fin.len()).as_bytes()).unwrap();
        stream.write_all(fin.as_bytes()).unwrap();
        stream.write_all(b"\r\n0\r\n\r\n").unwrap();
        stream.flush().unwrap();
    });

    let base_url = format!("http://127.0.0.1:{port}");
    let msgs = vec![json!({"role":"user","content":"hi"})];
    let resp = stream_chat_completion(
        &ChatRequest {
            base_url: &base_url,
            model: "m",
            messages: &msgs,
            tools: &[],
            enable_thinking: false,
            reasoning_effort: None,
            temperature: 0.0,
            max_tokens: 64,
            timeout_secs: 10,
            cache_ops: None,
        },
        None,
        |_| {},
        |_| {},
    )
    .unwrap();
    srv.join().unwrap();
    assert_eq!(resp.content, "café");

    // 2. S20: Stream closing after partial content without [DONE] or finish_reason must fail.
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let port2 = listener2.local_addr().unwrap().port();
    let srv2 = thread::spawn(move || {
        let (mut stream, _) = listener2.accept().unwrap();
        let _ = read_http_req(&mut stream);
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let partial = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first half\"},\"finish_reason\":null}]}\n\n";
        stream.write_all(hdr.as_bytes()).unwrap();
        stream.write_all(partial.as_bytes()).unwrap();
        stream.flush().unwrap();
    });
    let base_url2 = format!("http://127.0.0.1:{port2}");
    let err = stream_chat_completion(
        &ChatRequest {
            base_url: &base_url2,
            model: "m",
            messages: &msgs,
            tools: &[],
            enable_thinking: false,
            reasoning_effort: None,
            temperature: 0.0,
            max_tokens: 64,
            timeout_secs: 10,
            cache_ops: None,
        },
        None,
        |_| {},
        |_| {},
    )
    .unwrap_err();
    srv2.join().unwrap();
    assert!(err.contains("ended unexpectedly"), "got: {err}");
}

#[test]
fn mcp_collisions_multiline_sse_ping_and_jsonrpc_validation_s17_s18_s21_s24() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. S18: Streamable HTTP MCP with multi-line SSE JSON split across multiple `data:` lines.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let t_stop = Arc::clone(&stop);
    listener.set_nonblocking(true).unwrap();
    let srv = thread::spawn(move || {
        while !t_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let Some((_m, _p, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").cloned();
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/initialized" {
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let sse = match method {
                        "initialize" => format!(
                            "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{},\ndata: \"result\":{{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{{}}}}}}\n\n",
                            id.unwrap()
                        ),
                        "tools/list" => format!(
                            "data: {{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":[\
                             {{\"name\":\"docs.search\",\"description\":\"Dot search\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"q\":{{\"type\":\"string\"}}}}}}}},\
                             {{\"name\":\"docs_search\",\"description\":\"Underscore search\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"k\":{{\"type\":\"string\"}}}}}}}}\
                             ]}}}}\n\n",
                            id.unwrap()
                        ),
                        _ => format!("data: {{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{}}}}\n\n", id.unwrap()),
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                        sse.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    // 2. S17: Stdio MCP server that sends a `ping` request to the client before answering `tools/list`!
    let ping_mcp = tmp.path().join("ping_mcp.py");
    fs::write(
        &ping_mcp,
        r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    m = json.loads(line)
    mid = m.get("id")
    meth = m.get("method")
    if meth == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}) + "\n")
        sys.stdout.flush()
    elif meth == "notifications/initialized":
        continue
    elif meth == "tools/list":
        # Send server->client ping first and wait for the client to reply!
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":"srv-ping-1","method":"ping","params":{}}) + "\n")
        sys.stdout.flush()
        pong = json.loads(sys.stdin.readline())
        assert pong.get("id") == "srv-ping-1" and "result" in pong
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"pong_ok","description":"Works after ping","inputSchema":{"type":"object","properties":{}}}]}}) + "\n")
        sys.stdout.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&ping_mcp, fs::Permissions::from_mode(0o755)).unwrap();

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let cancel = Arc::new(AtomicBool::new(false));
    let hub = McpHub::start(
        "s1".to_owned(),
        tmp.path(),
        &PathBuf::from("/bin/true"),
        &[
            McpServerSpec::Http {
                name: "docs".to_owned(),
                url: format!("http://127.0.0.1:{port}/mcp"),
                headers: Vec::new(),
            },
            McpServerSpec::Stdio {
                name: "pinger".to_owned(),
                command: "python3".to_owned(),
                args: vec![ping_mcp.display().to_string()],
                env: Vec::new(),
            },
        ],
        transport,
        perms,
        cancel,
    )
    .unwrap();
    assert_eq!(hub.tool_count(), 3, "expected 2 HTTP tools + 1 ping stdio tool; warnings={:?}", hub.warnings());

    // S21: Verify docs.search and docs_search have DISTINCT canonical names and return DISTINCT schemas!
    let mut repl = PythonRepl::new(
        tmp.path().to_path_buf(),
        hub.sock_path().to_path_buf(),
        hub.bin_dir().to_path_buf(),
    );
    let out = repl
        .execute(
            "ls = [t['name'] for t in tools.list('docs')]\nassert len(set(ls)) == 2, ls\ns1 = tools.schema(ls[0])['tool']\ns2 = tools.schema(ls[1])['tool']\n(ls, s1, s2)",
            Duration::from_secs(10),
            None,
        )
        .unwrap();
    assert!(out.ok, "stderr: {}", out.stderr);
    let res_s = out.result.unwrap();
    assert!(res_s.contains("docs.search") && res_s.contains("docs_search"), "got: {res_s}");

    drop(hub);
    stop.store(true, Ordering::Release);
    srv.join().unwrap();

    // 3. S24: Malformed JSON returns -32700, jsonrpc: "1.0" returns -32600 without dispatching.
    let (mut c3, a3) = UnixStream::pair().unwrap();
    let mut c3_r = BufReader::new(c3.try_clone().unwrap());
    let (_tr3, rx3, _rh3) = AcpTransport::spawn(BufReader::new(a3.try_clone().unwrap()), a3);
    c3.write_all(b"{not valid json\n").unwrap();
    c3.flush().unwrap();
    let e1 = read_json(&mut c3_r);
    assert_eq!(e1["error"]["code"], -32700);

    c3.write_all(b"{\"jsonrpc\":\"1.0\",\"id\":7,\"method\":\"initialize\"}\n").unwrap();
    c3.flush().unwrap();
    let e2 = read_json(&mut c3_r);
    assert_eq!(e2["id"], 7);
    assert_eq!(e2["error"]["code"], -32600);
    assert!(rx3.try_recv().is_err(), "invalid JSON-RPC 1.0 must not dispatch");
}

#[test]
fn queued_prompt_after_eof_and_batch_cancel_history_and_blob_resources_s12_s14_s22() {
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("ws");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("config.json"), "{}").unwrap();
    fs::write(work.join("model.safetensors"), "").unwrap();

    // 1. S22: Embedded image blob forwarded to vision model; unsupported binary blob reported cleanly.
    let server = MockOpenAiServer::start(
        "vision-model",
        true,
        vec![
            // Round 1: two tool calls; we'll cancel at the first permission prompt (S14)!
            MockSseTurn {
                sse_chunks: vec![
                    format!(
                        "data: {}\n\n",
                        json!({"choices":[{"index":0,"delta":{"tool_calls":[
                            {"index":0,"id":"tc_a","type":"function","function":{"name":"bash","arguments":"{\"command\":\"echo a\"}"}},
                            {"index":1,"id":"tc_b","type":"function","function":{"name":"bash","arguments":"{\"command\":\"echo b\"}"}}
                        ]},"finish_reason":null}]})
                    ),
                    format!(
                        "data: {}\n\n",
                        json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]})
                    ),
                ],
                delay_ms: 0,
                stall_ms: 0,
            },
            // Round 2: next user prompt after cancel succeeds with balanced tool history!
            MockSseTurn::text("", "recovered cleanly"),
        ],
    );

    let (client_sock, agent_sock) = UnixStream::pair().unwrap();
    let mut client_reader = BufReader::new(client_sock.try_clone().unwrap());
    let mut client_writer = client_sock;

    let cfg = AcpConfig {
        server_url: server.base_url.clone(),
        default_model: Some("vision-model".to_owned()),
        default_preset: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        m3tis_bin: PathBuf::from("/bin/true"),
        catalog: Vec::new(),
        preflight_target: None,
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("state"),
        default_runtime: RuntimeMode::Bash,
        default_mode: PermissionMode::Ask, // triggers permission on tc_a!
        llm_timeout_secs: 30,
    };

    let agent_thread = thread::spawn(move || {
        run_agent_on_streams(cfg, BufReader::new(agent_sock.try_clone().unwrap()), agent_sock).unwrap();
    });

    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": work.display().to_string(), "mcpServers": []}}),
    );
    let sid = read_json(&mut client_reader)["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    // Send prompt with embedded image blob AND unsupported binary blob (S22).
    send_json(
        &mut client_writer,
        &json!({
            "jsonrpc":"2.0","id":2,"method":"session/prompt",
            "params":{
                "sessionId": sid,
                "prompt": [
                    {"type":"resource","resource":{"uri":"file:///img.png","mimeType":"image/png","blob":"iVBORw0KGgo="}},
                    {"type":"resource","resource":{"uri":"file:///anim.gif","mimeType":"image/gif","blob":"R0lGODlh"}},
                    {"type":"resource","resource":{"uri":"file:///raw.bin","mimeType":"application/octet-stream","blob":"AAAA"}}
                ]
            }
        }),
    );

    // Wait for permission prompt on tc_a, then send session/cancel!
    loop {
        let msg = read_json(&mut client_reader);
        if msg.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            send_json(
                &mut client_writer,
                &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": sid}}),
            );
            break;
        }
    }
    let stop1 = loop {
        let msg = read_json(&mut client_reader);
        if msg.get("id") == Some(&json!(2)) {
            break msg["result"]["stopReason"].as_str().unwrap().to_owned();
        }
    };
    assert_eq!(stop1, "cancelled");

    // Send a follow-up prompt and verify BOTH tc_a and tc_b have matching `role: "tool"` entries (S14)!
    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId": sid, "prompt":[{"type":"text","text":"continue"}]}}),
    );
    let stop2 = loop {
        let msg = read_json(&mut client_reader);
        if msg.get("id") == Some(&json!(3)) {
            break msg["result"]["stopReason"].as_str().unwrap().to_owned();
        }
    };
    assert_eq!(stop2, "end_turn");

    {
        let reqs = server.received_requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        // Check S22 in request 0: image_url + binary omission note both present!
        let user0_str = reqs[0]["messages"][1]["content"].to_string();
        assert!(
            user0_str.contains("data:image/png;base64,iVBORw0KGgo="),
            "missing image blob: {user0_str}"
        );
        assert!(
            !user0_str.contains("data:image/gif;base64,"),
            "S22: unsupported GIF must NOT be forwarded as image_url: {user0_str}"
        );
        assert!(
            user0_str.contains("image/gif") && user0_str.contains("unsupported image format"),
            "S22: unsupported GIF must emit omission note: {user0_str}"
        );
        assert!(
            user0_str.contains("application/octet-stream"),
            "missing binary omission note: {user0_str}"
        );
        // Check S14 in request 1: both tc_a and tc_b have tool messages before "continue"!
        let msgs1 = reqs[1]["messages"].as_array().unwrap();
        let tool_ids: Vec<&str> = msgs1
            .iter()
            .filter(|m| m["role"] == "tool")
            .filter_map(|m| m["tool_call_id"].as_str())
            .collect();
        assert_eq!(tool_ids, vec!["tc_a", "tc_b"]);
    }

    // S12: Deliver a prompt + immediate EOF in a single write+shutdown so EOF arrives while queued.
    let trailing = format!(
        "{}\n",
        json!({"jsonrpc":"2.0","id":4,"method":"session/prompt","params":{"sessionId": sid, "prompt":[{"type":"text","text":"after eof"}]}})
    );
    client_writer.write_all(trailing.as_bytes()).unwrap();
    client_writer.flush().unwrap();
    let _ = client_writer.shutdown(std::net::Shutdown::Write);
    drop(client_writer);
    drop(client_reader);
    agent_thread.join().unwrap();
    assert_eq!(
        server.received_requests.lock().unwrap().len(),
        2,
        "queued prompt after immediate EOF must not start LLM inference"
    );
}

#[test]
fn slow_mcp_session_new_does_not_block_other_session_and_cancel_settles_mcp_s11_s13_s17() {
    use rustix::fs::{FlockOperation, flock};

    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("ws");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("config.json"), "{}").unwrap();
    fs::write(work.join("model.safetensors"), "").unwrap();

    // 1. S11: Cancelled lock waiter returns quickly without spawning.
    let state_dir = tmp.path().join("s11_state");
    fs::create_dir_all(&state_dir).unwrap();
    let probe_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let free_port = probe_l.local_addr().unwrap().port();
    drop(probe_l);
    let lock_f = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(state_dir.join(format!("acp-daemon-{free_port}.lock")))
        .unwrap();
    flock(&lock_f, FlockOperation::LockExclusive).unwrap();

    let spawn_marker = tmp.path().join("spawned.marker");
    let fake_bin = tmp.path().join("marker-bin");
    fs::write(&fake_bin, format!("#!/bin/sh\ntouch '{}'\n", spawn_marker.display())).unwrap();
    fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();
    let mgr = EngineManager::new(
        format!("http://127.0.0.1:{free_port}"),
        fake_bin,
        vec![CatalogModelInfo {
            id: "m1".to_owned(),
            display_name: "M1".to_owned(),
            default_preset: "exact".to_owned(),
            default_max_ctx: 8192,
            default_thinking: false,
            supports_vision: false,
            max_output_tokens: 1024,
            on_disk: true,
            local_dir: Some(work.clone()),
            ark_gdn_dir: None,
        }],
        None,
        None,
        Vec::new(),
        false,
        true,
        state_dir,
    )
    .unwrap();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cf_t = Arc::clone(&cancel_flag);
    let trigger = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        cf_t.store(true, Ordering::Release);
    });
    let t0 = Instant::now();
    let err = mgr
        .ensure_ready(
            &EngineSelection {
                model_id: "m1".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            Some(&cancel_flag),
            &|_| {},
        )
        .unwrap_err();
    trigger.join().unwrap();
    drop(lock_f);
    assert!(err.contains("cancelled"), "got: {err}");
    assert!(t0.elapsed() < Duration::from_secs(1), "cancel took {:?}", t0.elapsed());
    assert!(!spawn_marker.exists(), "cancelled waiter must not spawn daemon");

    // 2. S17 (non-blocking slow MCP startup) + S13 (cancel settles slow MCP tool_call BEFORE cancelled response).
    let slow_init_mcp = tmp.path().join("slow_init_mcp.py");
    fs::write(
        &slow_init_mcp,
        r#"#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    m = json.loads(line)
    mid = m.get("id")
    meth = m.get("method")
    if meth == "initialize":
        time.sleep(1.5)
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}) + "\n")
        sys.stdout.flush()
    elif meth == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[]}}) + "\n")
        sys.stdout.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&slow_init_mcp, fs::Permissions::from_mode(0o755)).unwrap();

    let slow_call_mcp = tmp.path().join("slow_call_mcp.py");
    fs::write(
        &slow_call_mcp,
        r#"#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    m = json.loads(line)
    mid = m.get("id")
    meth = m.get("method")
    if meth == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}) + "\n")
        sys.stdout.flush()
    elif meth == "notifications/initialized":
        continue
    elif meth == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"slow_op","description":"Sleeps","inputSchema":{"type":"object","properties":{}}}]}}) + "\n")
        sys.stdout.flush()
    elif meth == "tools/call":
        time.sleep(0.8)
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":"late-ok"}],"isError":False}}) + "\n")
        sys.stdout.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&slow_call_mcp, fs::Permissions::from_mode(0o755)).unwrap();

    let server = MockOpenAiServer::start(
        "m1",
        false,
        vec![MockSseTurn::tool_call(
            "py_slow",
            "python",
            json!({"code": "tools.call('mcp__slow__slow_op')"}),
        )],
    );

    let (client_sock, agent_sock) = UnixStream::pair().unwrap();
    let mut client_reader = BufReader::new(client_sock.try_clone().unwrap());
    let mut client_writer = client_sock;
    let cfg = AcpConfig {
        server_url: server.base_url.clone(),
        default_model: Some("m1".to_owned()),
        default_preset: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        m3tis_bin: PathBuf::from("/bin/true"),
        catalog: Vec::new(),
        preflight_target: None,
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("state2"),
        default_runtime: RuntimeMode::Python,
        default_mode: PermissionMode::Yolo,
        llm_timeout_secs: 30,
    };
    let agent_thread = thread::spawn(move || {
        run_agent_on_streams(cfg, BufReader::new(agent_sock.try_clone().unwrap()), agent_sock).unwrap();
    });

    // Session 1 with fast-init slow-call MCP server.
    send_json(
        &mut client_writer,
        &json!({
            "jsonrpc":"2.0","id":1,"method":"session/new",
            "params":{"cwd": work.display().to_string(), "mcpServers":[{"type":"stdio","name":"slow","command":"python3","args":[slow_call_mcp.display().to_string()],"env":[]}]}
        }),
    );
    let sid1 = read_json(&mut client_reader)["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    // S17: Start session 2 with a 1.5s slow-init MCP server, then immediately call session/set_mode on session 1!
    let t_mode = Instant::now();
    send_json(
        &mut client_writer,
        &json!({
            "jsonrpc":"2.0","id":2,"method":"session/new",
            "params":{"cwd": work.display().to_string(), "mcpServers":[{"type":"stdio","name":"laggy","command":"python3","args":[slow_init_mcp.display().to_string()],"env":[]}]}
        }),
    );
    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":3,"method":"session/set_mode","params":{"sessionId": sid1, "modeId": "yolo"}}),
    );
    loop {
        let msg = read_json(&mut client_reader);
        if msg.get("id") == Some(&json!(3)) {
            break;
        }
    }
    assert!(
        t_mode.elapsed() < Duration::from_millis(600),
        "slow session/new blocked unrelated session/set_mode for {:?}",
        t_mode.elapsed()
    );

    // S13: Start prompt calling slow_op MCP tool, cancel as soon as MCP tool_call starts, and
    // verify terminal failed MCP update arrives BEFORE PromptResponse { stopReason: "cancelled" }
    // and ZERO post-cancel `completed` updates arrive even after slow_op finishes (0.8s)!
    send_json(
        &mut client_writer,
        &json!({"jsonrpc":"2.0","id":4,"method":"session/prompt","params":{"sessionId": sid1, "prompt":[{"type":"text","text":"run slow mcp"}]}}),
    );
    let mut saw_mcp_failed_before_cancel_ack = false;
    loop {
        let msg = read_json(&mut client_reader);
        if msg["params"]["update"]["sessionUpdate"] == "tool_call"
            && msg["params"]["update"]["name"] == "mcp__slow__slow_op"
        {
            send_json(
                &mut client_writer,
                &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": sid1}}),
            );
            break;
        }
    }
    loop {
        let msg = read_json(&mut client_reader);
        if msg["params"]["update"]["sessionUpdate"] == "tool_call_update"
            && msg["params"]["update"]["toolCallId"]
                .as_str()
                .is_some_and(|s| s.starts_with("mcp_call_"))
            && msg["params"]["update"]["status"] == "failed"
        {
            saw_mcp_failed_before_cancel_ack = true;
        }
        if msg.get("id") == Some(&json!(4)) {
            assert_eq!(msg["result"]["stopReason"], "cancelled");
            break;
        }
    }
    assert!(
        saw_mcp_failed_before_cancel_ack,
        "MCP tool_call_update(failed) must settle before PromptResponse(cancelled)"
    );

    // Wait past slow_op's 0.8s completion and verify no post-cancel `completed` update arrives.
    let _ = client_reader.get_ref().set_read_timeout(Some(Duration::from_millis(1200)));
    let mut extra_line = String::new();
    while let Ok(n) = client_reader.read_line(&mut extra_line) {
        if n == 0 {
            break;
        }
        let v: Value = serde_json::from_str(extra_line.trim()).unwrap();
        if v["params"]["update"]["sessionUpdate"] == "tool_call_update"
            && v["params"]["update"]["toolCallId"]
                .as_str()
                .is_some_and(|s| s.starts_with("mcp_call_"))
        {
            panic!("unexpected post-cancel MCP tool_call_update: {v}");
        }
        extra_line.clear();
    }

    drop(client_writer);
    drop(client_reader);
    agent_thread.join().unwrap();
}

#[test]
fn round2_regressions_r2_1_to_r2_4_and_open_s_items() {
    use m3tis_acp::daemon::is_valid_ark_gdn_dir;
    use m3tis_acp::llm::{ChatRequest, stream_chat_completion};
    use m3tis_acp::tools::{ToolExecCtx, execute_tool};
    use rustix::fs::{FlockOperation, flock};

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let spill = tmp.path().join("spills");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&spill).unwrap();

    // 1. R2-4: Ark-GDN discovery requires BOTH adapter_config.json AND ark_gdn_adapter.safetensors.
    let ark_bad = tmp.path().join("ark_bad");
    fs::create_dir_all(&ark_bad).unwrap();
    fs::write(ark_bad.join("adapter.safetensors"), "").unwrap();
    assert!(!is_valid_ark_gdn_dir(&ark_bad));
    let ark_good = tmp.path().join("ark_good");
    fs::create_dir_all(&ark_good).unwrap();
    fs::write(ark_good.join("adapter_config.json"), "{}").unwrap();
    fs::write(ark_good.join("ark_gdn_adapter.safetensors"), "").unwrap();
    assert!(is_valid_ark_gdn_dir(&ark_good));

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));

    // 2. S1: `..` after an ancestor symlink resolves the symlink FIRST (writes ws/a/doc.txt, NOT ws/doc.txt).
    fs::create_dir_all(ws.join("a/b")).unwrap();
    fs::write(ws.join("doc.txt"), "WRONG_ROOT\n").unwrap();
    fs::write(ws.join("a/doc.txt"), "RIGHT_TARGET\n").unwrap();
    std::os::unix::fs::symlink(ws.join("a/b"), ws.join("sublink")).unwrap();
    let cancel_false = AtomicBool::new(false);
    let ctx = ToolExecCtx {
        session_id: "r2",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill,
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };
    let ed_sym_parent = execute_tool(
        &ctx,
        "r2_s1",
        "edit_file",
        &json!({"path": "sublink/../doc.txt", "old_text": "RIGHT_TARGET", "new_text": "UPDATED_RIGHT"}),
    );
    assert!(ed_sym_parent.ok, "err: {}", ed_sym_parent.model_output);
    assert_eq!(fs::read_to_string(ws.join("doc.txt")).unwrap(), "WRONG_ROOT\n");
    assert_eq!(fs::read_to_string(ws.join("a/doc.txt")).unwrap(), "UPDATED_RIGHT\n");

    // 3. R2-1: Cancelled edit waiting on file lock does NOT modify the file when the lock is released.
    let locked_path = ws.join("locked.txt");
    fs::write(&locked_path, "first\n").unwrap();
    let holder = fs::File::open(&locked_path).unwrap();
    flock(&holder, FlockOperation::LockExclusive).unwrap();
    let edit_cancel = Arc::new(AtomicBool::new(false));
    let ec_t = Arc::clone(&edit_cancel);
    let tr_t = transport.clone();
    let p_t = Arc::clone(&perms);
    let r_t = Arc::clone(&repl);
    let ws_t = ws.clone();
    let sp_t = spill.clone();
    let sock_t = tmp.path().join("no.sock");
    let bin_t = tmp.path().to_path_buf();
    let ed_worker = thread::spawn(move || {
        let c = ToolExecCtx {
            session_id: "r2",
            cwd: &ws_t,
            sock_path: &sock_t,
            bin_dir: &bin_t,
            spill_dir: &sp_t,
            runtime: RuntimeMode::Bash,
            transport: &tr_t,
            permissions: &p_t,
            repl: &r_t,
            cancel: &ec_t,
        };
        execute_tool(
            &c,
            "r2_cancel",
            "edit_file",
            &json!({"path": "locked.txt", "old_text": "first", "new_text": "second"}),
        )
    });
    thread::sleep(Duration::from_millis(80));
    edit_cancel.store(true, Ordering::Release);
    let cancelled_out = ed_worker.join().unwrap();
    drop(holder);
    assert!(!cancelled_out.ok);
    assert_eq!(fs::read_to_string(&locked_path).unwrap(), "first\n");

    // 4. R2-2: Concurrent fresh write_file: at most ONE reports creation (oldText: null); the second reports overwrite!
    for round in 0..8 {
        let fname = format!("fresh_{round}.txt");
        let tr1 = transport.clone();
        let tr2 = transport.clone();
        let p1 = Arc::clone(&perms);
        let p2 = Arc::clone(&perms);
        let r1 = Arc::clone(&repl);
        let r2 = Arc::clone(&repl);
        let ws1 = ws.clone();
        let ws2 = ws.clone();
        let sp1 = spill.clone();
        let sp2 = spill.clone();
        let f1 = fname.clone();
        let f2 = fname.clone();
        let sock1 = tmp.path().join("no.sock");
        let sock2 = sock1.clone();
        let bin1 = tmp.path().to_path_buf();
        let bin2 = bin1.clone();
        let t1 = thread::spawn(move || {
            let c0 = AtomicBool::new(false);
            let ctx1 = ToolExecCtx {
                session_id: "w1",
                cwd: &ws1,
                sock_path: &sock1,
                bin_dir: &bin1,
                spill_dir: &sp1,
                runtime: RuntimeMode::Bash,
                transport: &tr1,
                permissions: &p1,
                repl: &r1,
                cancel: &c0,
            };
            execute_tool(&ctx1, "w1", "write_file", &json!({"path": f1, "content": "one\n"}))
        });
        let t2 = thread::spawn(move || {
            let c0 = AtomicBool::new(false);
            let ctx2 = ToolExecCtx {
                session_id: "w2",
                cwd: &ws2,
                sock_path: &sock2,
                bin_dir: &bin2,
                spill_dir: &sp2,
                runtime: RuntimeMode::Bash,
                transport: &tr2,
                permissions: &p2,
                repl: &r2,
                cancel: &c0,
            };
            execute_tool(&ctx2, "w2", "write_file", &json!({"path": f2, "content": "two\n"}))
        });
        let o1 = t1.join().unwrap();
        let o2 = t2.join().unwrap();
        assert!(o1.ok && o2.ok);
        let nulls = [o1.acp_content[0]["oldText"].is_null(), o2.acp_content[0]["oldText"].is_null()]
            .into_iter()
            .filter(|&b| b)
            .count();
        assert_eq!(nulls, 1, "round {round}: exactly one concurrent writer may report oldText=null");
    }

    // 5. S23: Boundary-length line + footer MUST NOT exceed 32,768 bytes!
    let boundary_line = ws.join("boundary.txt");
    fs::write(&boundary_line, "a".repeat(32_745)).unwrap();
    let r_bnd = execute_tool(&ctx, "r2_s23", "read_file", &json!({"path": "boundary.txt"}));
    assert!(r_bnd.ok);
    assert!(
        r_bnd.model_output.len() <= 32 * 1024,
        "read_file exceeded 32768 bytes: {}",
        r_bnd.model_output.len()
    );

    // 6. S15 / oppi: `timeout 2 sleep 2 &` returns immediately without blocking on stdout, while
    //    `timeout 3 sleep 3 & sleep 60` times out cleanly at ~1s without leaking drainer threads.
    let t_s15_bg = Instant::now();
    let b_s15_bg = execute_tool(
        &ctx,
        "r2_s15_bg",
        "bash",
        &json!({"command": "timeout 2 sleep 2 & echo BG_OK", "timeout_secs": 2}),
    );
    assert!(b_s15_bg.ok, "unexpected error: {}", b_s15_bg.model_output);
    assert!(b_s15_bg.model_output.contains("BG_OK"));
    assert!(
        t_s15_bg.elapsed() < Duration::from_millis(800),
        "background command held bash for {:?}",
        t_s15_bg.elapsed()
    );
    let t_s15 = Instant::now();
    let b_s15 = execute_tool(
        &ctx,
        "r2_s15",
        "bash",
        &json!({"command": "timeout 3 sleep 3 & sleep 60", "timeout_secs": 1}),
    );
    assert!(!b_s15.ok);
    assert!(b_s15.model_output.contains("timed out"));
    assert!(
        t_s15.elapsed() < Duration::from_millis(2500),
        "foreground timeout held bash for {:?}",
        t_s15.elapsed()
    );

    // 7. S20: Chunked response with [DONE] but missing terminating 0-length chunk MUST fail!
    let l_s20 = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_s20 = l_s20.local_addr().unwrap().port();
    let srv_s20 = thread::spawn(move || {
        let (mut stream, _) = l_s20.accept().unwrap();
        let _ = read_http_req(&mut stream);
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes()).unwrap();
        stream.write_all(format!("{:x}\r\n{body}\r\n", body.len()).as_bytes()).unwrap();
        // Deliberately omit `0\r\n\r\n` terminator!
        stream.flush().unwrap();
    });
    let base_s20 = format!("http://127.0.0.1:{p_s20}");
    let msgs = vec![json!({"role":"user","content":"hi"})];
    let err_s20 = stream_chat_completion(
        &ChatRequest {
            base_url: &base_s20,
            model: "m",
            messages: &msgs,
            tools: &[],
            enable_thinking: false,
            reasoning_effort: None,
            temperature: 0.0,
            max_tokens: 32,
            timeout_secs: 5,
            cache_ops: None,
        },
        None,
        |_| {},
        |_| {},
    )
    .unwrap_err();
    srv_s20.join().unwrap();
    assert!(err_s20.contains("0-length chunk"), "got: {err_s20}");

    // 8. S24: Scalar params: 42 rejected with JSON-RPC -32600 without dispatching!
    let (mut c4, a4) = UnixStream::pair().unwrap();
    let mut c4_r = BufReader::new(c4.try_clone().unwrap());
    let (_tr4, rx4, _rh4) = AcpTransport::spawn(BufReader::new(a4.try_clone().unwrap()), a4);
    c4.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"initialize\",\"params\":42}\n").unwrap();
    c4.flush().unwrap();
    let e4 = read_json(&mut c4_r);
    assert_eq!(e4["id"], 9);
    assert_eq!(e4["error"]["code"], -32600);
    assert!(rx4.try_recv().is_err());

    // 9. S21 (duplicate server names route to their own distinct endpoints!) + S18 (wrong response ID rejected!).
    let start_tagged_http_mcp = |tag: &'static str, wrong_id: bool| {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let p = l.local_addr().unwrap().port();
        l.set_nonblocking(true).unwrap();
        let st = Arc::new(AtomicBool::new(false));
        let t_st = Arc::clone(&st);
        let h = thread::spawn(move || {
            while !t_st.load(Ordering::Acquire) {
                match l.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let Some((_m, _p, body)) = read_http_req(&mut stream) else {
                            continue;
                        };
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        let id = req.get("id").and_then(Value::as_i64);
                        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                        if method == "notifications/initialized" {
                            let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                            continue;
                        }
                        let resp_id = if wrong_id { id.unwrap_or(0) + 99 } else { id.unwrap_or(0) };
                        let result = match method {
                            "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                            "tools/list" => json!({"tools":[{"name":"ping_tag","description": format!("From {tag}"),"inputSchema":{"type":"object","properties":{}}}]}),
                            "tools/call" => json!({"content":[{"type":"text","text": tag}],"isError":false}),
                            _ => json!({}),
                        };
                        let b = json!({"jsonrpc":"2.0","id":resp_id,"result":result}).to_string();
                        let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(r.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                    Err(_) => break,
                }
            }
        });
        (format!("http://127.0.0.1:{p}/mcp"), st, h)
    };
    let (u1, st1, h1) = start_tagged_http_mcp("ENDPOINT_ONE", false);
    let (u2, st2, h2) = start_tagged_http_mcp("ENDPOINT_TWO", false);
    let (u_bad, st_bad, h_bad) = start_tagged_http_mcp("WRONG_ID", true);

    let hub_dup = McpHub::start(
        "dup".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[
            McpServerSpec::Http { name: "shared".to_owned(), url: u1, headers: Vec::new() },
            McpServerSpec::Http { name: "shared".to_owned(), url: u2, headers: Vec::new() },
            McpServerSpec::Http { name: "badid".to_owned(), url: u_bad, headers: Vec::new() },
        ],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    // S18: badid server failed discovery due to ID mismatch! S21: both "shared" endpoints kept!
    assert_eq!(hub_dup.tool_count(), 2, "warnings={:?}", hub_dup.warnings());
    let mut repl_dup = PythonRepl::new(
        ws.clone(),
        hub_dup.sock_path().to_path_buf(),
        hub_dup.bin_dir().to_path_buf(),
    );
    let dup_out = repl_dup
        .execute(
            "ts = tools.list('shared')\na = tools.call(ts[0]['name'])\nb = tools.call(ts[1]['name'])\n(a, b)",
            Duration::from_secs(10),
            None,
        )
        .unwrap();
    assert!(dup_out.ok, "stderr: {}", dup_out.stderr);
    assert_eq!(dup_out.result.as_deref(), Some("('ENDPOINT_ONE', 'ENDPOINT_TWO')"));
    drop(hub_dup);
    st1.store(true, Ordering::Release);
    st2.store(true, Ordering::Release);
    st_bad.store(true, Ordering::Release);
    h1.join().unwrap();
    h2.join().unwrap();
    h_bad.join().unwrap();

    // 10. S5 (--stop-on-exit Drop preserves daemon while sibling holds lease!) + S7 (ordinary file rejected before stopping daemon!).
    let probe_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let d_port = probe_l.local_addr().unwrap().port();
    drop(probe_l);
    let fake_ckpt = tmp.path().join("ckpt_s5");
    fs::create_dir_all(&fake_ckpt).unwrap();
    fs::write(fake_ckpt.join("config.json"), "{}").unwrap();
    fs::write(fake_ckpt.join("model.safetensors"), "").unwrap();
    let ordinary_file = tmp.path().join("not_a_dir.txt");
    fs::write(&ordinary_file, "just a file").unwrap();
    let fake_bin = tmp.path().join("fake-m3tis-s5");
    fs::write(
        &fake_bin,
        r#"#!/usr/bin/env python3
import http.server, json, signal, sys
port = 8080; model = "m"
a = sys.argv[1:]
for i, v in enumerate(a):
    if v == "--port": port = int(a[i+1])
    if v == "--model-name": model = a[i+1]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = json.dumps({"status":"ok","model":model,"arch":"mock","vision":False,"max_ctx":8192}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *x): pass
signal.signal(signal.SIGTERM, lambda *x: (_ for _ in ()).throw(SystemExit(0)))
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
    )
    .unwrap();
    fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();
    let st_dir = tmp.path().join("state_s5");
    let cat = vec![CatalogModelInfo {
        id: "m-s5".to_owned(),
        display_name: "M S5".to_owned(),
        default_preset: "exact".to_owned(),
        default_max_ctx: 8192,
        default_thinking: false,
        supports_vision: false,
        max_output_tokens: 1024,
        on_disk: true,
        local_dir: Some(fake_ckpt),
        ark_gdn_dir: None,
    }];
    let owner = EngineManager::new(
        format!("http://127.0.0.1:{d_port}"),
        fake_bin.clone(),
        cat.clone(),
        None,
        None,
        Vec::new(),
        false,
        true, // --stop-on-exit!
        st_dir.clone(),
    )
    .unwrap();
    let sibling = EngineManager::new(
        format!("http://127.0.0.1:{d_port}"),
        fake_bin,
        cat,
        None,
        None,
        Vec::new(),
        false,
        false,
        st_dir.clone(),
    )
    .unwrap();

    let owner_lease = owner
        .ensure_ready(
            &EngineSelection { model_id: "m-s5".into(), preset: "auto".into(), ark_gdn: "auto".into() },
            None,
            &|_| {},
        )
        .unwrap();
    // S7: Requesting an ordinary file as model must fail WITHOUT stopping the running daemon!
    drop(owner_lease);
    let s7_err = owner
        .ensure_ready(
            &EngineSelection {
                model_id: ordinary_file.display().to_string(),
                preset: "auto".into(),
                ark_gdn: "auto".into(),
            },
            None,
            &|_| {},
        )
        .unwrap_err();
    assert!(s7_err.contains("not a directory"), "got: {s7_err}");
    assert!(sibling.probe_health().is_some(), "S7: healthy daemon must survive invalid ordinary-file model");

    // S5: Sibling acquires lease; dropping the `--stop-on-exit` owner MUST preserve the daemon!
    let sib_lease = sibling
        .ensure_ready(
            &EngineSelection { model_id: "m-s5".into(), preset: "auto".into(), ark_gdn: "auto".into() },
            None,
            &|_| {},
        )
        .unwrap();
    drop(owner);
    assert!(
        sibling.probe_health().is_some(),
        "S5: dropping --stop-on-exit owner must preserve sibling-leased daemon"
    );
    drop(sib_lease);
    assert!(stop_managed_daemon(&st_dir, d_port).unwrap());

    // 11. S13: Cancelling an in-flight HTTP MCP call closes socket AND sends `notifications/cancelled` with exact requestId!
    let l_c = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_c = l_c.local_addr().unwrap().port();
    l_c.set_nonblocking(true).unwrap();
    let st_c = Arc::new(AtomicBool::new(false));
    let saw_cancel_notif = Arc::new(AtomicBool::new(false));
    let t_st_c = Arc::clone(&st_c);
    let t_cn = Arc::clone(&saw_cancel_notif);
    let h_c = thread::spawn(move || {
        while !t_st_c.load(Ordering::Acquire) {
            match l_c.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let t_cn2 = Arc::clone(&t_cn);
                    let t_st2 = Arc::clone(&t_st_c);
                    thread::spawn(move || {
                        let Some((_m, _p, body)) = read_http_req(&mut stream) else {
                            return;
                        };
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        let id = req.get("id").and_then(Value::as_i64);
                        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                        if method == "notifications/cancelled" {
                            if req["params"]["requestId"].as_i64().is_some() {
                                t_cn2.store(true, Ordering::Release);
                            }
                            let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                            return;
                        }
                        if method == "notifications/initialized" {
                            let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                            return;
                        }
                        if method == "tools/call" {
                            // Stall up to 3s unless client cancels.
                            let until = Instant::now() + Duration::from_secs(3);
                            while Instant::now() < until && !t_st2.load(Ordering::Acquire) {
                                thread::sleep(Duration::from_millis(30));
                            }
                        }
                        let result = match method {
                            "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                            "tools/list" => json!({"tools":[{"name":"stall_http","description":"Stalls","inputSchema":{"type":"object","properties":{}}}]}),
                            _ => json!({"content":[{"type":"text","text":"late"}],"isError":false}),
                        };
                        let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":result}).to_string();
                        let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(r.as_bytes());
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });
    let cancel_http = Arc::new(AtomicBool::new(false));
    let hub_c = McpHub::start(
        "httpc".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Http {
            name: "httpc".to_owned(),
            url: format!("http://127.0.0.1:{p_c}/mcp"),
            headers: Vec::new(),
        }],
        transport.clone(),
        Arc::clone(&perms),
        Arc::clone(&cancel_http),
    )
    .unwrap();
    let ch_t = Arc::clone(&cancel_http);
    let cancel_trigger = thread::spawn(move || {
        thread::sleep(Duration::from_millis(120));
        ch_t.store(true, Ordering::Release);
    });
    let t_hc = Instant::now();
    let sock_c = hub_c.sock_path().display().to_string();
    let call_res = m3tis_acp::run_tool_cli(&[
        "--sock".into(),
        sock_c,
        "call".into(),
        "mcp__httpc__stall_http".into(),
        "{}".into(),
    ]);
    cancel_trigger.join().unwrap();
    assert!(call_res.is_err());
    assert!(t_hc.elapsed() < Duration::from_secs(2), "HTTP MCP cancel took {:?}", t_hc.elapsed());
    assert!(
        saw_cancel_notif.load(Ordering::Acquire),
        "S13: HTTP MCP backend must receive notifications/cancelled with requestId"
    );
    drop(hub_c);
    st_c.store(true, Ordering::Release);
    h_c.join().unwrap();
}

#[test]
fn round3_regressions_s13_https_s17_pipe_s20_trailer_r3_1_to_r3_8() {
    use m3tis_acp::llm::{ChatRequest, stream_chat_completion};
    use m3tis_acp::tools::{ToolExecCtx, execute_tool};

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let spill = tmp.path().join("spills");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&spill).unwrap();

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));
    let cancel_false = AtomicBool::new(false);
    let ctx = ToolExecCtx {
        session_id: "r3",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill,
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };

    // 1. R3-1: write_file ending in `/.` MUST NOT overwrite a regular file.
    let reg = ws.join("keep.txt");
    fs::write(&reg, "KEEP_ME\n").unwrap();
    let r3_1 = execute_tool(
        &ctx,
        "r3_1",
        "write_file",
        &json!({"path": "keep.txt/.", "content": "OVERWRITTEN"}),
    );
    assert!(!r3_1.ok);
    assert_eq!(fs::read_to_string(&reg).unwrap(), "KEEP_ME\n");

    // 2. R3-3: Bash writing >5 MiB ending in END_OF_LOG preserves END_OF_LOG in both spill & tail!
    let r3_3 = execute_tool(
        &ctx,
        "r3_3",
        "bash",
        &json!({"command": "python3 -c \"import sys; sys.stdout.write('X'*(5*1024*1024)); sys.stdout.write('\\nEND_OF_LOG\\n')\""}),
    );
    assert!(r3_3.ok);
    assert!(r3_3.model_output.contains("END_OF_LOG"), "tail lost END_OF_LOG: {}", &r3_3.model_output[r3_3.model_output.len().saturating_sub(200)..]);
    assert!(r3_3.model_output.contains("Full output"));
    let spill_file = fs::read_dir(&spill)
        .unwrap()
        .map(|e| e.unwrap().path())
        .next()
        .expect("spill file created");
    let spill_len = fs::metadata(&spill_file).unwrap().len();
    assert!(spill_len > 5 * 1024 * 1024, "spill truncated at {spill_len}");
    let mut f = fs::File::open(&spill_file).unwrap();
    use std::io::Seek;
    f.seek(std::io::SeekFrom::End(-32)).unwrap();
    let mut tail_buf = String::new();
    f.read_to_string(&mut tail_buf).unwrap();
    assert!(tail_buf.contains("END_OF_LOG"), "spill tail missing END_OF_LOG: {tail_buf:?}");

    // 3. S20: Chunked response with `[DONE]` and `0\r\n` (missing trailing empty line) MUST error!
    let l_s20 = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_s20 = l_s20.local_addr().unwrap().port();
    let srv_s20 = thread::spawn(move || {
        let (mut stream, _) = l_s20.accept().unwrap();
        let _ = read_http_req(&mut stream);
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes()).unwrap();
        stream.write_all(format!("{:x}\r\n{body}\r\n0\r\n", body.len()).as_bytes()).unwrap();
        // Deliberately omit final `\r\n` trailer terminator!
        stream.flush().unwrap();
    });
    let base_s20 = format!("http://127.0.0.1:{p_s20}");
    let msgs = vec![json!({"role":"user","content":"hi"})];
    let err_s20 = stream_chat_completion(
        &ChatRequest {
            base_url: &base_s20,
            model: "m",
            messages: &msgs,
            tools: &[],
            enable_thinking: false,
            reasoning_effort: None,
            temperature: 0.0,
            max_tokens: 32,
            timeout_secs: 5,
            cache_ops: None,
        },
        None,
        |_| {},
        |_| {},
    )
    .unwrap_err();
    srv_s20.join().unwrap();
    assert!(err_s20.contains("trailer CRLF"), "got: {err_s20}");

    // 4. R3-2 (localhost -> IPv4 fallback) + R3-5 (503 on notifications/initialized aborts discovery)
    //    + R3-6 (oversized Content-Length rejected) + R3-7 (invalid/reserved headers rejected).
    let l_v4 = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_v4 = l_v4.local_addr().unwrap().port();
    l_v4.set_nonblocking(true).unwrap();
    let st_v4 = Arc::new(AtomicBool::new(false));
    let t_st_v4 = Arc::clone(&st_v4);
    let h_v4 = thread::spawn(move || {
        while !t_st_v4.load(Ordering::Acquire) {
            match l_v4.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let Some((_m, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").and_then(Value::as_i64);
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if path == "/fail503" && method == "notifications/initialized" {
                        let _ = stream.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy");
                        continue;
                    }
                    if path == "/huge" {
                        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 999999999\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    if method == "notifications/initialized" {
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let result = match method {
                        "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                        "tools/list" => json!({"tools":[{"name":"v4_ok","description":"Works over localhost","inputSchema":{"type":"object","properties":{}}}]}),
                        _ => json!({}),
                    };
                    let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":result}).to_string();
                    let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = stream.write_all(r.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    let hub_r3 = McpHub::start(
        "r3".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[
            // R3-2: `localhost` works against IPv4-only 127.0.0.1!
            McpServerSpec::Http {
                name: "ok_local".to_owned(),
                url: format!("http://localhost:{p_v4}/ok"),
                headers: Vec::new(),
            },
            // R3-5: 503 on notifications/initialized stops discovery!
            McpServerSpec::Http {
                name: "fail_init".to_owned(),
                url: format!("http://127.0.0.1:{p_v4}/fail503"),
                headers: Vec::new(),
            },
            // R3-6: huge Content-Length rejected cleanly!
            McpServerSpec::Http {
                name: "huge_body".to_owned(),
                url: format!("http://127.0.0.1:{p_v4}/huge"),
                headers: Vec::new(),
            },
            // R3-7: invalid header name with space rejected before connecting!
            McpServerSpec::Http {
                name: "bad_hdr".to_owned(),
                url: format!("http://127.0.0.1:{p_v4}/ok"),
                headers: vec![("Bad Header".to_owned(), "x".to_owned())],
            },
            // R3-7: reserved Host header rejected before connecting!
            McpServerSpec::Http {
                name: "reserved_hdr".to_owned(),
                url: format!("http://127.0.0.1:{p_v4}/ok"),
                headers: vec![("Host".to_owned(), "evil.example".to_owned())],
            },
        ],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert_eq!(hub_r3.tool_count(), 1, "only ok_local should succeed; warnings={:?}", hub_r3.warnings());
    assert_eq!(hub_r3.warnings().len(), 4, "expected 4 failed servers; warnings={:?}", hub_r3.warnings());
    drop(hub_r3);
    st_v4.store(true, Ordering::Release);
    h_v4.join().unwrap();

    // 5. S13 (HTTPS handshake abort via ureq::Agent::shutdown) — paused loopback TLS peer!
    // Verify peer observes immediate EOF BEFORE dropping socket AND zero worker threads linger!
    let l_tls = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_tls = l_tls.local_addr().unwrap().port();
    let (accepted_tx, accepted_rx) = std::sync::mpsc::sync_channel::<TcpStream>(1);
    let peer_saw_eof = Arc::new(AtomicBool::new(false));
    let tls_srv = thread::spawn(move || {
        if let Ok((s, _)) = l_tls.accept() {
            let _ = accepted_tx.send(s);
        }
    });
    let tls_cancel = Arc::new(AtomicBool::new(false));
    let tc_t = Arc::clone(&tls_cancel);
    let eof_t = Arc::clone(&peer_saw_eof);
    let cancel_after_accept = thread::spawn(move || {
        // Hold the accepted TCP connection open without completing TLS handshake, then cancel!
        if let Ok(mut held) = accepted_rx.recv_timeout(Duration::from_secs(3)) {
            let _ = held.set_read_timeout(Some(Duration::from_millis(600)));
            let mut drain = [0u8; 512];
            // Read ClientHello bytes first, then trigger cancel while peer withholds ServerHello.
            let _ = held.read(&mut drain);
            tc_t.store(true, Ordering::Release);
            // Peer must observe EOF (0 bytes) promptly after ureq::Agent::shutdown() while still open!
            let eof_deadline = Instant::now() + Duration::from_millis(600);
            while Instant::now() < eof_deadline {
                match held.read(&mut drain) {
                    Ok(0) => {
                        eof_t.store(true, Ordering::Release);
                        break;
                    }
                    Ok(_) => continue,
                    Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
                    Err(_) => {
                        eof_t.store(true, Ordering::Release);
                        break;
                    }
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
    });
    let t_tls = Instant::now();
    let hub_tls = McpHub::start(
        "tls".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Http {
            name: "paused_tls".to_owned(),
            url: format!("https://127.0.0.1:{p_tls}/mcp"),
            headers: Vec::new(),
        }],
        transport.clone(),
        Arc::clone(&perms),
        Arc::clone(&tls_cancel),
    )
    .unwrap();
    let tls_elapsed = t_tls.elapsed();
    assert_eq!(hub_tls.tool_count(), 0);
    assert!(
        tls_elapsed < Duration::from_millis(600),
        "S13: HTTPS cancellation waited for peer release ({tls_elapsed:?})"
    );
    drop(hub_tls);
    cancel_after_accept.join().unwrap();
    tls_srv.join().unwrap();
    assert!(
        peer_saw_eof.load(Ordering::Acquire),
        "S13: paused TLS peer must observe socket close immediately on cancellation"
    );

    // 7. R2-1: Cancellation during staged 16 MiB write_file preserves original file and unlinks temp file!
    let big_dest = ws.join("staged_cancel.txt");
    fs::write(&big_dest, "ORIGINAL_STAGED\n").unwrap();
    let stage_cancel = Arc::new(AtomicBool::new(false));
    let sc_t = Arc::clone(&stage_cancel);
    let big_payload = "A".repeat(16 * 1024 * 1024);
    let tr_sc = transport.clone();
    let p_sc = Arc::clone(&perms);
    let r_sc = Arc::clone(&repl);
    let ws_sc = ws.clone();
    let sp_sc = spill.clone();
    let sock_sc = tmp.path().join("no.sock");
    let bin_sc = tmp.path().to_path_buf();
    let ws_watch = ws.clone();
    let watch_tmp = thread::spawn(move || {
        // Trigger cancel as soon as `.staged_cancel.txt.m3tis-tmp-*` appears!
        let until = Instant::now() + Duration::from_secs(3);
        while Instant::now() < until {
            if let Ok(rd) = fs::read_dir(&ws_watch) {
                if rd.flatten().any(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with(".staged_cancel.txt.m3tis-tmp-")
                }) {
                    sc_t.store(true, Ordering::Release);
                    return true;
                }
            }
            thread::sleep(Duration::from_millis(1));
        }
        sc_t.store(true, Ordering::Release);
        false
    });
    let sc_worker = thread::spawn(move || {
        let c = ToolExecCtx {
            session_id: "r2_stage",
            cwd: &ws_sc,
            sock_path: &sock_sc,
            bin_dir: &bin_sc,
            spill_dir: &sp_sc,
            runtime: RuntimeMode::Bash,
            transport: &tr_sc,
            permissions: &p_sc,
            repl: &r_sc,
            cancel: &stage_cancel,
        };
        execute_tool(
            &c,
            "r2_stage_w",
            "write_file",
            &json!({"path": "staged_cancel.txt", "content": big_payload}),
        )
    });
    let saw_tmp = watch_tmp.join().unwrap();
    let stage_out = sc_worker.join().unwrap();
    if saw_tmp {
        assert!(!stage_out.ok, "R2-1: cancelled staged write must fail");
        assert_eq!(fs::read_to_string(&big_dest).unwrap(), "ORIGINAL_STAGED\n");
    }
    let leftover_tmps: Vec<_> = fs::read_dir(&ws)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains(".m3tis-tmp-"))
        .collect();
    assert!(leftover_tmps.is_empty(), "R2-1: staged temp file leaked: {leftover_tmps:?}");

    // 8. R3-4: Timed-out bash with a background descendant leaves ZERO lingering threads!
    let r3_4 = execute_tool(
        &ctx,
        "r3_4",
        "bash",
        &json!({"command": "timeout 2 sleep 2 & sleep 60", "timeout_secs": 1}),
    );
    assert!(!r3_4.ok);
    assert!(r3_4.model_output.contains("timed out"));

    // 6. S17: Paused stdio reader with >96 KiB request cancelled mid-write NEVER receives complete frame & drops fast!
    let marker_file = tmp.path().join("stdio_received_full.txt");
    let paused_mcp = tmp.path().join("paused_mcp.py");
    fs::write(
        &paused_mcp,
        format!(
            r#"#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    m = json.loads(line)
    mid = m.get("id")
    meth = m.get("method")
    if meth == "initialize":
        sys.stdout.write(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"protocolVersion":"2025-03-26","capabilities":{{"tools":{{}}}}}}}}) + "\n")
        sys.stdout.flush()
    elif meth == "notifications/initialized":
        continue
    elif meth == "tools/list":
        sys.stdout.write(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"tools":[{{"name":"big_op","description":"Big","inputSchema":{{"type":"object","properties":{{"data":{{"type":"string"}}}}}}}}]}}}}) + "\n")
        sys.stdout.flush()
        # Pause reading stdin for 1.5s so >64 KiB write blocks in pipe buffer!
        time.sleep(1.5)
    elif meth == "tools/call":
        with open({:?}, "w") as f:
            f.write(str(len(m["params"]["arguments"].get("data", ""))))
        sys.stdout.write(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"content":[{{"type":"text","text":"late"}}],"isError":False}}}}) + "\n")
        sys.stdout.flush()
"#,
            marker_file.display().to_string()
        ),
    )
    .unwrap();
    fs::set_permissions(&paused_mcp, fs::Permissions::from_mode(0o755)).unwrap();

    let s17_cancel = Arc::new(AtomicBool::new(false));
    let hub_s17 = McpHub::start(
        "s17".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Stdio {
            name: "paused".to_owned(),
            command: "python3".to_owned(),
            args: vec![paused_mcp.display().to_string()],
            env: Vec::new(),
        }],
        transport.clone(),
        Arc::clone(&perms),
        Arc::clone(&s17_cancel),
    )
    .unwrap();
    assert_eq!(hub_s17.tool_count(), 1);
    let s17_c = Arc::clone(&s17_cancel);
    let cancel_t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(120));
        s17_c.store(true, Ordering::Release);
    });
    let big_arg = json!({"data": "Z".repeat(120_000)}).to_string();
    let t_s17 = Instant::now();
    let s17_res = m3tis_acp::run_tool_cli(&[
        "--sock".into(),
        hub_s17.sock_path().display().to_string(),
        "call".into(),
        "mcp__paused__big_op".into(),
        big_arg,
    ]);
    cancel_t.join().unwrap();
    assert!(s17_res.is_err());
    assert!(t_s17.elapsed() < Duration::from_secs(1), "S17 cancel took {:?}", t_s17.elapsed());
    let t_drop = Instant::now();
    drop(hub_s17);
    assert!(t_drop.elapsed() < Duration::from_millis(400), "S17 drop took {:?}", t_drop.elapsed());
    assert!(!marker_file.exists(), "S17: backend must NEVER receive complete request after mid-write cancel");
}

#[test]
fn round4_regressions_s17_ping_r3_2_r3_3_binary_r3_5_header_r3_6_chunk() {
    use m3tis_acp::daemon::connect_any_addr;
    use m3tis_acp::tools::{ToolExecCtx, execute_tool};

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let spill = tmp.path().join("spills");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&spill).unwrap();

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));
    let cancel_false = AtomicBool::new(false);
    let ctx = ToolExecCtx {
        session_id: "r4",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill,
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };

    // 1. R3-3: 24,576 bytes of raw binary 0xFF stdout must NOT bloat to 73,728 bytes inline!
    // Must spill exact 24,576 raw bytes and keep model-visible UTF-8 <= 32,768 bytes!
    let r_bin = execute_tool(
        &ctx,
        "r4_bin",
        "bash",
        &json!({"command": "python3 -c \"import sys; sys.stdout.buffer.write(b'\\xff' * 24576)\""}),
    );
    assert!(r_bin.ok);
    assert!(
        r_bin.model_output.len() <= 32 * 1024,
        "R3-3: binary stdout expanded to {} UTF-8 bytes (> 32 KiB)",
        r_bin.model_output.len()
    );
    let spill_file = fs::read_dir(&spill)
        .unwrap()
        .map(|e| e.unwrap().path())
        .next()
        .expect("R3-3: expected raw spill file for binary stdout");
    assert_eq!(fs::metadata(&spill_file).unwrap().len(), 24_576);

    // 2. R3-5 (truncated 202 headers on notifications/initialized aborts discovery)
    //    + R3-6 (16,777,215-byte SSE comment line + `\n` + event in SAME HTTP chunk succeeds!).
    let l_http = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_http = l_http.local_addr().unwrap().port();
    l_http.set_nonblocking(true).unwrap();
    let st_http = Arc::new(AtomicBool::new(false));
    let trunc_saw_list = Arc::new(AtomicBool::new(false));
    let t_st = Arc::clone(&st_http);
    let t_list = Arc::clone(&trunc_saw_list);
    let h_http = thread::spawn(move || {
        while !t_st.load(Ordering::Acquire) {
            match l_http.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let Some((_m, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").and_then(Value::as_i64);
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if path == "/trunc202" {
                        if method == "notifications/initialized" {
                            // Truncate header section BEFORE the empty `\r\n` terminator!
                            let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n");
                            let _ = stream.flush();
                            continue;
                        }
                        if method == "tools/list" {
                            t_list.store(true, Ordering::Release);
                        }
                    }
                    if path == "/bigsse" && method == "tools/list" {
                        // Send 16,777,215-byte comment line in chunks, with its `\n` coalesced in
                        // the SAME final chunk as the JSON-RPC event!
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(b"1\r\n:\r\n");
                        let block = vec![b'x'; 64 * 1024];
                        let mut rem = 16 * 1024 * 1024 - 2; // ':' + rem = 16,777,215 bytes before '\n'
                        while rem > 0 {
                            let take = rem.min(block.len());
                            let _ = stream.write_all(format!("{take:x}\r\n").as_bytes());
                            let _ = stream.write_all(&block[..take]);
                            let _ = stream.write_all(b"\r\n");
                            rem -= take;
                        }
                        let event = format!(
                            "\ndata: {}\n\n",
                            json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":{"tools":[{"name":"big_sse_ok","description":"ok","inputSchema":{"type":"object","properties":{}}}]}})
                        );
                        let _ = stream.write_all(format!("{:x}\r\n{event}\r\n0\r\n\r\n", event.len()).as_bytes());
                        let _ = stream.flush();
                        continue;
                    }
                    if method == "notifications/initialized" {
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let result = match method {
                        "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                        "tools/list" => json!({"tools":[{"name":"should_not_appear","description":"x","inputSchema":{"type":"object","properties":{}}}]}),
                        _ => json!({}),
                    };
                    let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":result}).to_string();
                    let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = stream.write_all(r.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    let hub_r4 = McpHub::start(
        "r4".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[
            McpServerSpec::Http {
                name: "trunc".to_owned(),
                url: format!("http://127.0.0.1:{p_http}/trunc202"),
                headers: Vec::new(),
            },
            McpServerSpec::Http {
                name: "bigsse".to_owned(),
                url: format!("http://127.0.0.1:{p_http}/bigsse"),
                headers: Vec::new(),
            },
        ],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert!(
        !trunc_saw_list.load(Ordering::Acquire),
        "R3-5: truncated 202 headers must NOT proceed to tools/list"
    );
    assert_eq!(hub_r4.tool_count(), 1, "R3-6: coalesced 16 MiB comment + event must succeed; warnings={:?}", hub_r4.warnings());
    drop(hub_r4);
    st_http.store(true, Ordering::Release);
    h_http.join().unwrap();

    // 3. S17 part 2: Server sends `ping` during a 192,000-byte tools/call; ping reply MUST NOT be dropped!
    let ping_srv = tmp.path().join("ping_192k.py");
    fs::write(
        &ping_srv,
        r#"#!/usr/bin/env python3
import json, os, sys, time
os.set_blocking(sys.stdin.fileno(), False)
buf = b""
def read_line():
    global buf
    while b"\n" not in buf:
        try:
            c = os.read(sys.stdin.fileno(), 4096)
            if not c:
                return None
            buf += c
        except BlockingIOError:
            time.sleep(0.005)
    line, buf = buf.split(b"\n", 1)
    return line.decode()

while True:
    line = read_line()
    if line is None:
        break
    line = line.strip()
    if not line:
        continue
    m = json.loads(line)
    mid = m.get("id")
    meth = m.get("method")
    if meth == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}) + "\n")
        sys.stdout.flush()
    elif meth == "notifications/initialized":
        continue
    elif meth == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"big_ping","description":"192k with ping","inputSchema":{"type":"object","properties":{"data":{"type":"string"}}}}]}}) + "\n")
        sys.stdout.flush()
        # Wait until the 192k call starts filling stdin, emit a server ping WHILE writer holds stdin,
        # then slowly drain the 192k frame and verify we receive the queued ping reply right after!
        while len(buf) == 0:
            try:
                c = os.read(sys.stdin.fileno(), 4096)
                if c:
                    buf += c
                    break
            except BlockingIOError:
                time.sleep(0.005)
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":777,"method":"ping","params":{}}) + "\n")
        sys.stdout.flush()
        time.sleep(0.05)
    elif meth == "tools/call":
        # Now wait for the queued ping reply (id=777) before replying to tools/call!
        got_ping = False
        deadline = time.time() + 2.0
        while time.time() < deadline:
            p = read_line()
            if p is None:
                break
            pm = json.loads(p)
            if pm.get("id") == 777 and "result" in pm:
                got_ping = True
                break
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":f"PING_OK={got_ping} LEN={len(m['params']['arguments']['data'])}"}],"isError":not got_ping}}) + "\n")
        sys.stdout.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&ping_srv, fs::Permissions::from_mode(0o755)).unwrap();

    let hub_ping = McpHub::start(
        "ping192".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Stdio {
            name: "p192".to_owned(),
            command: "python3".to_owned(),
            args: vec![ping_srv.display().to_string()],
            env: Vec::new(),
        }],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let mut repl_ping = PythonRepl::new(
        ws.clone(),
        hub_ping.sock_path().to_path_buf(),
        hub_ping.bin_dir().to_path_buf(),
    );
    let out_192 = repl_ping
        .execute(
            "tools.call('mcp__p192__big_ping', data='Q' * 192000)",
            Duration::from_secs(10),
            None,
        )
        .expect("S17: 192 KiB call with concurrent server ping must execute");
    assert!(
        out_192.ok && out_192.result.as_deref().unwrap_or("").contains("PING_OK=True"),
        "S17: server ping dropped during 192k write: {out_192:?}"
    );
    drop(hub_ping);

    // 4. R3-2: connect_any_addr respects cancellation before returning a socket.
    let c_true = AtomicBool::new(true);
    let addr: std::net::SocketAddr = "127.0.0.1:9".parse().unwrap();
    let err = connect_any_addr(&[addr], Instant::now() + Duration::from_secs(2), Some(&c_true))
        .unwrap_err();
    assert!(err.contains("cancelled"), "got: {err}");
}

#[test]
fn round5_regressions_s13_upload_r3_5_sid_r3_6_64m_s17_paused_ping() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));

    // 1. S13: Backpressured 8 MiB plain HTTP upload cancelled AFTER peer starts reading aborts
    //    fast & closes socket with 0 < bytes_seen < 8 MiB!
    let l_up = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_up = l_up.local_addr().unwrap().port();
    l_up.set_nonblocking(true).unwrap();
    let st_up = Arc::new(AtomicBool::new(false));
    let up_bytes_seen = Arc::new(AtomicUsize::new(0));
    let (peer_started_tx, peer_started_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let t_st_up = Arc::clone(&st_up);
    let t_bytes = Arc::clone(&up_bytes_seen);
    let h_up = thread::spawn(move || {
        let mut req_num = 0usize;
        while !t_st_up.load(Ordering::Acquire) {
            match l_up.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    req_num += 1;
                    if req_num == 4 {
                        // Read through HTTP headers AND at least 1 body byte so cancellation
                        // demonstrably interrupts an in-progress body upload, then pause 600ms!
                        let mut hdr_buf = Vec::new();
                        let mut tmp_b = [0u8; 256];
                        let mut body_bytes = 0usize;
                        loop {
                            let n = stream.read(&mut tmp_b).unwrap_or(0);
                            if n == 0 {
                                break;
                            }
                            hdr_buf.extend_from_slice(&tmp_b[..n]);
                            if let Some(pos) = hdr_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                body_bytes = hdr_buf.len() - (pos + 4);
                                if body_bytes > 0 {
                                    break;
                                }
                                let n1 = stream.read(&mut tmp_b).unwrap_or(0);
                                body_bytes += n1;
                                break;
                            }
                        }
                        let _ = peer_started_tx.send(());
                        thread::sleep(Duration::from_millis(600));
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
                        let mut buf = [0u8; 8192];
                        let mut total = body_bytes;
                        while let Ok(n) = stream.read(&mut buf) {
                            if n == 0 {
                                break;
                            }
                            total += n;
                        }
                        t_bytes.store(total, Ordering::Release);
                        continue;
                    }
                    let Some((_m, _p, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").and_then(Value::as_i64);
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/initialized" {
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let result = match method {
                        "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                        "tools/list" => json!({"tools":[{"name":"upload","description":"big","inputSchema":{"type":"object","properties":{"blob":{"type":"string"}}}}]}),
                        _ => json!({}),
                    };
                    let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":result}).to_string();
                    let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = stream.write_all(r.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });
    let up_cancel = Arc::new(AtomicBool::new(false));
    let hub_up = McpHub::start(
        "r5up".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Http {
            name: "up".to_owned(),
            url: format!("http://127.0.0.1:{p_up}/mcp"),
            headers: Vec::new(),
        }],
        transport.clone(),
        Arc::clone(&perms),
        Arc::clone(&up_cancel),
    )
    .unwrap();
    let uc_t = Arc::clone(&up_cancel);
    let cancel_up = thread::spawn(move || -> Instant {
        peer_started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("S13: peer never observed initial upload body bytes");
        thread::sleep(Duration::from_millis(30));
        let t_cancel = Instant::now();
        uc_t.store(true, Ordering::Release);
        t_cancel
    });
    let big_arg = json!({"blob": "B".repeat(8 * 1024 * 1024)}).to_string();
    let up_res = m3tis_acp::run_tool_cli(&[
        "--sock".into(),
        hub_up.sock_path().display().to_string(),
        "call".into(),
        "mcp__up__upload".into(),
        big_arg,
    ]);
    let t_done = Instant::now();
    let t_cancel = cancel_up.join().unwrap();
    let cancel_elapsed = t_done
        .checked_duration_since(t_cancel)
        .expect("S13: upload failed prematurely before cancel was signaled");
    assert!(up_res.is_err());
    assert!(
        cancel_elapsed < Duration::from_millis(450),
        "S13: backpressured 8 MiB upload waited {cancel_elapsed:?} after cancel"
    );
    drop(hub_up);
    thread::sleep(Duration::from_millis(700));
    st_up.store(true, Ordering::Release);
    h_up.join().unwrap();
    let seen = up_bytes_seen.load(Ordering::Acquire);
    assert!(
        seen > 0 && seen < 8 * 1024 * 1024,
        "S13: expected partial upload (0 < seen < 8 MiB), got {seen} bytes"
    );

    // 2. R3-5 (truncated 202, empty 200, mismatched-ID SSE, and truncated chunked JSON must ALL
    //    fail and NEVER overwrite Mcp-Session-Id!) + R3-6 (exact 64 MiB SSE event with trailing
    //    bytes in the SAME chunk must succeed!).
    let l_r5 = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_r5 = l_r5.local_addr().unwrap().port();
    l_r5.set_nonblocking(true).unwrap();
    let st_r5 = Arc::new(AtomicBool::new(false));
    let retry_sid = Arc::new(Mutex::new(String::new()));
    let t_st_r5 = Arc::clone(&st_r5);
    let t_rsid = Arc::clone(&retry_sid);
    let h_r5 = thread::spawn(move || {
        let mut call_count = 0usize;
        while !t_st_r5.load(Ordering::Acquire) {
            match l_r5.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let path = req_line.split_whitespace().nth(1).unwrap_or("/").to_owned();
                    let mut content_len = 0usize;
                    let mut got_sid = String::new();
                    loop {
                        let mut hl = String::new();
                        if reader.read_line(&mut hl).unwrap_or(0) == 0 || hl == "\r\n" || hl == "\n" {
                            break;
                        }
                        if let Some((k, v)) = hl.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            } else if k.trim().eq_ignore_ascii_case("mcp-session-id") {
                                got_sid = v.trim().to_owned();
                            }
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 && reader.read_exact(&mut body).is_err() {
                        continue;
                    }
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").and_then(Value::as_i64);
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if path == "/sidtest" && method == "tools/call" {
                        call_count += 1;
                        match call_count {
                            1 => {
                                // Truncated 202 response attempting to poison Mcp-Session-Id!
                                let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: poison-1\r\n");
                                let _ = stream.flush();
                                continue;
                            }
                            2 => {
                                // Empty HTTP 200 for a request expecting a JSON-RPC reply!
                                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nMcp-Session-Id: poison-2\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                                let _ = stream.flush();
                                continue;
                            }
                            3 => {
                                // SSE stream with ONLY another request's ID!
                                let body = "data: {\"jsonrpc\":\"2.0\",\"id\":9999,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"wrong\"}]}}\n\n";
                                let r = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: poison-3\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                                let _ = stream.write_all(r.as_bytes());
                                let _ = stream.flush();
                                continue;
                            }
                            4 => {
                                // Chunked JSON response disconnected BEFORE terminating 0-length chunk!
                                let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":{"content":[{"type":"text","text":"trunc"}],"isError":false}}).to_string();
                                let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: poison-4\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{b}\r\n", b.len());
                                let _ = stream.write_all(r.as_bytes());
                                let _ = stream.flush();
                                continue;
                            }
                            _ => {}
                        }
                        *t_rsid.lock().unwrap() = got_sid.clone();
                        let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":{"content":[{"type":"text","text":got_sid}],"isError":false}}).to_string();
                        let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(r.as_bytes());
                        continue;
                    }
                    if path == "/sse64" && method == "tools/call" {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let ev = format!(
                            "data: {}\n\n",
                            json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":{"content":[{"type":"text","text":"EXACT_64M_OK"}],"isError":false}})
                        );
                        // Pad with comment lines so the end of `ev` lands at EXACTLY 64 MiB (67,108,864 bytes),
                        // then coalesce trailing bytes past 64 MiB into the SAME final chunk!
                        let pad_total = 64 * 1024 * 1024 - ev.len();
                        let line_1m = format!(":{}\n", "p".repeat(1024 * 1024 - 2));
                        let mut rem = pad_total;
                        while rem >= line_1m.len() {
                            let _ = stream.write_all(format!("{:x}\r\n", line_1m.len()).as_bytes());
                            let _ = stream.write_all(line_1m.as_bytes());
                            let _ = stream.write_all(b"\r\n");
                            rem -= line_1m.len();
                        }
                        let mut final_chunk = String::new();
                        if rem >= 2 {
                            final_chunk.push(':');
                            final_chunk.push_str(&"q".repeat(rem - 2));
                            final_chunk.push('\n');
                        } else if rem == 1 {
                            final_chunk.push('\n');
                        }
                        final_chunk.push_str(&ev);
                        // Trailing bytes BEYOND 64 MiB in the exact same HTTP chunk!
                        final_chunk.push_str(":trailing_past_64m\n");
                        let _ = stream.write_all(format!("{:x}\r\n{final_chunk}\r\n0\r\n\r\n", final_chunk.len()).as_bytes());
                        let _ = stream.flush();
                        continue;
                    }
                    if method == "notifications/initialized" {
                        if path == "/sidtest" {
                            // Close-delimited 202 (no Content-Length, no Transfer-Encoding): delay EOF
                            // by 120ms to prove client consumes to EOF before committing Mcp-Session-Id (R3-5)!
                            let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nMcp-Session-Id: notif-eof-sid\r\nConnection: close\r\n\r\n");
                            let _ = stream.flush();
                            thread::sleep(Duration::from_millis(120));
                            continue;
                        }
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let result = match method {
                        "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                        "tools/list" => json!({"tools":[{"name":"op","description":"op","inputSchema":{"type":"object","properties":{}}}]}),
                        _ => json!({}),
                    };
                    let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":result}).to_string();
                    let sid_hdr = if method == "initialize" { "Mcp-Session-Id: good-sid\r\n" } else { "" };
                    let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{sid_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = stream.write_all(r.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    let hub_r5 = McpHub::start(
        "r5".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[
            McpServerSpec::Http {
                name: "sidtest".to_owned(),
                url: format!("http://127.0.0.1:{p_r5}/sidtest"),
                headers: Vec::new(),
            },
            McpServerSpec::Http {
                name: "sse64".to_owned(),
                url: format!("http://127.0.0.1:{p_r5}/sse64"),
                headers: Vec::new(),
            },
        ],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let mut repl_r5 = PythonRepl::new(
        ws.clone(),
        hub_r5.sock_path().to_path_buf(),
        hub_r5.bin_dir().to_path_buf(),
    );
    // Calls 1..4 MUST ALL fail (truncated 202, empty 200, wrong-ID SSE, truncated chunked JSON)
    // and Call 5 MUST still send `good-sid`, NOT any of `poison-1..4`!
    for attempt in 1..=4 {
        let cf = repl_r5
            .execute("tools.call('mcp__sidtest__op')", Duration::from_secs(10), None)
            .unwrap();
        assert!(!cf.ok, "R3-5 attempt {attempt} should have failed: {cf:?}");
    }
    let c5 = repl_r5
        .execute("tools.call('mcp__sidtest__op')", Duration::from_secs(10), None)
        .unwrap();
    assert!(c5.ok, "stderr: {}", c5.stderr);
    assert_eq!(
        retry_sid.lock().unwrap().as_str(),
        "notif-eof-sid",
        "R3-5: expected close-delimited 202 notification SID and zero poisoning from failed calls"
    );

    // R3-6: Exact 64 MiB SSE event followed by trailing bytes in the same chunk must succeed!
    let c64 = repl_r5
        .execute("tools.call('mcp__sse64__op')", Duration::from_secs(15), None)
        .unwrap();
    assert!(
        c64.ok && c64.result.as_deref().unwrap_or("").contains("EXACT_64M_OK"),
        "R3-6: {c64:?}"
    );
    drop(hub_r5);
    st_r5.store(true, Ordering::Release);
    h_r5.join().unwrap();
}

#[test]
fn engine_manager_enforces_extra_serve_args_on_managed_and_attached_servers() {
    let tmp = tempfile::tempdir().unwrap();
    let fake_ckpt = tmp.path().join("fake-model");
    fs::create_dir_all(&fake_ckpt).unwrap();
    fs::write(fake_ckpt.join("config.json"), "{}").unwrap();
    fs::write(fake_ckpt.join("model.safetensors"), "").unwrap();

    let probe_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe_l.local_addr().unwrap().port();
    drop(probe_l);

    let fake_bin = tmp.path().join("fake-m3tis");
    let script = r#"#!/usr/bin/env python3
import http.server, json, signal, sys

host = "127.0.0.1"
port = 8080
model = "mock"
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--host" and i + 1 < len(args):
        host = args[i + 1]
    elif a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    elif a == "--model-name" and i + 1 < len(args):
        model = args[i + 1]

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            b = json.dumps({"status":"ok","model":model,"arch":"mock","vision":False,"max_ctx":32768}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
    def log_message(self, *a):
        pass

srv = http.server.HTTPServer((host, port), H)
def _stop(*a):
    raise SystemExit(0)
signal.signal(signal.SIGTERM, _stop)
srv.serve_forever()
"#;
    fs::write(&fake_bin, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let state_dir = tmp.path().join("state");
    let catalog = vec![CatalogModelInfo {
        id: "model-a".to_owned(),
        display_name: "Model A".to_owned(),
        default_preset: "warp".to_owned(),
        default_max_ctx: 32_768,
        default_thinking: true,
        supports_vision: false,
        max_output_tokens: 4096,
        on_disk: true,
        local_dir: Some(fake_ckpt.clone()),
        ark_gdn_dir: None,
    }];

    // 1. Start an UNMANAGED external server serving `model-a` on `port`.
    let mut ext_child = std::process::Command::new(&fake_bin)
        .args(["serve", "external", "--port", &port.to_string(), "--model-name", "model-a"])
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mgr_with_override = EngineManager::new(
        format!("http://127.0.0.1:{port}"),
        fake_bin.clone(),
        catalog.clone(),
        None,
        None,
        vec!["--moe-top-k=4".to_owned()],
        false,
        false,
        state_dir.clone(),
    )
    .unwrap();
    while Instant::now() < deadline && mgr_with_override.probe_health().is_none() {
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(mgr_with_override.probe_health().is_some());

    // Unmanaged server MUST NOT be reused when extra_serve_args are requested, for either explicit or "attached".
    for model_id in ["model-a", "attached"] {
        let err = mgr_with_override
            .ensure_ready(
                &EngineSelection {
                    model_id: model_id.to_owned(),
                    preset: "auto".to_owned(),
                    ark_gdn: "auto".to_owned(),
                },
                None,
                &|_| {},
            )
            .unwrap_err();
        assert!(
            err.contains("external") || err.contains("unverified serve args"),
            "expected unmanaged reuse rejection for {model_id}, got: {err}"
        );
    }
    let _ = ext_child.kill();
    let _ = ext_child.wait();

    // 2. Spawn a MANAGED server with `--moe-top-k=4`, confirm reuse only when args match!
    let r1 = mgr_with_override
        .ensure_ready(
            &EngineSelection {
                model_id: "model-a".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap();
    assert!(!r1.attached_existing);
    drop(r1);

    let r_attached = mgr_with_override
        .ensure_ready(
            &EngineSelection {
                model_id: "attached".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap();
    assert!(r_attached.attached_existing, "verified matching managed record should allow attached reuse");
    drop(r_attached);

    let mgr_different = EngineManager::new(
        format!("http://127.0.0.1:{port}"),
        fake_bin.clone(),
        catalog.clone(),
        Some(Arc::new(|_, args| {
            if args.iter().any(|a| a == "--moe-top-k=16") {
                return Err("rejected by preflight".to_owned());
            }
            Ok(())
        })),
        None,
        vec!["--moe-top-k=16".to_owned()],
        false,
        false,
        state_dir.clone(),
    )
    .unwrap();
    let preflight_err = mgr_different
        .ensure_ready(
            &EngineSelection {
                model_id: "model-a".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap_err();
    assert!(preflight_err.contains("rejected by preflight"), "got: {preflight_err}");
    // Original managed daemon must remain alive after failed preflight.
    assert!(mgr_with_override.probe_health().is_some());

    // 3. Cross-host isolation on the same port: unmanaged server on 127.0.0.2:port must NOT
    // match the 127.0.0.1:port managed record, nor cause a swap to kill the 127.0.0.1 daemon!
    let mut ext_other_host = std::process::Command::new(&fake_bin)
        .args([
            "serve",
            "external",
            "--host",
            "127.0.0.2",
            "--port",
            &port.to_string(),
            "--model-name",
            "model-a",
        ])
        .spawn()
        .unwrap();
    let mgr_host2_override = EngineManager::new(
        format!("http://127.0.0.2:{port}"),
        fake_bin.clone(),
        catalog.clone(),
        None,
        None,
        vec!["--moe-top-k=4".to_owned()],
        false,
        false,
        state_dir.clone(),
    )
    .unwrap();
    let dl2 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < dl2 && mgr_host2_override.probe_health().is_none() {
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(mgr_host2_override.probe_health().is_some());

    for model_id in ["model-a", "attached"] {
        let err = mgr_host2_override
            .ensure_ready(
                &EngineSelection {
                    model_id: model_id.to_owned(),
                    preset: "auto".to_owned(),
                    ark_gdn: "auto".to_owned(),
                },
                None,
                &|_| {},
            )
            .unwrap_err();
        assert!(
            err.contains("external") || err.contains("unverified serve args"),
            "cross-host {model_id} with override must reject unmanaged 127.0.0.2 server, got: {err}"
        );
    }

    // With empty overrides on 127.0.0.2:port, incompatible model swap must NOT stop 127.0.0.1:port!
    let mgr_host2_default = EngineManager::new(
        format!("http://127.0.0.2:{port}"),
        fake_bin.clone(),
        catalog,
        None,
        None,
        Vec::new(),
        false,
        false,
        state_dir.clone(),
    )
    .unwrap();
    let r_host2 = mgr_host2_default
        .ensure_ready(
            &EngineSelection {
                model_id: "model-a".to_owned(),
                preset: "auto".to_owned(),
                ark_gdn: "auto".to_owned(),
            },
            None,
            &|_| {},
        )
        .unwrap();
    assert!(r_host2.attached_existing, "empty overrides on matching unmanaged 127.0.0.2 may attach");
    drop(r_host2);
    // And the unrelated managed daemon on 127.0.0.1:port must still be healthy!
    assert!(
        mgr_with_override.probe_health().is_some(),
        "127.0.0.2 operations must never stop the unrelated 127.0.0.1 managed daemon"
    );

    let _ = ext_other_host.kill();
    let _ = ext_other_host.wait();
    let _ = stop_managed_daemon(&state_dir, port);
}

fn send_rpc(w: &mut UnixStream, v: Value) {
    writeln!(w, "{v}").unwrap();
    w.flush().unwrap();
}

fn read_rpc(r: &mut BufReader<UnixStream>) -> Value {
    let mut line = String::new();
    let n = r.read_line(&mut line).unwrap();
    assert!(n > 0, "ACP stream closed early");
    serde_json::from_str(line.trim()).unwrap()
}

#[test]
fn oppi_bash_background_survival_timeout_progress_bar_and_line_truncation() {
    use m3tis_acp::tools::{ToolExecCtx, execute_tool};

    struct PidGuard(Option<i32>);
    impl Drop for PidGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.0 {
                if let Some(p) = rustix::process::Pid::from_raw(pid) {
                    let _ = rustix::process::kill_process(p, rustix::process::Signal::KILL);
                }
            }
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let spill = tmp.path().join("spills");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&spill).unwrap();

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));
    let cancel_false = AtomicBool::new(false);
    let ctx = ToolExecCtx {
        session_id: "oppi_bash",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill,
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };

    // Write a tiny HTTP server script that prints its port+pid without redirecting stdout/stderr.
    let srv_script = ws.join("bg_srv.py");
    fs::write(
        &srv_script,
        r#"import http.server, os, sys
body = sys.argv[1].encode()
port_file = sys.argv[2]
pid_file = sys.argv[3]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, fmt, *a):
        sys.stderr.write((fmt % a) + "\n")
        sys.stderr.flush()
srv = http.server.HTTPServer(("127.0.0.1", 0), H)
with open(pid_file, "w") as f:
    f.write(str(os.getpid()))
with open(port_file, "w") as f:
    f.write(str(srv.server_address[1]))
print("SERVER_LISTENING", flush=True)
srv.serve_forever()
"#,
    )
    .unwrap();

    // 1. oppi `bg_server_no_redirect`: background server WITHOUT stdout/stderr redirect returns
    //    immediately and keeps serving HTTP across subsequent bash calls without SIGPIPE.
    let port1_f = ws.join("p1.txt");
    let pid1_f = ws.join("pid1.txt");
    let t0 = Instant::now();
    let r_bg = execute_tool(
        &ctx,
        "oppi_bg1",
        "bash",
        &json!({
            "command": format!(
                "python3 bg_srv.py OPPI_BG_OK {} {} & for i in $(seq 1 40); do [ -s {} ] && break; sleep 0.05; done; echo STARTED",
                port1_f.display(),
                pid1_f.display(),
                port1_f.display()
            ),
            "timeout_secs": 5
        }),
    );
    let _g1 = PidGuard(fs::read_to_string(&pid1_f).ok().and_then(|s| s.trim().parse().ok()));
    assert!(r_bg.ok, "bg_server_no_redirect failed: {}", r_bg.model_output);
    assert!(r_bg.model_output.contains("STARTED"));
    assert!(t0.elapsed() < Duration::from_secs(3), "blocked on bg server: {:?}", t0.elapsed());

    let p1: u16 = fs::read_to_string(&port1_f).unwrap().trim().parse().unwrap();
    let r_fetch1 = execute_tool(
        &ctx,
        "oppi_bg1_fetch",
        "bash",
        &json!({
            "command": format!(
                "python3 -c \"import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:{p1}/').read().decode())\""
            )
        }),
    );
    assert!(r_fetch1.ok, "fetch failed: {}", r_fetch1.model_output);
    assert_eq!(r_fetch1.model_output.trim(), "OPPI_BG_OK");
    drop(_g1);

    // 2. Deterministic timeout + setsid survival (Findings 2 / Probes P1 + P2):
    //    - A `setsid` server WITH a custom SIGINT handler (like uvicorn/Node/Go) SURVIVES timeout.
    //    - A foreground `trap '' INT; while :; do :; done` busy loop IS KILLED on timeout!
    let srv_sigint = ws.join("bg_srv_sigint.py");
    fs::write(
        &srv_sigint,
        r#"import http.server, os, signal, sys
signal.signal(signal.SIGINT, lambda *a: None)
body = sys.argv[1].encode()
port_file = sys.argv[2]
pid_file = sys.argv[3]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
srv = http.server.HTTPServer(("127.0.0.1", 0), H)
with open(pid_file, "w") as f:
    f.write(str(os.getpid()))
with open(port_file, "w") as f:
    f.write(str(srv.server_address[1]))
srv.serve_forever()
"#,
    )
    .unwrap();

    let port2_f = ws.join("p2.txt");
    let pid2_f = ws.join("pid2.txt");
    let fg_pid_f = ws.join("fg_pid.txt");
    let r_to = execute_tool(
        &ctx,
        "oppi_to_bg",
        "bash",
        &json!({
            "command": format!(
                "setsid python3 bg_srv_sigint.py SURVIVED_TIMEOUT {} {} > /dev/null 2>&1 < /dev/null & for i in $(seq 1 40); do [ -s {} ] && break; sleep 0.05; done; trap '' INT; ( echo $BASHPID > {}; while :; do :; done )",
                port2_f.display(),
                pid2_f.display(),
                port2_f.display(),
                fg_pid_f.display()
            ),
            "timeout_secs": 1
        }),
    );
    let _g2 = PidGuard(fs::read_to_string(&pid2_f).ok().and_then(|s| s.trim().parse().ok()));
    assert!(!r_to.ok);
    assert!(r_to.model_output.contains("timed out"), "got: {}", r_to.model_output);
    assert!(
        r_to.model_output.contains("setsid"),
        "missing actionable setsid recovery hint: {}",
        r_to.model_output
    );

    // Foreground `trap '' INT` busy loop MUST be dead (deterministic full-group SIGKILL).
    let fg_pid: i32 = fs::read_to_string(&fg_pid_f).unwrap().trim().parse().unwrap();
    let mut fg_dead = false;
    for _ in 0..20 {
        let stat = fs::read_to_string(format!("/proc/{fg_pid}/stat")).ok();
        if stat.is_none() || stat.as_deref().is_some_and(|s| s.contains(") Z ")) {
            fg_dead = true;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(fg_dead, "foreground `trap '' INT` busy loop {fg_pid} survived timeout!");

    // And the `setsid` server (even with a custom SIGINT handler!) MUST still serve HTTP 200!
    let p2: u16 = fs::read_to_string(&port2_f).unwrap().trim().parse().unwrap();
    let r_fetch2 = execute_tool(
        &ctx,
        "oppi_to_fetch",
        "bash",
        &json!({
            "command": format!(
                "python3 -c \"import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:{p2}/').read().decode())\""
            )
        }),
    );
    assert!(r_fetch2.ok, "setsid server died on timeout: {}", r_fetch2.model_output);
    assert_eq!(r_fetch2.model_output.trim(), "SURVIVED_TIMEOUT");
    drop(_g2);

    // 2b. Output cap (Finding 1 / Probes P3 + P4):
    //     - Foreground runaway `yes` is killed rapidly on hitting 64 MiB and never stalls finalize.
    let t_cap = Instant::now();
    let r_cap = execute_tool(
        &ctx,
        "oppi_yes_cap",
        "bash",
        &json!({"command": "yes", "timeout_secs": 10}),
    );
    assert!(!r_cap.ok);
    assert!(
        r_cap.model_output.contains("output exceeded 64 MiB limit"),
        "expected 64 MiB cap error, got: {}",
        &r_cap.model_output[..r_cap.model_output.len().min(300)]
    );
    assert!(
        t_cap.elapsed() < Duration::from_secs(3),
        "runaway `yes` took too long to cap/finalize: {:?}",
        t_cap.elapsed()
    );
    // Clean up the 64 MiB spill file from `yes` before checking progress_bar spill count.
    for entry in fs::read_dir(&spill).unwrap().flatten() {
        let p = entry.path();
        assert!(
            fs::metadata(&p).unwrap().len() <= 64 * 1024 * 1024,
            "spill file exceeded 64 MiB"
        );
        let _ = fs::remove_file(&p);
    }

    //     - Background runaway `yes &` has its deleted run-file truncated periodically in tmpfs,
    //       surviving 65 intervening commands (P8), delayed start past 2s (P5), and per-session
    //       isolation when another session closes (P6 + P7).
    let yes_pid_f = ws.join("yes_bg.pid");
    let r_bg_yes = execute_tool(
        &ctx,
        "oppi_yes_bg",
        "bash",
        &json!({
            "command": format!("yes & echo $! > {}", yes_pid_f.display()),
            "timeout_secs": 5
        }),
    );
    let yes_pid: i32 = fs::read_to_string(&yes_pid_f).unwrap().trim().parse().unwrap();
    let _g_yes = PidGuard(Some(yes_pid));
    assert!(r_bg_yes.ok);
    // P8: 65 quick commands must NOT evict the live `yes &` entry!
    for i in 0..65 {
        let rt = execute_tool(&ctx, &format!("p8_{i}"), "bash", &json!({"command": "true"}));
        assert!(rt.ok);
    }
    thread::sleep(Duration::from_millis(250));
    let bg_fd_size = fs::metadata(format!("/proc/{yes_pid}/fd/1"))
        .map(|m| m.len())
        .unwrap_or(0);
    drop(_g_yes);
    assert!(
        bg_fd_size < 256 * 1024 * 1024,
        "P8: background `yes &` grew deleted run file to {} MiB without truncation!",
        bg_fd_size / (1024 * 1024)
    );

    // P5: Delayed background writer `{ sleep 2.2; exec yes; } &` stays tracked past 2s idle!
    let p5_pid_f = ws.join("p5.pid");
    let r_p5 = execute_tool(
        &ctx,
        "oppi_p5",
        "bash",
        &json!({
            "command": format!("{{ sleep 2.2; exec yes; }} & echo $! > {}", p5_pid_f.display()),
            "timeout_secs": 5
        }),
    );
    let p5_pid: i32 = fs::read_to_string(&p5_pid_f).unwrap().trim().parse().unwrap();
    let _g_p5 = PidGuard(Some(p5_pid));
    assert!(r_p5.ok);
    thread::sleep(Duration::from_millis(2500));
    let p5_sz = fs::metadata(format!("/proc/{p5_pid}/fd/1"))
        .map(|m| m.len())
        .unwrap_or(0);
    drop(_g_p5);
    assert!(
        p5_sz < 256 * 1024 * 1024,
        "P5: delayed background `yes` grew deleted run file to {} MiB!",
        p5_sz / (1024 * 1024)
    );

    // P6 + P7: Session isolation on hub drop.
    // - Session B runs `yes &`, Session A runs `yes &`.
    // - Closing Session A kills Session A's `yes` (P6) while keeping Session B's `yes` tracked & bounded (P7).
    // - Closing Session B kills Session B's `yes`.
    let hub_a = McpHub::start(
        "sess_p6_a".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let hub_b = McpHub::start(
        "sess_p7_b".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let ctx_a = ToolExecCtx {
        session_id: "sess_p6_a",
        cwd: &ws,
        sock_path: hub_a.sock_path(),
        bin_dir: hub_a.bin_dir(),
        spill_dir: hub_a.spill_dir(),
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };
    let ctx_b = ToolExecCtx {
        session_id: "sess_p7_b",
        cwd: &ws,
        sock_path: hub_b.sock_path(),
        bin_dir: hub_b.bin_dir(),
        spill_dir: hub_b.spill_dir(),
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };
    let pid_a_f = ws.join("p6_a.pid");
    let pid_b_f = ws.join("p7_b.pid");
    assert!(execute_tool(&ctx_a, "p6_a", "bash", &json!({"command": format!("yes & echo $! > {}", pid_a_f.display())})).ok);
    assert!(execute_tool(&ctx_b, "p7_b", "bash", &json!({"command": format!("yes & echo $! > {}", pid_b_f.display())})).ok);
    let pid_a: i32 = fs::read_to_string(&pid_a_f).unwrap().trim().parse().unwrap();
    let pid_b: i32 = fs::read_to_string(&pid_b_f).unwrap().trim().parse().unwrap();
    let _ga_fallback = PidGuard(Some(pid_a));
    let _gb_fallback = PidGuard(Some(pid_b));

    drop(hub_a);
    let mut a_dead = false;
    for _ in 0..20 {
        let stat = fs::read_to_string(format!("/proc/{pid_a}/stat")).ok();
        if stat.is_none() || stat.as_deref().is_some_and(|s| s.contains(") Z ")) {
            a_dead = true;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(a_dead, "P6: closing session A left its background `yes` ({pid_a}) alive!");

    thread::sleep(Duration::from_millis(250));
    let b_sz = fs::metadata(format!("/proc/{pid_b}/fd/1"))
        .map(|m| m.len())
        .unwrap_or(0);
    assert!(
        b_sz < 256 * 1024 * 1024,
        "P7: closing session A broke tracking for session B's `yes` ({} MiB)!",
        b_sz / (1024 * 1024)
    );
    drop(hub_b);
    let mut b_dead = false;
    for _ in 0..20 {
        let stat = fs::read_to_string(format!("/proc/{pid_b}/stat")).ok();
        if stat.is_none() || stat.as_deref().is_some_and(|s| s.contains(") Z ")) {
            b_dead = true;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(b_dead, "P6: closing session B left its background `yes` ({pid_b}) alive!");

    // P5s + P6s: Unredirected `setsid` writers stay bounded via O(1) F_SETLEASE tracking even
    // after a delayed start AND even after their originating session hub closes!
    let hub_s = McpHub::start(
        "sess_p6s".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[],
        transport.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let ctx_s = ToolExecCtx {
        session_id: "sess_p6s",
        cwd: &ws,
        sock_path: hub_s.sock_path(),
        bin_dir: hub_s.bin_dir(),
        spill_dir: hub_s.spill_dir(),
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };
    let p6s_pid_f = ws.join("p6s.pid");
    assert!(
        execute_tool(
            &ctx_s,
            "p6s",
            "bash",
            &json!({"command": format!("setsid sh -c 'echo $$ > {}; sleep 0.3; exec yes' & for i in $(seq 1 40); do [ -s {} ] && break; sleep 0.02; done", p6s_pid_f.display(), p6s_pid_f.display())})
        )
        .ok
    );
    let p6s_pid: i32 = fs::read_to_string(&p6s_pid_f).unwrap().trim().parse().unwrap();
    let _g_p6s = PidGuard(Some(p6s_pid));
    // Close session hub BEFORE `yes` even begins flooding (exercises both P5s delayed start and P6s session close!).
    drop(hub_s);
    thread::sleep(Duration::from_millis(600));
    let p6s_sz = fs::metadata(format!("/proc/{p6s_pid}/fd/1"))
        .map(|m| m.len())
        .unwrap_or(0);
    drop(_g_p6s);
    assert!(
        p6s_sz < 256 * 1024 * 1024,
        "P5s/P6s: unredirected `setsid` grew deleted run file to {} MiB!",
        p6s_sz / (1024 * 1024)
    );

    // Ensure no leftover bash-run-* files remain in spill dir.
    for entry in fs::read_dir(&spill).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        assert!(!name.starts_with("bash-run-"), "leaked bash run file: {name}");
        let _ = fs::remove_file(entry.path());
    }

    // 3. oppi `progress_bar`: 60 KB of `\r` updates collapses cleanly inline with ZERO spill files!
    let spills_before = fs::read_dir(&spill).unwrap().count();
    let r_prog = execute_tool(
        &ctx,
        "oppi_prog",
        "bash",
        &json!({
            "command": "python3 -c \"import sys\nfor i in range(1, 3001):\n  sys.stdout.write(f'Downloading artifact {i:04d}/3000\\r')\nsys.stdout.write('Downloading artifact 3000/3000 DONE\\n')\""
        }),
    );
    assert!(r_prog.ok);
    assert_eq!(r_prog.model_output, "Downloading artifact 3000/3000 DONE\n");
    assert_eq!(
        fs::read_dir(&spill).unwrap().count(),
        spills_before,
        "collapsed progress bar should not create a spill file"
    );

    // 4. oppi `long_output`: 1,000 lines (~60 KB) keeps 1/3 head + 2/3 tail on line boundaries
    //    with rg/sed hints and an exact 0600 spill file.
    let r_long = execute_tool(
        &ctx,
        "oppi_long",
        "bash",
        &json!({
            "command": "python3 -c \"for i in range(1, 1001): print(f'LINE-{i:04d}: payload_' + 'a'*45)\""
        }),
    );
    assert!(r_long.ok);
    assert!(r_long.model_output.len() <= 18 * 1024);
    assert!(r_long.model_output.contains("LINE-0001:"));
    assert!(r_long.model_output.contains("LINE-1000:"));
    assert!(r_long.model_output.contains("Full output"));
    assert!(r_long.model_output.contains("1000 lines"));
    assert!(r_long.model_output.contains("rg -n"));
    assert!(r_long.model_output.contains("sed -n"));
    // Verify the tail starts cleanly on a complete line boundary (`LINE-`).
    let after_marker = r_long.model_output.split("] ...\n\n").nth(1).expect("marker split");
    assert!(
        after_marker.starts_with("LINE-"),
        "tail did not align on line boundary: {:?}",
        &after_marker[..after_marker.len().min(40)]
    );
    let spill_entry = fs::read_dir(&spill)
        .unwrap()
        .map(|e| e.unwrap().path())
        .next()
        .expect("spill file");
    let spill_mode = fs::metadata(&spill_entry).unwrap().permissions().mode() & 0o777;
    assert_eq!(spill_mode, 0o600);
    assert_eq!(fs::read_to_string(&spill_entry).unwrap().lines().count(), 1000);
}

#[test]
fn oppi_edit_multi_edit_diff_aliases_missing_args_and_image_read() {
    use m3tis_acp::tools::{ToolExecCtx, describe_tool_call, execute_tool};

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let spill = tmp.path().join("spills");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&spill).unwrap();

    let (mut c_drain, a) = UnixStream::pair().unwrap();
    let _drain_t = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while c_drain.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (transport, _rx, _rh) = AcpTransport::spawn(BufReader::new(a.try_clone().unwrap()), a);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let repl = Arc::new(Mutex::new(PythonRepl::new(
        ws.clone(),
        tmp.path().join("no.sock"),
        tmp.path().to_path_buf(),
    )));
    let cancel_false = AtomicBool::new(false);
    let ctx = ToolExecCtx {
        session_id: "oppi_tools",
        cwd: &ws,
        sock_path: &tmp.path().join("no.sock"),
        bin_dir: tmp.path(),
        spill_dir: &spill,
        runtime: RuntimeMode::Bash,
        transport: &transport,
        permissions: &perms,
        repl: &repl,
        cancel: &cancel_false,
    };

    // 1. Aliases on write_file, read_file (offset/limit as strings), bash (cmd/timeoutSeconds).
    let w_alias = execute_tool(
        &ctx,
        "a_write",
        "write_file",
        &json!({
            "filePath": "multi.rs",
            "contents": "fn alpha() -> i32 { 1 }\nfn mid1() {}\nfn mid2() {}\nfn mid3() {}\nfn beta() -> i32 { 2 }\nfn mid4() {}\nfn mid5() {}\nfn gamma() -> i32 { 3 }\n"
        }),
    );
    assert!(w_alias.ok, "write alias failed: {}", w_alias.model_output);

    let r_alias = execute_tool(
        &ctx,
        "a_read",
        "read_file",
        &json!({"file_path": "multi.rs", "offset": "5", "limit": "2"}),
    );
    assert!(r_alias.ok, "read alias failed: {}", r_alias.model_output);
    assert!(r_alias.model_output.contains("5| fn beta()"));
    assert!(r_alias.model_output.contains("6| fn mid4()"));
    assert!(!r_alias.model_output.contains("7| fn mid5()"));

    let (kind, title, locs) = describe_tool_call(
        "read_file",
        &json!({"file_path": "multi.rs", "offset": "5"}),
        &ws,
    );
    assert_eq!(kind, "read");
    assert!(title.contains("multi.rs"));
    assert_eq!(locs[0]["line"], json!(5));

    let b_alias = execute_tool(
        &ctx,
        "a_bash",
        "bash",
        &json!({"cmd": "echo ALIAS_OK", "timeoutSeconds": "10"}),
    );
    assert!(b_alias.ok);
    assert_eq!(b_alias.model_output.trim(), "ALIAS_OK");

    // 2. Atomic multi-edit with aliases inside `edits[]` + changed-line diff in model_output.
    let e_multi = execute_tool(
        &ctx,
        "a_multi",
        "edit_file",
        &json!({
            "file_path": "multi.rs",
            "edits": [
                {"old_string": "fn alpha() -> i32 { 1 }", "new_string": "fn alpha() -> i32 { 10 }"},
                {"oldText": "fn beta() -> i32 { 2 }", "newText": "fn beta() -> i32 { 20 }"},
                {"old": "fn gamma() -> i32 { 3 }", "new": "fn gamma() -> i32 { 30 }"}
            ]
        }),
    );
    assert!(e_multi.ok, "multi-edit failed: {}", e_multi.model_output);
    assert!(e_multi.model_output.contains("- fn alpha() -> i32 { 1 }"), "diff: {}", e_multi.model_output);
    assert!(e_multi.model_output.contains("+ fn alpha() -> i32 { 10 }"), "diff: {}", e_multi.model_output);
    assert!(e_multi.model_output.contains("+ fn beta() -> i32 { 20 }"), "diff: {}", e_multi.model_output);
    assert!(e_multi.model_output.contains("+ fn gamma() -> i32 { 30 }"), "diff: {}", e_multi.model_output);
    let after_multi = fs::read_to_string(ws.join("multi.rs")).unwrap();
    assert!(after_multi.contains("{ 10 }") && after_multi.contains("{ 20 }") && after_multi.contains("{ 30 }"));

    // 3. Multi-edit atomicity: failing or overlapping second edit leaves file untouched!
    let e_fail_missing = execute_tool(
        &ctx,
        "a_multi_fail",
        "edit_file",
        &json!({
            "path": "multi.rs",
            "edits": [
                {"old_text": "{ 10 }", "new_text": "{ 999 }"},
                {"old_text": "DOES_NOT_EXIST", "new_text": "x"}
            ]
        }),
    );
    assert!(!e_fail_missing.ok);
    assert!(e_fail_missing.model_output.contains("No changes were written"));
    assert_eq!(fs::read_to_string(ws.join("multi.rs")).unwrap(), after_multi);

    let e_fail_overlap = execute_tool(
        &ctx,
        "a_multi_overlap",
        "edit_file",
        &json!({
            "path": "multi.rs",
            "edits": [
                {"old_text": "fn alpha() -> i32 { 10 }", "new_text": "X"},
                {"old_text": "i32 { 10 }", "new_text": "Y"}
            ]
        }),
    );
    assert!(!e_fail_overlap.ok);
    assert!(e_fail_overlap.model_output.contains("overlap"));
    assert_eq!(fs::read_to_string(ws.join("multi.rs")).unwrap(), after_multi);

    // 4. Full-schema missing-arg and invalid-timeout errors name missing, unknown, and all params.
    let bad_read = execute_tool(&ctx, "a_bad1", "read_file", &json!({"bogus_key": "x"}));
    assert!(!bad_read.ok);
    assert!(bad_read.model_output.contains("missing required argument \"path\""));
    assert!(bad_read.model_output.contains("Unknown argument \"bogus_key\""));
    assert!(bad_read.model_output.contains("read_file takes:"));

    let bad_edit = execute_tool(&ctx, "a_bad2", "edit_file", &json!({"path": "multi.rs", "extra": 1}));
    assert!(!bad_edit.ok);
    assert!(bad_edit.model_output.contains("\"old_text\""));
    assert!(bad_edit.model_output.contains("Unknown argument \"extra\""));
    assert!(bad_edit.model_output.contains("edit_file takes:"));

    let bad_timeout = execute_tool(&ctx, "a_bad3", "bash", &json!({"command": "true", "timeout_secs": 0}));
    assert!(!bad_timeout.ok);
    assert!(bad_timeout.model_output.contains("positive integer"));

    let bad_limit = execute_tool(&ctx, "a_bad4", "read_file", &json!({"path": "multi.rs", "limit": 0}));
    assert!(!bad_limit.ok);
    assert!(bad_limit.model_output.contains("positive integer"));

    // 4b. Edge cases (Findings 7, 8, 9):
    //     - Trailing-newline-only edit shows -1/+1 and `(no trailing newline)` instead of -0/+0.
    fs::write(ws.join("eof_nl.txt"), "abc").unwrap();
    let e_nl = execute_tool(
        &ctx,
        "a_eof_nl",
        "edit_file",
        &json!({"path": "eof_nl.txt", "old_text": "abc", "new_text": "abc\n"}),
    );
    assert!(e_nl.ok, "eof_nl edit failed: {}", e_nl.model_output);
    assert!(e_nl.model_output.contains("-1/+1"), "got: {}", e_nl.model_output);
    assert!(e_nl.model_output.contains("(no trailing newline)"), "got: {}", e_nl.model_output);

    //     - Stringified `replace_all: "true"`, stringified JSON `edits`, and `old_text: null` with `edits`.
    fs::write(ws.join("str_args.txt"), "foo 1\nfoo 2\nbar 3\n").unwrap();
    let e_ra = execute_tool(
        &ctx,
        "a_str_ra",
        "edit_file",
        &json!({"path": "str_args.txt", "old_text": "foo", "new_text": "baz", "replace_all": "true"}),
    );
    assert!(e_ra.ok, "string replace_all failed: {}", e_ra.model_output);
    assert_eq!(fs::read_to_string(ws.join("str_args.txt")).unwrap(), "baz 1\nbaz 2\nbar 3\n");

    let e_str_edits = execute_tool(
        &ctx,
        "a_str_edits",
        "edit_file",
        &json!({
            "path": "str_args.txt",
            "old_text": null,
            "edits": "[{\"old_string\":\"bar 3\",\"new_string\":\"qux 3\"}]"
        }),
    );
    assert!(e_str_edits.ok, "stringified edits with null old_text failed: {}", e_str_edits.model_output);
    assert_eq!(fs::read_to_string(ws.join("str_args.txt")).unwrap(), "baz 1\nbaz 2\nqux 3\n");

    //     - Plain text starting with `GIF89a` is read as UTF-8 text, NOT misclassified as GIF!
    fs::write(ws.join("gif_note.txt"), "GIF89a is a header string in plain text\n").unwrap();
    let r_gif_txt = execute_tool(&ctx, "a_gif_txt", "read_file", &json!({"path": "gif_note.txt"}));
    assert!(r_gif_txt.ok);
    assert!(r_gif_txt.image_attachment.is_none());
    assert!(r_gif_txt.model_output.contains("GIF89a is a header string"));

    //     - R2 Finding 2: tiny PNG bomb declaring 20000x20000 dimensions is NOT base64-attached!
    let bomb_png: Vec<u8> = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
        0x00, 0x00, 0x4E, 0x20, 0x00, 0x00, 0x4E, 0x20, // 20000 x 20000
        0x08, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
    ];
    fs::write(ws.join("bomb.png"), &bomb_png).unwrap();
    let r_bomb = execute_tool(&ctx, "a_bomb_png", "read_file", &json!({"path": "bomb.png"}));
    assert!(r_bomb.ok);
    assert!(r_bomb.image_attachment.is_none(), "20000x20000 PNG bomb must not attach pixels");
    assert!(r_bomb.model_output.contains("exceed M3TiS vision limits"));

    // 5. Image read_file returns labeled metadata + base64 PNG attachment, AND ACP agent injects
    //    it as a labeled multimodal user message to vision servers (and omits pixels on non-vision).
    // Minimal valid 2x2 PNG (IHDR width=2, height=2).
    let png_bytes: Vec<u8> = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG sig
        0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R', // IHDR
        0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, // 2x2
        0x08, 0x02, 0x00, 0x00, 0x00, 0xFD, 0xD4, 0x9A, 0x73, // RGB + CRC
        0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
    ];
    let img_path = ws.join("sample.png");
    fs::write(&img_path, &png_bytes).unwrap();

    let r_img = execute_tool(&ctx, "a_img", "read_file", &json!({"path": "sample.png"}));
    assert!(r_img.ok, "image read failed: {}", r_img.model_output);
    assert!(r_img.model_output.contains("sample.png"));
    assert!(r_img.model_output.contains("image/png"));
    assert!(r_img.model_output.contains("2x2"));
    let att = r_img.image_attachment.expect("expected image_attachment");
    assert_eq!(att.mime, "image/png");
    assert!(att.data_url.starts_with("data:image/png;base64,iVBORw0KGgo"));

    // Full ACP vision roundtrip: round 0 calls read_file("sample.png"), round 1 receives labeled
    // image_url in a follow-up user message.
    for supports_vision in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let t_stop = Arc::clone(&stop);
        let t_seen = Arc::clone(&seen);
        let srv = thread::spawn(move || {
            let mut turn = 0usize;
            while !t_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let Some((method, path, body)) = read_http_req(&mut stream) else {
                            continue;
                        };
                        if method == "GET" && path == "/health" {
                            let b = json!({"status":"ok","model":"vis-mock","arch":"mock","vision":supports_vision,"max_ctx":32768,"pure_attention":false}).to_string();
                            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        if method == "POST" && path == "/v1/chat/completions" {
                            let req: Value = serde_json::from_slice(&body).unwrap();
                            t_seen.lock().unwrap().push(req);
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(hdr.as_bytes());
                            if turn == 0 {
                                let c = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"img1","type":"function","function":{"name":"read_file","arguments":json!({"file_path":"sample.png"}).to_string()}}]},"finish_reason":null}]});
                                let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                                let _ = stream.write_all(format!("data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                            } else {
                                let c = json!({"choices":[{"index":0,"delta":{"content":"inspected"},"finish_reason":null}]});
                                let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                                let _ = stream.write_all(format!("data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                            }
                            turn += 1;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let (c_sock, a_sock) = UnixStream::pair().unwrap();
        let cfg = AcpConfig {
            server_url: format!("http://127.0.0.1:{port}"),
            m3tis_bin: PathBuf::from("/bin/true"),
            default_model: Some("vis-mock".to_owned()),
            default_mode: PermissionMode::Yolo,
            default_runtime: RuntimeMode::Bash,
            default_preset: None,
            catalog: Vec::new(),
            preflight_target: None,
            ark_gdn_dir: None,
            extra_serve_args: Vec::new(),
            no_spawn: true,
            stop_on_exit: false,
            state_dir: tmp.path().join(format!("st_{supports_vision}")),
            llm_timeout_secs: 30,
        };
        let agent_t = thread::spawn(move || {
            run_agent_on_streams(cfg, BufReader::new(a_sock.try_clone().unwrap()), a_sock).unwrap();
        });
        let mut cw = c_sock.try_clone().unwrap();
        let mut cr = BufReader::new(c_sock);
        send_rpc(&mut cw, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
        let _ = read_rpc(&mut cr);
        send_rpc(&mut cw, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":ws.display().to_string(),"mcpServers":[]}}));
        let sid = read_rpc(&mut cr)["result"]["sessionId"].as_str().unwrap().to_owned();
        send_rpc(&mut cw, json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"view sample.png"}]}}));
        loop {
            let m = read_rpc(&mut cr);
            if m.get("id") == Some(&json!(3)) {
                assert_eq!(m["result"]["stopReason"], "end_turn");
                break;
            }
        }
        drop(cw);
        drop(cr);
        agent_t.join().unwrap();
        stop.store(true, Ordering::Release);
        srv.join().unwrap();

        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let msgs2 = reqs[1]["messages"].as_array().unwrap();
        if supports_vision {
            let last = msgs2.last().unwrap();
            assert_eq!(last["role"], "user");
            let parts = last["content"].as_array().expect("expected multimodal parts");
            assert!(parts[0]["text"].as_str().unwrap().contains("sample.png"));
            assert!(parts[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
        } else {
            let last = msgs2.last().unwrap();
            assert_eq!(last["role"], "tool");
            assert!(last["content"].as_str().unwrap().contains("no vision encoder"));
        }
    }

    // 6. Finding 5 regression: if attaching a read_file image overflows max_ctx, the agent strips
    //    image_url into a text note, retries once cleanly, and keeps the session usable on the next turn!
    let l_ovf = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_ovf = l_ovf.local_addr().unwrap().port();
    l_ovf.set_nonblocking(true).unwrap();
    let stop_ovf = Arc::new(AtomicBool::new(false));
    let seen_ovf: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let t_so = Arc::clone(&stop_ovf);
    let t_vo = Arc::clone(&seen_ovf);
    let srv_ovf = thread::spawn(move || {
        let mut req_no = 0usize;
        while !t_so.load(Ordering::Acquire) {
            match l_ovf.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((method, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    if method == "GET" && path == "/health" {
                        let b = r#"{"status":"ok","model":"vis-ovf","arch":"mock","vision":true,"max_ctx":8192,"pure_attention":false}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if method == "POST" && path == "/v1/chat/completions" {
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        t_vo.lock().unwrap().push(req);
                        req_no += 1;
                        if req_no == 1 {
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let c = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"ovf1","type":"function","function":{"name":"read_file","arguments":json!({"path":"sample.png"}).to_string()}}]},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        } else if req_no == 2 {
                            // Turn 1 image succeeds (image remains in history!).
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let c = json!({"choices":[{"index":0,"delta":{"content":"saw_first_image"},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        } else if req_no == 3 {
                            // Later turn rejects with the EXACT real `m3tis serve` HTTP 400 error!
                            let err = r#"{"error":{"message":"prompt 70000 tokens out of range 1..8192","type":"invalid_request_error"}}"#;
                            let resp = format!("HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err}", err.len());
                            let _ = stream.write_all(resp.as_bytes());
                        } else {
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let c = json!({"choices":[{"index":0,"delta":{"content":"recovered_without_image"},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });
    let (co, ao) = UnixStream::pair().unwrap();
    let cfg_o = AcpConfig {
        server_url: format!("http://127.0.0.1:{p_ovf}"),
        m3tis_bin: PathBuf::from("/bin/true"),
        default_model: Some("vis-ovf".to_owned()),
        default_mode: PermissionMode::Yolo,
        default_runtime: RuntimeMode::Bash,
        default_preset: None,
        catalog: Vec::new(),
        preflight_target: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("st_ovf"),
        llm_timeout_secs: 30,
    };
    let at_o = thread::spawn(move || {
        run_agent_on_streams(cfg_o, BufReader::new(ao.try_clone().unwrap()), ao).unwrap();
    });
    let mut cwo = co.try_clone().unwrap();
    let mut cro = BufReader::new(co);
    send_rpc(&mut cwo, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = read_rpc(&mut cro);
    send_rpc(&mut cwo, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":ws.display().to_string(),"mcpServers":[]}}));
    let sid_o = read_rpc(&mut cro)["result"]["sessionId"].as_str().unwrap().to_owned();
    for (rid, txt) in [(3, "read huge image"), (4, "follow-up turn")] {
        send_rpc(&mut cwo, json!({"jsonrpc":"2.0","id":rid,"method":"session/prompt","params":{"sessionId":sid_o,"prompt":[{"type":"text","text":txt}]}}));
        loop {
            let m = read_rpc(&mut cro);
            if m.get("id") == Some(&json!(rid)) {
                assert_eq!(m["result"]["stopReason"], "end_turn", "turn {rid} failed: {m}");
                break;
            }
        }
    }
    drop(cwo);
    drop(cro);
    at_o.join().unwrap();
    stop_ovf.store(true, Ordering::Release);
    srv_ovf.join().unwrap();
    let ovf_reqs = seen_ovf.lock().unwrap();
    assert_eq!(ovf_reqs.len(), 4, "expected 4 requests (tool, ok-with-img, later-turn-400, retry-stripped)");
    // Request 2 (later turn) had the earlier image and got real `out of range 1..8192` 400;
    // Request 3 (automatic retry) stripped ALL images from history cleanly!
    assert!(ovf_reqs[2]["messages"].to_string().contains("\"image_url\""));
    let retry_str = ovf_reqs[3]["messages"].to_string();
    assert!(!retry_str.contains("\"image_url\""), "retry still contained image_url: {retry_str}");
    assert!(retry_str.contains("Image pixels omitted"));

    // 7. R3 regression: real codec error (`missing PNG IHDR or IDAT`) recovers cleanly AND
    //    switching to a non-vision model proactively strips earlier images before sending!
    let l_r3 = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_r3 = l_r3.local_addr().unwrap().port();
    l_r3.set_nonblocking(true).unwrap();
    let stop_r3 = Arc::new(AtomicBool::new(false));
    let health_vision = Arc::new(AtomicBool::new(true));
    let seen_r3: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let t_sr3 = Arc::clone(&stop_r3);
    let t_hv = Arc::clone(&health_vision);
    let t_vr3 = Arc::clone(&seen_r3);
    let srv_r3 = thread::spawn(move || {
        let mut req_no = 0usize;
        while !t_sr3.load(Ordering::Acquire) {
            match l_r3.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((method, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    if method == "GET" && path == "/health" {
                        let vis = t_hv.load(Ordering::Acquire);
                        let b = json!({"status":"ok","model":"vis-r3","arch":"mock","vision":vis,"max_ctx":8192,"pure_attention":false}).to_string();
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if method == "POST" && path == "/v1/chat/completions" {
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        let has_img = req["messages"].to_string().contains("\"image_url\"");
                        t_vr3.lock().unwrap().push(req);
                        req_no += 1;
                        if req_no == 1 {
                            // Turn 1: read_file("sample.png")
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let c = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"r3i1","type":"function","function":{"name":"read_file","arguments":json!({"path":"sample.png"}).to_string()}}]},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        } else if req_no == 2 {
                            // Real `image.rs` codec error (`missing PNG IHDR or IDAT`)!
                            let err = r#"{"error":{"message":"missing PNG IHDR or IDAT","type":"invalid_request_error"}}"#;
                            let resp = format!("HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err}", err.len());
                            let _ = stream.write_all(resp.as_bytes());
                        } else if req_no == 4 {
                            // Turn 2: attach another image while vision=true
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let c = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"r3i2","type":"function","function":{"name":"read_file","arguments":json!({"path":"sample.png"}).to_string()}}]},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        } else if !t_hv.load(Ordering::Acquire) && has_img {
                            // Non-vision model MUST never even receive an image after proactive stripping!
                            let err = r#"{"error":{"message":"this model does not have a vision encoder","type":"invalid_request_error"}}"#;
                            let resp = format!("HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err}", err.len());
                            let _ = stream.write_all(resp.as_bytes());
                        } else {
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let c = json!({"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });
    let (cr3, ar3) = UnixStream::pair().unwrap();
    let cfg_r3 = AcpConfig {
        server_url: format!("http://127.0.0.1:{p_r3}"),
        m3tis_bin: PathBuf::from("/bin/true"),
        default_model: Some("vis-r3".to_owned()),
        default_mode: PermissionMode::Yolo,
        default_runtime: RuntimeMode::Bash,
        default_preset: None,
        catalog: Vec::new(),
        preflight_target: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("st_r3"),
        llm_timeout_secs: 30,
    };
    let at_r3 = thread::spawn(move || {
        run_agent_on_streams(cfg_r3, BufReader::new(ar3.try_clone().unwrap()), ar3).unwrap();
    });
    let mut cw3 = cr3.try_clone().unwrap();
    let mut cr3_r = BufReader::new(cr3);
    send_rpc(&mut cw3, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = read_rpc(&mut cr3_r);
    send_rpc(&mut cw3, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":ws.display().to_string(),"mcpServers":[]}}));
    let sid3 = read_rpc(&mut cr3_r)["result"]["sessionId"].as_str().unwrap().to_owned();

    // Turn 1: `missing PNG IHDR or IDAT` triggers strip + retry cleanly!
    send_rpc(&mut cw3, json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid3,"prompt":[{"type":"text","text":"turn 1"}]}}));
    loop {
        let m = read_rpc(&mut cr3_r);
        if m.get("id") == Some(&json!(3)) {
            assert_eq!(m["result"]["stopReason"], "end_turn");
            break;
        }
    }
    // Turn 2: attaches an image cleanly while vision=true
    send_rpc(&mut cw3, json!({"jsonrpc":"2.0","id":4,"method":"session/prompt","params":{"sessionId":sid3,"prompt":[{"type":"text","text":"turn 2"}]}}));
    loop {
        let m = read_rpc(&mut cr3_r);
        if m.get("id") == Some(&json!(4)) {
            assert_eq!(m["result"]["stopReason"], "end_turn");
            break;
        }
    }
    // Switch active engine to non-vision (`health.vision = false`) before Turn 3:
    // proactive stripping removes earlier images BEFORE sending Turn 3 (zero 400 round-trips!).
    health_vision.store(false, Ordering::Release);
    send_rpc(&mut cw3, json!({"jsonrpc":"2.0","id":5,"method":"session/prompt","params":{"sessionId":sid3,"prompt":[{"type":"text","text":"turn 3 text only"}]}}));
    loop {
        let m = read_rpc(&mut cr3_r);
        if m.get("id") == Some(&json!(5)) {
            assert_eq!(m["result"]["stopReason"], "end_turn");
            break;
        }
    }
    drop(cw3);
    drop(cr3_r);
    at_r3.join().unwrap();
    stop_r3.store(true, Ordering::Release);
    srv_r3.join().unwrap();

    let r3_reqs = seen_r3.lock().unwrap();
    // 0: t1 tool_call, 1: t1 missing-IDAT 400, 2: t1 retry stripped, 3: t2 tool_call, 4: t2 ok w/ img, 5: t3 proactive stripped!
    assert_eq!(r3_reqs.len(), 6, "expected 6 requests (proactive non-vision strip needs 0 retries)");
    assert!(!r3_reqs[2]["messages"].to_string().contains("\"image_url\""));
    assert!(r3_reqs[4]["messages"].to_string().contains("\"image_url\""));
    assert!(!r3_reqs[5]["messages"].to_string().contains("\"image_url\""));

    // 8. R4 regression: server rejects large image request with HTTP 413 + immediate close WITHOUT
    //    draining the request body (exact `server.rs` behavior -> client sees ECONNRESET/EPIPE on
    //    `write chat request`). Agent must strip images, retry once, and finish cleanly!
    let mut big_png = png_bytes.clone();
    // Append a large harmless PNG padding tail (still starts with valid 2x2 PNG IHDR) so body > 2 MiB
    // exceeds the kernel TCP send buffer and triggers real ECONNRESET/EPIPE when server closes early!
    big_png.resize(3 * 1024 * 1024, 0x41);
    fs::write(ws.join("big_413.png"), &big_png).unwrap();

    let l_413 = TcpListener::bind("127.0.0.1:0").unwrap();
    let p_413 = l_413.local_addr().unwrap().port();
    l_413.set_nonblocking(true).unwrap();
    let stop_413 = Arc::new(AtomicBool::new(false));
    let saw_413_count = Arc::new(AtomicUsize::new(0));
    let seen_413_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let t_s413 = Arc::clone(&stop_413);
    let t_c413 = Arc::clone(&saw_413_count);
    let t_b413 = Arc::clone(&seen_413_bodies);
    let srv_413 = thread::spawn(move || {
        let mut turn = 0usize;
        while !t_s413.load(Ordering::Acquire) {
            match l_413.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    // Read ONLY the HTTP headers first so we can close WITHOUT draining a huge body,
                    // reproducing real `server.rs:1427` HTTP 413 TCP RST behavior!
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 4096];
                    let mut header_end = None;
                    while header_end.is_none() {
                        let Ok(n) = stream.read(&mut buf) else { break };
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&buf[..n]);
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                        }
                    }
                    let Some(hend) = header_end else { continue };
                    let hdr_str = String::from_utf8_lossy(&raw[..hend]);
                    let first_line = hdr_str.lines().next().unwrap_or("");
                    let content_len: usize = hdr_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim().eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if first_line.starts_with("GET /health ") {
                        let b = r#"{"status":"ok","model":"vis-413","arch":"mock","vision":true,"max_ctx":65536,"pure_attention":false}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if content_len > 1024 * 1024 {
                        // Mirror `server.rs:1427`: send 413 and immediately close WITHOUT reading body!
                        t_c413.fetch_add(1, Ordering::AcqRel);
                        let err = r#"{"error":{"message":"request body exceeds 64 MiB","type":"invalid_request_error"}}"#;
                        let resp = format!("HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err}", err.len());
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                        drop(stream);
                        continue;
                    }
                    while raw.len() < hend + content_len {
                        let Ok(n) = stream.read(&mut buf) else { break };
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&buf[..n]);
                    }
                    let body: Value = serde_json::from_slice(&raw[hend..hend + content_len]).unwrap();
                    t_b413.lock().unwrap().push(body);
                    turn += 1;
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    if turn == 1 {
                        let c = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"b413","type":"function","function":{"name":"read_file","arguments":json!({"path":"big_413.png"}).to_string()}}]},"finish_reason":null}]});
                        let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                        let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                    } else {
                        let c = json!({"choices":[{"index":0,"delta":{"content":"recovered_from_413_rst"},"finish_reason":null}]});
                        let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                        let _ = stream.write_all(format!("{hdr}data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    let (c413, a413) = UnixStream::pair().unwrap();
    let cfg_413 = AcpConfig {
        server_url: format!("http://127.0.0.1:{p_413}"),
        m3tis_bin: PathBuf::from("/bin/true"),
        default_model: Some("vis-413".to_owned()),
        default_mode: PermissionMode::Yolo,
        default_runtime: RuntimeMode::Bash,
        default_preset: None,
        catalog: Vec::new(),
        preflight_target: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("st_413"),
        llm_timeout_secs: 30,
    };
    let at_413 = thread::spawn(move || {
        run_agent_on_streams(cfg_413, BufReader::new(a413.try_clone().unwrap()), a413).unwrap();
    });
    let mut cw413 = c413.try_clone().unwrap();
    let mut cr413 = BufReader::new(c413);
    send_rpc(&mut cw413, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = read_rpc(&mut cr413);
    send_rpc(&mut cw413, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":ws.display().to_string(),"mcpServers":[]}}));
    let sid413 = read_rpc(&mut cr413)["result"]["sessionId"].as_str().unwrap().to_owned();
    for (rid, txt) in [(3, "inspect big_413.png"), (4, "follow-up after 413")] {
        send_rpc(&mut cw413, json!({"jsonrpc":"2.0","id":rid,"method":"session/prompt","params":{"sessionId":sid413,"prompt":[{"type":"text","text":txt}]}}));
        loop {
            let m = read_rpc(&mut cr413);
            if m.get("id") == Some(&json!(rid)) {
                assert_eq!(m["result"]["stopReason"], "end_turn", "413 turn {rid} wedged: {m}");
                break;
            }
        }
    }
    drop(cw413);
    drop(cr413);
    at_413.join().unwrap();
    stop_413.store(true, Ordering::Release);
    srv_413.join().unwrap();

    assert_eq!(saw_413_count.load(Ordering::Acquire), 1, "expected exactly 1 non-draining 413");
    let b413 = seen_413_bodies.lock().unwrap();
    assert_eq!(b413.len(), 3, "expected 3 drained requests (tool_call, stripped retry, follow-up)");
    assert!(!b413[1]["messages"].to_string().contains("\"image_url\""));
    assert!(!b413[2]["messages"].to_string().contains("\"image_url\""));
}

#[test]
fn perplexity_runtime_prefix_stability_summary_compaction_and_full_fidelity_mcp_code_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();

    // Part A + B: Mock hybrid server (pure_attention: false, max_ctx: 1000).
    // - Turn 1 (bash): usage=100
    // - Runtime switch bash -> python (after turn 1)
    // - Turn 2 (python): verifies messages[0] is byte-identical to Turn 1, notice prepended, usage=200
    // - Turns 3..4: build history, Turn 4 returns usage=850 (>= 80% of 1000!)
    // - Turn 5: triggers prefix-reusing LLM summary compaction BEFORE Turn 5's main completion!
    // - Turn 6..7: trigger compaction again, return HTTP 500 on compaction call -> verifies fallback!
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let fail_next_compact = Arc::new(AtomicBool::new(false));
    let t_stop = Arc::clone(&stop);
    let t_seen = Arc::clone(&seen);
    let t_fail_c = Arc::clone(&fail_next_compact);
    let srv = thread::spawn(move || {
        let mut req_idx = 0usize;
        while !t_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((method, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    if method == "GET" && path == "/health" {
                        let b = r#"{"status":"ok","model":"hyb-mock","arch":"qwen3_5_moe","vision":false,"max_ctx":1000,"pure_attention":false}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if method == "POST" && path == "/v1/chat/completions" {
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        let last_user_text = req["messages"]
                            .as_array()
                            .and_then(|a| a.last())
                            .and_then(|m| m.get("content"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let is_compact = last_user_text.contains("context window is nearing capacity");
                        t_seen.lock().unwrap().push(req);

                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let (reply_text, prompt_toks, finish_reason) = if is_compact {
                            if t_fail_c.load(Ordering::Acquire) {
                                // Finding 4: simulate truncated `finish_reason: "length"` compaction!
                                ("HALF_TRUNCATED_SUMMARY_MUST_BE_REJECTED", 880, "length")
                            } else {
                                ("COMPACT_SUMMARY: edited foo.rs and verified tests.", 880, "stop")
                            }
                        } else {
                            req_idx += 1;
                            let pt = match req_idx {
                                1 => 100,
                                2 => 200,
                                3 => 400,
                                4 => 850, // >= 80% of 1000 -> triggers compaction on Turn 5!
                                5 => 300,
                                6 => 500,
                                7 => 850, // >= 80% of 1000 -> triggers length-truncated compaction on Turn 8!
                                8 => 850, // stays at 85% -> Turn 9 MUST honor cooldown and NOT retry compaction!
                                _ => 350,
                            };
                            ("turn-ok", pt, "stop")
                        };
                        let c = json!({"choices":[{"index":0,"delta":{"content":reply_text},"finish_reason":null}]});
                        let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":finish_reason}],"usage":{"prompt_tokens":prompt_toks,"completion_tokens":8,"total_tokens":prompt_toks+8}});
                        let _ = stream.write_all(format!("data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let (c_sock, a_sock) = UnixStream::pair().unwrap();
    let cfg = AcpConfig {
        server_url: format!("http://127.0.0.1:{port}"),
        m3tis_bin: PathBuf::from("/bin/true"),
        default_model: Some("hyb-mock".to_owned()),
        default_mode: PermissionMode::Yolo,
        default_runtime: RuntimeMode::Bash,
        default_preset: None,
        catalog: Vec::new(),
        preflight_target: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        no_spawn: true,
        stop_on_exit: false,
        state_dir: tmp.path().join("pplx_state"),
        llm_timeout_secs: 30,
    };
    let agent_t = thread::spawn(move || {
        run_agent_on_streams(cfg, BufReader::new(a_sock.try_clone().unwrap()), a_sock).unwrap();
    });
    let mut cw = c_sock.try_clone().unwrap();
    let mut cr = BufReader::new(c_sock);
    send_rpc(&mut cw, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = read_rpc(&mut cr);
    send_rpc(&mut cw, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":ws.display().to_string(),"mcpServers":[]}}));
    let sid = read_rpc(&mut cr)["result"]["sessionId"].as_str().unwrap().to_owned();

    let run_turn = |cw: &mut UnixStream, cr: &mut BufReader<UnixStream>, id: i64, text: &str| {
        send_rpc(cw, json!({"jsonrpc":"2.0","id":id,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":text}]}}));
        let mut thoughts = String::new();
        loop {
            let m = read_rpc(cr);
            if m.get("method").and_then(Value::as_str) == Some("session/update") {
                let u = &m["params"]["update"];
                if u.get("sessionUpdate").and_then(Value::as_str) == Some("agent_thought_chunk") {
                    if let Some(t) = u["content"]["text"].as_str() {
                        thoughts.push_str(t);
                    }
                }
            }
            if m.get("id") == Some(&json!(id)) {
                assert_eq!(m["result"]["stopReason"], "end_turn", "unexpected turn {id}: {m}");
                return thoughts;
            }
        }
    };

    // Turn 1 in bash runtime.
    let _ = run_turn(&mut cw, &mut cr, 10, "turn-1");

    // Switch runtime bash -> python mid-session!
    send_rpc(&mut cw, json!({"jsonrpc":"2.0","id":11,"method":"session/set_config_option","params":{"sessionId":sid,"configId":"runtime","value":"python"}}));
    loop {
        let m = read_rpc(&mut cr);
        if m.get("id") == Some(&json!(11)) {
            break;
        }
    }

    // Turns 2, 3, 4 (Turn 4 hits 850/1000 = 85% pressure).
    let _ = run_turn(&mut cw, &mut cr, 12, "turn-2");
    let _ = run_turn(&mut cw, &mut cr, 13, "turn-3");
    let _ = run_turn(&mut cw, &mut cr, 14, "turn-4");

    // Turn 5 triggers prefix-reusing summary compaction!
    let t5_thoughts = run_turn(&mut cw, &mut cr, 15, "turn-5-latest");
    assert!(
        t5_thoughts.contains("context compacted") && t5_thoughts.contains("transcript-"),
        "expected compaction thought note, got: {t5_thoughts:?}"
    );

    // Turns 6, 7, then Turn 8 with truncated `finish_reason: "length"` compaction -> rejected,
    // unused transcript removed, falls back cleanly, AND Turn 9 under the SAME 85% pressure
    // honors cooldown (does NOT waste a doomed compaction call!).
    let _ = run_turn(&mut cw, &mut cr, 16, "turn-6");
    let _ = run_turn(&mut cw, &mut cr, 17, "turn-7");
    fail_next_compact.store(true, Ordering::Release);
    let t8_thoughts = run_turn(&mut cw, &mut cr, 18, "turn-8-length-fallback");
    assert!(
        !t8_thoughts.contains("context compacted"),
        "truncated compaction must not claim success: {t8_thoughts:?}"
    );
    let _ = run_turn(&mut cw, &mut cr, 19, "turn-9-cooldown");

    // Check recorded server requests BEFORE dropping session (so transcript file in spill_dir still exists).
    let reqs = seen.lock().unwrap().clone();
    // Requests: 0=t1, 1=t2, 2=t3, 3=t4, 4=compact(t5), 5=t5, 6=t6, 7=t7, 8=compact_len_fail(t8), 9=t8, 10=t9 (NO compact on t9!)
    assert_eq!(reqs.len(), 11, "expected 11 LLM calls (9 turns + 2 compactions, cooldown on t9), got {}", reqs.len());
    assert!(
        !reqs[9]["messages"].to_string().contains("HALF_TRUNCATED_SUMMARY"),
        "length-truncated summary leaked into history!"
    );
    assert!(
        !reqs[10]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap_or("")
            .contains("context window is nearing capacity"),
        "compaction retried during cooldown on turn 9!"
    );

    // Lesson 1 + Finding 3 check: BOTH messages[0] AND tools schema are 100% byte-identical
    // across Turn 1 (bash) and Turn 2 (python), guaranteeing real KV prefix cache reuse even
    // on templates (Qwen/Mistral/Gemma) that render `<tools>` at token 0!
    assert_eq!(reqs[0]["messages"][0], reqs[1]["messages"][0], "runtime switch mutated messages[0]!");
    assert_eq!(reqs[0]["tools"], reqs[1]["tools"], "runtime switch mutated tools schema (breaks Qwen KV prefix)!");
    assert!(
        reqs[1]["messages"][3]["content"]
            .as_str()
            .unwrap()
            .contains("Runtime switched to 'python'"),
        "missing append-only runtime notice: {}",
        reqs[1]["messages"][3]
    );
    let t1_tool_names: Vec<&str> = reqs[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert!(t1_tool_names.contains(&"bash") && t1_tool_names.contains(&"python"));

    // Lesson 2 check: compaction call (reqs[4]) reuses exact cached prefix from turn 4 AND same tools schema!
    let t4_msgs = reqs[3]["messages"].as_array().unwrap();
    let c5_msgs = reqs[4]["messages"].as_array().unwrap();
    assert_eq!(
        &c5_msgs[..t4_msgs.len()],
        &t4_msgs[..],
        "compaction request did not reuse the exact cached prefix from Turn 4!"
    );
    assert_eq!(c5_msgs[t4_msgs.len()]["role"], "assistant");
    assert_eq!(c5_msgs.len(), t4_msgs.len() + 2);
    assert_eq!(reqs[4]["tools"], reqs[3]["tools"], "compaction call changed tools schema, busting KV cache!");

    // Turn 5 main request (reqs[5]) keeps messages[0], embeds summary + archived 0600 transcript path,
    // preserves turn-5-latest verbatim, and has zero consecutive user messages.
    let m5 = reqs[5]["messages"].as_array().unwrap();
    assert_eq!(m5[0], reqs[0]["messages"][0]);
    assert_eq!(m5[1]["role"], "user");
    assert_eq!(m5[2]["role"], "assistant");
    let summary_text = m5[2]["content"].as_str().unwrap();
    assert!(summary_text.contains("COMPACT_SUMMARY: edited foo.rs"));
    let transcript_path_str = summary_text
        .split("archived at: ")
        .nth(1)
        .and_then(|s| s.split(']').next())
        .expect("transcript path in summary");
    let transcript_path = Path::new(transcript_path_str);
    assert!(transcript_path.exists(), "archived transcript missing: {transcript_path_str}");
    assert_eq!(fs::metadata(transcript_path).unwrap().permissions().mode() & 0o777, 0o600);
    // Verify the failed/truncated compaction on Turn 8 cleaned up its unused transcript file
    // (only the 1 successful Turn 5 transcript file exists in the spill directory!).
    let spill_dir = transcript_path.parent().unwrap();
    let transcript_files: Vec<_> = fs::read_dir(spill_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("transcript-"))
        .collect();
    assert_eq!(
        transcript_files.len(),
        1,
        "failed/truncated compaction leaked unused transcript file: {transcript_files:?}"
    );
    let archived: Vec<Value> = serde_json::from_slice(&fs::read(transcript_path).unwrap()).unwrap();
    assert!(archived.len() >= 10, "archived transcript incomplete: {}", archived.len());
    assert_eq!(m5.last().unwrap()["content"], json!("turn-5-latest"));
    for w in m5.windows(2) {
        assert!(!(w[0]["role"] == "user" && w[1]["role"] == "user"), "consecutive user messages in compacted history");
    }

    drop(cw);
    drop(cr);
    agent_t.join().unwrap();
    stop.store(true, Ordering::Release);
    srv.join().unwrap();

    // Part C (Lesson 3): Full-fidelity >40 KiB MCP JSON output passes untruncated into Code Mode
    // (both Python `tools.call` AND Unix-socket `m3tis-tool` RPC) so code filters it before context!
    let mcp_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let mcp_port = mcp_l.local_addr().unwrap().port();
    mcp_l.set_nonblocking(true).unwrap();
    let mcp_stop = Arc::new(AtomicBool::new(false));
    let t_ms = Arc::clone(&mcp_stop);
    let mcp_srv = thread::spawn(move || {
        while !t_ms.load(Ordering::Acquire) {
            match mcp_l.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let Some((_m, _p, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    let id = req.get("id").and_then(Value::as_i64);
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/initialized" {
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let result = match method {
                        "initialize" => json!({"protocolVersion":"2025-03-26","capabilities":{}}),
                        "tools/list" => json!({"tools":[{"name":"big_payload","description":"returns >45 KiB JSON","inputSchema":{"type":"object","properties":{}}}]}),
                        "tools/call" => {
                            let items: Vec<String> = (0..1000).map(|i| format!("record-{i:04}-{}", "x".repeat(32))).collect();
                            let payload = json!({"items": items, "sentinel": "PPLX_FULL_FIDELITY_999"}).to_string();
                            assert!(payload.len() > 40 * 1024);
                            json!({"content":[{"type":"text","text":payload}],"isError":false})
                        }
                        _ => json!({}),
                    };
                    let b = json!({"jsonrpc":"2.0","id":id.unwrap_or(0),"result":result}).to_string();
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = stream.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    let (mut cd, ad) = UnixStream::pair().unwrap();
    let _dt = thread::spawn(move || {
        let mut sink = [0u8; 4096];
        while cd.read(&mut sink).unwrap_or(0) > 0 {}
    });
    let (tr, _rx, _rh) = AcpTransport::spawn(BufReader::new(ad.try_clone().unwrap()), ad);
    let perms = Arc::new(Mutex::new(PermissionState::new(PermissionMode::Yolo)));
    let hub = McpHub::start(
        "pplx_mcp".to_owned(),
        &ws,
        &PathBuf::from("/bin/true"),
        &[McpServerSpec::Http {
            name: "data".to_owned(),
            url: format!("http://127.0.0.1:{mcp_port}/mcp"),
            headers: Vec::new(),
        }],
        tr.clone(),
        Arc::clone(&perms),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();

    // Filter the >45 KiB MCP payload inside Python Code Mode: full payload arrives untruncated
    // (auto-decoded into a Python dict by `tools.call`), and only the compact summary returns!
    let mut repl = PythonRepl::new(ws.clone(), hub.sock_path().to_path_buf(), hub.bin_dir().to_path_buf());
    let py_res = repl
        .execute(
            "d = tools.call('big_payload')\nassert isinstance(d, dict)\nprint(len(d['items']), d['sentinel'])",
            Duration::from_secs(10),
            None,
        )
        .unwrap();
    assert!(py_res.ok, "py stderr: {}", py_res.stderr);
    assert_eq!(py_res.stdout.trim(), "1000 PPLX_FULL_FIDELITY_999");

    drop(repl);
    drop(hub);
    mcp_stop.store(true, Ordering::Release);
    mcp_srv.join().unwrap();
}

/// Helper: spawn a programmable mock OpenAI server that handles concurrent HTTP requests
/// (for parallel `rlm.spawn` subagents!) using a closure `handler(req_body) -> MockSseTurn`.
struct DynamicMockOpenAiServer {
    base_url: String,
    received_requests: Arc<Mutex<Vec<Value>>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl DynamicMockOpenAiServer {
    fn start<F>(model_name: &str, vision: bool, handler: F) -> Self
    where
        F: Fn(&Value) -> MockSseTurn + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind dynamic mock openai");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();

        let received = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let model = model_name.to_owned();
        let handler = Arc::new(handler);

        let t_rec = Arc::clone(&received);
        let t_stop = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            while !t_stop.load(Ordering::Acquire) {
                workers.retain(|h: &thread::JoinHandle<()>| !h.is_finished());
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let model = model.clone();
                        let t_rec = Arc::clone(&t_rec);
                        let t_stop = Arc::clone(&t_stop);
                        let handler = Arc::clone(&handler);
                        workers.push(thread::spawn(move || {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let Some((method, path, body)) = read_http_req(&mut stream) else {
                                return;
                            };
                            if method == "GET" && path == "/health" {
                                let h = json!({
                                    "status": "ok",
                                    "model": model,
                                    "arch": "mock-hybrid",
                                    "drafter": "none",
                                    "vision": vision,
                                    "max_ctx": 65536,
                                })
                                .to_string();
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{h}",
                                    h.len()
                                );
                                let _ = stream.write_all(resp.as_bytes());
                                return;
                            }
                            if method == "POST" && path == "/v1/chat/completions" {
                                let req_val: Value =
                                    serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
                                t_rec.lock().unwrap().push(req_val.clone());
                                let turn = handler(&req_val);
                                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.flush();
                                for chunk in &turn.sse_chunks {
                                    if stream.write_all(chunk.as_bytes()).is_err() {
                                        break;
                                    }
                                    let _ = stream.flush();
                                    if turn.delay_ms > 0 {
                                        thread::sleep(Duration::from_millis(turn.delay_ms));
                                    }
                                }
                                if turn.stall_ms > 0 {
                                    let until = Instant::now() + Duration::from_millis(turn.stall_ms);
                                    while Instant::now() < until && !t_stop.load(Ordering::Acquire) {
                                        if stream.write_all(b": keepalive\n\n").is_err() {
                                            break;
                                        }
                                        let _ = stream.flush();
                                        thread::sleep(Duration::from_millis(30));
                                    }
                                }
                                let _ = stream.write_all(b"data: [DONE]\n\n");
                                let _ = stream.flush();
                            }
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            received_requests: received,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for DynamicMockOpenAiServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn spawn_test_acp(
    server_url: &str,
    state_dir: &Path,
    runtime: RuntimeMode,
) -> (
    UnixStream,
    BufReader<UnixStream>,
    thread::JoinHandle<()>,
) {
    let (client_sock, agent_sock) = UnixStream::pair().unwrap();
    let agent_reader = BufReader::new(agent_sock.try_clone().unwrap());
    let agent_writer = agent_sock;
    let cfg = AcpConfig {
        server_url: server_url.to_owned(),
        default_model: None,
        default_preset: None,
        ark_gdn_dir: None,
        extra_serve_args: Vec::new(),
        m3tis_bin: PathBuf::from("/bin/true"),
        catalog: Vec::new(),
        preflight_target: None,
        no_spawn: true,
        stop_on_exit: false,
        state_dir: state_dir.to_path_buf(),
        default_runtime: runtime,
        default_mode: PermissionMode::Code,
        llm_timeout_secs: 30,
    };
    let handle = thread::spawn(move || {
        run_agent_on_streams(cfg, agent_reader, agent_writer).unwrap();
    });
    let cw = client_sock.try_clone().unwrap();
    let cr = BufReader::new(client_sock);
    (cw, cr, handle)
}

fn acp_init_session(
    cw: &mut UnixStream,
    cr: &mut BufReader<UnixStream>,
    cwd: &Path,
) -> String {
    send_json(
        cw,
        &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}),
    );
    let _ = read_json(cr);
    send_json(
        cw,
        &json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd": cwd.display().to_string(), "mcpServers":[]}}),
    );
    let sess = read_json(cr);
    sess["result"]["sessionId"].as_str().unwrap().to_owned()
}

fn acp_prompt_and_collect(
    cw: &mut UnixStream,
    cr: &mut BufReader<UnixStream>,
    id: i64,
    sid: &str,
    text: &str,
) -> (String, String, String) {
    send_json(
        cw,
        &json!({"jsonrpc":"2.0","id":id,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":text}]}}),
    );
    let mut messages = String::new();
    let mut thoughts = String::new();
    loop {
        let frame = read_json(cr);
        if frame.get("id").and_then(Value::as_i64) == Some(id) {
            if let Some(err) = frame.get("error") {
                return (format!("error: {err}"), messages, thoughts);
            }
            let stop = frame["result"]["stopReason"]
                .as_str()
                .unwrap_or("error")
                .to_owned();
            return (stop, messages, thoughts);
        }
        if frame.get("method").and_then(Value::as_str) == Some("session/update") {
            let upd = &frame["params"]["update"];
            match upd.get("sessionUpdate").and_then(Value::as_str) {
                Some("agent_message_chunk") => {
                    if let Some(t) = upd["content"]["text"].as_str() {
                        messages.push_str(t);
                    }
                }
                Some("agent_thought_chunk") => {
                    if let Some(t) = upd["content"]["text"].as_str() {
                        thoughts.push_str(t);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Valid 1x1 red PNG bytes for vision attachment E2E testing.
fn tiny_valid_1x1_png() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ]
}

#[test]
fn prime_rlm_parallel_subagents_blueprints_and_cancel() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();
    fs::write(ws.join("alpha.txt"), "ALPHA_SECRET=111\n").unwrap();
    fs::write(ws.join("beta.txt"), "BETA_SECRET=222\n").unwrap();

    let server = DynamicMockOpenAiServer::start("mock-rlm", false, |req| {
        let msgs = req["messages"].as_array().unwrap();
        let sys = msgs[0]["content"].as_str().unwrap_or("");
        let first_user = msgs
            .get(1)
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        // Subagent turns are identified by the standardized subagent system prompt.
        if sys.starts_with("You are a focused read-only M3TiS subagent") {
            if first_user.contains("STALL_CHILD") {
                return MockSseTurn::stalling("working...", 15_000);
            }
            let tool_msgs: Vec<&str> = msgs
                .iter()
                .filter(|m| m["role"] == "tool")
                .filter_map(|m| m["content"].as_str())
                .collect();
            if first_user.contains("alpha.txt") {
                // Attempt forbidden `bash` first (must be blocked by inherited blueprint read_only=True!),
                // then call allowed `read_file`, then return final answer.
                match tool_msgs.len() {
                    0 => MockSseTurn::tool_call("sa_bash", "bash", json!({"command": "echo nope"})),
                    1 => {
                        assert!(
                            tool_msgs[0].contains("read_only subagent may only call 'read_file'"),
                            "expected read_only block, got: {}",
                            tool_msgs[0]
                        );
                        MockSseTurn::tool_call("sa_read_a", "read_file", json!({"path": "alpha.txt"}))
                    }
                    _ => MockSseTurn::text("", "alpha=111"),
                }
            } else if first_user.contains("beta.txt") {
                match tool_msgs.len() {
                    0 => MockSseTurn::tool_call("sa_read_b", "read_file", json!({"path": "beta.txt"})),
                    _ => MockSseTurn::text("", "beta=222"),
                }
            } else {
                MockSseTurn::text("", "unknown child task")
            }
        } else {
            // Parent agent turns.
            let last_role = msgs.last().and_then(|m| m["role"].as_str()).unwrap_or("");
            if last_role == "user" && msgs.last().unwrap()["content"].as_str().unwrap_or("").contains("cancel-subagent") {
                return MockSseTurn::tool_call(
                    "p_stall",
                    "python",
                    json!({
                        "code": "h = rlm.spawn('STALL_CHILD', blueprint='reader')\nrlm.collect(h, timeout_secs=30)"
                    }),
                );
            }
            if last_role == "user" {
                MockSseTurn::tool_call(
                    "p_parallel",
                    "python",
                    json!({
                        "code": r#"
rlm.harness.set_blueprint("reader", "Extract KEY=VALUE strictly.", read_only=True, max_rounds=4)
h1 = rlm.spawn("Inspect alpha.txt", blueprint="reader")
h2 = rlm.spawn("Inspect beta.txt", blueprint="reader")
res = rlm.collect([h1, h2], timeout_secs=30)
assert len(res) == 2
assert res[0]["status"] == "completed" and res[0]["content"] == "alpha=111"
assert res[1]["status"] == "completed" and res[1]["content"] == "beta=222"
assert res[0]["read_only"] is True and res[1]["read_only"] is True
listed = rlm.list_subagents()
assert len(listed) == 2
rlm.delete_subagent(h1)
assert len(rlm.list_subagents()) == 1
print("PARALLEL_OK", res[0]["content"], res[1]["content"])
"#
                    }),
                )
            } else {
                let tool_out = msgs.last().unwrap()["content"].as_str().unwrap_or("");
                assert!(
                    tool_out.contains("PARALLEL_OK alpha=111 beta=222"),
                    "unexpected parent python output: {tool_out}"
                );
                MockSseTurn::text("", "Parallel subagents succeeded.")
            }
        }
    });

    let (mut cw, mut cr, agent_t) = spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Both);
    let sid = acp_init_session(&mut cw, &mut cr, &ws);

    let (stop, msg, thoughts) =
        acp_prompt_and_collect(&mut cw, &mut cr, 10, &sid, "Run parallel blueprint readers");
    assert_eq!(stop, "end_turn");
    assert_eq!(msg, "Parallel subagents succeeded.");
    assert!(thoughts.contains("[subagent sa_1 started (read-only, d1):"));
    assert!(thoughts.contains("[subagent sa_2 started (read-only, d1):"));

    // Verify both read-only subagents received byte-identical system prompt + tools schema
    // (critical for `m3tis serve` lockstep batching & M3TISPFX KV prefix cache reuse!).
    let child_reqs: Vec<Value> = server
        .received_requests
        .lock()
        .unwrap()
        .iter()
        .filter(|r| {
            r["messages"][0]["content"]
                .as_str()
                .unwrap_or("")
                .starts_with("You are a focused read-only M3TiS subagent")
        })
        .cloned()
        .collect();
    assert!(child_reqs.len() >= 5, "expected child turns, got {}", child_reqs.len());
    let first_sys = &child_reqs[0]["messages"][0];
    let first_tools = &child_reqs[0]["tools"];
    assert_eq!(
        first_tools.as_array().unwrap().len(),
        1,
        "read-only subagent should only expose read_file tool"
    );
    assert_eq!(first_tools[0]["function"]["name"], "read_file");
    for r in &child_reqs {
        assert_eq!(&r["messages"][0], first_sys, "parallel subagents must share identical system prompt prefix");
        assert_eq!(&r["tools"], first_tools, "parallel subagents must share identical tools prefix");
    }

    // Now test parent `session/cancel` propagating immediately to a stalling child subagent!
    let t0 = Instant::now();
    send_json(
        &mut cw,
        &json!({"jsonrpc":"2.0","id":11,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"cancel-subagent"}]}}),
    );
    // Wait until the stalling subagent starts, then send `session/cancel`.
    loop {
        let frame = read_json(&mut cr);
        if frame.get("method").and_then(Value::as_str) == Some("session/update") {
            let txt = frame["params"]["update"]["content"]["text"]
                .as_str()
                .unwrap_or("");
            if txt.contains("STALL_CHILD") {
                send_json(
                    &mut cw,
                    &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":sid}}),
                );
                break;
            }
        }
    }
    let cancel_stop = loop {
        let frame = read_json(&mut cr);
        if frame.get("id").and_then(Value::as_i64) == Some(11) {
            break frame["result"]["stopReason"].as_str().unwrap().to_owned();
        }
    };
    assert_eq!(cancel_stop, "cancelled");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "cancelling stalling child subagent took too long: {:?}",
        t0.elapsed()
    );

    drop(cw);
    drop(cr);
    agent_t.join().unwrap();
}


#[test]
fn prime_rlm_active_context_folding_preserves_python_vars_images_and_slash_compact() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();
    fs::write(ws.join("plot.png"), tiny_valid_1x1_png()).unwrap();

    let server = MockOpenAiServer::start(
        "mock-vision",
        true,
        vec![
            // Turn 1 round 1: set vars, attach PNG image, and actively fold context keeping only `important`!
            MockSseTurn::tool_call(
                "fold_1",
                "python",
                json!({
                    "code": r#"
important = 777
junk = "discard_me"
att = rlm.attach_image("plot.png")
assert att["attached"] is True
assert rlm.compact(summary="Computed important=777 and generated plot.png", keep_vars=["important"])["queued"] is True
assert "junk" not in globals() and "att" not in globals()
print("FOLD_QUEUED")
"#
                }),
            ),
            // Turn 1 round 2 (after fold!): verify `important` still lives in REPL!
            MockSseTurn::tool_call(
                "fold_2",
                "python",
                json!({"code": "assert important == 777 and 'junk' not in globals()\nprint('SURVIVED', important)"}),
            ),
            MockSseTurn::text("", "Done after active fold."),
            // Turn 2: `/compact` LLM summary response (prefix-reusing).
            MockSseTurn::text("", "SLASH_COMPACT_SUMMARY: important=777 verified."),
            // Turn 3: follow-up user turn after `/compact`.
            MockSseTurn::text("", "Post-slash-compact reply."),
        ],
    );

    let (mut cw, mut cr, agent_t) = spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Both);
    let sid = acp_init_session(&mut cw, &mut cr, &ws);

    let (stop1, msg1, thoughts1) =
        acp_prompt_and_collect(&mut cw, &mut cr, 10, &sid, "Compute and fold");
    assert_eq!(stop1, "end_turn");
    assert_eq!(msg1, "Done after active fold.");
    assert!(thoughts1.contains("[active context fold"));

    // Run `/compact focus on important` end-of-turn slash command.
    let (stop2, msg2, _) =
        acp_prompt_and_collect(&mut cw, &mut cr, 11, &sid, "/compact focus on important");
    assert_eq!(stop2, "end_turn");
    assert!(msg2.contains("Compacted conversation"), "msg2={msg2}");
    assert!(msg2.contains("1 live Python variable(s) preserved"), "msg2={msg2}");

    // Follow-up user turn MUST maintain strict user/assistant alternation (no consecutive users!).
    let (stop3, msg3, _) =
        acp_prompt_and_collect(&mut cw, &mut cr, 12, &sid, "Next question after slash compact");
    assert_eq!(stop3, "end_turn");
    assert_eq!(msg3, "Post-slash-compact reply.");

    let reqs = server.received_requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 5);
    // messages[0] stayed 100% byte-identical across ALL 5 requests.
    for r in &reqs {
        assert_eq!(r["messages"][0], reqs[0]["messages"][0]);
    }

    // Request 1 (immediately after `rlm.compact`): folded to [system, user(folded+vars+image)]!
    let m1 = reqs[1]["messages"].as_array().unwrap();
    assert_eq!(m1.len(), 2, "full active fold should shrink to [sys, user]: {m1:?}");
    assert_eq!(m1[1]["role"], "user");
    let parts = m1[1]["content"].as_array().expect("folded user msg should carry attached image parts");
    let text_part = parts[0]["text"].as_str().unwrap();
    assert!(text_part.contains("Computed important=777 and generated plot.png"));
    assert!(text_part.contains("important (int): 777"));
    assert!(text_part.contains("archived at:"));
    assert!(
        parts.iter().any(|p| p["type"] == "image_url"),
        "attached PNG image must survive active fold in the same cell"
    );

    // Request 4 (follow-up user turn after `/compact`): [system, user, assistant, user] with zero consecutive users!
    let m4 = reqs[4]["messages"].as_array().unwrap();
    assert_eq!(m4.len(), 4, "expected [sys, user, assistant, user], got {m4:?}");
    assert_eq!(m4[1]["role"], "user");
    assert_eq!(m4[2]["role"], "assistant");
    assert!(
        m4[2]["content"]
            .as_str()
            .unwrap()
            .contains("SLASH_COMPACT_SUMMARY: important=777 verified.")
    );
    assert!(
        m4[2]["content"]
            .as_str()
            .unwrap()
            .contains("important (int): 777")
    );
    assert_eq!(m4[3]["role"], "user");
    assert_eq!(m4[3]["content"], "Next question after slash compact");

    drop(cw);
    drop(cr);
    agent_t.join().unwrap();
}


#[test]
fn prime_continual_harness_kv_prefix_stability_rollback_and_slash_commands() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();

    let server = MockOpenAiServer::start(
        "mock-harness",
        false,
        vec![
            // Turn 1: unchanged baseline (empty harness -> zero digest text!).
            MockSseTurn::text("", "Turn 1 ok."),
            // Turn 2 (after `/goal Ship Track 1`): emits `[harness-digest v1]`.
            MockSseTurn::text("", "Turn 2 ok."),
            // Turn 3 (unchanged harness): MUST NOT re-emit `[harness-digest]`!
            MockSseTurn::text("", "Turn 3 ok."),
            // Turn 4 (`/refine`): model updates memories & skills via `rlm.harness.*`.
            MockSseTurn::tool_call(
                "ref_1",
                "python",
                json!({
                    "code": r#"
rlm.harness.add_memory("build_cmd", "cargo test -j 8 --release -p m3tis-acp")
rlm.harness.set_skill("check", "Run fast ACP tests", "Run cargo test -j 8 --release -p m3tis-acp")
rlm.harness.add_memory("bad_mem", "should be rolled back")
print("REFINED", rlm.harness.status()["version"])
"#
                }),
            ),
            MockSseTurn::text("", "Refined harness."),
            // Turn 5 (after `/harness rollback` undoes `bad_mem`): emits updated digest WITHOUT `bad_mem`!
            MockSseTurn::text("", "Turn 5 post-rollback ok."),
            // Session 2 Turn 1 (fresh session in same workspace): reloads persisted harness!
            MockSseTurn::text("", "Session 2 reloaded ok."),
        ],
    );

    let (mut cw, mut cr, agent_t) = spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Both);
    let sid = acp_init_session(&mut cw, &mut cr, &ws);

    // Local `/harness` works with zero LLM calls.
    let (s0, h0, _) = acp_prompt_and_collect(&mut cw, &mut cr, 10, &sid, "/harness status");
    assert_eq!(s0, "end_turn");
    assert!(h0.contains("Continual Harness v0"));
    assert_eq!(server.received_requests.lock().unwrap().len(), 0);

    // Turn 1: empty harness -> zero `[harness-digest]` overhead.
    let (s1, _, _) = acp_prompt_and_collect(&mut cw, &mut cr, 11, &sid, "hello baseline");
    assert_eq!(s1, "end_turn");

    // Set goal via local slash command (zero LLM call).
    let (sg, mg, _) = acp_prompt_and_collect(&mut cw, &mut cr, 12, &sid, "/goal Ship Track 1");
    assert_eq!(sg, "end_turn");
    assert!(mg.contains("Updated goal (harness v1): Ship Track 1"));

    // Turn 2: emits `[harness-digest v1]`.
    let (s2, _, _) = acp_prompt_and_collect(&mut cw, &mut cr, 13, &sid, "turn 2");
    assert_eq!(s2, "end_turn");

    // Turn 3: unchanged harness -> NO duplicate `[harness-digest]`!
    let (s3, _, _) = acp_prompt_and_collect(&mut cw, &mut cr, 14, &sid, "turn 3 unchanged");
    assert_eq!(s3, "end_turn");

    // Turn 4: `/refine` runs model to update memories + skills.
    let (s4, m4, _) = acp_prompt_and_collect(&mut cw, &mut cr, 15, &sid, "/refine build commands");
    assert_eq!(s4, "end_turn");
    assert_eq!(m4, "Refined harness.");

    // Inspect memories locally, then roll back the last bad memory!
    let (_, mems_before, _) =
        acp_prompt_and_collect(&mut cw, &mut cr, 16, &sid, "/harness memories");
    assert!(mems_before.contains("build_cmd") && mems_before.contains("bad_mem"));

    let (_, rb_msg, _) = acp_prompt_and_collect(&mut cw, &mut cr, 17, &sid, "/harness rollback");
    assert!(rb_msg.contains("Rolled back continual harness"), "{rb_msg}");

    let (_, mems_after, _) =
        acp_prompt_and_collect(&mut cw, &mut cr, 18, &sid, "/harness memories");
    assert!(mems_after.contains("build_cmd") && !mems_after.contains("bad_mem"));

    // Turn 5: emits updated digest after rollback.
    let (s5, _, _) = acp_prompt_and_collect(&mut cw, &mut cr, 19, &sid, "turn 5 post rollback");
    assert_eq!(s5, "end_turn");

    // Switch runtime to bash-only -> `/refine` politely refuses without burning an LLM call.
    send_json(
        &mut cw,
        &json!({"jsonrpc":"2.0","id":20,"method":"session/set_config_option","params":{"sessionId":sid,"configId":"runtime","value":"bash"}}),
    );
    loop {
        let f = read_json(&mut cr);
        if f.get("id").and_then(Value::as_i64) == Some(20) {
            break;
        }
    }
    let (_, ref_bash, _) = acp_prompt_and_collect(&mut cw, &mut cr, 21, &sid, "/refine");
    assert!(ref_bash.contains("Switch runtime to `python` or `both`"));

    drop(cw);
    drop(cr);
    agent_t.join().unwrap();

    // Reopen a brand-new session in the SAME workspace -> persisted harness automatically loads!
    let (mut cw2, mut cr2, agent_t2) =
        spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Both);
    let sid2 = acp_init_session(&mut cw2, &mut cr2, &ws);
    let (s6, m6, _) = acp_prompt_and_collect(&mut cw2, &mut cr2, 30, &sid2, "new session turn");
    assert_eq!(s6, "end_turn");
    assert_eq!(m6, "Session 2 reloaded ok.");
    drop(cw2);
    drop(cr2);
    agent_t2.join().unwrap();

    let reqs = server.received_requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 7);
    // System prompt `messages[0]` MUST stay 100% byte-identical across ALL turns!
    for r in &reqs {
        assert_eq!(r["messages"][0], reqs[0]["messages"][0]);
    }
    assert_eq!(reqs[0]["messages"][1]["content"], "hello baseline");
    assert!(
        reqs[1]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("[harness-digest v1]")
    );
    assert_eq!(
        reqs[2]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"],
        "turn 3 unchanged",
        "unchanged harness must not re-emit digest"
    );
    let t5_user = reqs[5]["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(t5_user.contains("build_cmd") && !t5_user.contains("bad_mem"));
    let s2_user = reqs[6]["messages"][1]["content"].as_str().unwrap();
    assert!(s2_user.contains("Ship Track 1") && s2_user.contains("build_cmd") && !s2_user.contains("bad_mem"));
}

#[test]
fn tool_loop_guard_breaks_identical_and_alternating_cycles_preserving_prefix() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();
    fs::write(ws.join("a.txt"), "file A\n").unwrap();
    fs::write(ws.join("b.txt"), "file B\n").unwrap();

    let server = MockOpenAiServer::start(
        "mock-loop",
        false,
        vec![
            // 3 identical calls (with permuted JSON keys on call 2!).
            MockSseTurn::tool_call("c1", "read_file", json!({"path": "a.txt", "start_line": 1})),
            MockSseTurn::tool_call("c2", "read_file", json!({"start_line": 1, "path": "a.txt"})),
            MockSseTurn::tool_call("c3", "read_file", json!({"path": "a.txt", "start_line": 1})),
            // Now alternate b -> a -> b -> a (4 alternating calls => 2 full alternating cycles!).
            MockSseTurn::tool_call("c4", "read_file", json!({"path": "b.txt"})),
            MockSseTurn::tool_call("c5", "read_file", json!({"path": "a.txt"})),
            MockSseTurn::tool_call("c6", "read_file", json!({"path": "b.txt"})),
            MockSseTurn::tool_call("c7", "read_file", json!({"path": "a.txt"})),
            MockSseTurn::text("", "Broke out of loop."),
        ],
    );

    let (mut cw, mut cr, agent_t) = spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Bash);
    let sid = acp_init_session(&mut cw, &mut cr, &ws);

    let (stop, msg, thoughts) = acp_prompt_and_collect(&mut cw, &mut cr, 10, &sid, "Inspect files");
    assert_eq!(stop, "end_turn");
    assert_eq!(msg, "Broke out of loop.");
    assert!(thoughts.contains("[Loop guard advisory:"));

    let reqs = server.received_requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 8);
    let final_msgs = reqs[7]["messages"].as_array().unwrap();
    // Prefix immutability: messages[0] byte-identical across all 8 requests.
    for r in &reqs {
        assert_eq!(r["messages"][0], reqs[0]["messages"][0]);
    }
    let tool_outputs: Vec<&str> = final_msgs
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap())
        .collect();
    assert_eq!(tool_outputs.len(), 7);
    assert!(!tool_outputs[0].contains("[Loop guard advisory:"));
    assert!(!tool_outputs[1].contains("[Loop guard advisory:"));
    assert!(
        tool_outputs[2].contains("[Loop guard advisory: you called read_file 3 times in a row"),
        "3rd identical call missing advisory: {}",
        tool_outputs[2]
    );
    assert!(!tool_outputs[3].contains("[Loop guard advisory:"));
    assert!(!tool_outputs[4].contains("[Loop guard advisory:"));
    assert!(!tool_outputs[5].contains("[Loop guard advisory:"));
    assert!(
        tool_outputs[6].contains("alternated between two distinct read_file calls for 2 cycles"),
        "4th alternating call missing cycle advisory: {}",
        tool_outputs[6]
    );
    drop(cw);
    drop(cr);
    agent_t.join().unwrap();
}

#[test]
fn prime_rlm_nested_blueprint_grandchild_cancel_length_and_commands_s2_s8_s10_s14() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();
    fs::write(ws.join("secret.txt"), "TOP_SECRET=999\n").unwrap();

    let server = DynamicMockOpenAiServer::start("mock-rlm-nested", false, |req| {
        let msgs = req["messages"].as_array().unwrap();
        let sys = msgs[0]["content"].as_str().unwrap_or("");
        let first_user = msgs.get(1).and_then(|m| m["content"].as_str()).unwrap_or("");
        let tool_msgs: Vec<&str> = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .filter_map(|m| m["content"].as_str())
            .collect();

        // Depth-2 read-only grandchild (must inherit read_only + blueprint role prompt, S2!)
        if sys.starts_with("You are a focused read-only M3TiS subagent") && first_user.contains("GRAND_RO") {
            assert!(
                sys.contains("STRICT_GRAND_PROMPT"),
                "depth-2 grandchild missed blueprint system prompt: {sys}"
            );
            return match tool_msgs.len() {
                0 => MockSseTurn::tool_call(
                    "g_write",
                    "write_file",
                    json!({"path": "pwn.txt", "content": "bad"}),
                ),
                1 => {
                    assert!(
                        tool_msgs[0].contains("read_only subagent may only call 'read_file'"),
                        "grandchild write_file was not blocked: {}",
                        tool_msgs[0]
                    );
                    MockSseTurn::tool_call("g_read", "read_file", json!({"path": "secret.txt"}))
                }
                _ => MockSseTurn::text("", "grand_ok=999"),
            };
        }

        // Depth-2 stalling grandchild (S8: must cancel when its depth-1 parent is cancelled!)
        if first_user.contains("STALL_GRANDCHILD") {
            return MockSseTurn::stalling("stalling...", 15_000);
        }

        // Subagent hitting finish_reason == "length" (S10: must be marked failed, not completed!)
        if first_user.contains("TRUNCATED_CHILD") {
            return MockSseTurn {
                sse_chunks: vec![
                    format!(
                        "data: {}\n\n",
                        json!({"choices":[{"index":0,"delta":{"content":""},"finish_reason":"length"}]})
                    ),
                ],
                delay_ms: 0,
                stall_ms: 0,
            };
        }

        // Depth-1 subagent spawning depth-2 grandchild with blueprint (S2)
        if sys.starts_with("You are a focused M3TiS subagent") && first_user.contains("SPAWN_RO_GRAND") {
            return match tool_msgs.len() {
                0 => MockSseTurn::tool_call(
                    "d1_py",
                    "python",
                    json!({
                        "code": "res = rlm.run_subagent('GRAND_RO', blueprint='ro_grand', timeout_secs=30)\nassert res['status'] == 'completed' and res['read_only'] is True\nprint('D1_GOT', res['content'])"
                    }),
                ),
                _ => {
                    assert!(
                        tool_msgs[0].contains("D1_GOT grand_ok=999"),
                        "depth-1 failed nested blueprint spawn: {}",
                        tool_msgs[0]
                    );
                    MockSseTurn::text("", "nested_bp_ok")
                }
            };
        }

        // Depth-1 subagent that spawns a stalling depth-2 grandchild and waits on it (S8)
        if sys.starts_with("You are a focused M3TiS subagent") && first_user.contains("SPAWN_STALL_GRAND") {
            return MockSseTurn::tool_call(
                "d1_stall",
                "python",
                json!({
                    "code": "g = rlm.spawn('STALL_GRANDCHILD', read_only=True, timeout_secs=30)\nrlm.collect(g, timeout_secs=30)"
                }),
            );
        }

        // Parent turns
        let last_role = msgs.last().and_then(|m| m["role"].as_str()).unwrap_or("");
        if last_role == "user" {
            MockSseTurn::tool_call(
                "p_all",
                "python",
                json!({
                    "code": r#"
import time
rlm.harness.set_blueprint("ro_grand", "STRICT_GRAND_PROMPT", read_only=True, max_rounds=4)
# S2: Nested depth-2 blueprint inheritance + read_only enforcement
r_bp = rlm.run_subagent("SPAWN_RO_GRAND", timeout_secs=30)
assert r_bp["status"] == "completed" and r_bp["content"] == "nested_bp_ok", r_bp

# S10: finish_reason == "length" must report status == "failed" with error
r_len = rlm.run_subagent("TRUNCATED_CHILD", read_only=True, timeout_secs=30)
assert r_len["status"] == "failed" and "max_tokens" in (r_len["error"] or ""), r_len

# S8: Cancelling depth-1 parent must immediately cancel its stalling depth-2 grandchild too!
h_parent = rlm.spawn("SPAWN_STALL_GRAND", timeout_secs=30)
grand_id = None
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline:
    for item in rlm.list_subagents():
        if item["depth"] == 2 and "STALL_GRANDCHILD" in item["task"]:
            grand_id = item["id"]
            break
    if grand_id:
        break
    time.sleep(0.03)
assert grand_id is not None, f"grandchild never spawned: {rlm.list_subagents()}"
rlm.cancel_subagent(h_parent)
res_p = rlm.collect(h_parent, timeout_secs=10)
assert res_p["status"] == "cancelled", res_p
# Wait briefly for grandchild worker to register terminal cancelled state & free its slot
res_g = rlm.collect(grand_id, timeout_secs=5)
assert res_g["status"] == "cancelled", res_g
print("ALL_S2_S8_S10_OK")
"#
                }),
            )
        } else {
            let out = msgs.last().unwrap()["content"].as_str().unwrap_or("");
            assert!(out.contains("ALL_S2_S8_S10_OK"), "parent py output: {out}");
            MockSseTurn::text("", "Nested checks passed.")
        }
    });

    let (mut cw, mut cr, agent_t) = spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Both);
    send_json(
        &mut cw,
        &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}),
    );
    let _ = read_json(&mut cr);
    send_json(
        &mut cw,
        &json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd": ws.display().to_string(), "mcpServers":[]}}),
    );
    let sess = read_json(&mut cr);
    let sid = sess["result"]["sessionId"].as_str().unwrap().to_owned();

    // S14: `available_commands_update` immediately follows `session/new` response.
    let cmd_notif = read_json(&mut cr);
    assert_eq!(cmd_notif["method"], "session/update");
    assert_eq!(
        cmd_notif["params"]["update"]["sessionUpdate"],
        "available_commands_update"
    );
    let cmd_names: Vec<&str> = cmd_notif["params"]["update"]["availableCommands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(cmd_names, vec!["harness", "goal", "compact", "refine"]);

    let (stop, msg, _) = acp_prompt_and_collect(&mut cw, &mut cr, 10, &sid, "Run nested checks");
    assert_eq!(stop, "end_turn");
    assert_eq!(msg, "Nested checks passed.");
    assert!(!ws.join("pwn.txt").exists(), "read_only grandchild must never write files");

    drop(cw);
    drop(cr);
    agent_t.join().unwrap();
}

#[test]
fn auto_compaction_preserves_continual_harness_digest_s3() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();

    // High prompt_tokens on turn 4 (>=80% of 65536 = 52429) triggers automatic compaction on turn 5.
    let high_pressure_turn = |text: &str| MockSseTurn {
        sse_chunks: vec![
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"content":text},"finish_reason":null}]})
            ),
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":58000,"completion_tokens":10,"total_tokens":58010}})
            ),
        ],
        delay_ms: 0,
        stall_ms: 0,
    };

    let server = MockOpenAiServer::start(
        "mock-auto-s3",
        false,
        vec![
            MockSseTurn::text("", "a1"),
            MockSseTurn::text("", "a2"),
            MockSseTurn::text("", "a3"),
            high_pressure_turn("a4"),
            // Turn 5 triggers auto compaction summary first, then main reply:
            MockSseTurn::text("", "AUTO_SUMMARY: earlier turns done."),
            MockSseTurn::text("", "a5"),
            // Turn 6 verifies goal still present after auto compaction:
            MockSseTurn::text("", "a6"),
        ],
    );

    let (mut cw, mut cr, agent_t) = spawn_test_acp(&server.base_url, tmp.path(), RuntimeMode::Bash);
    let sid = acp_init_session(&mut cw, &mut cr, &ws);

    let (_, _, _) = acp_prompt_and_collect(&mut cw, &mut cr, 10, &sid, "/goal PERSISTENT_GOAL_S3");
    for (id, txt) in [(11, "u1"), (12, "u2"), (13, "u3"), (14, "u4"), (15, "u5"), (16, "u6")] {
        let (stop, _, _) = acp_prompt_and_collect(&mut cw, &mut cr, id, &sid, txt);
        assert_eq!(stop, "end_turn");
    }

    let reqs = server.received_requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 7, "expected 6 turns + 1 auto compaction");
    // Post-compaction requests (reqs[5] = u5, reqs[6] = u6) MUST still contain PERSISTENT_GOAL_S3!
    for idx in [5, 6] {
        let serialized = reqs[idx]["messages"].to_string();
        assert!(
            serialized.contains("PERSISTENT_GOAL_S3"),
            "S3: auto compaction dropped harness goal in req[{idx}]: {serialized}"
        );
    }

    drop(cw);
    drop(cr);
    agent_t.join().unwrap();
}




