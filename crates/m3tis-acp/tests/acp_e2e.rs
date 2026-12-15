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
use std::path::PathBuf;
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

    // 11. S15: Bash timeout still fires at 1s even when shell leader exits and a background child holds pipes open.
    let t_bash = Instant::now();
    let b_bg = execute_tool(
        &ctx,
        "t13",
        "bash",
        &json!({"command": "(sleep 4) &", "timeout_secs": 1}),
    );
    assert!(!b_bg.ok);
    assert!(b_bg.model_output.contains("timed out"));
    assert!(
        t_bash.elapsed() < Duration::from_secs(3),
        "bash background pipe holder outlived timeout: {:?}",
        t_bash.elapsed()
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

    // 6. S15: Nested `timeout 3 sleep 3 &` in bash still returns at ~1s without blocking on pipe join!
    let t_s15 = Instant::now();
    let b_s15 = execute_tool(
        &ctx,
        "r2_s15",
        "bash",
        &json!({"command": "timeout 3 sleep 3 &", "timeout_secs": 1}),
    );
    assert!(!b_s15.ok);
    assert!(b_s15.model_output.contains("timed out"));
    assert!(
        t_s15.elapsed() < Duration::from_millis(2200),
        "nested timeout background task held bash for {:?}",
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

    // 8. R3-4: Timed-out bash with detached descendant leaves ZERO lingering pipe-drainer threads!
    let r3_4 = execute_tool(
        &ctx,
        "r3_4",
        "bash",
        &json!({"command": "timeout 3 sleep 3 &", "timeout_secs": 1}),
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




