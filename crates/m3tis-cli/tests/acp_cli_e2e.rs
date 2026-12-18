//! Real-binary end-to-end test for `m3tis acp` + `m3tis tool` (`m3tis-tool` bash pipeline).

use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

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

#[test]
fn real_m3tis_binary_acp_and_bash_m3tis_tool_pipeline() {
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("ws");
    fs::create_dir_all(&work).unwrap();

    // Write a tiny stdio MCP server.
    let mcp_script = tmp.path().join("srv.py");
    fs::write(
        &mcp_script,
        r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    m = json.loads(line)
    mid = m.get("id")
    meth = m.get("method")
    if meth == "initialize":
        r = {"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"calc","version":"1"}}}
    elif meth == "notifications/initialized":
        continue
    elif meth == "tools/list":
        r = {"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"mul","description":"Multiply x and y","inputSchema":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}}}}]}}
    elif meth == "tools/call":
        a = m["params"]["arguments"]
        val = int(a["x"]) * int(a["y"])
        r = {"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":json.dumps({"product": val})}],"isError":False}}
    else:
        r = {"jsonrpc":"2.0","id":mid,"error":{"code":-32601,"message":"unknown"}}
    sys.stdout.write(json.dumps(r) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&mcp_script, fs::Permissions::from_mode(0o755)).unwrap();

    // Mock m3tis serve HTTP/SSE endpoint:
    // Turn 1: bash runs `m3tis-tool search mul` and pipes `m3tis-tool call mcp__calc__mul '{"x":6,"y":7}' | python3 -c ...`
    // Turn 2: returns final text echoing tool output!
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let turn = Arc::new(AtomicUsize::new(0));
    let last_tool_out = Arc::new(Mutex::new(String::new()));

    let t_stop = Arc::clone(&stop);
    let t_turn = Arc::clone(&turn);
    let t_out = Arc::clone(&last_tool_out);
    let srv = thread::spawn(move || {
        while !t_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((method, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    if method == "GET" && path == "/health" {
                        let b = r#"{"status":"ok","model":"mock-local","arch":"mock","vision":false,"max_ctx":65536}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if method == "POST" && path == "/v1/chat/completions" {
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        let cur = t_turn.fetch_add(1, Ordering::Relaxed);
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        if cur == 0 {
                            let cmd = r#"m3tis-tool search mul && m3tis-tool call mcp__calc__mul '{"x":6,"y":7}' | python3 -c "import json,sys; print('PROD=' + str(json.load(sys.stdin)['product']))""#;
                            let chunk = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"bash","arguments":json!({"command":cmd}).to_string()}}]},"finish_reason":null}]});
                            let fin = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("data: {chunk}\n\ndata: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                        } else {
                            let tool_msg = req["messages"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .rev()
                                .find(|m| m["role"] == "tool")
                                .unwrap()["content"]
                                .as_str()
                                .unwrap()
                                .to_owned();
                            *t_out.lock().unwrap() = tool_msg.clone();
                            let chunk = json!({"choices":[{"index":0,"delta":{"content": format!("Got: {}", tool_msg.trim())},"finish_reason":null}]});
                            let fin = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("data: {chunk}\n\ndata: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    // Spawn the REAL compiled `m3tis` binary!
    let bin = env!("CARGO_BIN_EXE_m3tis");
    let mut child = Command::new(bin)
        .args([
            "acp",
            "--url",
            &format!("http://127.0.0.1:{port}"),
            "--no-spawn",
            "--mode",
            "yolo",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn m3tis acp");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let send = |w: &mut std::process::ChildStdin, v: Value| {
        writeln!(w, "{}", v).unwrap();
        w.flush().unwrap();
    };
    let recv = |r: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut line = String::new();
        let n = r.read_line(&mut line).unwrap();
        assert!(n > 0, "m3tis acp closed stdout early");
        serde_json::from_str(line.trim()).expect("stdout must be pure ACP JSON-RPC")
    };

    send(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}),
    );
    let r1 = recv(&mut stdout);
    assert_eq!(r1["result"]["agentInfo"]["name"], "m3tis");

    send(
        &mut stdin,
        json!({
            "jsonrpc":"2.0","id":2,"method":"session/new",
            "params":{
                "cwd": work.display().to_string(),
                "mcpServers":[{"type":"stdio","name":"calc","command":"python3","args":[mcp_script.display().to_string()],"env":[]}]
            }
        }),
    );
    let r2 = recv(&mut stdout);
    let sid = r2["result"]["sessionId"].as_str().unwrap().to_owned();

    send(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"multiply 6 and 7"}]}}),
    );

    let mut text = String::new();
    let mut saw_mcp_card = false;
    loop {
        let msg = recv(&mut stdout);
        if msg.get("id") == Some(&json!(3)) {
            assert_eq!(msg["result"]["stopReason"], "end_turn");
            break;
        }
        if msg["params"]["update"]["sessionUpdate"] == "agent_message_chunk" {
            text.push_str(msg["params"]["update"]["content"]["text"].as_str().unwrap_or(""));
        }
        if msg["params"]["update"]["sessionUpdate"] == "tool_call"
            && msg["params"]["update"]["name"] == "mcp__calc__mul"
        {
            saw_mcp_card = true;
        }
    }

    assert!(saw_mcp_card, "expected live ACP tool card for MCP call from inside bash");
    assert!(text.contains("mcp__calc__mul"), "expected search hit in output: {text}");
    assert!(text.contains("PROD=42"), "expected piped calculation PROD=42 in output: {text}");
    assert!(last_tool_out.lock().unwrap().contains("PROD=42"));

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "m3tis acp exited with {status}");

    stop.store(true, Ordering::Release);
    srv.join().unwrap();
}

#[test]
fn acp_stop_and_status_cli_flag_validation_s8_s9() {
    let bin = env!("CARGO_BIN_EXE_m3tis");
    let tmp = tempfile::tempdir().unwrap();

    // S8: `acp stop --help` prints usage and does NOT touch port 8080.
    let help = Command::new(bin)
        .args(["acp", "stop", "--help"])
        .env("HOME", tmp.path())
        .output()
        .unwrap();
    assert!(help.status.success());
    let stderr = String::from_utf8_lossy(&help.stderr);
    assert!(stderr.contains("Usage: m3tis acp stop"), "got: {stderr}");
    assert!(!stderr.contains("8080"), "must not inspect port 8080 on --help: {stderr}");

    // S8: `acp stop --port=39001` parses inline = value and checks port 39001, not 8080.
    let eq_port = Command::new(bin)
        .args(["acp", "stop", "--port=39001"])
        .env("HOME", tmp.path())
        .output()
        .unwrap();
    assert!(eq_port.status.success());
    let eq_err = String::from_utf8_lossy(&eq_port.stderr);
    assert!(eq_err.contains("39001"), "expected port 39001, got: {eq_err}");

    // S8: `acp stop --url ...` must fail with unknown option instead of stopping 8080.
    let bad_url = Command::new(bin)
        .args(["acp", "stop", "--url", "http://127.0.0.1:39001"])
        .env("HOME", tmp.path())
        .output()
        .unwrap();
    assert!(!bad_url.status.success(), "acp stop --url must fail");

    // S9: `acp status --url https://...` must reject unsupported scheme before connecting.
    let https_st = Command::new(bin)
        .args(["acp", "status", "--url", "https://127.0.0.1:8080"])
        .env("HOME", tmp.path())
        .output()
        .unwrap();
    assert!(!https_st.status.success(), "https status must fail");
    let https_err = String::from_utf8_lossy(&https_st.stderr);
    assert!(https_err.contains("unsupported URL scheme"), "got: {https_err}");
}

#[test]
fn real_m3tis_binary_s7_preflight_and_r3_8_umask_and_r3_4_threads() {
    let bin = env!("CARGO_BIN_EXE_m3tis");
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("ws");
    fs::create_dir_all(&work).unwrap();

    // Create a healthy managed daemon record pointing to a mock HTTP server on an ephemeral port.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let turn = Arc::new(AtomicUsize::new(0));
    let t_stop = Arc::clone(&stop);
    let t_turn = Arc::clone(&turn);
    let srv = thread::spawn(move || {
        while !t_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((method, path, _body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    if method == "GET" && path == "/health" {
                        let b = r#"{"status":"ok","model":"healthy-running","arch":"mock","vision":false,"max_ctx":65536}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if method == "POST" && path == "/v1/chat/completions" {
                        let cur = t_turn.fetch_add(1, Ordering::Relaxed);
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        if cur == 0 {
                            // R3-8: overwrite a 0600 file under umask 0277!
                            let chunk = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"w1","type":"function","function":{"name":"write_file","arguments":json!({"path":"secret.txt","content":"updated\n"}).to_string()}}]},"finish_reason":null}]});
                            let fin = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("data: {chunk}\n\ndata: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                        } else if cur == 1 {
                            let chunk = json!({"choices":[{"index":0,"delta":{"content":"wrote"},"finish_reason":null}]});
                            let fin = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("data: {chunk}\n\ndata: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                        } else if cur == 2 {
                            // R3-4: timed-out bash with detached descendant.
                            let chunk = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"b1","type":"function","function":{"name":"bash","arguments":json!({"command":"timeout 3 sleep 3 &","timeout_secs":1}).to_string()}}]},"finish_reason":null}]});
                            let fin = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("data: {chunk}\n\ndata: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                        } else {
                            let chunk = json!({"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":null}]});
                            let fin = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("data: {chunk}\n\ndata: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    // Prepare secret.txt with mode 0600 on a FRESH HOME (no pre-existing .cache dir) under umask 0277 (S7, R3-8)!
    let secret = work.join("secret.txt");
    fs::write(&secret, "orig\n").unwrap();
    fs::set_permissions(&secret, fs::Permissions::from_mode(0o600)).unwrap();

    // Prepare two bad checkpoints for S7:
    // (a) Qwen3.5 MoE checkpoint missing its `.m3tis` pack.
    let bad_no_pack = tmp.path().join("bad_no_pack");
    fs::create_dir_all(&bad_no_pack).unwrap();
    fs::write(bad_no_pack.join("config.json"), r#"{"text_config":{"model_type":"qwen3_5_moe_text"}}"#).unwrap();
    fs::write(bad_no_pack.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();

    // (b) Qwen3.5 MoE checkpoint with an unusable/corrupt `.m3tis` pack.
    let bad_pack = tmp.path().join("bad_pack");
    fs::create_dir_all(&bad_pack).unwrap();
    fs::write(bad_pack.join("config.json"), r#"{"text_config":{"model_type":"qwen3_5_moe_text"}}"#).unwrap();
    fs::write(bad_pack.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
    fs::write(bad_pack.join("experts.m3tis"), b"NOT_A_VALID_PACK").unwrap();

    // (c) Unwired architecture `mimo_v2` (detected by config, not wired in open_engine -> must fail S7!).
    let bad_mimo = tmp.path().join("bad_mimo");
    fs::create_dir_all(&bad_mimo).unwrap();
    fs::write(bad_mimo.join("config.json"), r#"{"model_type":"mimo_v2"}"#).unwrap();
    fs::write(bad_mimo.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();

    // (d) Native Qwen3 checkpoint missing `hidden_size` must fail CPU config preflight (S7).
    let qwen3_missing_hidden = tmp.path().join("qwen3_missing_hidden");
    fs::create_dir_all(&qwen3_missing_hidden).unwrap();
    fs::write(qwen3_missing_hidden.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
    fs::write(qwen3_missing_hidden.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();

    // (e) Valid native Qwen3 checkpoint with a stray/unused corrupt `.m3tis` pack: must NOT fail on the pack!
    let qwen3_valid_cfg = r#"{"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,"vocab_size":16}"#;
    let qwen3_unused_pack = tmp.path().join("qwen3_unused_pack");
    fs::create_dir_all(&qwen3_unused_pack).unwrap();
    fs::write(qwen3_unused_pack.join("config.json"), qwen3_valid_cfg).unwrap();
    fs::write(qwen3_unused_pack.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
    fs::write(qwen3_unused_pack.join("unused.m3tis"), b"NOT_A_VALID_PACK").unwrap();

    // (f) Looped Inkling-2 checkpoint WITH EXL3 expert tensors but NO `.m3tis` pack must fail S7!
    let inkling_loop_exl3 = tmp.path().join("inkling_loop_exl3");
    fs::create_dir_all(&inkling_loop_exl3).unwrap();
    fs::write(
        inkling_loop_exl3.join("config.json"),
        r#"{"text_config":{"model_type":"inkling2_loop_text"}}"#,
    )
    .unwrap();
    let st_hdr = r#"{"model.llm.layers.0.mlp.experts.0.gate_proj.trellis":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut st_bytes = (st_hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(st_hdr.as_bytes());
    st_bytes.push(0u8);
    fs::write(inkling_loop_exl3.join("model.safetensors"), &st_bytes).unwrap();

    // Spawn real `m3tis acp` under umask 0277 (via sh -c 'umask 0277; exec ...') so R3-8 is tested cleanly!
    let mut child = Command::new("sh")
        .args([
            "-c",
            r#"umask 0277; exec "$1" acp --url "$2" --model attached --mode yolo --runtime bash"#,
            "sh",
            bin,
            &format!("http://127.0.0.1:{port}"),
        ])
        .env("HOME", tmp.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn m3tis acp");

    let child_pid = child.id();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let send = |w: &mut std::process::ChildStdin, v: Value| {
        writeln!(w, "{v}").unwrap();
        w.flush().unwrap();
    };
    let recv = |r: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut line = String::new();
        let n = r.read_line(&mut line).unwrap();
        assert!(n > 0, "m3tis acp closed stdout early");
        serde_json::from_str(line.trim()).unwrap()
    };

    send(&mut stdin, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = recv(&mut stdout);
    send(&mut stdin, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":work.display().to_string(),"mcpServers":[]}}));
    let sid = recv(&mut stdout)["result"]["sessionId"].as_str().unwrap().to_owned();

    // R3-8: write_file replacing secret.txt under umask 0277 must preserve mode 0600 (NOT 0400)!
    send(&mut stdin, json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"update secret"}]}}));
    loop {
        let msg = recv(&mut stdout);
        if msg.get("id") == Some(&json!(3)) {
            assert_eq!(msg["result"]["stopReason"], "end_turn", "unexpected msg: {msg}");
            break;
        }
    }
    let final_mode = fs::metadata(&secret).unwrap().permissions().mode() & 0o777;
    assert_eq!(final_mode, 0o600, "R3-8: 0600 file narrowed to {final_mode:o} under umask 0277");

    // R3-4: record thread count before & after timed-out bash with detached descendant.
    let read_threads = |pid: u32| -> usize {
        let st = fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        st.lines()
            .find_map(|l| l.strip_prefix("Threads:").and_then(|v| v.trim().parse().ok()))
            .unwrap()
    };
    thread::sleep(Duration::from_millis(80));
    let threads_before = read_threads(child_pid);
    send(&mut stdin, json!({"jsonrpc":"2.0","id":4,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"run timeout bash"}]}}));
    loop {
        let msg = recv(&mut stdout);
        if msg.get("id") == Some(&json!(4)) {
            assert_eq!(msg["result"]["stopReason"], "end_turn", "unexpected msg: {msg}");
            break;
        }
    }
    thread::sleep(Duration::from_millis(80));
    let threads_after = read_threads(child_pid);
    assert_eq!(
        threads_after, threads_before,
        "R3-4: bash timeout leaked drainer threads ({threads_before} -> {threads_after})"
    );

    // S7: switching to missing-pack, corrupt-pack, unwired mimo_v2, and incomplete Qwen3 config must fail preflight cleanly!
    for (req_id, bad_dir, expected_substr) in [
        (5, &bad_no_pack, "model preflight failed"),
        (6, &bad_pack, "not a usable expert pack"),
        (7, &bad_mimo, "not yet wired"),
        (8, &qwen3_missing_hidden, "missing hidden_size"),
        // Native Qwen3 with complete config must skip the unused stray `.m3tis` pack and only report tokenizer missing!
        (9, &qwen3_unused_pack, "tokenizer load failed"),
        // Looped Inkling with EXL3 tensors must require & open its expert pack!
        (10, &inkling_loop_exl3, "cannot open Inkling-2 expert pack"),
    ] {
        send(
            &mut stdin,
            json!({"jsonrpc":"2.0","id":req_id,"method":"session/set_config_option","params":{"sessionId":sid,"configId":"model","value":bad_dir.display().to_string()}}),
        );
        let _ = recv(&mut stdout);
        send(
            &mut stdin,
            json!({"jsonrpc":"2.0","id":req_id + 10,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"trigger preflight"}]}}),
        );
        loop {
            let msg = recv(&mut stdout);
            if msg.get("id") == Some(&json!(req_id + 10)) {
                let err_msg = msg["error"]["message"].as_str().unwrap_or("");
                assert!(
                    err_msg.contains(expected_substr),
                    "S7: expected '{expected_substr}' for {}, got: {msg}",
                    bad_dir.display()
                );
                break;
            }
        }
    }

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "m3tis acp exited with {status}");

    // S7: nonexistent `--ark-gdn`, valid-arch Ark-GDN exceeding kernel LoRA rank limit (320/16/8),
    // AND `--weight-cache-max-gib -1` supplied after `--` must fail preflight cleanly!
    let qwen3_good = tmp.path().join("qwen3_good");
    fs::create_dir_all(&qwen3_good).unwrap();
    fs::write(qwen3_good.join("config.json"), qwen3_valid_cfg).unwrap();
    fs::write(qwen3_good.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
    fs::write(
        qwen3_good.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[]}"#,
    )
    .unwrap();
    let ark_bad_rank = tmp.path().join("ark_bad_rank");
    fs::create_dir_all(&ark_bad_rank).unwrap();
    fs::write(
        ark_bad_rank.join("adapter_config.json"),
        r#"{
            "adapter_type": "block_exit_ark_gdn",
            "m3tis_adapter_version": 1,
            "vocab_size": 16,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 1,
            "num_heads": 2,
            "num_kv_heads": 2,
            "head_dim": 128,
            "qk_norm": false,
            "sink_tokens": 4,
            "local_window": 128,
            "block_span": 16,
            "kv_block_size": 16,
            "gdn_q_lora_rank": 320,
            "gdn_k_lora_rank": 16,
            "gdn_v_lora_rank": 8,
            "rope_linear_factor": 1.0
        }"#,
    )
    .unwrap();
    {
        let mut entries = Vec::new();
        let mut data = Vec::new();
        for suffix in [
            "q_rec_lora_a.weight",
            "q_rec_lora_b.weight",
            "k_rec_lora_a.weight",
            "k_rec_lora_b.weight",
            "v_rec_lora_a.weight",
            "v_rec_lora_b.weight",
            "a_proj.weight",
            "A_log",
            "dt_bias",
            "b_proj.weight",
            "b_proj.bias",
            "gdn_scale",
            "router_proj.weight",
            "router_proj.bias",
            "router_stat_weights",
            "router_threshold",
            "mass_proj.weight",
            "mass_proj.bias",
            "raw_mass_scale",
        ] {
            let start = data.len();
            data.extend_from_slice(&0.0f32.to_le_bytes());
            let end = data.len();
            entries.push(format!(
                "\"layers.0.mixer.{suffix}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let hdr = format!("{{{}}}", entries.join(","));
        let mut raw = Vec::with_capacity(8 + hdr.len() + data.len());
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(hdr.as_bytes());
        raw.extend_from_slice(&data);
        fs::write(ark_bad_rank.join("ark_gdn_adapter.safetensors"), raw).unwrap();
    }
    for (extra_args, expected_err) in [
        (
            vec!["--ark-gdn".to_owned(), tmp.path().join("does_not_exist_ark").display().to_string()],
            "model preflight failed",
        ),
        (
            vec!["--ark-gdn".to_owned(), ark_bad_rank.display().to_string()],
            "kernel shared-memory limit of 256",
        ),
        (
            vec!["--weight-cache-max-gib".to_owned(), "-1".to_owned()],
            "model preflight failed",
        ),
    ] {
        let mut args = vec![
            "acp".to_owned(),
            "--url".to_owned(),
            format!("http://127.0.0.1:{port}"),
            "--model".to_owned(),
            qwen3_good.display().to_string(),
            "--mode".to_owned(),
            "yolo".to_owned(),
            "--".to_owned(),
        ];
        args.extend(extra_args);
        let mut child2 = Command::new(bin)
            .args(&args)
            .env("HOME", tmp.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn m3tis acp for extra-args preflight");
        let mut stdin2 = child2.stdin.take().unwrap();
        let mut stdout2 = BufReader::new(child2.stdout.take().unwrap());
        send(&mut stdin2, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
        let _ = recv(&mut stdout2);
        send(&mut stdin2, json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":work.display().to_string(),"mcpServers":[]}}));
        let sid2 = recv(&mut stdout2)["result"]["sessionId"].as_str().unwrap().to_owned();
        send(&mut stdin2, json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid2,"prompt":[{"type":"text","text":"hi"}]}}));
        loop {
            let msg = recv(&mut stdout2);
            if msg.get("id") == Some(&json!(3)) {
                let err_msg = msg["error"]["message"].as_str().unwrap_or("");
                assert!(
                    err_msg.contains(expected_err),
                    "S7: expected '{expected_err}' for args {args:?}, got: {msg}"
                );
                break;
            }
        }
        drop(stdin2);
        assert!(child2.wait().unwrap().success());
    }

    // S13: Configured HTTPS_PROXY must receive `CONNECT` from the HTTPS MCP client (not fail with `no resolved socket addresses`)!
    let proxy_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_port = proxy_l.local_addr().unwrap().port();
    let saw_connect = Arc::new(Mutex::new(String::new()));
    let sc_t = Arc::clone(&saw_connect);
    let proxy_srv = thread::spawn(move || {
        if let Ok((mut s, _)) = proxy_l.accept() {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            let _ = r.read_line(&mut line);
            *sc_t.lock().unwrap() = line;
            let _ = s.write_all(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    });
    let mut child3 = Command::new(bin)
        .args([
            "acp",
            "--url",
            &format!("http://127.0.0.1:{port}"),
            "--no-spawn",
            "--mode",
            "yolo",
        ])
        .env("HOME", tmp.path())
        .env("HTTPS_PROXY", format!("http://127.0.0.1:{proxy_port}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn m3tis acp for HTTPS_PROXY CONNECT test");
    let mut stdin3 = child3.stdin.take().unwrap();
    let mut stdout3 = BufReader::new(child3.stdout.take().unwrap());
    let mut stderr3 = child3.stderr.take().unwrap();
    send(&mut stdin3, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = recv(&mut stdout3);
    send(
        &mut stdin3,
        json!({
            "jsonrpc":"2.0","id":2,"method":"session/new",
            "params":{
                "cwd": work.display().to_string(),
                "mcpServers":[{"type":"http","name":"proxied","url":"https://proxy-target.invalid/mcp","headers":[]}]
            }
        }),
    );
    let _ = recv(&mut stdout3);
    drop(stdin3);
    assert!(child3.wait().unwrap().success());
    let mut err_txt = String::new();
    let _ = stderr3.read_to_string(&mut err_txt);
    let _ = TcpStream::connect(("127.0.0.1", proxy_port));
    proxy_srv.join().unwrap();
    let got_connect = saw_connect.lock().unwrap().clone();
    assert!(
        got_connect.starts_with("CONNECT proxy-target.invalid:443 HTTP/1.1"),
        "S13: expected CONNECT to HTTPS_PROXY, got head={got_connect:?}, stderr={err_txt:?}"
    );

    stop.store(true, Ordering::Release);
    srv.join().unwrap();
}

#[test]
fn m3tis_acp_bash_m3tis_tool_full_fidelity_json_pipeline() {
    let bin = env!("CARGO_BIN_EXE_m3tis");
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    fs::create_dir_all(&work).unwrap();

    // 1. Mock HTTP MCP server returning a >45 KiB JSON payload (well above 16 KiB tool cap).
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
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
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
                            let items: Vec<String> = (0..1000).map(|i| format!("row-{i:04}-{}", "v".repeat(36))).collect();
                            let payload = json!({"items": items, "sentinel": "CLI_FULL_FIDELITY_777"}).to_string();
                            assert!(payload.len() > 45 * 1024);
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

    // 2. Mock OpenAI server: round 0 invokes `m3tis-tool call --json big_payload '{}' | python3 ...`
    //    inside `bash`; round 1 captures the tool result that entered LLM context!
    let llm_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let llm_port = llm_l.local_addr().unwrap().port();
    llm_l.set_nonblocking(true).unwrap();
    let llm_stop = Arc::new(AtomicBool::new(false));
    let seen_tool_out: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let t_ls = Arc::clone(&llm_stop);
    let t_seen = Arc::clone(&seen_tool_out);
    let llm_srv = thread::spawn(move || {
        let mut turn = 0usize;
        while !t_ls.load(Ordering::Acquire) {
            match llm_l.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((method, path, body)) = read_http_req(&mut stream) else {
                        continue;
                    };
                    if method == "GET" && path == "/health" {
                        let b = r#"{"status":"ok","model":"mock","arch":"mock","vision":false,"max_ctx":65536}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if method == "POST" && path == "/v1/chat/completions" {
                        let req: Value = serde_json::from_slice(&body).unwrap();
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        if turn == 0 {
                            let cmd = r#"m3tis-tool call --json big_payload '{}' | python3 -c "import json,sys; raw=json.load(sys.stdin); d=json.loads(raw['content'][0]['text']); print(len(d['items']), d['sentinel'])""#;
                            let c = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"t1","type":"function","function":{"name":"bash","arguments":json!({"command":cmd}).to_string()}}]},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                            let _ = stream.write_all(format!("data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        } else {
                            let last_tool = req["messages"]
                                .as_array()
                                .and_then(|a| a.last())
                                .and_then(|m| m.get("content"))
                                .and_then(Value::as_str)
                                .map(str::to_owned);
                            *t_seen.lock().unwrap() = last_tool;
                            let c = json!({"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":null}]});
                            let f = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
                            let _ = stream.write_all(format!("data: {c}\n\ndata: {f}\n\ndata: [DONE]\n\n").as_bytes());
                        }
                        turn += 1;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
    });

    let mut child = Command::new(bin)
        .args([
            "acp",
            "--url",
            &format!("http://127.0.0.1:{llm_port}"),
            "--no-spawn",
            "--mode",
            "yolo",
            "--runtime",
            "bash",
        ])
        .env("HOME", tmp.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn m3tis acp");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let send = |w: &mut std::process::ChildStdin, v: Value| {
        writeln!(w, "{v}").unwrap();
        w.flush().unwrap();
    };
    let recv = |r: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut line = String::new();
        let n = r.read_line(&mut line).unwrap();
        assert!(n > 0, "m3tis acp closed stdout early");
        serde_json::from_str(line.trim()).unwrap()
    };

    send(&mut stdin, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}));
    let _ = recv(&mut stdout);
    send(&mut stdin, json!({
        "jsonrpc":"2.0","id":2,"method":"session/new",
        "params":{
            "cwd": work.display().to_string(),
            "mcpServers":[{"type":"http","name":"big","url":format!("http://127.0.0.1:{mcp_port}/mcp"),"headers":[]}]
        }
    }));
    let sid = recv(&mut stdout)["result"]["sessionId"].as_str().unwrap().to_owned();
    send(&mut stdin, json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"aggregate big_payload"}]}}));
    loop {
        let msg = recv(&mut stdout);
        if msg.get("id") == Some(&json!(3)) {
            assert_eq!(msg["result"]["stopReason"], "end_turn", "unexpected msg: {msg}");
            break;
        }
    }
    drop(stdin);
    assert!(child.wait().unwrap().success());

    let tool_out = seen_tool_out
        .lock()
        .unwrap()
        .clone()
        .expect("expected bash tool output");
    assert_eq!(
        tool_out.trim(),
        "1000 CLI_FULL_FIDELITY_777",
        "full-fidelity MCP JSON pipeline truncated or failed: {tool_out:?}"
    );

    llm_stop.store(true, Ordering::Release);
    mcp_stop.store(true, Ordering::Release);
    llm_srv.join().unwrap();
    mcp_srv.join().unwrap();
}

