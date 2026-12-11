//! `m3tis tool` / `m3tis-tool`: fast Unix-socket client for Omnara-style CLI code mode.
//!
//! Runs with zero GPU/CUDA initialization so shell pipelines like:
//!   `m3tis-tool call mcp__srv__query '{"q":"foo"}' | jq -r '.items[]'`
//! complete with sub-millisecond CLI overhead.

use serde_json::{Value, json};
use std::env;
use std::error::Error;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

pub fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let (sock_override, rest) = extract_sock_flag(args)?;
    let Some(sub) = rest.first().map(String::as_str) else {
        print_usage();
        return Err("missing subcommand (expected list, search, schema, or call)".into());
    };
    if matches!(sub, "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    let sock_path = sock_override
        .or_else(|| env::var("M3TIS_TOOL_SOCK").ok().filter(|s| !s.trim().is_empty()))
        .ok_or("M3TIS_TOOL_SOCK is not set (run inside an active `m3tis acp` session or pass --sock <path>)")?;

    match sub {
        "list" => cmd_list(&sock_path, &rest[1..]),
        "search" => cmd_search(&sock_path, &rest[1..]),
        "schema" => cmd_schema(&sock_path, &rest[1..]),
        "call" => cmd_call(&sock_path, &rest[1..]),
        other => {
            print_usage();
            Err(format!("unknown `m3tis tool` subcommand '{other}'").into())
        }
    }
}

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  m3tis-tool list [--server <name>] [--json]");
    eprintln!("  m3tis-tool search <query...> [--limit N] [--json]");
    eprintln!("  m3tis-tool schema <tool_name>");
    eprintln!("  m3tis-tool call [--output=text|json] <tool_name> ['<json_args>' | -]");
}

fn extract_sock_flag(args: &[String]) -> Result<(Option<String>, Vec<String>), Box<dyn Error>> {
    let mut sock = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--sock" {
            let val = args.get(i + 1).ok_or("missing value for --sock")?;
            sock = Some(val.clone());
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--sock=") {
            sock = Some(val.to_owned());
            i += 1;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    Ok((sock, rest))
}

fn send_rpc(sock_path: &str, req: &Value) -> Result<Value, Box<dyn Error>> {
    let path = PathBuf::from(sock_path);
    let mut stream = UnixStream::connect(&path)
        .map_err(|e| format!("connect to tool socket {}: {e}", path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut line = serde_json::to_string(req)?;
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    let n = reader.read_line(&mut resp_line)?;
    if n == 0 {
        return Err("tool control plane closed connection unexpectedly".into());
    }
    let val: Value = serde_json::from_str(resp_line.trim())?;
    Ok(val)
}

fn cmd_list(sock: &str, args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut server: Option<String> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--server" => {
                server = Some(args.get(i + 1).ok_or("missing value for --server")?.clone());
                i += 2;
            }
            s if s.starts_with("--server=") => {
                server = Some(s["--server=".len()..].to_owned());
                i += 1;
            }
            other => return Err(format!("unexpected flag '{other}' for list").into()),
        }
    }
    let resp = send_rpc(sock, &json!({ "op": "list", "server": server }))?;
    if !resp.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        return Err(resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("list failed")
            .into());
    }
    let tools = resp
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&tools)?);
    } else if tools.is_empty() {
        println!("(no MCP tools connected)");
    } else {
        for t in tools {
            let name = t.get("name").and_then(Value::as_str).unwrap_or("");
            let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
            if desc.is_empty() {
                println!("{name}");
            } else {
                println!("{name}\t{desc}");
            }
        }
    }
    Ok(())
}

fn cmd_search(sock: &str, args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut limit: usize = 10;
    let mut as_json = false;
    let mut query_parts = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--limit" => {
                let v = args.get(i + 1).ok_or("missing value for --limit")?;
                limit = v.parse()?;
                i += 2;
            }
            s if s.starts_with("--limit=") => {
                limit = s["--limit=".len()..].parse()?;
                i += 1;
            }
            other => {
                query_parts.push(other.to_owned());
                i += 1;
            }
        }
    }
    let query = query_parts.join(" ");
    let resp = send_rpc(
        sock,
        &json!({ "op": "search", "query": query, "limit": limit }),
    )?;
    if !resp.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        return Err(resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("search failed")
            .into());
    }
    let tools = resp
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&tools)?);
    } else if tools.is_empty() {
        println!("(no matching tools)");
    } else {
        for t in tools {
            let name = t.get("name").and_then(Value::as_str).unwrap_or("");
            let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
            if desc.is_empty() {
                println!("{name}");
            } else {
                println!("{name}\t{desc}");
            }
        }
    }
    Ok(())
}

fn cmd_schema(sock: &str, args: &[String]) -> Result<(), Box<dyn Error>> {
    let name = args
        .first()
        .ok_or("usage: m3tis-tool schema <tool_name>")?;
    let resp = send_rpc(sock, &json!({ "op": "schema", "name": name }))?;
    if !resp.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        return Err(resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("schema lookup failed")
            .into());
    }
    println!("{}", serde_json::to_string_pretty(&resp)?);
    Ok(())
}

fn cmd_call(sock: &str, args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut output_mode = "text".to_owned();
    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                output_mode = args
                    .get(i + 1)
                    .ok_or("missing value for --output")?
                    .to_ascii_lowercase();
                i += 2;
            }
            s if s.starts_with("--output=") => {
                output_mode = s["--output=".len()..].to_ascii_lowercase();
                i += 1;
            }
            "--json" => {
                output_mode = "json".to_owned();
                i += 1;
            }
            other => {
                positional.push(other.to_owned());
                i += 1;
            }
        }
    }
    if !matches!(output_mode.as_str(), "text" | "json") {
        return Err(format!("invalid --output '{output_mode}' (expected text|json)").into());
    }
    let name = positional
        .first()
        .ok_or("usage: m3tis-tool call [--output=text|json] <tool_name> ['<json_args>' | -]")?;

    let raw_args = match positional.get(1).map(String::as_str) {
        Some("-") => {
            let mut s = String::new();
            io::stdin().read_to_string(&mut s)?;
            s
        }
        Some(s) => s.to_owned(),
        None => {
            if !io::stdin().is_terminal() {
                let mut s = String::new();
                io::stdin().read_to_string(&mut s)?;
                s
            } else {
                "{}".to_owned()
            }
        }
    };
    let trimmed = raw_args.trim();
    let arguments: Value = if trimmed.is_empty() {
        json!({})
    } else {
        serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON arguments for '{name}': {e}"))?
    };

    let resp = send_rpc(
        sock,
        &json!({
            "op": "call",
            "name": name,
            "arguments": arguments,
            "output": output_mode,
        }),
    )?;

    let ok = resp.get("ok").and_then(Value::as_bool).unwrap_or(false);
    if !ok {
        let err = resp
            .get("error")
            .or_else(|| resp.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("MCP tool call failed");
        return Err(err.into());
    }

    if output_mode == "json" {
        let raw = resp.get("raw").unwrap_or(&resp);
        println!("{}", serde_json::to_string_pretty(raw)?);
    } else {
        let text = resp.get("text").and_then(Value::as_str).unwrap_or("");
        print!("{text}");
        if !text.ends_with('\n') && !text.is_empty() {
            println!();
        }
    }
    Ok(())
}
