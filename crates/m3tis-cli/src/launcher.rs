//! `metis`: pick a local model, start the engine in the background, and chat with it in Pi
//! with a live speed bar under the editor.

use crate::picker::{self, Choice};
use crate::style::{self, accent, dim, err, ok, wordmark};
use crate::{pi, registry};
use m3tis_format::json::{JsonVal, parse_json};
use std::error::Error;
use std::ffi::c_int;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const STATS_EXTENSION: &str = include_str!("../assets/metis-stats.ts");
const PI_THEME: &str = include_str!("../assets/metis-theme.json");
const DEFAULT_PORT: u16 = 8080;

unsafe extern "C" {
    fn kill(pid: c_int, sig: c_int) -> c_int;
}
const SIGTERM: c_int = 15;

/// Plain HTTP GET against the local engine; the body of a 200 response.
fn get(port: u16, path: &str) -> Option<String> {
    let mut s =
        TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500))
            .ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_millis(1500)));
    s.write_all(
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )
    .ok()?;
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    let (head, body) = resp.split_once("\r\n\r\n")?;
    let status = head.split_whitespace().nth(1)?;
    (head.starts_with("HTTP/1.") && status == "200").then(|| body.trim().to_owned())
}

fn json_field(body: &str, key: &str) -> Option<JsonVal> {
    parse_json(body.as_bytes()).ok()?.get(key).cloned()
}

fn flag_value(flags: &[String], name: &str) -> Option<String> {
    flags
        .iter()
        .position(|f| f == name)
        .and_then(|i| flags.get(i + 1))
        .cloned()
}

fn port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn any_free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port())
}

/// The last non-empty line of the log, without escape sequences, at most `width` characters.
fn last_log_line(path: &Path, width: usize) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map_or(0, |m| m.len());
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(4096)));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let line = text
        .split(['\n', '\r'])
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .last()
        .unwrap_or("");
    let mut clean = String::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            // Skip a CSI sequence such as ESC [ 1 ; 2 m.
            if chars.peek() == Some(&'[') {
                chars.next();
                while let Some(n) = chars.next() {
                    if n.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else if !c.is_control() {
            clean.push(c);
        }
    }
    clean.chars().take(width).collect()
}

fn log_tail(path: &Path, lines: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// A server `metis` started; stopped with SIGTERM when dropped.
struct Engine {
    child: Option<Child>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let Some(child) = self.child.as_mut() else {
            return;
        };
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        unsafe { kill(child.id() as c_int, SIGTERM) };
        let until = Instant::now() + Duration::from_secs(15);
        while Instant::now() < until {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

pub fn run(flags: &[String]) -> Result<(), Box<dyn Error>> {
    if !picker::interactive() {
        return Err(
            "metis needs an interactive terminal. Use m3tis serve MODEL [flags] for scripts."
                .into(),
        );
    }
    let drafter = crate::DrafterChoice::from_args(flags, m3tis_models::qwen4_exp::mtp_enabled())?;
    let lora = !flags
        .iter()
        .any(|f| matches!(f.as_str(), "--lora" | "--no-lora"));
    let (target, label) = match picker::pick(|entry| drafter.allow_catalog(entry), lora)? {
        Some(Choice::Model(entry)) => {
            let Some(dir) = registry::prepare_launch(
                entry,
                drafter.allow_catalog(entry),
                lora,
                flags.iter().any(|f| f == "--plain"),
                true,
                true,
            )?
            else {
                return Ok(());
            };
            // Serve the prepared path so --auto-pull cannot retry a declined companion.
            (dir.into_os_string(), entry.id.to_owned())
        }
        Some(Choice::Path(path)) => {
            let label =
                registry::lookup_catalog(&path).map_or_else(|| path.clone(), |e| e.id.to_owned());
            (path.into(), label)
        }
        None => return Ok(()),
    };

    // Reuse an engine already serving this model on the default port; otherwise start one.
    let wanted_port = flag_value(flags, "--port").and_then(|p| p.parse().ok());
    let running = get(wanted_port.unwrap_or(DEFAULT_PORT), "/health").filter(|h| {
        json_field(h, "model")
            .and_then(|m| m.as_str().map(str::to_owned))
            .as_deref()
            == Some(label.as_str())
    });
    let (port, _engine, log) = if running.is_some() {
        let port = wanted_port.unwrap_or(DEFAULT_PORT);
        println!(
            "\n  {} {}  {}",
            wordmark(),
            accent(&label),
            dim(&format!("already running on :{port}, reusing it"))
        );
        (port, Engine { child: None }, None)
    } else {
        let port = match wanted_port {
            Some(p) => p,
            None if port_free(DEFAULT_PORT) => DEFAULT_PORT,
            None => any_free_port()?,
        };
        let log_dir = registry::home_dir().join(".cache/m3tis/logs");
        fs::create_dir_all(&log_dir)?;
        let log = log_dir.join(format!("{}.log", label.replace('/', "_")));
        let out = File::create(&log)?;
        let mut args = vec!["serve".into(), target];
        args.extend(flags.iter().map(std::ffi::OsString::from));
        if wanted_port.is_none() {
            args.extend(["--port".into(), port.to_string().into()]);
        }
        let child = Command::new(std::env::current_exe()?)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(out.try_clone()?)
            .stderr(out)
            .spawn()?;
        let mut engine = Engine { child: Some(child) };
        wait_ready(&mut engine, &label, port, &log)?;
        (port, engine, Some(log))
    };

    let health = get(port, "/health").unwrap_or_default();
    let served = json_field(&health, "model")
        .and_then(|m| m.as_str().map(str::to_owned))
        .unwrap_or(label.clone());
    let max_ctx = json_field(&health, "max_ctx")
        .and_then(|v| v.as_f64())
        .map_or(65_536, |v| v as usize);
    let base_url = format!("http://127.0.0.1:{port}/v1");
    let (pi_opts, pi_model) = launcher_pi_setup_opts(&served, max_ctx, base_url.clone());
    pi::write_pi_models_json(&pi_opts)?;
    let ext = write_asset("metis-stats.ts", STATS_EXTENSION)?;
    let theme = write_asset("metis.json", PI_THEME)?;

    let status = Command::new("pi")
        .args([
            "--provider",
            "m3tis",
            "--model",
            &pi_model,
            "--use-theme",
            "metis",
            "-e",
        ])
        .arg(&ext)
        .arg("--theme")
        .arg(&theme)
        .env("M3TIS_URL", format!("http://127.0.0.1:{port}"))
        .env("M3TIS_MODEL", &pi_model)
        .status();

    print_summary(port, &label, running.is_some());
    if _engine.child.is_some() {
        print!("  {}", dim("stopping engine…"));
        let _ = std::io::stdout().flush();
        drop(_engine);
        println!("\r\x1b[2K  {}", dim("engine stopped"));
    }
    if let Some(log) = log {
        println!("  {}", dim(&format!("engine log: {}", log.display())));
    }
    match status {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("pi exited with {s}").into()),
        Err(e) => Err(format!("could not start pi ({e}); is it on PATH?").into()),
    }
}

/// Draws the loading screen until `/health` answers, or fails with the log tail if the engine exits.
fn wait_ready(
    engine: &mut Engine,
    label: &str,
    port: u16,
    log: &Path,
) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let width = terminal_width().saturating_sub(16).max(20);
    println!(
        "\n  {} {}  {}",
        wordmark(),
        accent(label),
        dim(&format!("127.0.0.1:{port}"))
    );
    println!();
    println!();
    let mut i = 0;
    loop {
        if let Some(status) = engine
            .child
            .as_mut()
            .and_then(|c| c.try_wait().ok().flatten())
        {
            print!("\x1b[2A\r\x1b[J");
            println!(
                "  {} engine exited ({status}) after {:.1}s\n",
                err("✗"),
                start.elapsed().as_secs_f64()
            );
            println!("{}", dim(&log_tail(log, 15)));
            engine.child = None;
            return Err(format!("the engine failed to start; full log: {}", log.display()).into());
        }
        if get(port, "/health").is_some() {
            print!("\x1b[2A\r\x1b[J");
            println!(
                "  {} ready in {:.1}s  {}",
                ok("✓"),
                start.elapsed().as_secs_f64(),
                dim("opening Pi…")
            );
            return Ok(());
        }
        let comet = style::infinity_frame(i, 8, 2);
        let line = last_log_line(log, width);
        print!(
            "\x1b[2A\r\x1b[2K  {}   loading {}\n\x1b[2K  {}   {}\n",
            comet[0],
            dim(&format!("{:.1}s", start.elapsed().as_secs_f64())),
            comet[1],
            dim(&line)
        );
        let _ = std::io::stdout().flush();
        i += 1;
        std::thread::sleep(Duration::from_millis(60));
    }
}

fn print_summary(port: u16, label: &str, reused: bool) {
    let stats = get(port, "/stats").unwrap_or_default();
    let totals = json_field(&stats, "totals");
    let num = |k: &str| {
        totals
            .as_ref()
            .and_then(|t| t.get(k))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    };
    let (replies, tokens, secs) = (num("requests"), num("gen_tokens"), num("decode_secs"));
    let avg = if secs > 0.0 {
        format!(" · avg {:.1} tok/s", tokens / secs)
    } else {
        String::new()
    };
    let tail = if reused { "engine left running" } else { "" };
    println!(
        "\n  {} {}  {} replies · {} tokens{avg}  {}",
        wordmark(),
        accent(label),
        replies as u64,
        tokens as u64,
        dim(tail)
    );
}

/// Writes a Pi asset (the stats extension or the theme) to ~/.cache/m3tis/pi and returns its path.
fn write_asset(name: &str, content: &str) -> std::io::Result<PathBuf> {
    let dir = registry::home_dir().join(".cache/m3tis/pi");
    fs::create_dir_all(&dir)?;
    let path = dir.join(name);
    if fs::read_to_string(&path).ok().as_deref() != Some(content) {
        fs::write(&path, content)?;
    }
    Ok(path)
}

fn launcher_pi_setup_opts(
    served: &str,
    max_ctx: usize,
    base_url: String,
) -> (pi::PiSetupOpts, String) {
    let cat = registry::lookup_catalog(served);
    let model_id = cat.map_or_else(|| served.to_owned(), |c| c.id.to_string());
    let opts = pi::PiSetupOpts {
        models_json_path: pi::default_pi_models_json_path(),
        base_url,
        extra_model_id: Some(model_id.clone()),
        context_window: max_ctx,
        max_tokens: cat.map_or(16_384, |_| 32_768),
    };
    (opts, model_id)
}

fn terminal_width() -> usize {
    picker::terminal_size().1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launcher_pi_setup_opts_applies_served_max_ctx_to_catalog_model() {
        let (opts, model_id) =
            launcher_pi_setup_opts("inkling-small", 512, "http://127.0.0.1:8080/v1".into());
        assert_eq!(model_id, "inkling-2-small");
        assert_eq!(opts.extra_model_id.as_deref(), Some("inkling-2-small"));
        let json = pi::build_m3tis_provider_json(&opts);
        let small = json
            .get("models")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .find(|m| m.get_str("id") == Some("inkling-2-small"))
            .unwrap();
        assert_eq!(small.get_i64("contextWindow"), Some(512));
        assert_eq!(small.get_i64("maxTokens"), Some(512));
    }
}
