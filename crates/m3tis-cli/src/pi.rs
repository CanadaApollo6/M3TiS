//! First-class Pi coding agent integration (`m3tis pi setup|launch|status`).
//!
//! Writes an idempotent `m3tis` custom provider entry into `~/.pi/agent/models.json`
//! following Pi's `models.json` schema (`openai-completions`, `thinkingFormat: "zai"`,
//! `samplingParams: { "temperature": 0 }` for full DFlash2 speculative throughput).

use crate::registry::{home_dir, lookup_catalog, CATALOG};
use m3tis_format::json::{parse_json, JsonVal};
use std::env;
use std::error::Error;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8080/v1";

pub fn default_pi_models_json_path() -> PathBuf {
    if let Ok(d) = env::var("PI_CODING_AGENT_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d).join("models.json");
        }
    }
    home_dir().join(".pi/agent/models.json")
}

pub struct PiSetupOpts {
    pub models_json_path: PathBuf,
    pub base_url: String,
    pub extra_model_id: Option<String>,
    pub context_window: usize,
    pub max_tokens: usize,
}

fn build_model_entry(
    id: &str,
    name: &str,
    context_window: usize,
    max_tokens: usize,
    supports_vision: bool,
) -> JsonVal {
    let mut inputs = vec![JsonVal::Str("text".into())];
    if supports_vision {
        inputs.push(JsonVal::Str("image".into()));
    }
    JsonVal::Obj(vec![
        ("id".into(), JsonVal::Str(id.into())),
        ("name".into(), JsonVal::Str(name.into())),
        ("reasoning".into(), JsonVal::Bool(true)),
        ("input".into(), JsonVal::Arr(inputs)),
        (
            "cost".into(),
            JsonVal::Obj(vec![
                ("input".into(), JsonVal::Num(0.0)),
                ("output".into(), JsonVal::Num(0.0)),
                ("cacheRead".into(), JsonVal::Num(0.0)),
                ("cacheWrite".into(), JsonVal::Num(0.0)),
            ]),
        ),
        ("contextWindow".into(), JsonVal::Num(context_window as f64)),
        ("maxTokens".into(), JsonVal::Num(max_tokens as f64)),
        (
            "samplingParams".into(),
            JsonVal::Obj(vec![("temperature".into(), JsonVal::Num(0.0))]),
        ),
    ])
}

/// Build the `providers.m3tis` JSON object for Pi's `models.json`.
pub fn build_m3tis_provider_json(opts: &PiSetupOpts) -> JsonVal {
    let mut models = Vec::new();
    let mut seen_extra = false;

    for entry in CATALOG {
        let active = opts.extra_model_id.as_deref() == Some(entry.id);
        seen_extra |= active;
        let (mut ctx, mut max_t) = if active {
            (opts.context_window, opts.max_tokens)
        } else {
            (opts.context_window.max(entry.default_max_ctx), opts.max_tokens.max(4096))
        };
        max_t = max_t.min(entry.max_output_tokens);
        // Pi must not plan for more context than the engine accepts; keep 3/4 of it for the prompt.
        if let Some(ceiling) = entry.max_ctx_ceiling {
            ctx = ctx.min(ceiling);
            max_t = max_t.min(ceiling / 4);
        }
        if active {
            max_t = max_t.min(ctx);
        }
        models.push(build_model_entry(
            entry.id,
            entry.display_name,
            ctx,
            max_t,
            entry.supports_vision,
        ));
    }

    if let Some(ref extra_id) = opts.extra_model_id {
        if !seen_extra && !extra_id.trim().is_empty() {
            models.push(build_model_entry(
                extra_id,
                &format!("{extra_id} (M3TiS)"),
                opts.context_window,
                opts.max_tokens.min(opts.context_window),
                false,
            ));
        }
    }

    JsonVal::Obj(vec![
        ("name".into(), JsonVal::Str("M3TiS (Local)".into())),
        ("baseUrl".into(), JsonVal::Str(opts.base_url.clone())),
        ("api".into(), JsonVal::Str("openai-completions".into())),
        ("apiKey".into(), JsonVal::Str("m3tis-local".into())),
        (
            "compat".into(),
            JsonVal::Obj(vec![
                ("supportsStore".into(), JsonVal::Bool(false)),
                ("supportsDeveloperRole".into(), JsonVal::Bool(false)),
                ("supportsReasoningEffort".into(), JsonVal::Bool(true)),
                ("supportsUsageInStreaming".into(), JsonVal::Bool(true)),
                ("maxTokensField".into(), JsonVal::Str("max_tokens".into())),
                ("thinkingFormat".into(), JsonVal::Str("zai".into())),
            ]),
        ),
        ("models".into(), JsonVal::Arr(models)),
    ])
}

/// Merge `providers.m3tis` into an existing `models.json` string (or empty/new config),
/// preserving all other providers and top-level fields untouched.
pub fn merge_pi_models_json(existing_raw: Option<&str>, opts: &PiSetupOpts) -> Result<String, Box<dyn Error>> {
    let mut root = match existing_raw {
        Some(raw) if !raw.trim().is_empty() => match parse_json(raw.as_bytes()) {
            Ok(v @ JsonVal::Obj(_)) => v,
            Ok(_) => return Err("existing models.json root is not a JSON object".into()),
            Err(e) => return Err(format!("failed to parse existing models.json: {e}").into()),
        },
        _ => JsonVal::Obj(vec![(
            "$schema".into(),
            JsonVal::Str("https://pi.dev/schemas/models.schema.json".into()),
        )]),
    };

    if root.get("$schema").is_none() {
        if let JsonVal::Obj(entries) = &mut root {
            entries.insert(
                0,
                (
                    "$schema".into(),
                    JsonVal::Str("https://pi.dev/schemas/models.schema.json".into()),
                ),
            );
        }
    }

    let provider_obj = build_m3tis_provider_json(opts);
    match root.get_mut("providers") {
        Some(provs @ JsonVal::Obj(_)) => provs.set("m3tis", provider_obj),
        _ => root.set("providers", JsonVal::Obj(vec![("m3tis".into(), provider_obj)])),
    }
    Ok(root.to_json_pretty())
}

/// Idempotently write or update `~/.pi/agent/models.json` with atomic rename and restrictive permissions.
/// Writes the `m3tis` provider into Pi's `models.json` without printing.
pub fn write_pi_models_json(opts: &PiSetupOpts) -> Result<(), Box<dyn Error>> {
    let existing = if opts.models_json_path.exists() {
        Some(fs::read_to_string(&opts.models_json_path)?)
    } else {
        None
    };
    let updated = merge_pi_models_json(existing.as_deref(), opts)?;
    write_models_json_atomic(&opts.models_json_path, &updated)
}

fn write_models_json_atomic(path: &Path, updated: &str) -> Result<(), Box<dyn Error>> {
    #[cfg(unix)]
    let target_mode: u32 = {
        use std::os::unix::fs::PermissionsExt;
        match fs::metadata(path) {
            Ok(meta) => meta.permissions().mode() & 0o600,
            Err(_) => 0o600,
        }
    };
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pid = std::process::id();
    let mut tmp = PathBuf::new();
    let mut file = None;
    for attempt in 0u32..64 {
        let cand = path.with_file_name(format!(
            ".{}.m3tis.{pid}.{attempt}.tmp",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("models.json")
        ));
        let mut open = fs::OpenOptions::new();
        open.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open.mode(target_mode);
        }
        match open.open(&cand) {
            Ok(f) => {
                tmp = cand;
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let mut f = file.ok_or("could not allocate unique temp file for pi setup")?;
    let write_res: Result<(), Box<dyn Error>> = (|| {
        f.write_all(updated.as_bytes())?;
        f.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(fs::Permissions::from_mode(target_mode))?;
        }
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

pub fn run_pi_setup(opts: &PiSetupOpts) -> Result<(), Box<dyn Error>> {
    write_pi_models_json(opts)?;
    let model_id = opts
        .extra_model_id
        .as_deref()
        .unwrap_or(CATALOG[0].id);
    println!(
        "[m3tis pi] configured provider 'm3tis' ({}) in {}",
        opts.base_url,
        opts.models_json_path.display()
    );
    println!("[m3tis pi] start M3TiS server: m3tis serve {model_id}");
    println!("[m3tis pi] launch Pi with    : pi --provider m3tis --model {model_id}");
    Ok(())
}

/// Quick HTTP `GET /health` check against an M3TiS server URL (e.g. `http://127.0.0.1:8080/v1`).
pub fn probe_server_health(base_url: &str) -> Option<String> {
    let stripped = base_url
        .trim()
        .strip_prefix("http://")
        .or_else(|| base_url.trim().strip_prefix("https://"))?;
    let host_port = stripped.split('/').next()?;
    let addr = if host_port.contains(':') {
        host_port.to_owned()
    } else {
        format!("{host_port}:80")
    };
    let sock_addr = addr.to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(800)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(800)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let (_, body) = resp.split_once("\r\n\r\n")?;
    if resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200") {
        Some(body.trim().to_owned())
    } else {
        None
    }
}

pub fn run_pi_status(models_json_path: &Path, base_url: &str) {
    println!("M3TiS Pi Integration Status:");
    let pi_ok = Command::new("pi").arg("--version").output().ok();
    match pi_ok {
        Some(o) if o.status.success() => {
            println!("  Pi CLI      : {}", String::from_utf8_lossy(&o.stdout).trim());
        }
        _ => println!("  Pi CLI      : not found on PATH"),
    }
    let configured = fs::read_to_string(models_json_path)
        .ok()
        .and_then(|s| parse_json(s.as_bytes()).ok())
        .and_then(|v| v.get("providers")?.get("m3tis").cloned())
        .is_some();
    println!(
        "  models.json : {} ({})",
        models_json_path.display(),
        if configured { "configured" } else { "missing 'm3tis' provider (run: m3tis pi setup)" }
    );
    match probe_server_health(base_url) {
        Some(body) => println!("  Server      : ONLINE at {base_url} -> {body}"),
        None => println!("  Server      : offline at {base_url} (run: m3tis serve glm-5.3-flash)"),
    }
}

fn clamp_active_limits(
    model_id: &str,
    mut ctx: usize,
    mut max_t: usize,
) -> (usize, usize) {
    if let Some(entry) = lookup_catalog(model_id) {
        max_t = max_t.min(entry.max_output_tokens);
        if let Some(ceiling) = entry.max_ctx_ceiling {
            ctx = ctx.min(ceiling);
            max_t = max_t.min(ceiling / 4);
        }
    }
    max_t = max_t.min(ctx);
    (ctx, max_t)
}

/// Ensure `models.json` has `providers.m3tis` with `model_id`, apply any explicit
/// launch overrides (`--context`, `--max-tokens`, `--url`) into the existing entry
/// without clobbering sibling models or custom provider fields, and return the
/// effective `baseUrl` configured on `providers.m3tis`.
pub fn sync_pi_launch_models_json(
    opts: &PiSetupOpts,
    model_id: &str,
    explicit_ctx: Option<usize>,
    explicit_max_tokens: Option<usize>,
    explicit_url: bool,
) -> Result<String, Box<dyn Error>> {
    if !opts.models_json_path.exists() {
        run_pi_setup(opts)?;
        return Ok(opts.base_url.clone());
    }
    let existing = fs::read_to_string(&opts.models_json_path)?;
    let mut root = match parse_json(existing.as_bytes()) {
        Ok(v @ JsonVal::Obj(_)) => v,
        _ => {
            write_pi_models_json(opts)?;
            return Ok(opts.base_url.clone());
        }
    };
    let has_m3tis_provider = matches!(
        root.get("providers").and_then(|p| p.get("m3tis")),
        Some(JsonVal::Obj(_))
    );
    if !has_m3tis_provider {
        write_pi_models_json(opts)?;
        return Ok(opts.base_url.clone());
    }
    let saved_url = root
        .get("providers")
        .and_then(|p| p.get("m3tis"))
        .and_then(|m| m.get_str("baseUrl"))
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let effective_url = if explicit_url {
        opts.base_url.clone()
    } else {
        saved_url.unwrap_or_else(|| opts.base_url.clone())
    };
    let has_model = root
        .get("providers")
        .and_then(|p| p.get("m3tis"))
        .and_then(|m| m.get("models"))
        .and_then(JsonVal::as_arr)
        .is_some_and(|arr| arr.iter().any(|m| m.get_str("id") == Some(model_id)));
    if has_model && explicit_ctx.is_none() && explicit_max_tokens.is_none() && !explicit_url {
        return Ok(effective_url);
    }
    if let JsonVal::Obj(top) = &mut root {
        if let Some((_, JsonVal::Obj(providers))) = top.iter_mut().find(|(k, _)| k == "providers") {
            if let Some((_, JsonVal::Obj(m3))) = providers.iter_mut().find(|(k, _)| k == "m3tis") {
                if explicit_url {
                    if let Some((_, v)) = m3.iter_mut().find(|(k, _)| k == "baseUrl") {
                        *v = JsonVal::Str(opts.base_url.clone());
                    } else {
                        m3.push(("baseUrl".into(), JsonVal::Str(opts.base_url.clone())));
                    }
                }
                let models = match m3.iter_mut().find(|(k, _)| k == "models") {
                    Some((_, JsonVal::Arr(arr))) => arr,
                    Some((_, other)) => {
                        *other = JsonVal::Arr(Vec::new());
                        match other {
                            JsonVal::Arr(arr) => arr,
                            _ => unreachable!(),
                        }
                    }
                    None => {
                        m3.push(("models".into(), JsonVal::Arr(Vec::new())));
                        match m3.last_mut() {
                            Some((_, JsonVal::Arr(arr))) => arr,
                            _ => unreachable!(),
                        }
                    }
                };
                if let Some(JsonVal::Obj(entry)) = models
                    .iter_mut()
                    .find(|m| m.get_str("id") == Some(model_id))
                {
                    let cur_ctx = entry
                        .iter()
                        .find(|(k, _)| k == "contextWindow")
                        .and_then(|(_, v)| v.as_f64())
                        .map_or(opts.context_window, |v| v as usize);
                    let cur_max_t = entry
                        .iter()
                        .find(|(k, _)| k == "maxTokens")
                        .and_then(|(_, v)| v.as_f64())
                        .map_or(opts.max_tokens, |v| v as usize);
                    let (ctx, max_t) = clamp_active_limits(
                        model_id,
                        explicit_ctx.unwrap_or(cur_ctx),
                        explicit_max_tokens.unwrap_or(cur_max_t),
                    );
                    if let Some((_, v)) = entry.iter_mut().find(|(k, _)| k == "contextWindow") {
                        *v = JsonVal::Num(ctx as f64);
                    } else {
                        entry.push(("contextWindow".into(), JsonVal::Num(ctx as f64)));
                    }
                    if let Some((_, v)) = entry.iter_mut().find(|(k, _)| k == "maxTokens") {
                        *v = JsonVal::Num(max_t as f64);
                    } else {
                        entry.push(("maxTokens".into(), JsonVal::Num(max_t as f64)));
                    }
                } else {
                    let cat = lookup_catalog(model_id);
                    let base_ctx = explicit_ctx
                        .unwrap_or_else(|| cat.map_or(opts.context_window, |c| c.default_max_ctx));
                    let base_max_t = explicit_max_tokens
                        .unwrap_or_else(|| cat.map_or(opts.max_tokens, |c| opts.max_tokens.min(c.max_output_tokens)));
                    let (ctx, max_t) = clamp_active_limits(model_id, base_ctx, base_max_t);
                    let display_name = cat
                        .map(|c| c.display_name.to_owned())
                        .unwrap_or_else(|| format!("{model_id} (M3TiS)"));
                    let supports_vision = cat.is_some_and(|c| c.supports_vision);
                    models.push(build_model_entry(
                        model_id,
                        &display_name,
                        ctx,
                        max_t,
                        supports_vision,
                    ));
                }
            }
        }
    }
    let merged = format!("{}\n", root.to_json_pretty());
    write_models_json_atomic(&opts.models_json_path, &merged)?;
    Ok(effective_url)
}

pub fn run_pi_launch(
    opts: &PiSetupOpts,
    model_id: &str,
    explicit_ctx: Option<usize>,
    explicit_max_tokens: Option<usize>,
    explicit_url: bool,
    extra_pi_args: &[String],
) -> Result<(), Box<dyn Error>> {
    let effective_url =
        sync_pi_launch_models_json(opts, model_id, explicit_ctx, explicit_max_tokens, explicit_url)?;
    if probe_server_health(&effective_url).is_none() {
        return Err(format!(
            "M3TiS server is not responding at {effective_url}.\nStart it in another terminal first: m3tis serve {model_id}"
        )
        .into());
    }
    let status = Command::new("pi")
        .args(["--provider", "m3tis", "--model", model_id])
        .args(extra_pi_args)
        .env("M3TIS_MODEL", model_id)
        .status()?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_model_keeps_explicit_limits_within_context() {
        for id in ["inkling-2-mini", "local-checkpoint"] {
            for (max_tokens, expected) in [(128, 128), (4096, 512)] {
                let opts = PiSetupOpts {
                    models_json_path: PathBuf::from("/tmp/models.json"),
                    base_url: DEFAULT_BASE_URL.into(),
                    extra_model_id: Some(id.into()),
                    context_window: 512,
                    max_tokens,
                };
                let provider = build_m3tis_provider_json(&opts);
                let model = provider.get("models").unwrap().as_arr().unwrap().iter()
                    .find(|model| model.get_str("id") == Some(id)).unwrap();
                assert_eq!(model.get_i64("contextWindow"), Some(512));
                assert_eq!(model.get_i64("maxTokens"), Some(expected));
            }
        }
    }

    #[test]
    fn merge_pi_models_json_preserves_existing_providers_and_is_idempotent() {
        let existing = r#"{
  "providers": {
    "other": {
      "baseUrl": "http://localhost:9999/v1",
      "api": "openai-completions",
      "models": []
    }
  }
}"#;
        let opts = PiSetupOpts {
            models_json_path: PathBuf::from("/tmp/models.json"),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: None,
            context_window: 131_072,
            max_tokens: 16_384,
        };
        let first = merge_pi_models_json(Some(existing), &opts).unwrap();
        let second = merge_pi_models_json(Some(&first), &opts).unwrap();
        assert_eq!(first, second, "merge must be idempotent");

        let parsed = parse_json(first.as_bytes()).unwrap();
        assert!(parsed.get("providers").unwrap().get("other").is_some());
        let m3 = parsed.get("providers").unwrap().get("m3tis").unwrap();
        assert_eq!(m3.get_str("baseUrl"), Some(DEFAULT_BASE_URL));
        assert_eq!(m3.get("compat").unwrap().get_str("thinkingFormat"), Some("zai"));
        let models = m3.get("models").unwrap().as_arr().unwrap();
        assert_eq!(models[0].get_str("id"), Some("glm-5.3-flash"));
        assert_eq!(
            models[0]
                .get("input")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>(),
            vec!["text"]
        );
        let qwen = models
            .iter()
            .find(|m| m.get_str("id") == Some("qwen3.8-27b"))
            .expect("qwen3.8-27b in Pi provider models");
        assert_eq!(
            qwen.get("input")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>(),
            vec!["text", "image"]
        );
        let inkling = models
            .iter()
            .find(|m| m.get_str("id") == Some("inkling-2-mini"))
            .expect("inkling-2-mini in Pi provider models");
        assert_eq!(
            inkling
                .get("input")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>(),
            vec!["text", "image"]
        );
        assert_eq!(
            models[0]
                .get("samplingParams")
                .unwrap()
                .get_f64("temperature"),
            Some(0.0)
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_pi_setup_preserves_restrictive_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("m3tis_pi_perm_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("models.json");
        fs::write(&path, r#"{"providers":{"secret":{"apiKey":"sk-test"}}}"#).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();

        let opts = PiSetupOpts {
            models_json_path: path.clone(),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: None,
            context_window: 131_072,
            max_tokens: 16_384,
        };
        run_pi_setup(&opts).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "models.json permissions broadened to {:o}", mode);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_extended_context_is_opt_in() {
        let id = "qwen4-35b-a3b";
        assert_eq!(lookup_catalog(id).unwrap().default_max_ctx, 65_536);
        for ctx in [65_536, 262_144, 262_145, 393_216, 393_217] {
            assert_eq!(clamp_active_limits(id, ctx, 32_768), (ctx.min(393_216), 16_384));
        }
        assert_eq!(clamp_active_limits("flash-next", 393_216, 32_768), (262_144, 8192));
    }

    #[test]
    fn provider_json_respects_engine_context_ceiling() {
        let opts = PiSetupOpts {
            models_json_path: PathBuf::from("/tmp/models.json"),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: None,
            context_window: 393_217,
            max_tokens: 16_384,
        };
        let json = build_m3tis_provider_json(&opts).to_json_pretty();
        let flash = &json[json.find("\"qwen3.8-flash-next\"").unwrap()..];
        let flash = &flash[..flash.find("samplingParams").unwrap()];
        let field = |name: &str| {
            let at = flash.find(name).unwrap() + name.len();
            let digits: String = flash[at..]
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse::<usize>().unwrap()
        };
        assert_eq!(field("\"contextWindow\""), 262_144);
        assert_eq!(field("\"maxTokens\""), 8_192);
        assert!(json.contains("393217"), "uncapped models keep the configured window");
        let provider = build_m3tis_provider_json(&opts);
        let qwen4 = provider.get("models").unwrap().as_arr().unwrap().iter()
            .find(|m| m.get_str("id") == Some("qwen4-35b-a3b")).unwrap();
        assert_eq!(qwen4.get_i64("contextWindow"), Some(393_216));

        let launch_opts = PiSetupOpts {
            models_json_path: PathBuf::from("/tmp/models.json"),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: None,
            context_window: 32_768,
            max_tokens: 32_768,
        };
        let launch_parsed =
            parse_json(build_m3tis_provider_json(&launch_opts).to_json_pretty().as_bytes()).unwrap();
        let models = launch_parsed.get("models").unwrap().as_arr().unwrap();
        let max_for = |id: &str| {
            models
                .iter()
                .find(|m| m.get_str("id") == Some(id))
                .and_then(|m| m.get_f64("maxTokens"))
                .map(|v| v as usize)
        };
        assert_eq!(max_for("qwen3.8-flash-next"), Some(8_192));
        assert_eq!(max_for("qwen3.8-flash-next-uncensored"), Some(8_192));
        assert_eq!(max_for("qwen3.8-27b"), Some(32_768));
        assert_eq!(max_for("glm-5.3-flash"), Some(16_384));
    }

    #[test]
    fn sync_pi_launch_merges_explicit_overrides_into_existing_config() {
        let dir = std::env::temp_dir().join(format!("m3tis_pi_launch_override_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("models.json");

        let initial = PiSetupOpts {
            models_json_path: path.clone(),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: Some("inkling-2-mini".into()),
            context_window: 8_192,
            max_tokens: 2_048,
        };
        write_pi_models_json(&initial).unwrap();

        let launch_opts = PiSetupOpts {
            models_json_path: path.clone(),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: Some("inkling-2-mini".into()),
            context_window: 512,
            max_tokens: 128,
        };
        sync_pi_launch_models_json(&launch_opts, "inkling-2-mini", Some(512), Some(128), false).unwrap();

        let parsed = parse_json(&fs::read(&path).unwrap()).unwrap();
        let models = parsed
            .get("providers")
            .unwrap()
            .get("m3tis")
            .unwrap()
            .get("models")
            .unwrap()
            .as_arr()
            .unwrap();
        let small = models
            .iter()
            .find(|m| m.get_str("id") == Some("inkling-2-mini"))
            .unwrap();
        assert_eq!(small.get_i64("contextWindow"), Some(512));
        assert_eq!(small.get_i64("maxTokens"), Some(128));

        // Lowering context alone must also clamp existing maxTokens to the new context.
        sync_pi_launch_models_json(&launch_opts, "inkling-2-mini", Some(64), None, false).unwrap();
        let parsed2 = parse_json(&fs::read(&path).unwrap()).unwrap();
        let small2 = parsed2
            .get("providers")
            .unwrap()
            .get("m3tis")
            .unwrap()
            .get("models")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .find(|m| m.get_str("id") == Some("inkling-2-mini"))
            .unwrap();
        assert_eq!(small2.get_i64("contextWindow"), Some(64));
        assert_eq!(small2.get_i64("maxTokens"), Some(64));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_pi_launch_appends_missing_model_without_clobbering_siblings_or_headers() {
        let dir = std::env::temp_dir().join(format!("m3tis_pi_launch_append_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("models.json");
        fs::write(
            &path,
            r#"{
  "providers": {
    "m3tis": {
      "name": "M3TiS Custom",
      "baseUrl": "http://127.0.0.1:9191/v1",
      "headers": { "X-Custom": "keep-me" },
      "models": [
        { "id": "lab-model", "name": "Lab", "contextWindow": 4096, "maxTokens": 1024 }
      ]
    }
  }
}"#,
        )
        .unwrap();

        let launch_opts = PiSetupOpts {
            models_json_path: path.clone(),
            base_url: DEFAULT_BASE_URL.into(),
            extra_model_id: Some("inkling-2-mini".into()),
            context_window: 512,
            max_tokens: 128,
        };
        let effective_url = sync_pi_launch_models_json(
            &launch_opts,
            "inkling-2-mini",
            Some(512),
            Some(128),
            false,
        )
        .unwrap();
        assert_eq!(effective_url, "http://127.0.0.1:9191/v1");

        let parsed = parse_json(&fs::read(&path).unwrap()).unwrap();
        let m3 = parsed.get("providers").unwrap().get("m3tis").unwrap();
        assert_eq!(m3.get_str("baseUrl"), Some("http://127.0.0.1:9191/v1"));
        assert_eq!(
            m3.get("headers").unwrap().get_str("X-Custom"),
            Some("keep-me")
        );
        let models = m3.get("models").unwrap().as_arr().unwrap();
        assert!(models.iter().any(|m| m.get_str("id") == Some("lab-model")));
        let small = models
            .iter()
            .find(|m| m.get_str("id") == Some("inkling-2-mini"))
            .unwrap();
        assert_eq!(small.get_i64("contextWindow"), Some(512));
        assert_eq!(small.get_i64("maxTokens"), Some(128));
        let _ = fs::remove_dir_all(&dir);
    }
}
