//! Shared `m3tis serve` lifecycle manager.
//!
//! Owns single-GPU safety across multiple T3 Code threads:
//! - Rejects non-`http://` engine URLs before connecting (never downgrades HTTPS to plaintext).
//! - Attaches to an already-running compatible `m3tis serve` under a cross-process shared
//!   usage lease (`acp-use-<port>.lock`) so a sibling session's model switch cannot kill
//!   active inference mid-stream.
//! - Serializes spawn/swap with a cancellable advisory `flock` (`acp-daemon-<port>.lock`).
//! - Validates replacement model prerequisites BEFORE stopping a healthy running daemon.
//! - Establishes managed PID ownership with `pidfd_open` + `/proc/<pid>/stat` start time +
//!   `/proc/<pid>/exe` + cmdline verification, and signals via `pidfd_send_signal`.

use crate::{CatalogModelInfo, PreflightTargetFn};
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fd::OwnedFd;
use rustix::fs::{CWD, FlockOperation, Mode, OFlags, fcntl_getfl, fcntl_setfl, flock, openat};
use rustix::net::{
    AddressFamily, SocketAddrV4, SocketAddrV6, SocketFlags, SocketType, connect, socket_with,
    sockopt,
};
use rustix::process::{Pid, PidfdFlags, Signal, pidfd_open, pidfd_send_signal};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File, Permissions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, mpsc};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Parsed `/health` payload from `m3tis serve`.
#[derive(Debug, Clone)]
pub struct HealthInfo {
    pub model: String,
    pub arch: String,
    pub pure_attention: bool,
    pub drafter: Option<String>,
    pub vision: bool,
    pub max_ctx: usize,
}

/// Desired engine target for a session turn.
#[derive(Debug, Clone)]
pub struct EngineSelection {
    pub model_id: String,
    /// `"auto"` or explicit preset (`exact|balanced|turbo|ludicrous|warp`).
    pub preset: String,
    /// `"auto"` or `"off"` or an explicit path string.
    pub ark_gdn: String,
}

/// Shared cross-process usage lease held while inference uses the daemon on `port`.
/// Dropping this releases `LOCK_SH`, allowing sibling sessions to swap/stop the daemon.
#[derive(Debug)]
pub struct EngineLease {
    _file: File,
}

#[derive(Debug)]
pub struct ReadyEngine {
    pub base_url: String,
    pub health: HealthInfo,
    pub attached_existing: bool,
    pub _lease: EngineLease,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManagedDaemonRecord {
    pid: u32,
    start_time_ticks: u64,
    exe_path: String,
    host: String,
    port: u16,
    model_id: String,
    preset: String,
    ark_gdn: Option<String>,
    #[serde(default)]
    extra_serve_args: Vec<String>,
    log_path: String,
    started_at: u64,
}

pub struct EngineManager {
    base_url: String,
    host: String,
    port: u16,
    m3tis_bin: PathBuf,
    catalog: Vec<CatalogModelInfo>,
    preflight_target: Option<PreflightTargetFn>,
    ark_gdn_override: Option<PathBuf>,
    extra_serve_args: Vec<String>,
    no_spawn: bool,
    stop_on_exit: bool,
    state_dir: PathBuf,
    owned_child: Mutex<Option<Child>>,
}

impl EngineManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        server_url: String,
        m3tis_bin: PathBuf,
        catalog: Vec<CatalogModelInfo>,
        preflight_target: Option<PreflightTargetFn>,
        ark_gdn_override: Option<PathBuf>,
        extra_serve_args: Vec<String>,
        no_spawn: bool,
        stop_on_exit: bool,
        state_dir: PathBuf,
    ) -> Result<Self, String> {
        let (normalized, host, port) = parse_http_base_url(&server_url)?;
        Ok(Self {
            base_url: normalized,
            host,
            port,
            m3tis_bin,
            catalog,
            preflight_target,
            ark_gdn_override,
            extra_serve_args,
            no_spawn,
            stop_on_exit,
            state_dir,
            owned_child: Mutex::new(None),
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn probe_health(&self) -> Option<HealthInfo> {
        probe_health_url(&self.host, self.port)
    }

    pub fn probe_stats(&self) -> Option<Value> {
        let body = http_get_text(&self.host, self.port, "/stats", 500, 1500)?;
        serde_json::from_str(&body).ok()
    }

    /// Ensure `m3tis serve` is reachable and serving `sel`, returning an `EngineLease` that
    /// protects this turn's inference from being stopped mid-flight by a sibling model switch.
    pub fn ensure_ready(
        &self,
        sel: &EngineSelection,
        cancel: Option<&AtomicBool>,
        status_cb: &dyn Fn(&str),
    ) -> Result<ReadyEngine, String> {
        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }

        // Fast path: acquire shared usage lease first, then probe health so a concurrent swap
        // cannot tear down the daemon between probe and lease acquisition.
        {
            let lease_file = self.acquire_shared_use_lease(cancel)?;
            if let Some(health) = self.probe_health() {
                if self.is_compatible(&health, sel, self.read_record().as_ref()) {
                    return Ok(ReadyEngine {
                        base_url: self.base_url.clone(),
                        health,
                        attached_existing: true,
                        _lease: EngineLease { _file: lease_file },
                    });
                }
                if self.no_spawn {
                    if !self.extra_serve_args.is_empty() {
                        return Err(format!(
                            "m3tis serve at {} (serving '{}') could not be verified to match requested serve args {:?} (and --no-spawn is set).",
                            self.base_url, health.model, self.extra_serve_args
                        ));
                    }
                    return Err(format!(
                        "m3tis serve at {} is serving '{}', not requested '{}' (and --no-spawn is set).",
                        self.base_url, health.model, sel.model_id
                    ));
                }
            } else if self.no_spawn {
                return Err(format!(
                    "m3tis serve is not reachable at {} (and --no-spawn is set). Start `m3tis serve` first.",
                    self.base_url
                ));
            }
            // Drop shared lease BEFORE acquiring the exclusive lifecycle lock (strict lock order).
        }

        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }

        // Acquire cross-process lifecycle lock (cancellable) so concurrent threads serialize spawn/swap.
        let _lifecycle_lock = self.lock_lifecycle_cancellable(cancel)?;
        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }

        // Re-check health after acquiring the lifecycle lock (another thread may have just started it).
        let existing_record = self.read_record();
        if let Some(health) = self.probe_health() {
            if self.is_compatible(&health, sel, existing_record.as_ref()) {
                let lease_file = self.acquire_shared_use_lease(cancel)?;
                return Ok(ReadyEngine {
                    base_url: self.base_url.clone(),
                    health,
                    attached_existing: true,
                    _lease: EngineLease { _file: lease_file },
                });
            }
        }

        // Validate replacement prerequisites BEFORE stopping any healthy running daemon (S7).
        let (target_arg, effective_preset, effective_ark_gdn, serve_args) =
            self.resolve_spawn_spec(sel)?;
        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }

        // Acquire exclusive usage lock before stopping/swapping so active sibling inference is NEVER killed (S5).
        let exclusive_use_lock = self.try_acquire_exclusive_use_lease(cancel)?;
        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }

        // If a server is currently occupying this port, stop it ONLY after proving managed ownership (S6).
        if let Some(health) = self.probe_health() {
            let rec = existing_record
                .as_ref()
                .filter(|r| r.port == self.port && r.host.eq_ignore_ascii_case(&self.host))
                .ok_or_else(|| {
                    format!(
                        "An external m3tis serve is already running on {}:{} (serving '{}'). Stop it first or pick '{}' to attach without restarting.",
                        self.host, self.port, health.model, health.model
                    )
                })?;

            let pidfd = open_verified_daemon_pidfd(rec, self.port).ok_or_else(|| {
                format!(
                    "An external server is already running on {}:{} (serving '{}'; managed daemon record did not match). Stop it or switch to '{}'.",
                    self.host, self.port, health.model, health.model
                )
            })?;

            status_cb(&format!(
                "Stopping previous managed m3tis serve ({}, pid {}) before loading {}...",
                rec.model_id, rec.pid, sel.model_id
            ));

            let mut owned = self.owned_child.lock().ok().and_then(|mut g| g.take());
            if let Some(ref mut c) = owned {
                if c.id() == rec.pid {
                    stop_child_with_pidfd(c, &pidfd, Duration::from_secs(15));
                } else {
                    stop_verified_pidfd(&pidfd, rec.pid, rec.start_time_ticks, Duration::from_secs(15));
                    let _ = c.try_wait();
                }
            } else {
                stop_verified_pidfd(&pidfd, rec.pid, rec.start_time_ticks, Duration::from_secs(15));
            }
            self.clear_record();

            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && self.probe_health().is_some() {
                if is_cancelled(cancel) {
                    return Err("cancelled".to_owned());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }

        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }

        let log_dir = self.state_dir.join("logs");
        ensure_writable_dir(&log_dir)?;
        let log_path = log_dir.join(format!("acp-serve-{}.log", self.port));
        let _ = fs::remove_file(&log_path);
        let log_file = File::create(&log_path)
            .map_err(|e| format!("create serve log {}: {e}", log_path.display()))?;
        let _ = fs::set_permissions(&log_path, Permissions::from_mode(0o600));
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("clone serve log fd: {e}"))?;

        let _ = target_arg;
        let mut cmd = Command::new(&self.m3tis_bin);
        cmd.arg("serve");
        for arg in &serve_args {
            cmd.arg(arg);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .process_group(0);

        status_cb(&format!(
            "Starting m3tis serve for '{}' on {}:{} (preset={}, ark_gdn={})...",
            sel.model_id,
            self.host,
            self.port,
            effective_preset.as_deref().unwrap_or("default"),
            effective_ark_gdn
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "off".to_owned()),
        ));

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", self.m3tis_bin.display()))?;
        let pid = child.id();
        let start_time_ticks = read_proc_start_time(pid).unwrap_or(0);
        let exe_path = read_proc_exe(pid)
            .unwrap_or_else(|| self.m3tis_bin.display().to_string());

        let rec = ManagedDaemonRecord {
            pid,
            start_time_ticks,
            exe_path,
            host: self.host.clone(),
            port: self.port,
            model_id: sel.model_id.clone(),
            preset: effective_preset.clone().unwrap_or_else(|| "auto".to_owned()),
            ark_gdn: effective_ark_gdn.as_ref().map(|p| p.display().to_string()),
            extra_serve_args: self.extra_serve_args.clone(),
            log_path: log_path.display().to_string(),
            started_at: unix_now(),
        };
        self.write_record(&rec);

        // Wait for `/health` readiness while reporting progress and checking cancellation / early exit.
        let mut last_line = String::new();
        let mut last_emit = Instant::now();
        let wait_deadline = Instant::now() + Duration::from_secs(300);
        loop {
            if is_cancelled(cancel) {
                stop_child_gracefully(&mut child, Duration::from_secs(5));
                self.clear_record();
                return Err("cancelled while starting m3tis serve".to_owned());
            }
            if let Ok(Some(status)) = child.try_wait() {
                self.clear_record();
                let tail = read_log_tail(&log_path, 25);
                return Err(format!(
                    "m3tis serve exited early ({status}). Log ({}):\n{tail}",
                    log_path.display()
                ));
            }
            if let Some(health) = self.probe_health() {
                // Re-read exe_path/start_time now that exec() is guaranteed finished (important for scripts).
                if let (Some(st), Some(exe)) = (read_proc_start_time(pid), read_proc_exe(pid)) {
                    let mut final_rec = rec.clone();
                    final_rec.start_time_ticks = st;
                    final_rec.exe_path = exe;
                    self.write_record(&final_rec);
                }
                if self.stop_on_exit {
                    if let Ok(mut guard) = self.owned_child.lock() {
                        *guard = Some(child);
                    }
                } else {
                    let _ = std::thread::Builder::new()
                        .name("m3tis-serve-reaper".to_owned())
                        .spawn(move || {
                            let _ = child.wait();
                        });
                }
                status_cb(&format!(
                    "m3tis serve ready: {} ({}, max_ctx={}, vision={}).",
                    health.model, health.arch, health.max_ctx, health.vision
                ));
                // Downgrade exclusive use lock to shared lease cleanly before releasing lifecycle lock.
                flock(&exclusive_use_lock, FlockOperation::LockShared)
                    .map_err(|e| format!("downgrade use lease to shared: {e}"))?;
                return Ok(ReadyEngine {
                    base_url: self.base_url.clone(),
                    health,
                    attached_existing: false,
                    _lease: EngineLease {
                        _file: exclusive_use_lock,
                    },
                });
            }
            if Instant::now() >= wait_deadline {
                stop_child_gracefully(&mut child, Duration::from_secs(5));
                self.clear_record();
                let tail = read_log_tail(&log_path, 25);
                return Err(format!(
                    "timed out waiting for m3tis serve on {}:{}. Log:\n{tail}",
                    self.host, self.port
                ));
            }
            if last_emit.elapsed() >= Duration::from_secs(2) {
                let line = read_last_log_line(&log_path);
                if !line.is_empty() && line != last_line {
                    status_cb(&format!("[m3tis serve] {line}"));
                    last_line = line;
                }
                last_emit = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn is_compatible(
        &self,
        health: &HealthInfo,
        sel: &EngineSelection,
        record: Option<&ManagedDaemonRecord>,
    ) -> bool {
        let verified_rec = record.filter(|r| {
            r.port == self.port
                && r.host.eq_ignore_ascii_case(&self.host)
                && open_verified_daemon_pidfd(r, self.port).is_some()
        });
        if !self.extra_serve_args.is_empty() {
            match verified_rec {
                Some(rec) if rec.extra_serve_args == self.extra_serve_args => {}
                _ => return false,
            }
        } else if let Some(rec) = verified_rec {
            if !rec.extra_serve_args.is_empty() {
                return false;
            }
        }
        if sel.model_id == "attached" {
            return true;
        }
        let model_matches = health.model.eq_ignore_ascii_case(&sel.model_id)
            || self.catalog.iter().any(|c| {
                c.id.eq_ignore_ascii_case(&sel.model_id)
                    && (health.model.eq_ignore_ascii_case(&c.id)
                        || c.local_dir
                            .as_ref()
                            .and_then(|d| d.file_name())
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| health.model.eq_ignore_ascii_case(n)))
            });
        if !model_matches {
            return false;
        }
        if let Some(rec) = verified_rec {
            if sel.preset != "auto" && !rec.preset.eq_ignore_ascii_case(&sel.preset) {
                return false;
            }
            let want_ark = self.resolve_ark_gdn_for(sel);
            let want_ark_str = want_ark.as_ref().map(|p| p.display().to_string());
            if sel.ark_gdn.eq_ignore_ascii_case("off") && rec.ark_gdn.is_some() {
                return false;
            }
            if want_ark_str != rec.ark_gdn && !sel.ark_gdn.eq_ignore_ascii_case("auto") {
                return false;
            }
        }
        true
    }

    fn resolve_ark_gdn_for(&self, sel: &EngineSelection) -> Option<PathBuf> {
        if sel.ark_gdn.eq_ignore_ascii_case("off") {
            return None;
        }
        if !sel.ark_gdn.eq_ignore_ascii_case("auto") && !sel.ark_gdn.trim().is_empty() {
            return Some(PathBuf::from(sel.ark_gdn.trim()));
        }
        if let Some(ref p) = self.ark_gdn_override {
            return Some(p.clone());
        }
        self.catalog
            .iter()
            .find(|c| c.id.eq_ignore_ascii_case(&sel.model_id))
            .and_then(|c| c.ark_gdn_dir.clone())
    }

    fn build_serve_args(
        &self,
        target_arg: &str,
        sel: &EngineSelection,
        effective_preset: Option<&str>,
        effective_ark_gdn: Option<&Path>,
    ) -> Vec<String> {
        let mut args = vec![
            target_arg.to_owned(),
            "--host".to_owned(),
            self.host.clone(),
            "--port".to_owned(),
            self.port.to_string(),
            "--model-name".to_owned(),
            sel.model_id.clone(),
        ];
        if let Some(preset) = effective_preset {
            args.push("--preset".to_owned());
            args.push(preset.to_owned());
        }
        if let Some(ark_dir) = effective_ark_gdn {
            args.push("--ark-gdn".to_owned());
            args.push(ark_dir.display().to_string());
        }
        args.extend(self.extra_serve_args.iter().cloned());
        args
    }

    fn resolve_spawn_spec(
        &self,
        sel: &EngineSelection,
    ) -> Result<(String, Option<String>, Option<PathBuf>, Vec<String>), String> {
        if sel.model_id == "attached" {
            return Err(format!(
                "Cannot reuse attached server at {} with unverified serve args {:?}. Pass an explicit --model or restart the server with matching flags.",
                self.base_url, self.extra_serve_args
            ));
        }
        let ark = self.resolve_ark_gdn_for(sel);
        if let Some(ref d) = ark {
            if !is_valid_ark_gdn_dir(d) {
                return Err(format!(
                    "Ark-GDN adapter directory '{}' must contain both adapter_config.json and ark_gdn_adapter.safetensors.",
                    d.display()
                ));
            }
        }
        if let Some(cat) = self
            .catalog
            .iter()
            .find(|c| c.id.eq_ignore_ascii_case(&sel.model_id))
        {
            let Some(ref dir) = cat.local_dir else {
                return Err(format!(
                    "Model '{}' is not downloaded locally yet. Run `m3tis pull {}` in a terminal first.",
                    cat.id, cat.id
                ));
            };
            validate_checkpoint_dir(dir)?;
            let preset = if sel.preset != "auto" {
                Some(sel.preset.clone())
            } else {
                Some(cat.default_preset.clone())
            };
            let target_arg = dir.display().to_string();
            let serve_args =
                self.build_serve_args(&target_arg, sel, preset.as_deref(), ark.as_deref());
            if let Some(ref preflight) = self.preflight_target {
                preflight(dir, &serve_args)?;
            }
            return Ok((target_arg, preset, ark, serve_args));
        }

        let p = Path::new(&sel.model_id);
        if p.exists() {
            validate_checkpoint_dir(p)?;
            let preset = (sel.preset != "auto").then(|| sel.preset.clone());
            let serve_args =
                self.build_serve_args(&sel.model_id, sel, preset.as_deref(), ark.as_deref());
            if let Some(ref preflight) = self.preflight_target {
                preflight(p, &serve_args)?;
            }
            return Ok((sel.model_id.clone(), preset, ark, serve_args));
        }

        Err(format!(
            "Unknown or unavailable model '{}'. Pick one of the [on disk] models or run `m3tis pull <model>`.",
            sel.model_id
        ))
    }

    fn lifecycle_lock_path(&self) -> PathBuf {
        self.state_dir.join(format!("acp-daemon-{}.lock", self.port))
    }

    fn use_lock_path(&self) -> PathBuf {
        self.state_dir.join(format!("acp-use-{}.lock", self.port))
    }

    fn lock_lifecycle_cancellable(&self, cancel: Option<&AtomicBool>) -> Result<File, String> {
        lock_file_cancellable(&self.state_dir, &self.lifecycle_lock_path(), true, cancel, None)
    }

    fn acquire_shared_use_lease(&self, cancel: Option<&AtomicBool>) -> Result<File, String> {
        lock_file_cancellable(&self.state_dir, &self.use_lock_path(), false, cancel, None)
    }

    fn try_acquire_exclusive_use_lease(&self, cancel: Option<&AtomicBool>) -> Result<File, String> {
        lock_file_cancellable(
            &self.state_dir,
            &self.use_lock_path(),
            true,
            cancel,
            Some(Duration::from_millis(250)),
        )
        .map_err(|_| {
            format!(
                "Cannot switch or stop m3tis serve on port {}: another active session is currently running inference. Wait for it to finish and retry.",
                self.port
            )
        })
    }

    fn record_path(&self) -> PathBuf {
        self.state_dir.join(format!("acp-daemon-{}.json", self.port))
    }

    fn read_record(&self) -> Option<ManagedDaemonRecord> {
        let text = fs::read_to_string(self.record_path()).ok()?;
        serde_json::from_str(&text).ok()
    }

    fn write_record(&self, rec: &ManagedDaemonRecord) {
        let _ = ensure_writable_dir(&self.state_dir);
        if let Ok(json) = serde_json::to_string_pretty(rec) {
            let path = self.record_path();
            let _ = fs::remove_file(&path);
            if fs::write(&path, json).is_ok() {
                let _ = fs::set_permissions(&path, Permissions::from_mode(0o600));
            }
        }
    }

    fn clear_record(&self) {
        let _ = fs::remove_file(self.record_path());
    }
}

impl Drop for EngineManager {
    fn drop(&mut self) {
        if !self.stop_on_exit {
            return;
        }
        let child_opt = self.owned_child.lock().ok().and_then(|mut g| g.take());
        let Some(mut child) = child_opt else {
            return;
        };
        let pid = child.id();
        // Acquire both lifecycle and exclusive usage locks before stopping on Drop so a sibling
        // session actively leasing this daemon is never interrupted (S5).
        let lifecycle = lock_file_cancellable(
            &self.state_dir,
            &self.lifecycle_lock_path(),
            true,
            None,
            Some(Duration::from_millis(250)),
        );
        let use_ex = lifecycle.as_ref().ok().and_then(|_| {
            lock_file_cancellable(
                &self.state_dir,
                &self.use_lock_path(),
                true,
                None,
                Some(Duration::from_millis(250)),
            )
            .ok()
        });
        if use_ex.is_none() {
            // A sibling session is actively using this daemon; preserve the daemon and its record.
            let _ = std::thread::Builder::new()
                .name("m3tis-serve-reaper".to_owned())
                .spawn(move || {
                    let _ = child.wait();
                });
            return;
        }
        stop_child_gracefully(&mut child, Duration::from_secs(15));
        if let Some(rec) = self.read_record() {
            if rec.pid == pid {
                self.clear_record();
            }
        }
    }
}

/// Check whether `dir` contains the two files required by `m3tis_format::ark_gdn::ArkGdnAdapter::open` (R2-4).
pub fn is_valid_ark_gdn_dir(dir: &Path) -> bool {
    dir.join("adapter_config.json").is_file() && dir.join("ark_gdn_adapter.safetensors").is_file()
}

/// Validate that a checkpoint path is a directory containing `config.json` and at least one
/// `.safetensors` or `.m3tis` weight file before stopping a healthy running daemon (S7).
pub fn validate_checkpoint_dir(dir: &Path) -> Result<(), String> {
    if !dir.is_dir() {
        return Err(format!(
            "Checkpoint path '{}' is not a directory.",
            dir.display()
        ));
    }
    if !dir.join("config.json").is_file() {
        return Err(format!(
            "Checkpoint directory '{}' is missing config.json.",
            dir.display()
        ));
    }
    let has_weights = fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            let p = entry.path();
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("safetensors" | "m3tis")
            ) && p.is_file()
        })
    });
    if !has_weights {
        return Err(format!(
            "Checkpoint directory '{}' contains no .safetensors or .m3tis weight files.",
            dir.display()
        ));
    }
    Ok(())
}

/// Stop a managed `m3tis serve` daemon previously started by `m3tis acp` on `port`.
/// Refuses to stop if another active session holds an inference lease or ownership fails.
pub fn stop_managed_daemon(state_dir: &Path, port: u16) -> Result<bool, String> {
    let lock_path = state_dir.join(format!("acp-daemon-{port}.lock"));
    let use_path = state_dir.join(format!("acp-use-{port}.lock"));
    let rec_path = state_dir.join(format!("acp-daemon-{port}.json"));
    if !rec_path.exists() {
        return Ok(false);
    }
    let _lifecycle = lock_file_cancellable(state_dir, &lock_path, true, None, Some(Duration::from_secs(5)))?;
    let Ok(text) = fs::read_to_string(&rec_path) else {
        return Ok(false);
    };
    let rec: ManagedDaemonRecord =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", rec_path.display()))?;
    let Some(pidfd) = open_verified_daemon_pidfd(&rec, port) else {
        let _ = fs::remove_file(&rec_path);
        return Ok(false);
    };
    let _use_ex = lock_file_cancellable(state_dir, &use_path, true, None, Some(Duration::from_millis(250)))
        .map_err(|_| {
            format!(
                "Cannot stop m3tis serve on port {port}: another active session is currently running inference."
            )
        })?;
    stop_verified_pidfd(&pidfd, rec.pid, rec.start_time_ticks, Duration::from_secs(15));
    let _ = fs::remove_file(&rec_path);
    Ok(true)
}

/// Parse and validate an `http://` M3TiS engine base URL.
/// Rejects `https://` and any other non-HTTP scheme to prevent silent plaintext downgrade.
pub fn parse_http_base_url(raw: &str) -> Result<(String, String, u16), String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("empty server URL".to_owned());
    }
    let without_scheme = if let Some(pos) = trimmed.find("://") {
        let scheme = &trimmed[..pos];
        if !scheme.eq_ignore_ascii_case("http") {
            return Err(format!(
                "unsupported URL scheme '{scheme}://' in '{raw}': only local http:// M3TiS endpoints are supported"
            ));
        }
        &trimmed[pos + 3..]
    } else {
        trimmed
    };

    let without_v1 = without_scheme
        .strip_suffix("/v1")
        .unwrap_or(without_scheme)
        .trim_end_matches('/');
    if without_v1.contains('/') || without_v1.contains('?') || without_v1.contains('#') || without_v1.contains('@') {
        return Err(format!(
            "invalid server URL '{raw}': expected http://host:port (with optional /v1 suffix)"
        ));
    }

    let (host, port) = if let Some(rest) = without_v1.strip_prefix('[') {
        let (h, tail) = rest
            .split_once(']')
            .ok_or_else(|| format!("invalid IPv6 host in URL '{raw}'"))?;
        let p = if let Some(ps) = tail.strip_prefix(':') {
            ps.parse::<u16>()
                .map_err(|_| format!("invalid port in URL '{raw}'"))?
        } else if tail.is_empty() {
            80
        } else {
            return Err(format!("invalid host:port in URL '{raw}'"));
        };
        (h.to_owned(), p)
    } else if let Some((h, ps)) = without_v1.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL '{raw}'"))?;
        (h.to_owned(), p)
    } else {
        (without_v1.to_owned(), 80)
    };

    if host.is_empty() || port == 0 {
        return Err(format!("invalid host or port in URL '{raw}'"));
    }
    let norm = if host.contains(':') {
        format!("http://[{host}]:{port}")
    } else {
        format!("http://{host}:{port}")
    };
    Ok((norm, host, port))
}

pub fn probe_health_url(host: &str, port: u16) -> Option<HealthInfo> {
    let body = http_get_text(host, port, "/health", 400, 1500)?;
    let v: Value = serde_json::from_str(&body).ok()?;
    let model = v.get("model").and_then(Value::as_str)?.to_owned();
    let arch = v
        .get("arch")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let pure_attention = v
        .get("pure_attention")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let drafter = v
        .get("drafter")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && *s != "none")
        .map(str::to_owned);
    let vision = v.get("vision").and_then(Value::as_bool).unwrap_or(false);
    let max_ctx = v
        .get("max_ctx")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(65_536);
    Some(HealthInfo {
        model,
        arch,
        pure_attention,
        drafter,
        vision,
        max_ctx,
    })
}

fn ensure_writable_dir(dir: &Path) -> Result<(), String> {
    if dir.is_dir() {
        return Ok(());
    }
    let mut cur = PathBuf::new();
    for comp in dir.components() {
        cur.push(comp);
        if cur.as_os_str().is_empty() || cur == Path::new("/") {
            continue;
        }
        if !cur.exists() {
            match rustix::fs::mkdir(&cur, Mode::from_raw_mode(0o700)) {
                Ok(()) => {
                    // Explicit chmod after mkdir so restrictive umasks (e.g. 0277) still grant
                    // owner rwx on newly created state/cache/log directories (S7).
                    fs::set_permissions(&cur, Permissions::from_mode(0o700))
                        .map_err(|e| format!("chmod 0700 {}: {e}", cur.display()))?;
                }
                Err(e) if e == rustix::io::Errno::EXIST => {}
                Err(e) => return Err(format!("create state dir {}: {e}", cur.display())),
            }
        }
    }
    Ok(())
}

fn lock_file_cancellable(
    state_dir: &Path,
    lock_path: &Path,
    exclusive: bool,
    cancel: Option<&AtomicBool>,
    timeout: Option<Duration>,
) -> Result<File, String> {
    ensure_writable_dir(state_dir)?;
    let fd = openat(
        CWD,
        lock_path,
        OFlags::RDONLY | OFlags::CREATE | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    )
    .map_err(|e| format!("open lock {}: {e}", lock_path.display()))?;
    let f = File::from(fd);
    let op = if exclusive {
        FlockOperation::NonBlockingLockExclusive
    } else {
        FlockOperation::NonBlockingLockShared
    };
    let deadline = timeout.map(|d| Instant::now() + d);
    loop {
        if is_cancelled(cancel) {
            return Err("cancelled while waiting for daemon lock".to_owned());
        }
        match flock(&f, op) {
            Ok(()) => return Ok(f),
            Err(e) if e == rustix::io::Errno::WOULDBLOCK || e == rustix::io::Errno::INTR => {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(format!("lock busy: {}", lock_path.display()));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("flock {}: {e}", lock_path.display())),
        }
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

/// Resolve `host:port` to socket addresses with cancellation and deadline enforcement (S13).
/// Parses IP literals directly without spawning a thread; runs hostname lookup off-thread so
/// cancellation returns within <=20ms even if DNS stalls.
pub fn resolve_addrs_cancellable(
    host: &str,
    port: u16,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<SocketAddr>, String> {
    if is_cancelled(cancel) {
        return Err("cancelled".to_owned());
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(ip, port)]);
    }
    let host_owned = host.to_owned();
    let (tx, rx) = mpsc::sync_channel::<Result<Vec<SocketAddr>, String>>(1);
    let _ = std::thread::Builder::new()
        .name("m3tis-dns-resolve".to_owned())
        .spawn(move || {
            let res = (host_owned.as_str(), port)
                .to_socket_addrs()
                .map(|it| it.collect::<Vec<_>>())
                .map_err(|e| format!("resolve {host_owned}:{port}: {e}"));
            let _ = tx.send(res);
        });
    loop {
        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(format!("DNS resolve timed out for {host}:{port}"));
        };
        match rx.recv_timeout(rem.min(Duration::from_millis(10))) {
            Ok(Ok(addrs)) => {
                if is_cancelled(cancel) {
                    return Err("cancelled".to_owned());
                }
                if addrs.is_empty() {
                    return Err(format!("no resolved addresses for {host}:{port}"));
                }
                return Ok(addrs);
            }
            Ok(Err(e)) => return Err(e),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(format!("DNS resolver failed for {host}:{port}"));
            }
        }
    }
}

/// Connect to the first reachable address among `addrs` within `deadline` using nonblocking
/// `connect()` + `poll(POLLOUT, 20ms)`, rechecking `cancel` during dial and immediately before
/// returning the socket (R3-2, S13).
pub fn connect_any_addr(
    addrs: &[SocketAddr],
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<TcpStream, String> {
    let mut last_err = String::from("no resolved socket addresses");
    let total = addrs.len().max(1) as u32;
    for (idx, addr) in addrs.iter().enumerate() {
        if is_cancelled(cancel) {
            return Err("cancelled".to_owned());
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(format!("connect timed out ({last_err})"));
        };
        let left = (total.saturating_sub(idx as u32)).max(1);
        let slice = (rem / left).max(Duration::from_millis(50)).min(rem);
        let addr_deadline = (Instant::now() + slice).min(deadline);
        match connect_nonblocking_cancellable(*addr, addr_deadline, cancel) {
            Ok(stream) => return Ok(stream),
            Err(ConnectErr::Cancelled) => return Err("cancelled".to_owned()),
            Err(ConnectErr::Failed(e)) => last_err = format!("{addr}: {e}"),
        }
    }
    Err(last_err)
}

enum ConnectErr {
    Cancelled,
    Failed(String),
}

fn connect_nonblocking_cancellable(
    addr: SocketAddr,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<TcpStream, ConnectErr> {
    if is_cancelled(cancel) {
        return Err(ConnectErr::Cancelled);
    }
    let family = match addr {
        SocketAddr::V4(_) => AddressFamily::INET,
        SocketAddr::V6(_) => AddressFamily::INET6,
    };
    let fd = socket_with(
        family,
        SocketType::STREAM,
        SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
        None,
    )
    .map_err(|e| ConnectErr::Failed(format!("socket: {e}")))?;

    let init_res = match addr {
        SocketAddr::V4(v4) => connect(&fd, &SocketAddrV4::new(*v4.ip(), v4.port())),
        SocketAddr::V6(v6) => {
            connect(&fd, &SocketAddrV6::new(*v6.ip(), v6.port(), v6.flowinfo(), v6.scope_id()))
        }
    };
    match init_res {
        Ok(()) => {}
        Err(e)
            if e == rustix::io::Errno::INPROGRESS
                || e == rustix::io::Errno::INTR
                || e == rustix::io::Errno::WOULDBLOCK =>
        {
            loop {
                if is_cancelled(cancel) {
                    return Err(ConnectErr::Cancelled);
                }
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(ConnectErr::Failed("timed out".to_owned()));
                };
                let step = rem.min(Duration::from_millis(20));
                let ts = Timespec {
                    tv_sec: step.as_secs() as i64,
                    tv_nsec: step.subsec_nanos() as i64,
                };
                let mut fds = [PollFd::new(&fd, PollFlags::OUT)];
                match poll(&mut fds, Some(&ts)) {
                    Ok(0) => continue,
                    Ok(_) => {
                        if is_cancelled(cancel) {
                            return Err(ConnectErr::Cancelled);
                        }
                        match sockopt::socket_error(&fd) {
                            Ok(Ok(())) => break,
                            Ok(Err(err)) => return Err(ConnectErr::Failed(err.to_string())),
                            Err(err) => return Err(ConnectErr::Failed(err.to_string())),
                        }
                    }
                    Err(e) if e == rustix::io::Errno::INTR => continue,
                    Err(e) => return Err(ConnectErr::Failed(format!("poll connect: {e}"))),
                }
            }
        }
        Err(e) => return Err(ConnectErr::Failed(e.to_string())),
    }

    if is_cancelled(cancel) {
        return Err(ConnectErr::Cancelled);
    }
    if let Ok(fl) = fcntl_getfl(&fd) {
        let _ = fcntl_setfl(&fd, fl & !OFlags::NONBLOCK);
    }
    Ok(TcpStream::from(fd))
}

fn http_get_text(
    host: &str,
    port: u16,
    path: &str,
    connect_ms: u64,
    read_ms: u64,
) -> Option<String> {
    let addrs: Vec<SocketAddr> = (host, port).to_socket_addrs().ok()?.collect();
    let deadline = Instant::now() + Duration::from_millis(connect_ms);
    let mut s = connect_any_addr(&addrs, deadline, None).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_millis(read_ms)));
    let _ = s.set_write_timeout(Some(Duration::from_millis(read_ms)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw);
    let (head, body) = text.split_once("\r\n\r\n")?;
    let status = head.lines().next()?.split_whitespace().nth(1)?;
    if status != "200" {
        return None;
    }
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase().starts_with("transfer-encoding:")
            && l.to_ascii_lowercase().contains("chunked")
    });
    if is_chunked {
        decode_chunked_str(body)
    } else {
        Some(body.trim().to_owned())
    }
}

fn decode_chunked_str(mut s: &str) -> Option<String> {
    let mut out = String::new();
    loop {
        let (size_line, rest) = s.split_once("\r\n")?;
        let size_hex = size_line.split(';').next()?.trim();
        let size = usize::from_str_radix(size_hex, 16).ok()?;
        if size == 0 {
            break;
        }
        if rest.len() < size {
            return None;
        }
        out.push_str(&rest[..size]);
        s = rest[size..].strip_prefix("\r\n")?;
    }
    Some(out)
}

/// Read Linux `/proc/<pid>/stat` process state and field 22 (`starttime` ticks since boot).
fn read_proc_state_and_start(pid: u32) -> Option<(u8, u64)> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = stat.rsplit_once(')')?.1.trim_start();
    let mut fields = rest.split_whitespace();
    let state = *fields.next()?.as_bytes().first()?;
    // Field 3 (state) is index 0; field 22 (starttime) is index 19 (18 steps after state).
    let starttime_str = fields.nth(18)?;
    let starttime = starttime_str.parse::<u64>().ok()?;
    Some((state, starttime))
}

fn read_proc_start_time(pid: u32) -> Option<u64> {
    read_proc_state_and_start(pid).map(|(_, st)| st)
}

fn read_proc_exe(pid: u32) -> Option<String> {
    fs::read_link(format!("/proc/{pid}/exe"))
        .ok()
        .map(|p| p.display().to_string())
}

fn is_verified_m3tis_serve_cmdline(pid: u32, port: u16) -> bool {
    let Ok(bytes) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return false;
    };
    if bytes.is_empty() {
        return false;
    }
    let parts: Vec<String> = bytes
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8_lossy(p).into_owned())
        .collect();
    let has_serve = parts.iter().any(|p| p == "serve");
    let port_str = port.to_string();
    let has_port = parts
        .windows(2)
        .any(|w| w[0] == "--port" && w[1] == port_str);
    has_serve && has_port
}

/// Open a `pidfd` BEFORE verifying start time, executable path, and command line so signaling
/// through the returned handle is immune to PID reuse races.
fn open_verified_daemon_pidfd(rec: &ManagedDaemonRecord, port: u16) -> Option<OwnedFd> {
    if rec.start_time_ticks == 0 || rec.exe_path.is_empty() {
        return None;
    }
    let rpid = Pid::from_raw(rec.pid as i32)?;
    let pidfd = pidfd_open(rpid, PidfdFlags::empty()).ok()?;
    let (state, start_time) = read_proc_state_and_start(rec.pid)?;
    if matches!(state, b'Z' | b'X' | b'x') || start_time != rec.start_time_ticks {
        return None;
    }
    if read_proc_exe(rec.pid).as_deref() != Some(rec.exe_path.as_str()) {
        return None;
    }
    if !is_verified_m3tis_serve_cmdline(rec.pid, port) {
        return None;
    }
    Some(pidfd)
}

fn pid_alive_with_start(pid: u32, expected_start: u64) -> bool {
    match read_proc_state_and_start(pid) {
        Some((state, st)) => !matches!(state, b'Z' | b'X' | b'x') && st == expected_start,
        None => false,
    }
}

fn stop_child_gracefully(child: &mut Child, timeout: Duration) {
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    if let Some(rpid) = Pid::from_raw(child.id() as i32) {
        if let Ok(pidfd) = pidfd_open(rpid, PidfdFlags::empty()) {
            stop_child_with_pidfd(child, &pidfd, timeout);
            return;
        }
        let _ = rustix::process::kill_process(rpid, Signal::TERM);
    }
    let until = Instant::now() + timeout;
    while Instant::now() < until {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn stop_child_with_pidfd(child: &mut Child, pidfd: &OwnedFd, timeout: Duration) {
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    let _ = pidfd_send_signal(pidfd, Signal::TERM);
    let until = Instant::now() + timeout;
    while Instant::now() < until {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = pidfd_send_signal(pidfd, Signal::KILL);
    let _ = child.wait();
}

fn stop_verified_pidfd(pidfd: &OwnedFd, pid: u32, expected_start: u64, timeout: Duration) {
    let _ = pidfd_send_signal(pidfd, Signal::TERM);
    let until = Instant::now() + timeout;
    while Instant::now() < until {
        if !pid_alive_with_start(pid, expected_start) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = pidfd_send_signal(pidfd, Signal::KILL);
    let kill_until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < kill_until && pid_alive_with_start(pid, expected_start) {
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn read_last_log_line(path: &Path) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map_or(0, |m| m.len());
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(4096)));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf)
        .split(['\n', '\r'])
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .last()
        .unwrap_or("")
        .chars()
        .filter(|c| !c.is_control())
        .take(160)
        .collect()
}

fn read_log_tail(path: &Path, lines: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
