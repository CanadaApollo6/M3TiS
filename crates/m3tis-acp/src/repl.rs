//! Prime-Intellect-style persistent Python/IPython REPL worker.
//!
//! Spawns one persistent `python3` subprocess per ACP session (lazily on first use).
//! Preloads a lightweight `tools` module talking directly over `$M3TIS_TOOL_SOCK` so Python
//! code can invoke MCP tools programmatically and keep variables/state across turns.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const PYTHON_WORKER_SCRIPT: &str = r#"
import ast, io, json, os, socket, sys, tempfile, traceback

_proto_in = sys.stdin
_proto_fd = os.dup(1)
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull_fd, 1)
os.dup2(_devnull_fd, 2)
_proto_out = os.fdopen(_proto_fd, "w", buffering=1, encoding="utf-8")

class _M3tisToolsClient:
    def __init__(self, sock_path):
        self._sock_path = sock_path

    def _rpc(self, payload):
        if not self._sock_path:
            raise RuntimeError("M3TIS_TOOL_SOCK is not configured")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(self._sock_path)
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            chunks = []
            while True:
                data = s.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            raise RuntimeError("Empty response from tool control plane")
        resp = json.loads(raw)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or resp.get("text") or "Tool call failed")
        return resp

    def list(self, server=None):
        return self._rpc({"op": "list", "server": server}).get("tools", [])

    def search(self, query, limit=10):
        return self._rpc({"op": "search", "query": query, "limit": limit}).get("tools", [])

    def schema(self, name):
        return self._rpc({"op": "schema", "name": name})

    def call(self, name, arguments=None, **kwargs):
        if arguments is None:
            args = kwargs
        elif isinstance(arguments, dict):
            args = dict(arguments)
            args.update(kwargs)
        else:
            raise TypeError("arguments must be a dict or keyword arguments")
        resp = self._rpc({"op": "call", "name": name, "arguments": args, "output": "text"})
        text = resp.get("text", "")
        stripped = text.strip()
        if stripped and stripped[0] in "{[":
            try:
                return json.loads(stripped)
            except Exception:
                pass
        return text

tools = _M3tisToolsClient(os.environ.get("M3TIS_TOOL_SOCK", ""))

_ip_shell = None
_backend = "python"
try:
    from IPython.core.interactiveshell import InteractiveShell
    _ip_shell = InteractiveShell()
    _ip_shell.user_ns["tools"] = tools
    _backend = "ipython"
except Exception:
    _ip_shell = None

_ns = {"__name__": "__main__", "tools": tools}

def _exec_stdlib(code):
    tree = ast.parse(code, "<repl>", "exec")
    last_val = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(tree.body.pop().value)
        if tree.body:
            exec(compile(tree, "<repl>", "exec"), _ns, _ns)
        last_val = eval(compile(last_expr, "<repl>", "eval"), _ns, _ns)
    else:
        exec(compile(tree, "<repl>", "exec"), _ns, _ns)
    return last_val

def _run_code(code):
    ok = True
    result_repr = None
    with tempfile.TemporaryFile(mode="w+b") as out_f, tempfile.TemporaryFile(mode="w+b") as err_f:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        os.dup2(out_f.fileno(), 1)
        os.dup2(err_f.fileno(), 2)
        py_out = io.TextIOWrapper(os.fdopen(os.dup(1), "wb", buffering=0), encoding="utf-8", errors="replace", line_buffering=True)
        py_err = io.TextIOWrapper(os.fdopen(os.dup(2), "wb", buffering=0), encoding="utf-8", errors="replace", line_buffering=True)
        sys.stdout = py_out
        sys.stderr = py_err
        try:
            if _ip_shell is not None:
                res = _ip_shell.run_cell(code, store_history=True)
                if res.error_before_exec is not None or res.error_in_exec is not None:
                    ok = False
                elif res.result is not None:
                    result_repr = repr(res.result)
            else:
                val = _exec_stdlib(code)
                if val is not None:
                    result_repr = repr(val)
        except BaseException:
            ok = False
            traceback.print_exc(file=sys.stderr)
        finally:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            try:
                sys.stderr.flush()
            except Exception:
                pass
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            try:
                py_out.close()
            except Exception:
                pass
            try:
                py_err.close()
            except Exception:
                pass
            os.dup2(_devnull_fd, 1)
            os.dup2(_devnull_fd, 2)
        out_f.seek(0)
        err_f.seek(0)
        stdout_text = out_f.read().decode("utf-8", errors="replace")
        stderr_text = err_f.read().decode("utf-8", errors="replace")
    return {
        "ok": ok,
        "backend": _backend,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "result": result_repr,
    }

_proto_out.write(json.dumps({"ready": True, "backend": _backend}) + "\n")
_proto_out.flush()

for _line in _proto_in:
    _line = _line.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
    except Exception as _e:
        _proto_out.write(json.dumps({"ok": False, "stderr": f"protocol error: {_e}", "stdout": "", "result": None}) + "\n")
        _proto_out.flush()
        continue
    if _req.get("op") == "shutdown":
        break
    _resp = _run_code(_req.get("code", ""))
    _proto_out.write(json.dumps(_resp) + "\n")
    _proto_out.flush()
"#;

#[derive(Debug, Clone)]
pub struct ReplOutput {
    pub ok: bool,
    pub backend: String,
    pub stdout: String,
    pub stderr: String,
    pub result: Option<String>,
}

struct RunningWorker {
    child: Child,
    stdin: ChildStdin,
    line_rx: mpsc::Receiver<Option<String>>,
    backend: String,
}

impl RunningWorker {
    fn kill_group(&mut self) {
        let pgid = self.child.id() as i32;
        if let Some(pid) = rustix::process::Pid::from_raw(pgid) {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for RunningWorker {
    fn drop(&mut self) {
        self.kill_group();
    }
}

pub struct PythonRepl {
    cwd: PathBuf,
    sock_path: PathBuf,
    bin_dir: PathBuf,
    worker: Option<RunningWorker>,
}

impl PythonRepl {
    pub fn new(cwd: PathBuf, sock_path: PathBuf, bin_dir: PathBuf) -> Self {
        Self {
            cwd,
            sock_path,
            bin_dir,
            worker: None,
        }
    }

    pub fn reset(&mut self) {
        self.worker = None;
    }

    fn ensure_started(&mut self) -> Result<&mut RunningWorker, String> {
        if let Some(ref mut w) = self.worker {
            if matches!(w.child.try_wait(), Ok(None)) {
                return Ok(self.worker.as_mut().unwrap());
            }
            self.worker = None;
        }

        let path_env = match std::env::var("PATH") {
            Ok(existing) if !existing.is_empty() => {
                format!("{}:{existing}", self.bin_dir.display())
            }
            _ => self.bin_dir.display().to_string(),
        };

        let mut cmd = Command::new("python3");
        cmd.arg("-u")
            .arg("-c")
            .arg(PYTHON_WORKER_SCRIPT)
            .current_dir(&self.cwd)
            .env("M3TIS_TOOL_SOCK", &self.sock_path)
            .env("PATH", path_env)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .process_group(0);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn python3 REPL worker: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "missing python worker stdin".to_owned())?;
        let stdout: ChildStdout = child
            .stdout
            .take()
            .ok_or_else(|| "missing python worker stdout".to_owned())?;

        let (tx, rx) = mpsc::channel::<Option<String>>();
        let _ = thread::Builder::new()
            .name("m3tis-py-repl-stdout".to_owned())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(None);
                            break;
                        }
                        Ok(_) => {
                            if tx.send(Some(line.clone())).is_err() {
                                break;
                            }
                        }
                    }
                }
            });

        let ready_line = rx
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| "timed out waiting for python3 REPL startup".to_owned())?
            .ok_or_else(|| "python3 REPL exited during startup".to_owned())?;
        let ready: Value = serde_json::from_str(ready_line.trim())
            .map_err(|e| format!("invalid python3 REPL startup banner: {e}"))?;
        let backend = ready
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or("python")
            .to_owned();

        self.worker = Some(RunningWorker {
            child,
            stdin,
            line_rx: rx,
            backend,
        });
        Ok(self.worker.as_mut().unwrap())
    }

    pub fn execute(
        &mut self,
        code: &str,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<ReplOutput, String> {
        let w = self.ensure_started()?;
        let backend = w.backend.clone();
        let req = json!({ "op": "exec", "code": code });
        let mut frame = serde_json::to_string(&req).map_err(|e| format!("encode python req: {e}"))?;
        frame.push('\n');
        if let Err(e) = w.stdin.write_all(frame.as_bytes()).and_then(|_| w.stdin.flush()) {
            self.worker = None;
            return Err(format!("write to python REPL failed (worker reset): {e}"));
        }

        let deadline = Instant::now() + timeout;
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                self.worker = None;
                return Err("python execution cancelled (REPL worker restarted)".to_owned());
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                self.worker = None;
                return Err(format!(
                    "python execution timed out after {}s (REPL worker restarted)",
                    timeout.as_secs()
                ));
            };
            let step = rem.min(Duration::from_millis(50));
            match w.line_rx.recv_timeout(step) {
                Ok(Some(line)) => {
                    let val: Value = serde_json::from_str(line.trim())
                        .map_err(|e| format!("parse python REPL output: {e}"))?;
                    return Ok(ReplOutput {
                        ok: val.get("ok").and_then(Value::as_bool).unwrap_or(false),
                        backend: val
                            .get("backend")
                            .and_then(Value::as_str)
                            .unwrap_or(&backend)
                            .to_owned(),
                        stdout: val
                            .get("stdout")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        stderr: val
                            .get("stderr")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        result: val.get("result").and_then(Value::as_str).map(str::to_owned),
                    });
                }
                Ok(None) => {
                    self.worker = None;
                    return Err("python REPL worker exited unexpectedly (will restart on next call)".to_owned());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.worker = None;
                    return Err("python REPL worker disconnected".to_owned());
                }
            }
        }
    }

    pub fn cwd(&self) -> &Path {
        &self.cwd
    }
}
