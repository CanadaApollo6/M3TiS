//! A persistent Python worker per ACP session. Only the private protocol pipes carry NDJSON.

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
use rustix::process::{self, Pid, Signal, WaitId, WaitIdOptions};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const PYTHON_WORKER_SCRIPT: &str = r#"
import os, sys, io

_saved_sys_path = sys.path[:]
if sys.path and (sys.path[0] == "" or os.path.abspath(sys.path[0]) == os.getcwd()):
    sys.path.pop(0)

_reader = os.dup(0)
_writer = os.dup(1)
os.set_inheritable(_reader, False)
os.set_inheritable(_writer, False)
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)
os.close(_null)
sys.stdin = sys.__stdin__ = io.StringIO("")

def _redirect(fd):
    read, write = os.pipe()
    os.dup2(write, fd)
    os.close(write)
    return read

_stdout, _stderr = _redirect(1), _redirect(2)

import _thread, ast, asyncio, builtins, codecs, errno, inspect, itertools, json, linecache
import pickle, queue, signal, socket, tempfile, threading, time, traceback, types

_main_tid = threading.get_ident()
_send_lock = threading.Lock()
_cell = None
_executing = False
_interrupted = False
_writing = False
_deferred = False
_forked = False

# SIGINT can arrive both directly and via the reader. Raise once, between frames.
def _on_interrupt(*_):
    global _interrupted, _deferred
    if _executing and not _interrupted:
        _interrupted = True
        if _writing:
            _deferred = True
        else:
            raise KeyboardInterrupt

signal.signal(signal.SIGINT, _on_interrupt)

def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8", "replace")

def _send(event, id, **fields):
    global _writing, _deferred
    if _forked:
        raise OSError(errno.EBADF, "REPL protocol is unavailable in a forked child")
    data = memoryview(_json(dict(event=event, id=id, **fields)) + b"\n")
    main = threading.get_ident() == _main_tid
    with _send_lock:
        try:
            if main:
                _writing = True
            while data:
                data = data[os.write(_writer, data):]
        finally:
            if main:
                _writing = False
    if main and _deferred:
        _deferred = False
        raise KeyboardInterrupt

def _send_text(event, cell, text):
    # At most four UTF-8 bytes per character, including replacement characters.
    for i in range(0, len(text), 16384):
        _send(event, cell, text=text[i:i+16384])

class _Stream(io.TextIOBase):
    encoding = "utf-8"
    errors = "replace"

    def __init__(self, fd, event):
        self.buffer = io.FileIO(fd, "wb", closefd=False)
        self.event = event

    def writable(self):
        return True

    def fileno(self):
        return self.buffer.fileno()

    def flush(self):
        self.buffer.flush()

    def write(self, text):
        if not isinstance(text, str):
            raise TypeError("write() argument must be str")
        if _forked:
            data = memoryview(text.encode("utf-8", "replace"))
            fd = self.buffer.fileno()
            while data:
                data = data[os.write(fd, data):]
        elif _cell is not None:
            _send_text(self.event, _cell, text)
        return len(text)

class _Pump:
    def __init__(self, read, fd, event):
        self.fd = fd
        self.event = event
        self.marker = None
        self.drained = threading.Event()
        self.decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        threading.Thread(target=self.run, args=(read,), daemon=True).start()

    def forward(self, data, final=False):
        text = self.decode(data, final)
        if text and _cell is not None:
            _send_text(self.event, None, text)

    def run(self, read):
        tail = b""
        while True:
            data = os.read(read, 65536)
            if not data:
                self.forward(tail, True)
                return
            data, tail = tail + data, b""
            marker = self.marker
            if marker:
                before, found, after = data.partition(marker)
                if found:
                    self.forward(before, True)
                    self.marker = None
                    self.drained.set()
                    data = after
                else:
                    # Retain only a possible split marker. Never hold ordinary output.
                    pos = data.rfind(marker[:1], max(0, len(data) - len(marker) + 1))
                    if pos >= 0 and marker.startswith(data[pos:]):
                        data, tail = data[:pos], data[pos:]
            self.forward(data)

    def fence(self):
        self.drained.clear()
        self.marker = b"\0" + os.urandom(24).hex().encode()
        os.write(self.fd, self.marker)

sys.stdout = _out = _Stream(1, "stdout")
sys.stderr = _err = _Stream(2, "stderr")
_pumps = [_Pump(_stdout, 1, "stdout"), _Pump(_stderr, 2, "stderr")]

if hasattr(os, "register_at_fork"):
    def _after_fork():
        global _forked, _reader, _writer, _stdout, _stderr
        if not _forked:
            _forked = True
            for _fd in (_reader, _writer, _stdout, _stderr):
                try:
                    os.close(_fd)
                except OSError:
                    pass
            _reader = _writer = _stdout = _stderr = -1

    os.register_at_fork(after_in_child=_after_fork)

def _drain():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    sys.stdout, sys.stderr = _out, _err
    for pump in _pumps:
        pump.fence()
    deadline = time.monotonic() + 2
    for pump in _pumps:
        if not pump.drained.wait(max(0, deadline - time.monotonic())):
            raise TimeoutError("Python output drain timed out")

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

# Keep imports, worker state and user bindings in separate modules. Pickle and
# "import __main__" must both resolve classes defined in a cell.
_worker_module = sys.modules["__main__"]
sys.modules["__main__"] = types.ModuleType("__main__")
_ns = vars(sys.modules["__main__"])
_loop = asyncio.new_event_loop()
asyncio.set_event_loop(_loop)

def _user_name(name):
    return isinstance(name, str) and not name.startswith("_") and name not in ("tools", "rlm", "emit")

def _items():
    for name, value in sorted((k, v) for k, v in _ns.copy().items() if _user_name(k)):
        if (not isinstance(value, types.ModuleType) and not inspect.isbuiltin(value)
                and not (isinstance(value, type) and value.__module__ == "builtins")
                and not (name in vars(builtins) and vars(builtins)[name] is value)):
            yield name, value

def _cap(text, limit=1048576):
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"

def _names():
    result = []
    for name, value in _items():
        try:
            preview = _cap(repr(value), 160)
        except Exception:
            preview = "<repr failed>"
        result.append(dict(name=name, type_name=type(value).__name__, preview=preview))
    return result

try:
    import dill as _serializer
except ImportError:
    _serializer = pickle

sys.path[:] = _saved_sys_path

# Each record is a JSON [name, byte length] line followed by that many bytes.
# Bound the complete file including framing, and replace only after close.
def _snapshot(path, max_bytes=16*1024*1024, max_var_bytes=4*1024*1024, prune_oversized=False):
    if max_bytes < 0 or max_var_bytes < 0:
        raise ValueError("snapshot limits must be nonnegative")
    saved, skipped, oversized = [], [], {}
    path = os.path.abspath(path)
    tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False)
    try:
        with tmp:
            for name, value in _items():
                try:
                    blob = _serializer.dumps(value)
                except Exception:
                    skipped.append(name)
                    continue
                header = _json([name, len(blob)]) + b"\n"
                if len(blob) > max_var_bytes and prune_oversized:
                    oversized[name] = value
                    continue
                if len(blob) > max_var_bytes or tmp.tell() + len(header) + len(blob) > max_bytes:
                    skipped.append(name)
                    continue
                tmp.write(header)
                tmp.write(blob)
                saved.append(name)
            size = tmp.tell()
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    except BaseException:
        try:
            os.unlink(tmp.name)
        except FileNotFoundError:
            pass
        raise
    pruned = []
    for name, value in oversized.items():
        if name in _ns and _ns[name] is value:
            del _ns[name]
            pruned.append(name)
        else:
            skipped.append(name)
    return dict(saved=saved, skipped=skipped, pruned=pruned, bytes=size)

def _restore(path):
    restored, failed = [], []
    stats = dict(restored=restored, failed=failed, reason=None)
    try:
        file = open(path, "rb")
    except FileNotFoundError:
        stats["reason"] = "snapshot not found"
        return stats
    with file:
        end = os.fstat(file.fileno()).st_size
        while header := file.readline():
            name, size = json.loads(header)
            if not isinstance(name, str) or not isinstance(size, int) or size < 0:
                raise ValueError("invalid snapshot length")
            if size > end - file.tell():
                failed.append(name)
                break
            blob = file.read(size)
            try:
                if len(blob) != size or not _user_name(name):
                    raise ValueError("invalid snapshot record")
                _ns[name] = _serializer.loads(blob)
                restored.append(name)
            except Exception:
                failed.append(name)
    return stats

_requests = queue.Queue()
_stopping = threading.Event()
_pending = {}
_host_ids = itertools.count(1)

def _validate(data):
    try:
        size = len(_json(data))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("expected JSON-serializable data") from exc
    if size > 4 * 1024 * 1024:
        raise ValueError("JSON payload exceeds 4 MiB")

def emit(data):
    _validate(data)
    _send("display", _cell, data=data)

def _host_call(op, payload=None):
    _validate(payload)
    rid = "hr_" + str(next(_host_ids))
    ready = threading.Event()
    reply = {}
    try:
        _pending[rid] = (ready, reply)
        _send("host_request", rid, op=op, payload=payload)
        while not ready.wait(0.05):
            if _stopping.is_set():
                raise RuntimeError("REPL shutting down")
            if _interrupted:
                raise KeyboardInterrupt
        if reply.get("status") != "ok":
            raise RuntimeError(reply.get("error") or "host request failed")
        return reply.get("result")
    finally:
        _pending.pop(rid, None)

class _Harness:
    def _call(self, action, **args):
        return _host_call("harness", dict(action=action, **args))

    def status(self):
        return self._call("status")

    def digest(self):
        return self._call("digest")

    def list_memories(self):
        return self._call("list_memories")

    def add_memory(self, key, text):
        return self._call("add_memory", key=key, text=text)

    def remove_memory(self, key):
        return self._call("remove_memory", key=key)

    def list_prompts(self):
        return self._call("list_prompts")

    def set_prompt(self, name, text):
        return self._call("set_prompt", name=name, text=text)

    def remove_prompt(self, name):
        return self._call("remove_prompt", name=name)

    def list_skills(self):
        return self._call("list_skills")

    def get_skill(self, name):
        return self._call("get_skill", name=name)

    def set_skill(self, name, description, body):
        return self._call("set_skill", name=name, description=description, body=body)

    def remove_skill(self, name):
        return self._call("remove_skill", name=name)

    def list_blueprints(self):
        return self._call("list_blueprints")

    def set_blueprint(self, name, system_prompt, read_only=False, max_rounds=12, model=None):
        return self._call("set_blueprint", name=name, system_prompt=system_prompt,
                          read_only=read_only, max_rounds=max_rounds, model=model)

    def remove_blueprint(self, name):
        return self._call("remove_blueprint", name=name)

    def snapshots(self):
        return self._call("snapshots")

    def rollback(self, version=None):
        return self._call("rollback", version=version)

def _strings(values):
    result = list(values)
    if not all(isinstance(v, str) for v in result):
        raise TypeError("expected an iterable of strings")
    return result

def _handle_id(handle):
    return handle["id"] if isinstance(handle, dict) else handle

class _Rlm:
    harness = _Harness()

    def spawn(self, task, *, model=None, system=None, blueprint=None, max_rounds=None, read_only=None, timeout_secs=180):
        return _host_call("subagent_spawn", dict(task=task, model=model, system=system,
                          blueprint=blueprint, max_rounds=max_rounds, read_only=read_only, timeout_secs=timeout_secs))

    def collect(self, handles, *, timeout_secs=300):
        single = isinstance(handles, (str, dict))
        ids = _strings(_handle_id(h) for h in ([handles] if single else handles))
        results = _host_call("subagent_collect", dict(ids=ids, timeout_secs=timeout_secs))
        if single:
            return results[0] if isinstance(results, list) else results
        return results

    def run_subagent(self, task, **kwargs):
        handle = self.spawn(task, **kwargs)
        return self.collect(handle, timeout_secs=kwargs.get("timeout_secs", 300))

    def list_subagents(self):
        return _host_call("subagent_list", {})

    def cancel_subagent(self, handle):
        return _host_call("subagent_cancel", dict(id=_handle_id(handle)))

    def delete_subagent(self, handle):
        return _host_call("subagent_delete", dict(id=_handle_id(handle)))

    def vars(self):
        return _names()

    def compact(self, summary=None, *, keep_vars=None, preserve_tail=0):
        tail = int(preserve_tail)
        if keep_vars is not None:
            if isinstance(keep_vars, str):
                raise TypeError("keep_vars must be an iterable of names")
            keep_vars = _strings(keep_vars)
            keep_set = set(keep_vars)
            live = [v for v in _names() if v["name"] in keep_set]
        else:
            live = _names()
        res = _host_call("compact", dict(summary=summary, keep_vars=keep_vars, preserve_tail=tail,
                                         live_vars=live))
        if keep_vars is not None:
            keep_set = set(keep_vars)
            for name, _ in _items():
                if name not in keep_set:
                    _ns.pop(name, None)
        return res

    def snapshot(self, path, *, max_bytes=16*1024*1024, max_var_bytes=4*1024*1024, prune_oversized=False):
        return _snapshot(path, max_bytes, max_var_bytes, prune_oversized)

    def restore(self, path):
        return _restore(path)

    def goal(self, text=None):
        return _host_call("goal", dict(text=text))

    def clear_goal(self):
        return _host_call("goal", dict(clear=True))

    def progress(self, note):
        return _host_call("progress", dict(note=str(note)))

    def attach_image(self, path):
        return _host_call("attach_image", dict(path=str(path)))

_ns.update(tools=tools, rlm=_Rlm(), emit=emit, __builtins__=builtins)

_cells = {}

def _read_requests():
    with os.fdopen(_reader, "rb") as reader:
        for line in reader:
            try:
                req = json.loads(line)
                kind, rid = req["type"], req.get("id")
                if kind != "shutdown" and not isinstance(rid, (str, int)):
                    raise ValueError("expected a request id")
                if kind == "host_reply":
                    pending = _pending.get(rid)
                    if pending:
                        ready, reply = pending
                        reply.update(req)
                        ready.set()
                elif kind == "interrupt":
                    target = _cells.get(rid)
                    if target is not None:
                        target["interrupted"] = True
                        if _cell == rid and _executing:
                            try:
                                signal.pthread_kill(_main_tid, signal.SIGINT)
                            except (AttributeError, OSError):
                                _thread.interrupt_main()
                elif kind == "shutdown":
                    break
                elif kind in ("execute", "list_names", "snapshot", "restore"):
                    if kind == "execute":
                        _cells[rid] = req
                    _requests.put(req)
                else:
                    raise ValueError("unknown request type")
            except Exception as exc:
                _send("error", None, ename="ProtocolError", evalue=_cap(str(exc)))
    _stopping.set()
    _requests.put(None)

def _evaluate(tree, filename, mode):
    code = compile(tree, filename, mode, flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
    value = eval(code, _ns)
    if not inspect.iscoroutine(value):
        return value
    task = _loop.create_task(value)
    try:
        return _loop.run_until_complete(task)
    except BaseException:
        if not task.done():
            task.cancel()
            _loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        raise

_cell_numbers = itertools.count(1)

def _execute(source):
    filename = f"<cell-{next(_cell_numbers)}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    tree = ast.parse(source, filename)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    if tree.body:
        _evaluate(tree, filename, "exec")
    if last is not None:
        result = _evaluate(last, filename, "eval")
        if result is not None:
            _ns["_"] = result
            _send("result", _cell, text=_cap(repr(result)))

def _error(rid, exc):
    tb = traceback.TracebackException.from_exception(exc)
    part = tb
    while part:
        part.stack[:] = [f for f in part.stack if f.filename != "<string>"]
        part = part.__cause__ or part.__context__
    _send("error", rid, ename=type(exc).__name__, evalue=_cap(str(tb)),
          traceback=[_cap(line) for line in tb.format()])

def _run(req):
    global _cell, _executing, _interrupted
    rid, kind = req["id"], req["type"]
    status, result = "ok", None
    try:
        if kind == "execute":
            _cell, _interrupted = rid, False
            signal.signal(signal.SIGINT, _on_interrupt)
            try:
                _executing = True
                if req.get("interrupted"):
                    raise KeyboardInterrupt
                _execute(req["code"])
            finally:
                _executing = False
                _cells.pop(rid, None)
                _drain()
        elif kind == "list_names":
            result = _names()
        elif kind == "snapshot":
            result = _snapshot(req["path"], req["max_bytes"], req["max_var_bytes"], req["prune_oversized"])
        elif kind == "restore":
            result = _restore(req["path"])
    except BaseException as exc:
        status = "error"
        _error(rid, exc)
    finally:
        _cell = None
    _send("done", rid, status=status, result=result)

_send("ready", None, protocol=3, backend="python", python=sys.version)
threading.Thread(target=_read_requests, daemon=True).start()
while True:
    _req = _requests.get()
    if _req is None:
        break
    _run(_req)
"#;

#[derive(Debug, Clone, Default)]
pub struct ReplOutput {
    pub ok: bool,
    pub backend: String,
    pub stdout: String,
    pub stderr: String,
    pub result: Option<String>,
    pub display: Vec<Value>,
}

/// Callbacks run synchronously on the caller's thread. Long operations should
/// observe the session cancellation flag and enforce their own deadline.
pub trait ReplHostBridge {
    fn handle(&mut self, op: &str, payload: &Value) -> Result<Value, String>;
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ReplVarInfo {
    pub name: String,
    pub type_name: String,
    pub preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ReplSnapshotStats {
    pub saved: Vec<String>,
    pub skipped: Vec<String>,
    pub pruned: Vec<String>,
    pub bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ReplRestoreStats {
    pub restored: Vec<String>,
    pub failed: Vec<String>,
    pub reason: Option<String>,
}

const STREAM_LIMIT: usize = 8 * 1024 * 1024;
const FRAME_LIMIT: usize = 32 * 1024 * 1024;
const START_TIMEOUT: Duration = Duration::from_secs(10);
const INTERRUPT_GRACE: Duration = Duration::from_millis(500);

fn append_output(dst: &mut String, text: &str) {
    if dst.len() > STREAM_LIMIT {
        return;
    }
    let remaining = STREAM_LIMIT - dst.len();
    if text.len() <= remaining {
        dst.push_str(text);
    } else {
        dst.push_str(&text[..text.floor_char_boundary(remaining)]);
        dst.push_str("\n...[truncated]");
    }
}

fn wait_for(fd: &impl AsFd, flags: PollFlags, until: Instant) -> Result<(), String> {
    let mut fds = [PollFd::new(fd, flags)];
    let wait = Timespec::try_from(until.saturating_duration_since(Instant::now()))
        .map_err(|e| format!("invalid python REPL poll timeout: {e}"))?;
    match poll(&mut fds, Some(&wait)) {
        Ok(_) | Err(rustix::io::Errno::INTR) => Ok(()),
        Err(e) => Err(format!("poll python REPL: {e}")),
    }
}

struct RunningWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    frame: Vec<u8>,
    sequence: u64,
}

impl RunningWorker {
    fn pid(&self) -> Pid {
        Pid::from_raw(self.child.id() as i32).expect("child has a positive PID")
    }

    fn is_running(&self) -> bool {
        let flags = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        matches!(process::waitid(WaitId::Pid(self.pid()), flags), Ok(None))
    }

    fn send(&mut self, request: Value, until: Instant) -> Result<(), String> {
        let mut buf = serde_json::to_vec(&request).map_err(|e| e.to_string())?;
        buf.push(b'\n');
        let mut rest = buf.as_slice();
        while !rest.is_empty() {
            match self.stdin.write(rest) {
                Ok(0) => return Err("python REPL stdin closed".into()),
                Ok(n) => rest = &rest[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() >= until {
                        return Err("write to python REPL timed out".into());
                    }
                    wait_for(&self.stdin, PollFlags::OUT, until)?;
                }
                Err(e) => return Err(format!("write to python REPL: {e}")),
            }
        }
        Ok(())
    }

    // Keep partial lines across poll deadlines. Backpressure stays in the pipe
    // instead of accumulating an unbounded queue of events on a reader thread.
    fn receive(&mut self, until: Instant) -> Result<Option<Value>, String> {
        while Instant::now() < until {
            let mut reader = self
                .stdout
                .by_ref()
                .take((FRAME_LIMIT + 1 - self.frame.len()) as u64);
            match reader.read_until(b'\n', &mut self.frame) {
                Ok(0) => return Err("python REPL worker exited unexpectedly".into()),
                Ok(_) if self.frame.len() > FRAME_LIMIT => {
                    return Err("python REPL frame too large".into());
                }
                Ok(_) => {
                    let event = serde_json::from_slice(&self.frame)
                        .map_err(|e| format!("parse python REPL output: {e}"))?;
                    self.frame.clear();
                    return Ok(Some(event));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    wait_for(self.stdout.get_ref(), PollFlags::IN, until)?;
                }
                Err(e) => return Err(format!("read python REPL: {e}")),
            }
        }
        Ok(None)
    }

    fn interrupt(&mut self, id: u64) -> bool {
        let until = Instant::now() + INTERRUPT_GRACE;
        let sent = self.send(json!({"type":"interrupt", "id":id}), until);
        let _ = process::kill_process(self.pid(), Signal::INT);
        if sent.is_err() {
            return false;
        }
        while let Ok(Some(event)) = self.receive(until) {
            if event["event"] == "done" && event["id"] == id {
                return true;
            }
        }
        false
    }
}

impl Drop for RunningWorker {
    fn drop(&mut self) {
        let _ = process::kill_process_group(self.pid(), Signal::KILL);
        let _ = self.child.kill();
        let _ = self.child.wait();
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

    pub fn is_running(&self) -> bool {
        self.worker.as_ref().is_some_and(RunningWorker::is_running)
    }

    fn start(&self) -> Result<RunningWorker, String> {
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

        let mut worker = RunningWorker {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            frame: Vec::new(),
            sequence: 0,
        };
        for fd in [worker.stdin.as_fd(), worker.stdout.get_ref().as_fd()] {
            fcntl_getfl(fd)
                .and_then(|flags| fcntl_setfl(fd, flags | OFlags::NONBLOCK))
                .map_err(|e| format!("set python REPL pipe nonblocking: {e}"))?;
        }
        let ready = worker
            .receive(Instant::now() + START_TIMEOUT)?
            .ok_or_else(|| "timed out waiting for python3 REPL startup".to_owned())?;
        if ready["event"] != "ready" || ready["protocol"] != 3 || ready["backend"] != "python" {
            return Err("invalid python3 REPL startup banner".into());
        }
        Ok(worker)
    }

    pub fn execute(
        &mut self,
        code: &str,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<ReplOutput, String> {
        self.execute_with_host(code, timeout, cancel, None)
    }

    pub fn execute_with_host(
        &mut self,
        code: &str,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
        host: Option<&mut dyn ReplHostBridge>,
    ) -> Result<ReplOutput, String> {
        let req = json!({"type":"execute", "code":code});
        self.request(req, timeout, cancel, host).map(|(out, _)| out)
    }

    pub fn list_names(&mut self) -> Result<Vec<ReplVarInfo>, String> {
        self.control(json!({"type":"list_names"}))
    }

    pub fn snapshot(
        &mut self,
        path: &Path,
        max_bytes: usize,
        max_var_bytes: usize,
        prune_oversized: bool,
    ) -> Result<ReplSnapshotStats, String> {
        let path = path.to_str().ok_or("snapshot path must be UTF-8")?;
        self.control(
            json!({"type":"snapshot", "path":path, "max_bytes":max_bytes,
                            "max_var_bytes":max_var_bytes, "prune_oversized":prune_oversized}),
        )
    }

    /// Restore only trusted snapshots. Python pickle can execute code during loading.
    pub fn restore(&mut self, path: &Path) -> Result<ReplRestoreStats, String> {
        let path = path.to_str().ok_or("snapshot path must be UTF-8")?;
        self.control(json!({"type":"restore", "path":path}))
    }

    fn control<T: serde::de::DeserializeOwned>(&mut self, req: Value) -> Result<T, String> {
        let (out, data) = self.request(req, Duration::from_secs(30), None, None)?;
        if !out.ok {
            return Err(out.stderr);
        }
        serde_json::from_value(data).map_err(|e| format!("invalid python REPL response: {e}"))
    }

    fn request(
        &mut self,
        mut req: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
        mut host: Option<&mut dyn ReplHostBridge>,
    ) -> Result<(ReplOutput, Value), String> {
        // Only return a synchronized worker to the session after its matching done.
        let mut worker = match self.worker.take() {
            Some(w) if w.is_running() => w,
            _ => self.start()?,
        };
        worker.sequence += 1;
        let id = worker.sequence;
        req["id"] = json!(id);
        worker.send(req, Instant::now() + START_TIMEOUT)?;
        let mut output = ReplOutput {
            backend: "python".into(),
            ..Default::default()
        };
        let mut deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            let cancelled = cancel.is_some_and(|c| c.load(Ordering::Acquire));
            if cancelled || now >= deadline {
                let reason = if cancelled {
                    "python execution cancelled".to_owned()
                } else {
                    format!(
                        "python execution timed out after {}s",
                        timeout.as_secs_f64()
                    )
                };
                if worker.interrupt(id) {
                    self.worker = Some(worker);
                    return Err(format!("{reason} (REPL state preserved)"));
                }
                return Err(format!("{reason} (REPL worker restarted)"));
            }

            let until = if cancel.is_some() {
                deadline.min(now + Duration::from_millis(20))
            } else {
                deadline
            };
            let Some(mut event) = worker.receive(until)? else {
                continue;
            };
            let kind = event["event"].as_str().ok_or("missing python REPL event")?;
            if kind == "host_request" {
                let op = event["op"].as_str().ok_or("missing python host op")?;
                let host_started = Instant::now();
                let reply = match host.as_deref_mut() {
                    Some(bridge) => bridge.handle(op, &event["payload"]),
                    None => Err(format!("no host bridge available for {op}")),
                };
                // Host calls (e.g. `rlm.collect`) enforce their own deadlines; don't charge
                // synchronous host wait time against the Python cell's execution budget (S5).
                deadline += host_started.elapsed();
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    continue;
                }
                let mut frame = json!({"type":"host_reply", "id":event["id"]});
                match reply {
                    Ok(value) => {
                        frame["status"] = json!("ok");
                        frame["result"] = value;
                    }
                    Err(err) => {
                        frame["status"] = json!("error");
                        frame["error"] = Value::String(err);
                    }
                }
                worker.send(frame, deadline)?;
                continue;
            }
            if !event["id"].is_null() && event["id"] != id {
                continue;
            }
            let text = event["text"].as_str().unwrap_or("");
            match kind {
                "stdout" => append_output(&mut output.stdout, text),
                "stderr" => append_output(&mut output.stderr, text),
                "result" => output.result = Some(text.to_owned()),
                "display" => output.display.push(event["data"].take()),
                "error" => {
                    if let Some(lines) = event["traceback"].as_array() {
                        for line in lines.iter().filter_map(Value::as_str) {
                            append_output(&mut output.stderr, line);
                        }
                    } else {
                        append_output(
                            &mut output.stderr,
                            event["evalue"].as_str().unwrap_or("protocol error"),
                        );
                    }
                }
                "done" if event["id"] == id => {
                    output.ok = event["status"] == "ok";
                    self.worker = Some(worker);
                    return Ok((output, event["result"].take()));
                }
                _ => return Err(format!("unexpected python REPL event: {kind}")),
            }
        }
    }

    pub fn cwd(&self) -> &Path {
        &self.cwd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NORMAL: Duration = Duration::from_secs(5);

    fn repl() -> PythonRepl {
        PythonRepl::new(std::env::temp_dir(), PathBuf::new(), "/usr/bin".into())
    }

    fn run(repl: &mut PythonRepl, code: &str) -> ReplOutput {
        let out = repl.execute(code, NORMAL, None).unwrap();
        assert!(out.ok, "{}", out.stderr);
        out
    }

    #[test]
    fn host_call_wait_does_not_expire_cell_deadline_and_compact_preserves_vars_on_error_s5_s13() {
        struct SlowAndRejectHost;
        impl ReplHostBridge for SlowAndRejectHost {
            fn handle(&mut self, op: &str, _payload: &Value) -> Result<Value, String> {
                match op {
                    "subagent_collect" => {
                        std::thread::sleep(Duration::from_millis(350));
                        Ok(json!([{"id": "c1", "status": "completed", "content": "ok"}]))
                    }
                    "compact" => Err("compact disabled in subagent".into()),
                    _ => Ok(json!({})),
                }
            }
        }
        let mut host = SlowAndRejectHost;
        let mut repl = repl();
        // S5: 200ms cell timeout succeeds when host call takes 350ms.
        let out = repl
            .execute_with_host(
                "res = rlm.collect('c1')\nres['content']",
                Duration::from_millis(200),
                None,
                Some(&mut host),
            )
            .unwrap();
        assert!(out.ok, "{}", out.stderr);
        assert_eq!(out.result.as_deref(), Some("'ok'"));

        // S13: Rejected rlm.compact(keep_vars=...) MUST NOT delete user variables.
        let out2 = repl
            .execute_with_host(
                r#"
keep = 1
precious = 99
try:
    rlm.compact(keep_vars=['keep'])
except RuntimeError as exc:
    assert 'compact disabled' in str(exc)
else:
    raise AssertionError('expected RuntimeError')
assert precious == 99
precious
"#,
                NORMAL,
                None,
                Some(&mut host),
            )
            .unwrap();
        assert!(out2.ok, "{}", out2.stderr);
        assert_eq!(out2.result.as_deref(), Some("99"));
    }

    #[test]
    fn forked_pool_and_between_cell_popen_and_shadowed_stdlib_work_s6_s7_s9() {
        // S9: Workspace containing `queue.py` and `signal.py` must not break REPL startup,
        // while user code can still import workspace modules cleanly.
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("queue.py"), "SHADOW = 'user_queue'\n").unwrap();
        std::fs::write(tmp.path().join("signal.py"), "raise RuntimeError('bad signal shadow')\n").unwrap();
        std::fs::write(tmp.path().join("user_mod.py"), "VAL = 123\n").unwrap();

        let mut repl = PythonRepl::new(tmp.path().to_path_buf(), PathBuf::new(), "/usr/bin".into());
        let mod_out = run(&mut repl, "import user_mod\nuser_mod.VAL");
        assert_eq!(mod_out.result.as_deref(), Some("123"));

        // S6/S15/S16: multiprocessing fork Pool printing 30 KiB lines, pre-fork logging/saved
        // stream references, nested fork via preexec_fn + nested Process, and emit() in child.
        let fork_out = run(
            &mut repl,
            r#"
import errno, logging, multiprocessing as mp, os, subprocess, sys
saved_stdout = sys.stdout
logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="LOG:%(message)s", force=True)

def _nested_child(q):
    q.put("nested_ok")

def _outer_process(q):
    ctx_inner = mp.get_context("fork")
    q_inner = ctx_inner.Queue()
    p_inner = ctx_inner.Process(target=_nested_child, args=(q_inner,))
    p_inner.start()
    q.put(q_inner.get(timeout=5))
    p_inner.join(timeout=5)
    assert p_inner.exitcode == 0

def _work(i):
    print(f"FORK_{i}_" + "A" * 30000, flush=True)
    print(f"SAVED_{i}", file=saved_stdout, flush=True)
    logging.info(f"logged_{i}")
    res = subprocess.run(
        [sys.executable, "-c", "print('PREEXEC_OK')"],
        capture_output=True,
        text=True,
        preexec_fn=os.setsid,
        check=True,
    )
    assert res.stdout.strip() == "PREEXEC_OK"
    if i == 0:
        f = open(os.devnull, "w")
        try:
            try:
                emit({"bad": True})
            except OSError as exc:
                assert exc.errno == errno.EBADF, exc
            else:
                raise AssertionError("emit() in forked child must fail with EBADF")
        finally:
            f.close()
    return i * 2

ctx = mp.get_context("fork")
with ctx.Pool(4) as pool:
    vals = pool.map(_work, range(4))
# S17: Concurrent fd-1 flood keeps `_Pump` contending on `_send_lock` during fork();
# calling `emit()` in forked children must still raise EBADF immediately (0 deadlocks).
flood = subprocess.Popen(
    [sys.executable, "-c", "import os; chunk = b'F' * 2048 + b'\\n'\nwhile True: os.write(1, chunk)"]
)
try:
    for _ in range(25):
        pid = os.fork()
        if pid == 0:
            import signal as _sig
            _sig.alarm(2)
            try:
                emit(1)
            except OSError as exc:
                os._exit(0 if exc.errno == errno.EBADF else 2)
            os._exit(3)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"forked emit failed/hung: {status}"
finally:
    flood.terminate()
    flood.wait(timeout=5)
q_outer = ctx.Queue()
p_outer = ctx.Process(target=_outer_process, args=(q_outer,))
p_outer.start()
assert q_outer.get(timeout=5) == "nested_ok"
p_outer.join(timeout=5)
assert p_outer.exitcode == 0
vals
"#,
        );
        assert_eq!(fork_out.result.as_deref(), Some("[0, 2, 4, 6]"));
        assert!(fork_out.stdout.contains("FORK_0_"));
        assert!(fork_out.stdout.contains("SAVED_0"));
        assert!(fork_out.stderr.contains("LOG:logged_0"), "stderr={}", fork_out.stderr);
        assert!(!fork_out.stderr.contains("Logging error"), "stderr={}", fork_out.stderr);
        assert_eq!(run(&mut repl, "user_mod.VAL").result.as_deref(), Some("123"));

        // S7: Background Popen emitting >256 KiB between cells must finish without stalling.
        run(
            &mut repl,
            r#"
import subprocess, sys
bg_proc = subprocess.Popen(
    [sys.executable, "-c", "for i in range(400): print(f'{i:04d} ' + 'X'*1000, flush=True)"]
)
"#,
        );
        std::thread::sleep(Duration::from_millis(600));
        let bg_out = run(&mut repl, "bg_proc.wait(timeout=3)");
        assert_eq!(bg_out.result.as_deref(), Some("0"));
    }

    #[test]
    fn await_and_last_result_persist_across_cells() {
        let mut repl = repl();
        let first = run(
            &mut repl,
            "import asyncio\nx = await asyncio.sleep(0, result=20)\nloop = asyncio.get_event_loop()\nx + 1",
        );
        assert_eq!(first.result.as_deref(), Some("21"));
        run(&mut repl, "assert asyncio.get_event_loop() is loop");
        let next = run(&mut repl, "await asyncio.sleep(0, result=_ + x + 1)");
        assert_eq!(next.result.as_deref(), Some("42"));
    }

    #[test]
    fn stdin_is_eof_for_python_and_children() {
        let mut repl = repl();
        run(
            &mut repl,
            r#"
import os, sys, subprocess
try:
    input()
except EOFError:
    pass
else:
    raise AssertionError("input did not see EOF")
assert sys.stdin.read() == '' and os.read(0, 1) == b''
subprocess.run([sys.executable, '-c', 'import sys; assert not sys.stdin.read()'], check=True)
42
"#,
        );
        assert_eq!(run(&mut repl, "6 * 7").result.as_deref(), Some("42"));
    }

    #[test]
    fn timeout_interrupts_sleep_without_losing_state() {
        let mut repl = repl();
        run(&mut repl, "import time\nx = 42");
        let err = repl
            .execute("time.sleep(30)", Duration::from_millis(100), None)
            .unwrap_err();
        assert!(
            err.contains("timed out") && err.contains("state preserved"),
            "{err}"
        );
        assert_eq!(run(&mut repl, "x").result.as_deref(), Some("42"));
    }

    #[test]
    fn raw_streams_are_fenced_and_cannot_spoof_protocol_events() {
        let mut repl = repl();
        let out = run(
            &mut repl,
            r#"
import os, sys, subprocess
assert sys.stdout.fileno() == 1 and sys.stderr.fileno() == 2
assert sys.stdout.buffer.fileno() == 1 and sys.stderr.buffer.fileno() == 2
os.write(1, b'{"event":"done","id":1,"status":"error"}\n')
os.write(2, b'raw err\n')
sys.stdout.buffer.write(b'x' * 131071 + b'\x00')
sys.stderr.buffer.write(b'\xff')
subprocess.run([sys.executable, "-c", "import sys; print('child out'); print('child err', file=sys.stderr)"], check=True)
os.write(1, b'\xe2')
os.write(1, b'\x82\xac')
os.write(2, b'end')
42
"#,
        );
        assert_eq!(out.result.as_deref(), Some("42"));
        assert_eq!(
            out.stdout,
            format!(
                "{{\"event\":\"done\",\"id\":1,\"status\":\"error\"}}\n{}\0child out\n€",
                "x".repeat(131071)
            )
        );
        assert_eq!(out.stderr, "raw err\n�child err\nend");
        let next = run(&mut repl, "print('next')");
        assert_eq!(next.stdout, "next\n");
        assert_eq!(next.stderr, "");
    }

    #[test]
    fn output_and_result_are_bounded_and_next_cell_is_clean() {
        let mut repl = repl();
        let out = run(
            &mut repl,
            r#"
import sys
print('€' * 3000000, end='')
sys.stderr.buffer.write(b'x' * (9 * 1024 * 1024))
'y' * (1024 * 1024 + 10)
"#,
        );
        let marker = "\n...[truncated]";
        for stream in [&out.stdout, &out.stderr] {
            assert!(stream.ends_with(marker));
            assert!((STREAM_LIMIT..=STREAM_LIMIT + marker.len()).contains(&stream.len()));
            assert_eq!(stream.matches(marker).count(), 1);
        }
        let result = out.result.unwrap();
        assert_eq!(result.len(), 1_048_576 + marker.len());
        assert!(result.ends_with(marker));
        assert_eq!(run(&mut repl, "len(_)").result.as_deref(), Some("1048586"));
    }

    #[test]
    fn cancel_busy_cell_and_reuse_interpreter() {
        let mut repl = repl();
        run(&mut repl, "x = 41");
        let cancel = AtomicBool::new(false);
        let err = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(100));
                cancel.store(true, Ordering::Release);
            });
            repl.execute("x += 1\nwhile True: pass", NORMAL, Some(&cancel))
                .unwrap_err()
        });
        assert_eq!(err, "python execution cancelled (REPL state preserved)");
        assert!(repl.is_running());
        assert_eq!(run(&mut repl, "x").result.as_deref(), Some("42"));
    }

    #[test]
    fn early_interrupt_and_interrupted_await_do_not_poison_next_cell() {
        let mut repl = repl();
        run(&mut repl, "import asyncio\nx = 42");
        for timeout in [Duration::ZERO, Duration::from_millis(100)] {
            let err = repl
                .execute("await asyncio.sleep(30)", timeout, None)
                .unwrap_err();
            assert!(err.contains("state preserved"), "{err}");
            let next = run(&mut repl, "await asyncio.sleep(0, result=x)");
            assert_eq!(next.result.as_deref(), Some("42"));
        }
    }

    #[test]
    fn unresponsive_worker_restarts_on_next_use() {
        let mut repl = repl();
        assert!(!repl.is_running());
        run(&mut repl, "import signal, time\nx = 42");
        let err = repl
            .execute(
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(30)",
                Duration::from_millis(150),
                None,
            )
            .unwrap_err();
        assert!(
            err.contains("timed out") && err.contains("worker restarted"),
            "{err}"
        );
        assert!(!repl.is_running());
        assert_eq!(
            run(&mut repl, "'x' in globals()").result.as_deref(),
            Some("False")
        );
    }

    #[derive(Default)]
    struct Host(Vec<(String, Value)>);

    impl ReplHostBridge for Host {
        fn handle(&mut self, op: &str, payload: &Value) -> Result<Value, String> {
            self.0.push((op.to_owned(), payload.clone()));
            match op {
                "subagent_spawn" => Ok(json!({"id":"child"})),
                "subagent_collect" => Ok(json!([{"id":"child","answer":42}])),
                "goal" => Err("goal rejected".into()),
                _ => Ok(payload.clone()),
            }
        }
    }

    #[test]
    fn host_calls_during_await_and_compaction_use_live_user_names() {
        let mut host = Host::default();
        let mut repl = repl();
        let out = repl
            .execute_with_host(
                r#"
import asyncio
async def f():
    await asyncio.sleep(0)
    return rlm.run_subagent('compute', timeout_secs=7, read_only=True)
assert (await f())['answer'] == 42
assert rlm.collect(iter(['child'])) == [{'id':'child','answer':42}]
assert rlm.harness.set_blueprint('b', 'prompt')['action'] == 'set_blueprint'
assert rlm.harness.status()['action'] == 'status'
keep = 42
discard = 99
_private = 'hidden'
builtin = len
try:
    rlm.compact(keep_vars=['keep', 2])
except TypeError:
    assert discard == 99
else:
    raise AssertionError('invalid keep_vars accepted')
rlm.compact('brief', keep_vars=iter(['keep']), preserve_tail='2')
assert 'discard' not in globals() and 'f' not in globals()
assert _private == 'hidden' and builtin is len and asyncio and tools and emit
emit(rlm.vars())
keep
"#,
                NORMAL,
                None,
                Some(&mut host),
            )
            .unwrap();
        assert!(out.ok, "{}", out.stderr);
        assert_eq!(out.result.as_deref(), Some("42"));
        let names = json!([{"name":"keep", "type_name":"int", "preview":"42"}]);
        assert_eq!(out.display, vec![names.clone()]);
        assert_eq!(
            host.0,
            vec![
                (
                    "subagent_spawn".into(),
                    json!({"task":"compute","model":null,"system":null,"blueprint":null,"max_rounds":null,"read_only":true,"timeout_secs":7})
                ),
                (
                    "subagent_collect".into(),
                    json!({"ids":["child"],"timeout_secs":7})
                ),
                (
                    "subagent_collect".into(),
                    json!({"ids":["child"],"timeout_secs":300})
                ),
                (
                    "harness".into(),
                    json!({"action":"set_blueprint","name":"b","system_prompt":"prompt","read_only":false,"max_rounds":12,"model":null})
                ),
                ("harness".into(), json!({"action":"status"})),
                (
                    "compact".into(),
                    json!({"summary":"brief","keep_vars":["keep"],"preserve_tail":2,"live_vars":names})
                ),
            ]
        );
    }

    #[test]
    fn host_errors_are_python_exceptions_with_cell_source() {
        let mut repl = repl();
        let mut host = Host::default();
        let out = repl
            .execute_with_host("x = 2\nrlm.goal('bad')", NORMAL, None, Some(&mut host))
            .unwrap();
        assert!(!out.ok);
        assert!(
            out.stderr.contains("RuntimeError: goal rejected"),
            "{}",
            out.stderr
        );
        assert!(out.stderr.contains("<cell-1>") && out.stderr.contains("rlm.goal('bad')"));
        assert!(!out.stderr.contains("<string>"));
        let no_host = repl.execute("rlm.progress('hello')", NORMAL, None).unwrap();
        assert!(!no_host.ok && no_host.stderr.contains("RuntimeError"));
        assert_eq!(run(&mut repl, "x").result.as_deref(), Some("2"));
    }

    #[test]
    fn display_and_host_payloads_require_bounded_json() {
        let mut repl = repl();
        let mut host = Host::default();
        let out = repl
            .execute_with_host(
                r#"
emit({'data':[True, 42]})
emit(None)
for send in (lambda: emit(set()), lambda: emit(float('nan')),
             lambda: emit('x' * 4194304), lambda: rlm.progress('x' * 4194304)):
    try:
        send()
    except ValueError:
        pass
    else:
        raise AssertionError('invalid JSON accepted')
emit('end')
"#,
                NORMAL,
                None,
                Some(&mut host),
            )
            .unwrap();
        assert!(out.ok, "{}", out.stderr);
        assert_eq!(
            out.display,
            vec![json!({"data":[true,42]}), Value::Null, json!("end")]
        );
        assert!(host.0.is_empty());
    }

    #[test]
    fn snapshot_limits_permissions_and_restore_across_reset() {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let mut repl = repl();
        let dir = std::env::temp_dir().join(format!("m3tis-repl-{}-snapshot", std::process::id()));
        std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let path = dir.join("state");
        let missing = repl.restore(&path).unwrap();
        assert_eq!(
            missing,
            ReplRestoreStats {
                restored: vec![],
                failed: vec![],
                reason: Some("snapshot not found".into())
            }
        );
        run(
            &mut repl,
            "import os\n_private = 1\na = 42\nb = 'x'*4096\nc = (i for i in range(3))\nd = [1,2]",
        );
        let names = repl.list_names().unwrap();
        assert_eq!(
            names.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c", "d"]
        );
        assert_eq!(
            names[0],
            ReplVarInfo {
                name: "a".into(),
                type_name: "int".into(),
                preview: "42".into()
            }
        );
        assert!(names[1].preview.len() < 200);
        let stats = repl.snapshot(&path, 1024, 128, false).unwrap();
        assert_eq!(stats.saved, ["a", "d"]);
        assert_eq!(stats.skipped, ["b", "c"]);
        assert!(stats.pruned.is_empty());
        let meta = path.metadata().unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        assert_eq!(stats.bytes, meta.len() as usize);
        let smaller = repl.snapshot(&path, stats.bytes - 1, 128, false).unwrap();
        assert_eq!(smaller.saved, ["a"]);
        assert!(smaller.bytes < stats.bytes);
        let full = repl.snapshot(&path, 0, 8192, true).unwrap();
        assert!(full.pruned.is_empty() && full.saved.is_empty());
        assert_eq!(full.skipped, ["a", "b", "c", "d"]);
        assert_eq!(full.bytes, 0);
        assert!(repl.snapshot(&dir, 1024, 128, true).is_err());
        assert_eq!(dir.read_dir().unwrap().count(), 1);
        run(&mut repl, "assert len(b) == 4096");
        let pruned = repl.snapshot(&path, 1024, 128, true).unwrap();
        assert_eq!(pruned.pruned, ["b"]);
        assert_eq!(pruned.skipped, ["c"]);
        run(&mut repl, "assert 'b' not in globals() and c");
        repl.reset();
        assert!(!repl.is_running());
        let restored = repl.restore(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        assert_eq!(
            restored,
            ReplRestoreStats {
                restored: vec!["a".into(), "d".into()],
                failed: vec![],
                reason: None
            }
        );
        run(
            &mut repl,
            "assert a == 42 and d == [1,2] and 'c' not in globals()",
        );
    }

    #[test]
    fn local_snapshot_and_restore_isolate_failed_records() {
        let mut repl = repl();
        let out = run(
            &mut repl,
            r#"
import tempfile, pathlib
with tempfile.TemporaryDirectory() as _dir:
    _path = pathlib.Path(_dir) / 'state'
    a, b, c = 1, 2, 3
    assert rlm.snapshot(_path)['saved'] == ['a','b','c']
    del a, b, c
    with _path.open('r+b') as _file:
        _file.readline()
        _file.write(b'!')
    emit(rlm.restore(_path))
    assert 'a' not in globals() and b == 2 and c == 3
"#,
        );
        assert_eq!(
            out.display,
            vec![json!({"restored":["b","c"],"failed":["a"],"reason":null})]
        );
    }

    #[test]
    fn malformed_frames_and_interrupted_host_wait_leave_reader_usable() {
        let mut repl = repl();
        let mut worker = repl.start().unwrap();
        let until = Instant::now() + NORMAL;
        worker
            .stdin
            .write_all(b"bad json\n{\"type\":\"execute\"}\n")
            .unwrap();
        for _ in 0..2 {
            let err = worker.receive(until).unwrap().unwrap();
            assert_eq!(err["event"], "error");
            assert_eq!(err["ename"], "ProtocolError");
            assert!(err["id"].is_null());
        }
        worker
            .send(
                json!({"type":"execute","id":5,"code":"x=42\nrlm.goal()"}),
                until,
            )
            .unwrap();
        let event = worker.receive(until).unwrap().unwrap();
        assert_eq!(event["event"], "host_request");
        assert_eq!(event["id"], "hr_1");
        // Deliberately withhold the host reply and use only the out-of-band request.
        worker
            .send(json!({"type":"interrupt","id":5}), until)
            .unwrap();
        let err = worker.receive(until).unwrap().unwrap();
        assert_eq!(err["ename"], "KeyboardInterrupt");
        let done = worker.receive(until).unwrap().unwrap();
        assert_eq!(done["event"], "done");
        assert_eq!(done["id"], 5);
        repl.worker = Some(worker);
        assert_eq!(run(&mut repl, "x").result.as_deref(), Some("42"));
    }
}
