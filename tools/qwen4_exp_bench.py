"""Measure the release CLI, local HTTP server, or an Nsight trace on frozen prompts.

Run from the engine root in an environment with NumPy and Hugging Face tokenizers.
An invocation of forward-check opens a fresh pool. Its warm runs reset sequence state.
The HTTP cases share one server and expert pool, in the supplied order.
"""
import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def request(port, route, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as response:
        assert response.status == 200
        return json.load(response)


@contextlib.contextmanager
def server(command, port, log):
    with log.open("w") as outfile:
        proc = subprocess.Popen(
            [*command, "--host", "127.0.0.1", "--port", str(port)],
            stdout=outfile, stderr=subprocess.STDOUT, env={**os.environ, "M3TIS_QWEN4_TRAFFIC": "1"},
        )
        try:
            while proc.poll() is None:
                try:
                    request(port, "/health")
                    break
                except OSError:
                    time.sleep(0.5)
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}, see {log}")
            yield
        finally:
            proc.terminate()
            proc.wait()


def http_case(port, ids, tokenizer, limit, temperature):
    text = tokenizer.decode(ids, skip_special_tokens=False)
    assert tokenizer.encode(text, add_special_tokens=False).ids == ids
    before = request(port, "/stats")["totals"]["requests"]
    started = time.time()
    res = request(port, "/v1/completions", dict(prompt=text, max_tokens=limit, temperature=temperature, seed=42))
    finished = time.time()
    stats = request(port, "/stats")
    while stats["totals"]["requests"] == before:
        time.sleep(0.01)
        stats = request(port, "/stats")
    assert stats["totals"]["requests"] == before + 1
    usage = res["usage"]
    last = stats["last"]
    assert len(res["choices"]) == 1
    assert usage["prompt_tokens"] == last["prompt_tokens"] == len(ids)
    assert usage["completion_tokens"] == last["gen_tokens"]
    choice = res["choices"][0]
    return dict(usage=usage, last=last, finish=choice["finish_reason"], started_at=started, finished_at=finished,
                out_hash=hashlib.sha256(choice["text"].encode()).hexdigest())


RUN = re.compile(
    r"\[run #(\d+) \w+\] prefill=(\d+) tok \(([.\d]+) tok/s, cached=(\d+)\) "
    r"\| decode=(\d+) tok in [.\d]+s \(([.\d]+) tok/s\) \| finish=(\w+) "
    r"\| VRAM=(\d+)/(\d+) RAM=(\d+) NVMe=(\d+)"
)


def cli_case(command, ids, runs, limit, logits_temperature, logfile, profile):
    cmd = [*command, "--tokens", ",".join(map(str, ids)), "--max-tokens", str(limit),
           "--temp", str(logits_temperature), "--warm-runs", str(runs)]
    if profile:
        cmd = ["nsys", "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,osrt",
               "--cuda-graph-trace=node", "--force-overwrite=true", "--export=sqlite", "-o", str(logfile.with_suffix("")), *cmd]
    # Mark completed requests on the wall clock so a desktop GPU monitor can
    # be joined to each observation. Throughput still comes from the engine.
    completions = {}
    with logfile.open("w") as log, subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "M3TIS_QWEN4_TRAFFIC": "1"},
    ) as proc:
        for line in proc.stdout:
            log.write(line)
            match = RUN.search(line)
            if match:
                completions[int(match[1])] = time.time()
        if proc.wait():
            raise RuntimeError(f"{cmd[0]} exited {proc.returncode}, see {logfile}")
    raw = logfile.read_text()
    results = RUN.findall(raw)
    gens = re.findall(r"\[tokens #\d+\] (\[[^\]]*\])", raw)
    assert len(results) == len(gens) == runs, logfile
    for result, tokens in zip(results, gens):
        i, n, pf, cached, steps, dt, finish, hit, total, ram, disk = result
        gen = ast.literal_eval(tokens)
        assert int(n) == len(ids) and int(cached) == 0 and 0 <= int(hit) <= int(total)
        assert len(gen) == int(steps) + (finish == "length")
        assert all(0 <= v < 248320 for v in gen)
        yield dict(i=int(i), tokens=len(ids), pf=float(pf), steps=int(steps), dt=float(dt),
                   finish=finish, gen=gen, vhit=int(hit), total=int(total), ram=int(ram), disk=int(disk),
                   pid=proc.pid, finished_at=completions[int(i)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("tag", help="results subdirectory under --output")
    parser.add_argument("mode", choices=["cli", "server", "profile"])
    parser.add_argument("pool", choices=["default", "tier"])
    parser.add_argument("cases", nargs="+", choices=["short", *(f"p{i}" for i in range(5))])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=9)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--port", type=int, default=39073)
    parser.add_argument("--max-ctx", type=int, default=8192)
    parser.add_argument("--profile-rows", type=int, default=64, help="prefix length for Nsight mode")
    parser.add_argument("--vram-gib", type=float, help="override the selected VRAM pool")
    parser.add_argument("--ram-gib", type=float, help="override the selected host pool")
    parser.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prewarm-ram", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefill-batch", type=int, help="override the entry point default")
    parser.add_argument("--output", type=Path, default=Path("target/unit5"))
    parser.add_argument("--reference", type=Path, default=Path.home() / ".cache/m3tis/reference/qwen4_exp")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--weights", type=Path, default=Path.home() / "models/Qwen3.8-Flash-Next-exl3-2.68bpw")
    args = parser.parse_args()
    if args.limit < 1 or args.runs < 1:
        parser.error("--runs and --limit must be positive")
    out = args.output / args.tag
    out.mkdir(exist_ok=True, parents=True)
    pool = []
    for name, override, tier in (("--vram-gib", args.vram_gib, 14.1), ("--ram-gib", args.ram_gib, 22)):
        size = override if override is not None else (tier if args.pool == "tier" else None)
        if size is not None:
            pool.extend([name, str(size)])
    http = args.mode == "server"
    cmd = [str(args.binary.resolve()), "serve" if http else "forward-check", args.model,
           "--max-ctx", str(args.max_ctx), "--preset", "exact", "--no-drafter", *pool]
    if args.prefill_batch is not None:
        cmd.extend(["--prefill-batch", str(args.prefill_batch)])
    for option in ("prewarm", "prewarm_ram"):
        value = getattr(args, option)
        if value is not None:
            cmd.append(("--" if value else "--no-") + option.replace("_", "-"))
    tokenizer = Tokenizer.from_file(str(args.weights / "tokenizer.json")) if http else None
    service = server(cmd, args.port, out / f"server-{args.pool}.log") if http else contextlib.nullcontext()
    with (args.output / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with service, (out / "runs.jsonl").open("a") as results:
            for case in args.cases:
                fixture = "smoke2/p0" if case == "short" else f"agent/{case}"
                ids = np.load(args.reference / fixture / "tokens.npy").tolist()
                tag = f"{args.mode}-{args.pool}-{case}"
                if http:
                    rows = (dict(i=i, **http_case(args.port, ids, tokenizer, args.limit, args.temperature)) for i in range(args.runs))
                else:
                    profile = args.mode == "profile"
                    rows = cli_case(cmd, ids[:args.profile_rows] if profile else ids, args.runs, args.limit, args.temperature,
                                    out / f"{tag}.log", profile)
                for row in rows:
                    encoded = json.dumps(dict(tag=tag, **row))
                    print(encoded, file=results, flush=True)
                    print(encoded, flush=True)


if __name__ == "__main__":
    main()
