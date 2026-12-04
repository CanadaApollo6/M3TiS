#!/usr/bin/env python3
"""Compare a local model bundle with the complete file tree at one Hub commit."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def hf_json(*args):
    return json.loads(subprocess.check_output(["uvx", "hf", *args, "--json"]))


def verify(repo, directory):
    info = hf_json("models", "info", repo, "--expand", "sha,private")
    tree = hf_json("models", "ls", repo, "-R", "--revision", info["sha"])
    remote = {entry["path"]: entry for entry in tree if "size" in entry
              and not entry["path"].startswith(".m3tis-download.")}
    local = {
        path.relative_to(directory).as_posix(): path
        for path in directory.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(directory).parts
        and not path.relative_to(directory).as_posix().startswith(".m3tis-download.")
    }
    report = {"repo": repo, "revision": info["sha"], "public": not info["private"],
              "total_bytes": sum(f["size"] for f in remote.values()), "files": {}}
    for name in sorted(remote.keys() | local.keys()):
        entry, path = remote.get(name), local.get(name)
        row = report["files"][name] = {}
        if entry:
            row["remote_bytes"] = entry["size"]
            lfs = entry.get("lfs")
            algorithm = "sha256" if lfs else "git_blob_sha1"
            row["algorithm"] = algorithm
            row["remote_digest"] = lfs["sha256"] if lfs else entry["blob_id"]
        if path:
            row["local_bytes"] = path.stat().st_size
        if entry and path:
            with path.open("rb") as stream:
                if lfs:
                    digest = hashlib.file_digest(stream, "sha256")
                else:
                    digest = hashlib.sha1(f"blob {row['local_bytes']}\0".encode())
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
            row["local_digest"] = digest.hexdigest()
        row["match"] = bool(entry and path and row["remote_bytes"] == row["local_bytes"]
                            and row["remote_digest"] == row["local_digest"])
    report["match"] = all(row["match"] for row in report["files"].values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = verify(args.repo, args.directory)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["match"] else 1)
