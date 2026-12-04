"""Summarize Flash-Next forward ranges in an Nsight Systems CUDA SQLite export."""
import argparse
import sqlite3
from pathlib import Path

KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
COPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"
API = "CUPTI_ACTIVITY_KIND_RUNTIME"


def union_ns(intervals):
    total = last = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total


def report(db, start, end, tiles):
    bounds = (start, end)
    within = "start >= ? AND end <= ?"
    print(f"\n{tiles} input tile(s), {(end - start) / 1e6:.3f} ms wall")
    activity = []
    kernels = []
    for name in (KERNEL, COPY, MEMSET):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
            continue
        spans = db.execute(f"SELECT start,end FROM {name} WHERE {within}", bounds).fetchall()
        print(f"{name}  {len(spans)} calls, {union_ns(spans) / 1e6:.3f} ms")
        activity.extend(spans)
        if name == KERNEL:
            kernels = spans
    print(f"GPU idle  {(end - start - union_ns(activity)) / 1e6:.3f} ms")
    copies = db.execute(f"SELECT start,end,bytes FROM {COPY} WHERE {within} "
                        "AND copyKind=1 AND bytes IN (512000,614400)", bounds).fetchall()
    dma = [(a, b) for a, b, _ in copies]
    active = union_ns(dma)
    exposed = union_ns(kernels + dma) - union_ns(kernels)
    print(f"Expert H2D  {sum(c[2] for c in copies)} bytes, {active / 1e6:.3f} ms, "
          f"{exposed / 1e6:.3f} ms outside kernels")
    scale = db.execute(f"SELECT start,end,bytes FROM {COPY} WHERE {within} "
                       "AND copyKind=1 AND bytes IN (1280,5120)", bounds).fetchall()
    with_scale = dma + [(a, b) for a, b, _ in scale]
    exposed_with_scale = union_ns(kernels + with_scale) - union_ns(kernels)
    print(f"Expert H2D including scale-size copies  {sum(c[2] for c in copies + scale)} bytes, "
          f"{union_ns(with_scale) / 1e6:.3f} ms, {exposed_with_scale / 1e6:.3f} ms outside kernels")
    for table, key in ((KERNEL, "shortName"), (API, "nameId")):
        rows = db.execute(f"SELECT s.value,COUNT(*),SUM(a.end-a.start)*1e-6 AS ms "
                          f"FROM {table} a JOIN StringIds s ON a.{key}=s.id "
                          "WHERE a.start >= ? AND a.end <= ? GROUP BY s.value ORDER BY ms DESC LIMIT 12", bounds)
        for name, calls, ms in rows:
            print(f"{ms:10.3f} ms  {calls:6d}  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        starts = [r[0] for r in db.execute(f"SELECT k.start FROM {KERNEL} k "
                  "JOIN StringIds s ON k.shortName=s.id WHERE s.value='q4_expand' ORDER BY k.start")]
        ends = db.execute(f"SELECT start,end FROM {COPY} WHERE copyKind=2 AND bytes=248320*4 ORDER BY start")
        previous = -1
        ranges = 0
        for copy_start, copy_end in ends:
            tiles = [t for t in starts if previous < t < copy_start]
            if tiles:
                report(db, tiles[0], copy_end, len(tiles))
                ranges += 1
            previous = copy_end
        if not ranges:
            parser.error("no interval from q4_expand to a full-vocabulary FP32 download")


if __name__ == "__main__":
    main()
