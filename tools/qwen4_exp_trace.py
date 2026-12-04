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
    # A mapped-memory wait is a GPU kernel. A transfer concurrent only with a
    # waiting block does not overlap useful model computation.
    waits = db.execute(
        f"SELECT k.start,k.end FROM {KERNEL} k JOIN StringIds s ON k.shortName=s.id "
        "WHERE k.start>=? AND k.end<=? AND s.value='q4_wait_routes'", bounds
    ).fetchall()
    if waits:
        waiting = set(waits)
        kernels = [span for span in kernels if span not in waiting]
        print(f"Router waits  {len(waits)} calls, {union_ns(waits) / 1e6:.3f} ms; "
              f"useful kernels {union_ns(kernels) / 1e6:.3f} ms")
    copies = db.execute(f"SELECT start,end,bytes FROM {COPY} WHERE {within} "
                        "AND copyKind=1 AND bytes IN (512000,614400)", bounds).fetchall()
    # Nsight may emit one activity for all nine copies in cuMemcpyBatchAsync_v2,
    # or split the three trellises from the six scale arrays. Distinguish batch
    # submissions from other transfers of the same size by their driver call.
    packed_sizes = {1_536_000: 1_536_000, 1_843_200: 1_843_200,
                    1_555_200: 1_536_000, 1_862_400: 1_843_200, 19_200: 0}
    batch = db.execute(
        f"SELECT c.start,c.end,c.bytes FROM {COPY} c JOIN {API} a "
        "ON c.correlationId=a.correlationId AND (c.globalPid >> 24)=(a.globalTid >> 24) "
        "JOIN StringIds s ON s.id=a.nameId WHERE c.start>=? AND c.end<=? "
        "AND c.copyKind=1 AND s.value LIKE 'cuMemcpyBatchAsync%'",
        bounds,
    ).fetchall()
    combined = [(a, b, size, packed_sizes[size]) for a, b, size in batch if size in packed_sizes]
    dma = [(a, b) for a, b, _ in copies] + [(a, b) for a, b, _, trellis in combined if trellis]
    active = union_ns(dma)
    exposed = union_ns(kernels + dma) - union_ns(kernels)
    trellises = sum(c[2] for c in copies) + sum(c[3] for c in combined)
    print(f"Expert H2D  {trellises} bytes, {active / 1e6:.3f} ms, "
          f"{exposed / 1e6:.3f} ms outside useful kernels")
    if any(size != trellis and trellis for _, _, size, trellis in combined):
        print("The trellis intervals include scales submitted in the same copy batch.")
    scale = db.execute(f"SELECT start,end,bytes FROM {COPY} WHERE {within} "
                       "AND copyKind=1 AND bytes IN (1280,5120)", bounds).fetchall()
    with_scale = [(a, b) for a, b, _ in copies + scale] + [(a, b) for a, b, _, _ in combined]
    exposed_with_scale = union_ns(kernels + with_scale) - union_ns(kernels)
    all_bytes = sum(c[2] for c in copies + scale) + sum(c[2] for c in combined)
    print(f"Expert H2D including scale-size copies  {all_bytes} bytes, "
          f"{union_ns(with_scale) / 1e6:.3f} ms, {exposed_with_scale / 1e6:.3f} ms outside useful kernels")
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
        # A greedy forward copies one ID after the device reduction. Other sampling
        # modes and correctness probes copy the full FP32 vocabulary.
        ends = list(db.execute(f"SELECT start,end FROM {COPY} WHERE copyKind=2 AND bytes=248320*4"))
        for (reduced,) in db.execute(f"SELECT k.end FROM {KERNEL} k JOIN StringIds s ON k.shortName=s.id "
                                     "WHERE s.value='m3tis_qwen35_argmax_reduce_f32'"):
            winner = db.execute(f"SELECT start,end FROM {COPY} WHERE copyKind=2 AND bytes=4 "
                                "AND start>=? ORDER BY start LIMIT 1", (reduced,)).fetchone()
            if winner:
                ends.append(winner)
        ends.sort()
        previous = -1
        ranges = 0
        for copy_start, copy_end in ends:
            tiles = [t for t in starts if previous < t < copy_start]
            if tiles:
                report(db, tiles[0], copy_end, len(tiles))
                ranges += 1
            previous = copy_end
        if not ranges:
            parser.error("no interval from q4_expand to downloaded scores or a greedy winner")


if __name__ == "__main__":
    main()
