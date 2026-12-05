"""Summarize Flash-Next forward ranges in an Nsight Systems CUDA SQLite export."""
import argparse
import sqlite3
from pathlib import Path

KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
COPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"
API = "CUPTI_ACTIVITY_KIND_RUNTIME"
WAIT_KERNELS = {"q4_wait_routes": "Router waits", "q4_receive_ngram": "N-gram receives"}


def union_ns(intervals):
    total = last = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total


def index_capture(db):
    # An Nsight export has no activity indexes. Build narrow temporary tables so a
    # 128-step report reads just its current time window. The capture stays read-only.
    columns = {KERNEL: "start,end,shortName", COPY: "start,end,bytes,copyKind,correlationId,globalPid",
               MEMSET: "start,end", API: "start,end,nameId,correlationId,globalTid"}
    for table, fields in columns.items():
        if db.execute("SELECT 1 FROM main.sqlite_master WHERE name=?", (table,)).fetchone():
            db.execute(f"CREATE TEMP TABLE {table} AS SELECT {fields} FROM main.{table}")
            db.execute(f"CREATE INDEX temp.time_{table} ON {table}(start)")
    db.execute(f"CREATE TEMP TABLE batch_calls AS SELECT a.correlationId, a.globalTid >> 24 AS process "
               f"FROM {API} a JOIN StringIds s ON a.nameId=s.id WHERE s.value LIKE 'cuMemcpyBatchAsync%'")
    db.execute("CREATE INDEX temp.batch_correlation ON batch_calls(correlationId, process)")


def report(db, start, end, tiles):
    bounds = (start, end)
    within = "start BETWEEN ?1 AND ?2 AND end <= ?2"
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
    # A mapped-memory wait runs on the GPU. Count a transfer overlapping only
    # a polling block as exposed. The n-gram receiver also copies 2,592 bytes
    # after the flag arrives. Excluding that complete kernel is conservative.
    waiting = []
    for symbol, label in WAIT_KERNELS.items():
        spans = db.execute(
            f"SELECT k.start,k.end FROM {KERNEL} k JOIN StringIds s ON k.shortName=s.id "
            "WHERE k.start BETWEEN ?1 AND ?2 AND k.end<=?2 AND s.value=?", (*bounds, symbol),
        ).fetchall()
        if spans:
            waiting.extend(spans)
            print(f"{label}  {len(spans)} calls, {union_ns(spans) / 1e6:.3f} ms")
    if waiting:
        waits = set(waiting)
        kernels = [span for span in kernels if span not in waits]
        print(f"useful kernels {union_ns(kernels) / 1e6:.3f} ms")
    copies = db.execute(f"SELECT start,end,bytes FROM {COPY} WHERE {within} "
                        "AND copyKind=1 AND bytes IN (512000,614400)", bounds).fetchall()
    # Nsight may emit one activity for all nine copies in cuMemcpyBatchAsync_v2,
    # or split the three trellises from the six scale arrays. Distinguish batch
    # submissions from other transfers of the same size by their driver call.
    packed_sizes = {1_536_000: 1_536_000, 1_843_200: 1_843_200,
                    1_555_200: 1_536_000, 1_862_400: 1_843_200, 19_200: 0}
    batch = db.execute(
        f"SELECT c.start,c.end,c.bytes FROM {COPY} c JOIN batch_calls b "
        "ON c.correlationId=b.correlationId AND (c.globalPid >> 24)=b.process "
        "WHERE c.start BETWEEN ?1 AND ?2 AND c.end<=?2 AND c.copyKind=1",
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
    # Writeback first preserves each displaced trellis in a D2D staging slot.
    # The driver can report the three components separately or combine their
    # independent transfers into one batch on the download stream.
    for direction, kind in (("D2D", 8), ("D2H", 2)):
        moved = db.execute(
            f"SELECT c.start,c.end,c.bytes FROM {COPY} c WHERE c.start BETWEEN ?1 AND ?2 AND c.end<=?2 "
            "AND c.copyKind=? AND (c.bytes IN (512000,614400) OR (c.bytes IN (1536000,1843200) "
            "AND EXISTS (SELECT 1 FROM batch_calls b WHERE b.correlationId=c.correlationId "
            "AND b.process=(c.globalPid >> 24))))",
            (*bounds, kind),
        ).fetchall()
        if moved:
            spans = [(a, b) for a, b, _ in moved]
            active_ns = union_ns(spans)
            shared_ns = union_ns(with_scale) + active_ns - union_ns(with_scale + spans)
            outside = union_ns(kernels + spans) - union_ns(kernels)
            print(f"Expert {direction}  {sum(r[2] for r in moved)} bytes, {active_ns / 1e6:.3f} ms, "
                  f"{shared_ns / 1e6:.3f} ms concurrent with H2D, "
                  f"{outside / 1e6:.3f} ms outside useful kernels")
    for table, key in ((KERNEL, "shortName"), (API, "nameId")):
        rows = db.execute(f"SELECT s.value,COUNT(*),SUM(a.end-a.start)*1e-6 AS ms "
                          f"FROM {table} a JOIN StringIds s ON a.{key}=s.id "
                          "WHERE a.start BETWEEN ?1 AND ?2 AND a.end<=?2 GROUP BY s.value ORDER BY ms DESC LIMIT 12", bounds)
        for name, calls, ms in rows:
            print(f"{ms:10.3f} ms  {calls:6d}  {name}")
    return all_bytes, union_ns(with_scale), exposed_with_scale


def decode_spans(db, forwards, steps):
    """Compare sparse and dense attention over every measured generation step."""
    if steps < 1 or len(forwards) % (steps + 1):
        raise ValueError("each request must contain one prefill followed by the specified number of decode forwards")
    attention = ("q4_index_", "q4_index1_", "m3tis_qwen4_dense_one", "m3tis_qwen35_gqa_attend_gated",
                 "m3tis_qwen4_sparse_", "m3tis_qwen4_gather_values")
    print("\nMean GPU timeline milliseconds per decode forward.")
    print("| Request | Steps | Forward | Attention and index | All useful kernels | "
          "Expert H2D outside useful kernels | Other time inside forward | Gap between forwards |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for base in range(0, len(forwards), steps + 1):
        # Each public request starts with a prefill, even when only one tile is needed.
        generation = forwards[base + 1:base + steps + 1]
        total_wall = total_attention = total_useful = total_exposed = 0
        gap = sum(b[0] - a[1] for a, b in zip(generation, generation[1:]))
        for start, end, exposed in generation:
            kernels = db.execute(
                f"SELECT k.start,k.end,s.value FROM {KERNEL} k JOIN StringIds s ON k.shortName=s.id "
                "WHERE k.start BETWEEN ?1 AND ?2 AND k.end<=?2", (start, end),
            ).fetchall()
            useful = union_ns((a, b) for a, b, name in kernels if name not in WAIT_KERNELS)
            attend = union_ns((a, b) for a, b, name in kernels if name.startswith(attention))
            if not 0 < attend <= useful or useful + exposed > end - start:
                raise ValueError("invalid attention or transfer time for the decode window")
            total_wall += end - start
            total_attention += attend
            total_useful += useful
            total_exposed += exposed
        values = [total_wall, total_attention, total_useful, total_exposed,
                  total_wall - total_useful - total_exposed]
        times = " | ".join(f"{value / steps / 1e6:.3f}" for value in values)
        average_gap = f"{gap / (steps - 1) / 1e6:.3f}" if steps > 1 else "—"
        print(f"| {1 + base // (steps + 1)} | {steps} | {times} | {average_gap} |")


def decode_budget(db, bounds, context, expert_dma):
    """Compare the final singleton kernel times with this checkpoint's useful payload."""
    rows = db.execute(
        f"SELECT s.value,COUNT(*),SUM(k.end-k.start)*1e-6 FROM {KERNEL} k "
        "JOIN StringIds s ON k.shortName=s.id WHERE k.start BETWEEN ?1 AND ?2 AND k.end<=?2 GROUP BY s.value",
        bounds,
    ).fetchall()

    def counts(prefix):
        chosen = [(count, ms) for name, count, ms in rows if name.startswith(prefix)]
        return sum(count for count, _ in chosen), sum(ms for _, ms in chosen)

    # These formulas use the 6-bit dense trellises and FP16 HC weights in
    # Flash-Next. Require the observed projection schedule before assigning bytes.
    if counts("m3tis_exl3_dense_m1_k12")[0] != 192 or counts("m3tis_exl3_pair_mul1")[0] != 60:
        raise ValueError("the last forward did not execute the paired Flash-Next singleton schedule")
    d, wide, rank = 2560, 10240, 320
    dense = 36 * d * (wide + 6144) + 48 * 6144 * d + 12 * d * (12288 + 640) + 48 * 640 * d
    pair = 2 * d * (48 * 640 + 12 * 512)
    low_rank = 97 * wide * rank * 2
    small = (36 * 2 * 48 + 48) * d * 2
    router_ple = (48 * 512 + wide + d) * d * 2
    selected = min(context, 2048 + context % 4)
    kv_plane = 12 * 2 * 256 * selected * 2
    parts = [
        ("Dense split-K trellises", "m3tis_exl3_dense_m1_k12", dense * 3 // 4),
        ("LM head trellis", "m3tis_exl3_dense_m8_k12", d * 248320 * 3 // 4),
        ("Paired dense trellises", "m3tis_exl3_pair_mul1", pair * 3 // 4),
        ("Routed trellises", "m3tis_exl3_grouped_mul1", 761856000),
        ("HC down and inject weights", "q4_hc_vec", low_rank + 96 * 4 * wide * 2),
        ("HC up weights", "q4_up_mix", low_rank),
        ("GDN recurrent state read plus write", "m3tis_qwen35_gdn_step", 36 * 48 * 128 * 128 * 8),
    ]
    if counts("q4_small_projections")[0]:
        parts += [("GDN A/B and shared gate weights", "q4_small_projections", small),
                  ("Router and PLE weights", "q4_linear", router_ple)]
    else:
        parts += [("Router, PLE, GDN A/B and shared gate weights", "q4_linear", router_ple + small)]
    if counts("m3tis_qwen4_sparse_dots")[0]:
        parts += [("Selected unique keys", "m3tis_qwen4_sparse_dots", kv_plane),
                  ("Selected unique values", ("m3tis_qwen4_sparse_weighted", "m3tis_qwen4_gather_values"), kv_plane),
                  ("Pooled index keys", "q4_index_scores", context // 4 * 12 * 128 * 2)]
    # The dense count includes all resident checkpoint tensors. Count a routed
    # expert's three trellises and six scale vectors once, and read + write its
    # recurrent state. Each selected KV vector is shared by twelve query heads.
    dense_bytes = 4_174_004_736
    routed = 761_856_000 + 480 * 19_200
    recurrent = 36 * 48 * 128 * 128 * 8
    index = context // 4 * 12 * 128 * 2 if context > 2051 else 0
    useful = dense_bytes + routed + recurrent + 2 * kv_plane + index
    copied, active_ns, exposed_ns = expert_dma
    exposure = exposed_ns / active_ns if active_ns else 0.
    device_secs = useful / 936e9
    pci_secs = copied / 22.7e9 * exposure
    print(f"\nSingle-step bandwidth model at context {context}: {useful:,} device bytes, "
          f"{copied:,} H2D bytes including scale-size copies, {exposure:.1%} of DMA exposed.")
    print(f"Device floor {1e3 * device_secs:.3f} ms at 936 GB/s; exposed H2D "
          f"{1e3 * pci_secs:.3f} ms at 22.7 GB/s; combined ceiling "
          f"{1 / (device_secs + pci_secs):.1f} tok/s.")
    print("\nFinal one-token forward. Unique weight and state bytes per operator.")
    print("| Operator | Useful MB | Kernel ms | Useful GB/s | Fraction of 936 GB/s |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, prefix, payload in parts:
        calls, ms = counts(prefix)
        if calls:
            rate = payload / (ms * 1e6)
            print(f"| {label} | {payload / 1e6:.2f} | {ms:.3f} | {rate:.1f} | {rate / 936:.1%} |")

    host_calls(db, bounds, "the final step")


def host_calls(db, bounds, phase):
    calls = db.execute(
        f"SELECT s.value,COUNT(*),SUM(MIN(a.end,?2)-MAX(a.start,?1))*1e-6 FROM {API} a "
        "JOIN StringIds s ON a.nameId=s.id "
        "WHERE a.start<?2 AND a.end>?1 GROUP BY s.value", bounds,
    ).fetchall()
    groups = [
        ("Graph launches", ("cuGraphLaunch",)),
        ("Individual kernel launches", ("cuLaunchKernel", "cuLaunchCooperativeKernel")),
        ("Device allocations", ("cuMemAlloc_v", "cuMemAllocAsync", "cuMemAllocFromPoolAsync")),
        ("Device frees", ("cuMemFree_v", "cuMemFreeAsync")),
        ("Device-to-host copies", ("cuMemcpyDtoH",)),
        ("Stream or event synchronization", ("cuStreamSynchronize", "cuEventSynchronize", "cuCtxSynchronize")),
        ("Stream queries", ("cuStreamQuery",)),
        ("Stream event dependencies", ("cuStreamWaitEvent",)),
    ]
    print(f"\nCUDA driver calls overlapping {phase}. Host durations are clipped to the interval and can overlap GPU work.")
    print("| API operation | Calls | Host ms within interval |")
    print("| --- | ---: | ---: |")
    for label, prefixes in groups:
        selected = [(count, ms) for name, count, ms in calls if name.startswith(prefixes)]
        print(f"| {label} | {sum(count for count, _ in selected)} | {sum(ms for _, ms in selected):.3f} |")


def prefill_host_waits(db, bounds):
    # A synchronous free can merely expose earlier GPU work to the host.
    # Measure how much of the forward had neither a kernel nor a device copy
    # in progress while the host was inside an allocation or free.
    activity = []
    for name in (KERNEL, COPY, MEMSET):
        if db.execute("SELECT 1 FROM main.sqlite_master WHERE name=?", (name,)).fetchone():
            activity.extend(db.execute(
                f"SELECT MAX(start,?1),MIN(end,?2) FROM {name} WHERE start<?2 AND end>?1", bounds,
            ))
    allocator = db.execute(
        f"SELECT MAX(a.start,?1),MIN(a.end,?2) FROM {API} a JOIN StringIds s ON a.nameId=s.id "
        "WHERE a.start<?2 AND a.end>?1 AND (s.value GLOB 'cuMemAlloc_v*' OR "
        "s.value GLOB 'cuMemAllocAsync*' OR s.value GLOB 'cuMemAllocFromPoolAsync*' OR "
        "s.value GLOB 'cuMemFree_v*' OR s.value GLOB 'cuMemFreeAsync*')", bounds,
    ).fetchall()
    active_ns = union_ns(activity)
    idle = union_ns(activity + allocator) - active_ns
    print(f"\nAllocator API intervals occupied {union_ns(allocator) / 1e6:.3f} ms of wall time, "
          f"including {idle / 1e6:.3f} ms with no kernel, copy or memset active.")

    # A pageable route download and a pinned writeback can use the same driver
    # API. Match the host call to its GPU copy using the process and correlation.
    sizes = {}
    for call, process, size in db.execute(
        f"SELECT correlationId,globalPid >> 24,bytes FROM {COPY} "
        "WHERE start BETWEEN ?1 AND ?2 AND copyKind=2", bounds,
    ):
        key = (call, process)
        sizes[key] = sizes.get(key, 0) + size
    reads = {}
    for call, process, start, end in db.execute(
        f"SELECT correlationId,globalTid >> 24,MAX(a.start,?1),MIN(a.end,?2) FROM {API} a "
        "JOIN StringIds s ON a.nameId=s.id WHERE a.start<?2 AND a.end>?1 "
        "AND s.value LIKE 'cuMemcpyDtoH%'", bounds,
    ):
        size = sizes.get((call, process))
        reads.setdefault(size, []).append((start, end))
    print("\nDevice-to-host driver calls grouped by correlated GPU copy payload.")
    print("| Bytes per call | Calls | Host ms | GPU idle during calls, ms |")
    print("| ---: | ---: | ---: | ---: |")
    for size, spans in sorted(reads.items(), key=lambda item: union_ns(item[1]), reverse=True):
        idle = union_ns(activity + spans) - active_ns
        size_label = f"{size:,}" if size is not None else "Unmatched"
        print(f"| {size_label} | {len(spans):,} | {union_ns(spans) / 1e6:.3f} | {idle / 1e6:.3f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--decode-budget", metavar="CONTEXT", type=int,
                        help="report useful bytes and kernel times for the final one-token forward "
                             "at this context length (paired Flash-Next schedule)")
    parser.add_argument("--prefill-host-calls", action="store_true",
                        help="report launch, allocation and synchronization calls during the first prefill")
    parser.add_argument("--decode-span", metavar="STEPS", type=int,
                        help="average attention, useful kernels and uncovered expert transfers over each "
                             "complete request with this many executed decode forwards")
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        index_capture(db)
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
        forwards = []
        first = None
        for copy_start, copy_end in ends:
            tiles = [t for t in starts if previous < t < copy_start]
            if tiles:
                last = (tiles[0], copy_end)
                if first is None:
                    first = last
                expert_dma = report(db, *last, len(tiles))
                if args.decode_span is not None:
                    forwards.append((*last, expert_dma[2]))
                ranges += 1
            previous = copy_end
        if not ranges:
            parser.error("no interval from q4_expand to downloaded scores or a greedy winner")
        if args.decode_span is not None:
            try:
                decode_spans(db, forwards, args.decode_span)
            except ValueError as error:
                parser.error(str(error))
        if args.prefill_host_calls:
            host_calls(db, first, "the first prefill")
            prefill_host_waits(db, first)
        if args.decode_budget is not None:
            if args.decode_budget <= 0:
                parser.error("context must be positive")
            try:
                decode_budget(db, last, args.decode_budget, expert_dma)
            except ValueError as error:
                parser.error(str(error))


if __name__ == "__main__":
    main()
