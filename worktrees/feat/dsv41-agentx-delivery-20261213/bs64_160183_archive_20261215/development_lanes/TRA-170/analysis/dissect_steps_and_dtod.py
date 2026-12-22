import glob
import gzip
import json
import os
from collections import Counter, defaultdict

TRACE_DIR = "/tmp/tra170_dev/inspect/profiles"


def load_trace(path):
    with gzip.open(path, "rt") as fp:
        return json.load(fp)["traceEvents"]


def build_leaf_gaps(events, start_ts, end_ts, tid, min_gap_us=1500):
    evs = [
        e for e in events
        if e.get("tid") == tid
        and e.get("ph") == "X"
        and e.get("cat") in ("cpu_op", "cuda_runtime")
        and e["ts"] < end_ts
        and (e["ts"] + e.get("dur", 0)) > start_ts
    ]
    evs.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
    # Find leaf intervals (events with no strictly nested child of smaller or equal bounds)
    # Wait: even simpler, record ALL intervals (s, en) of cpu_op/cuda_runtime that have dur < 1000us or are cuda_runtime,
    # OR build a proper containment tree!
    n = len(evs)
    has_child = [False] * n
    stack = []
    for i, e in enumerate(evs):
        s, en = e["ts"], e["ts"] + e.get("dur", 0)
        while stack and stack[-1][1] <= s:
            stack.pop()
        if stack:
            # If current fits inside parent (allow slight rounding)
            if en <= stack[-1][1] + 5:
                has_child[stack[-1][0]] = True
        stack.append((i, en))
    leaves = [evs[i] for i in range(n) if not has_child[i]]
    leaves.sort(key=lambda e: e["ts"])

    gaps = []
    cur_end = start_ts
    prev_ev = None
    for e in leaves:
        s, en = e["ts"], e["ts"] + e.get("dur", 0)
        if s - cur_end >= min_gap_us:
            mid = (cur_end + s) / 2
            enc = [
                x["name"] for x in evs
                if x["ts"] <= mid <= (x["ts"] + x.get("dur", 0))
            ]
            gaps.append({
                "start": cur_end,
                "end": s,
                "dur_ms": (s - cur_end) / 1000.0,
                "prev": f"{prev_ev.get('cat')}:{prev_ev.get('name')}" if prev_ev else "STEP_START",
                "next": f"{e.get('cat')}:{e.get('name')}",
                "enclosing": enc,
            })
        if en > cur_end:
            cur_end = en
            prev_ev = e
    return gaps


def main():
    paths = sorted(glob.glob(f"{TRACE_DIR}/*rank*.pt.trace.json.gz"))
    rank_evs = {}
    global_min_ts = None
    for p in paths:
        rank = int(os.path.basename(p).split("_rank")[1].split(".")[0])
        evs = load_trace(p)
        rank_evs[rank] = evs
        ts0 = min(e["ts"] for e in evs if "ts" in e and e["ts"] > 0)
        if global_min_ts is None or ts0 < global_min_ts:
            global_min_ts = ts0

    # Collect execute_* annotations
    step_table = defaultdict(dict)
    main_tids = {}
    for r in sorted(rank_evs):
        evs = rank_evs[r]
        cpu_tids = Counter(e.get("tid") for e in evs if e.get("cat") == "cpu_op")
        main_tids[r] = cpu_tids.most_common(1)[0][0]
        execs = sorted(
            [e for e in evs if e.get("cat") == "user_annotation" and str(e.get("name", "")).startswith("execute_")],
            key=lambda e: e["ts"],
        )
        for i, ex in enumerate(execs):
            step_table[i][r] = (ex["name"], ex["ts"], ex.get("dur", 0))

    print("=== STEP WALL-CLOCK COMPARISON ACROSS RANKS (rel global_min_ts ms) ===")
    for si in sorted(step_table):
        names = set(v[0] for v in step_table[si].values())
        print(f"\nStep {si}: annotations={list(names)}")
        for r in range(8):
            if r in step_table[si]:
                nm, ts, dur = step_table[si][r]
                gaps = build_leaf_gaps(rank_evs[r], ts, ts + dur, main_tids[r], min_gap_us=2000)
                first60_gaps = [g for g in gaps if (g["start"] - ts) < 120000]
                g_str = ", ".join(
                    f"+{(g['start']-ts)/1000:.1f}ms:{g['dur_ms']:.2f}ms({g['enclosing'][-1] if g['enclosing'] else g['next'].split(':')[-1]})"
                    for g in first60_gaps[:12]
                )
                all_gap_ms = sum(g["dur_ms"] for g in gaps)
                f_gap_ms = sum(g["dur_ms"] for g in first60_gaps)
                print(f"  R{r}: start={(ts-global_min_ts)/1000:7.2f}ms dur={dur/1000:6.2f}ms | gaps>=2ms: total={all_gap_ms:6.2f}ms (n={len(gaps)}), first120ms={f_gap_ms:6.2f}ms (n={len(first60_gaps)}) | {g_str}")

    # Inspect exact event stream around t=+8..+28ms for Rank 2 Step 0, Step 1, Step 2, Step 6 and Rank 4 Step 0
    for r, si in [(2, 0), (2, 2), (2, 6), (4, 0)]:
        evs = rank_evs[r]
        nm, sa, sdur = step_table[si][r]
        corr_map = {
            e["args"]["correlation"]: e
            for e in evs
            if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            and "correlation" in e.get("args", {})
        }
        print(f"\n=== R{r} Step {si} ({nm[:45]}) GPU/CPU STREAM t=+0..30ms ===")
        # Show all cuda_runtime that launch a kernel/memcpy OR are Synchronize/Malloc/Stream/EventWait, plus any cpu_op >= 300us
        rt_and_big = [
            e for e in evs
            if e.get("ph") == "X"
            and sa <= e["ts"] <= sa + 35000
            and (
                (e.get("cat") == "cuda_runtime" and (
                    e.get("args", {}).get("correlation") in corr_map
                    or "Synchronize" in e.get("name", "")
                    or "Malloc" in e.get("name", "")
                    or "Free" in e.get("name", "")
                    or "WaitEvent" in e.get("name", "")
                    or e.get("dur", 0) >= 50
                ))
                or (e.get("cat") == "cpu_op" and (e.get("dur", 0) >= 400 or "allgather" in e.get("name", "").lower() or "all_to_all" in e.get("name", "").lower()))
                or (e.get("cat") == "user_annotation" and not e.get("name", "").startswith("execute_"))
            )
        ]
        rt_and_big.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
        for e in rt_and_big[:120]:
            rel = (e["ts"] - sa) / 1000.0
            dur = e.get("dur", 0) / 1000.0
            corr = e.get("args", {}).get("correlation")
            kinfo = ""
            if corr in corr_map:
                ke = corr_map[corr]
                k_rel = (ke["ts"] - sa) / 1000.0
                k_dur = ke.get("dur", 0) / 1000.0
                extra = f" bytes={ke.get('args',{}).get('bytes')}" if 'bytes' in ke.get('args',{}) else ""
                kinfo = f" -> GPU[{ke['cat']}:{ke['name'][:50]} @+{k_rel:.3f}ms dur={k_dur:.3f}ms st={ke.get('tid')}{extra}]"
            print(f"  +{rel:6.3f}ms tid={e.get('tid')} [{e.get('cat')}] {e.get('name')[:45]} dur={dur:.3f}ms{kinfo}")

    # Now attribute ALL gpu_memcpy in Rank 2 Step 0 and Rank 2 Step 2!
    for si in (0, 2):
        evs = rank_evs[2]
        nm, sa, sdur = step_table[si][2]
        sb = sa + sdur
        corr_to_cpu = {}
        for e in evs:
            if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and sa - 1000 <= e["ts"] <= sb + 1000:
                c = e.get("args", {}).get("correlation")
                if c is not None:
                    corr_to_cpu[c] = e

        cpu_ops = sorted(
            [e for e in evs if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation") and sa - 1000 <= e["ts"] <= sb + 1000],
            key=lambda e: (e["ts"], e.get("dur", 0)),
        )
        kernels = sorted(
            [e for e in evs if e.get("ph") == "X" and e.get("cat") == "kernel" and sa - 1000 <= e["ts"] <= sb + 1000],
            key=lambda e: e["ts"],
        )

        # Build index by tid for cpu_ops to find enclosing cpu_op stack of runtime event
        memcpys = sorted(
            [e for e in evs if e.get("ph") == "X" and e.get("cat") == "gpu_memcpy" and sa <= e["ts"] <= sb],
            key=lambda e: e["ts"],
        )
        print(f"\n=== RANK 2 STEP {si} GPU_MEMCPY ATTRIBUTION (total={len(memcpys)}) ===")
        groups = defaultdict(list)
        for m in memcpys:
            args = m.get("args", {})
            key = (m.get("name"), args.get("bytes"), m.get("tid"))
            c = args.get("correlation")
            rt = corr_to_cpu.get(c)
            stack = []
            if rt:
                rts = rt["ts"]
                stack = [
                    x["name"] for x in cpu_ops
                    if x.get("tid") == rt.get("tid") and x["ts"] <= rts <= (x["ts"] + x.get("dur", 0))
                    and not x["name"].startswith("execute_")
                ]
            # find prev & next kernel on same stream or global GPU around m["ts"]
            prev_k = None
            next_k = None
            mts = m["ts"]
            for k in kernels:
                if k["ts"] <= mts:
                    prev_k = k
                elif next_k is None:
                    next_k = k
                    break
            groups[key].append((
                (mts - sa) / 1000.0,
                m.get("dur", 0) / 1000.0,
                (rt["ts"] - sa) / 1000.0 if rt else -1,
                rt.get("name") if rt else "?",
                tuple(stack),
                prev_k["name"][:40] if prev_k else "NONE",
                next_k["name"][:40] if next_k else "NONE",
            ))
        for key, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), -(kv[0][1] or 0))):
            mname, nbytes, st = key
            tot_mb = (nbytes or 0) * len(items) / (1024 * 1024)
            tot_ms = sum(x[1] for x in items)
            stacks = Counter(x[4] for x in items).most_common(3)
            print(f"  [{mname}] bytes={nbytes} st={st} count={len(items)} totMB={tot_mb:.2f} totGPUms={tot_ms:.2f}")
            for sk, cnt in stacks:
                print(f"    stack(x{cnt}): {list(sk)}")
            for samp in items[:2]:
                print(f"    sample: gpu=+{samp[0]:.2f}ms dur={samp[1]:.3f}ms cpu=+{samp[2]:.2f}ms ({samp[3]}) | prevK={samp[5]} | nextK={samp[6]}")


if __name__ == "__main__":
    main()
