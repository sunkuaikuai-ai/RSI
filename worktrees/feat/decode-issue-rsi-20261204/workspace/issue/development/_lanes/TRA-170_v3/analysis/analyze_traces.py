import glob
import gzip
import json
import os
from collections import Counter, defaultdict

TRACE_DIR = "/tmp/tra170_dev/inspect/profiles"


def load_trace(path):
    with gzip.open(path, "rt") as fp:
        return json.load(fp)["traceEvents"]


def find_step_windows(events):
    # Identify steps from top-level Worker/execute_model or Step annotations or gaps > 20ms between GPU/CPU bursts.
    # Let's check user_annotations and cpu_ops first.
    uann = [
        e for e in events
        if e.get("cat") == "user_annotation" and e.get("ph") == "X"
    ]
    uann_names = Counter(e.get("name") for e in uann)
    return uann, uann_names


def analyze_rank_steps(rank, events):
    # Find main CPU pid (highest count of cpu_op)
    cpu_ops = [e for e in events if e.get("cat") == "cpu_op" and e.get("ph") == "X"]
    runtimes = [e for e in events if e.get("cat") == "cuda_runtime" and e.get("ph") == "X"]
    uanns = [e for e in events if e.get("cat") == "user_annotation" and e.get("ph") == "X"]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    memcpys = [e for e in events if e.get("cat") == "gpu_memcpy" and e.get("ph") == "X"]

    pid_counts = Counter((e.get("pid"), e.get("tid")) for e in cpu_ops)
    main_pid, main_tid = pid_counts.most_common(1)[0][0]
    rt_tids = Counter((e.get("pid"), e.get("tid")) for e in runtimes).most_common(10)

    # Identify step boundaries: in vLLM profiler traces, large CPU idle gaps (> 50ms) or root model_runner execute_model or record_function?
    # Let's print user_annotation names and see what marks steps, plus cluster cpu_ops by idle gap > 25ms on main_tid.
    main_ops = sorted(
        [e for e in cpu_ops if e.get("pid") == main_pid and e.get("tid") == main_tid],
        key=lambda e: (e["ts"], -e.get("dur", 0)),
    )
    return {
        "main_pid": main_pid,
        "main_tid": main_tid,
        "cpu_tid_counts": pid_counts.most_common(10),
        "rt_tid_counts": rt_tids,
        "uann_counts": Counter(e.get("name") for e in uanns).most_common(30),
        "cpu_ops": cpu_ops,
        "runtimes": runtimes,
        "uanns": uanns,
        "kernels": kernels,
        "memcpys": memcpys,
    }


def main():
    paths = sorted(glob.glob(f"{TRACE_DIR}/*rank*.pt.trace.json.gz"))
    rank_data = {}
    global_min_ts = None
    for p in paths:
        # extract rank
        base = os.path.basename(p)
        rank = int(base.split("_rank")[1].split(".")[0])
        ev = load_trace(p)
        info = analyze_rank_steps(rank, ev)
        rank_data[rank] = info
        ts0 = min(e["ts"] for e in ev if "ts" in e and e["ts"] > 0)
        if global_min_ts is None or ts0 < global_min_ts:
            global_min_ts = ts0

    print(f"global_min_ts = {global_min_ts}")
    for r in sorted(rank_data):
        info = rank_data[r]
        print(f"Rank {r}: main=({info['main_pid']},{info['main_tid']}) cpu_tids={info['cpu_tid_counts']} rt_tids={info['rt_tid_counts'][:5]}")
    print("\nRank 2 user_annotations:", rank_data[2]["uann_counts"])

    # Let's segment steps using main thread cuda_runtime/cpu_op timeline gaps > 30ms on Rank 2 and compare to all ranks
    r2_all_cpu = sorted(
        [e for e in (rank_data[2]["cpu_ops"] + rank_data[2]["runtimes"] + rank_data[2]["uanns"])
         if e.get("tid") == rank_data[2]["main_tid"]],
        key=lambda e: (e["ts"], -e.get("dur", 0)),
    )
    # Compute step segments by scanning top-level intervals on main_tid
    def get_step_starts(info, gap_us=30000):
        mtid = info["main_tid"]
        evs = sorted(
            [e for e in (info["cpu_ops"] + info["runtimes"]) if e.get("tid") == mtid],
            key=lambda e: e["ts"],
        )
        steps = []
        cur_start = evs[0]["ts"]
        cur_end = evs[0]["ts"] + evs[0].get("dur", 0)
        for e in evs[1:]:
            s = e["ts"]
            en = s + e.get("dur", 0)
            if s - cur_end > gap_us:
                steps.append((cur_start, cur_end))
                cur_start = s
                cur_end = en
            else:
                if en > cur_end:
                    cur_end = en
        steps.append((cur_start, cur_end))
        return steps

    print("\n=== STEP WINDOWS PER RANK (ms rel global_min_ts) ===")
    rank_steps = {}
    for r in sorted(rank_data):
        st = get_step_starts(rank_data[r])
        rank_steps[r] = st
        s_str = ", ".join(f"[{ (a-global_min_ts)/1000:.2f}..{(b-global_min_ts)/1000:.2f} ({(b-a)/1000:.1f}ms)]" for a, b in st)
        print(f"R{r} ({len(st)} steps): {s_str}")

    # Now inspect t=0..30ms of EACH step on Rank 2 & Rank 4
    for r in (2, 4):
        info = rank_data[r]
        st = rank_steps[r]
        corr_to_kernel = {e["args"]["correlation"]: e for e in info["kernels"] + info["memcpys"] if "correlation" in e.get("args", {})}
        print(f"\n================ RANK {r} STEP-START DETAIL (first 30ms of each step) ================")
        for si, (sa, sb) in enumerate(st):
            print(f"\n--- R{r} Step {si}: window [{(sa-global_min_ts)/1000:.3f} .. {(sb-global_min_ts)/1000:.3f} ms] (dur={(sb-sa)/1000:.2f}ms) ---")
            win_evs = [
                e for e in (info["cpu_ops"] + info["runtimes"] + info["uanns"])
                if sa - 2000 <= e["ts"] <= sa + 35000
            ]
            win_evs.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
            # Print leaf cuda_runtime or large cpu_ops or gaps > 1.0ms on main_tid
            prev_end = sa
            shown = 0
            for e in win_evs:
                tid = e.get("tid")
                cat = e.get("cat")
                name = e.get("name", "")
                ts = e["ts"]
                dur = e.get("dur", 0)
                rel = (ts - sa) / 1000.0
                abs_rel = (ts - global_min_ts) / 1000.0
                gap = (ts - prev_end) / 1000.0
                if tid == info["main_tid"] and gap >= 0.8:
                    print(f"  *** MAIN-TID GAP {gap:.3f} ms at step+{ (prev_end-sa)/1000:.3f}..{rel:.3f} ms ***")
                corr = e.get("args", {}).get("correlation")
                kname = ""
                if corr in corr_to_kernel:
                    ke = corr_to_kernel[corr]
                    kname = f" -> GPU[{ke['cat']}:{ke['name'][:55]} dur={ke.get('dur',0)/1000:.3f}ms st={ke.get('tid')}]"
                interesting = (
                    tid != info["main_tid"]
                    or dur >= 400
                    or "Synchronize" in name
                    or "allgather" in name.lower()
                    or "all_gather" in name.lower()
                    or "alltoall" in name.lower()
                    or "all_to_all" in name.lower()
                    or "copy_" in name
                    or "gather" in name.lower()
                    or "hash" in name.lower()
                    or "engram" in name.lower()
                    or cat == "user_annotation"
                    or rel < 22.0
                )
                if interesting and shown < 140:
                    # collapse tiny cpu_ops < 100us if rel > 3ms unless gap or kernel sync
                    if cat == "cpu_op" and dur < 150 and rel > 3.0 and not kname and gap < 0.8 and "copy" not in name and "gather" not in name.lower():
                        pass
                    else:
                        print(f"  t=+{rel:7.3f}ms (g={abs_rel:8.3f}) tid={tid} [{cat}] {name[:60]} dur={dur/1000:.3f}ms{kname}")
                        shown += 1
                if tid == info["main_tid"] and ts + dur > prev_end:
                    # Only advance prev_end cleanly if not an outer wrapper? Actually track leaf activity vs nested!
                    pass
            # Better main_tid gap detector using merged intervals of tiny ops (leaf cpu_op + cuda_runtime)
            # Filter out outer wrapper cpu_ops by checking if child intervals cover them, or just check gaps between ANY cuda_runtime / leaf cpu_op (<5ms)
            # Wait: an unannotated pause inside a wrapper cpu_op (like c10d::_allgather_base_) or between python ops shows up as gaps between LEAF intervals!
            leaf_evs = [
                e for e in (info["cpu_ops"] + info["runtimes"])
                if e.get("tid") == info["main_tid"] and sa <= e["ts"] <= sa + 120000
            ]
            # Sort by start, find intervals where NO event starts/ends or check specifically gaps between cuda_runtime + leaf cpu_ops
            # Identify parent ops that enclose other events
            leaf_evs.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
            leaves = []
            # Stack to find true leaf events
            stack = []
            for e in leaf_evs:
                s, en = e["ts"], e["ts"] + e.get("dur", 0)
                while stack and stack[-1][1] <= s:
                    stack.pop()
                if stack:
                    stack[-1][2] = True  # parent has child
                node = [s, en, False, e]
                stack.append(node)
                leaves.append(node)
            true_leaves = [n[3] for n in leaves if not n[2]]
            true_leaves.sort(key=lambda e: e["ts"])
            print(f"  [Main-tid gaps >= 1.5ms in first 120ms of Step {si}]:")
            pe = sa
            prev_ev = None
            for e in true_leaves:
                s, en = e["ts"], e["ts"] + e.get("dur", 0)
                if s - pe >= 1500:
                    # Also find enclosing parent ops at midpoint
                    mid = (pe + s) / 2
                    enclosing = [x["name"] for x in leaf_evs if x["ts"] <= mid <= x["ts"] + x.get("dur", 0)]
                    pn = prev_ev["name"] if prev_ev else "START"
                    pc = prev_ev.get("cat") if prev_ev else ""
                    print(f"    GAP {(s-pe)/1000:6.3f}ms at +{(pe-sa)/1000:7.3f}..+{(s-sa)/1000:7.3f}ms | prev=({pc}:{pn[:35]}) -> next=({e.get('cat')}:{e['name'][:35]}) | enclosing={enclosing}")
                if en > pe:
                    pe = en
                    prev_ev = e


if __name__ == "__main__":
    main()
