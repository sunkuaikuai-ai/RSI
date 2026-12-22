"""Audit completed TRA-135 runs and emit Markdown tables from their raw samples."""
import argparse
import gzip
import json
import re
from pathlib import Path
from statistics import median

SHAPES = (12, 18, 24, 30, 48)


def read_rows(log, rank, expected_shapes, samples):
    data = log.read_text()
    decoder = json.JSONDecoder()
    rows = {}
    # torchrun can concatenate two complete JSON objects on one line.
    for match in re.finditer(r'\{"(?:rank|m)":', data):
        row, _ = decoder.raw_decode(data[match.start():])
        if row.get("rank", 0) != rank:
            continue
        m = row["m"]
        assert m not in rows, (log, rank, m)
        assert row["replay_alloc"] == 0 and row["evict_mib"] == 96, (log, row)
        assert len(row["samples"]) == samples, (log, m)
        if isinstance(row["ms"], float):
            assert row["ms"] == median(row["samples"]), (log, m)
        rows[m] = row
    assert tuple(rows) == expected_shapes, (log, rank, rows.keys())
    return rows


def digests(log, pair=False):
    pattern = (r'outputs_sha256_rank ([01]) (\d+) \S+ ([0-9a-f]{64})' if pair
               else r'outputs_sha256 (\d+) \S+ ([0-9a-f]{64})')
    return sorted(re.findall(pattern, log.read_text()))


def ensure_status(folder, names):
    entries = dict(line.split() for line in (folder / "status.log").read_text().splitlines())
    for name in names:
        assert entries.get(name) == "0", (folder, name, entries)


def table(columns, rows):
    print("| " + " | ".join(columns) + " |")
    print("|" + "|".join(["---"] * len(columns)) + "|")
    for row in rows:
        print("| " + " | ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + " |")
    print()


def render(solo, pair, pair_chain):
    variants = ("base", "accepted")
    for folder in (pair, pair_chain):
        ensure_status(folder, variants)
    ensure_status(solo, [f"{v}_{op}" for v in variants for op in
                         ("bench_ab", "bench_ipc", "chain", "chain160", "hipprof")])
    for op, folder, hashes in (("chain", solo, 5), ("chain160", solo, 1), ("", pair_chain, 10)):
        names = [folder / (f"{v}_{op}.log" if op else f"{v}.log") for v in variants]
        a, b = [digests(name, not op) for name in names]
        assert len(a) == hashes and a == b, names

    print("### 单卡显式 Cold-L2，40 层，单位 ms\n")
    solo_rows = {}
    for v in variants:
        for op, samples in (("bench_ab", 11), ("bench_ipc", 11), ("chain", 15)):
            solo_rows[v, op] = read_rows(solo / f"{v}_{op}.log", 0, SHAPES, samples)
        assert all(row["oracle"] == ("saved" if v == "base" else "exact") and
                   row["world"] == 1 and row["rotation"] == 40 for row in solo_rows[v, "bench_ipc"].values())
    rows = []
    for m in SHAPES:
        ab = [solo_rows[v, "bench_ab"][m]["ms"] for v in variants]
        ipc = [solo_rows[v, "bench_ipc"][m]["ms"] for v in variants]
        wall = [solo_rows[v, "chain"][m]["ms"] for v in variants]
        rows.append([m, *[r["shared_solo"] for r in ab], *[r["layer_joined"] for r in ab],
                     *ipc, *wall, wall[0] - wall[1]])
    table(["M", "Shared 基线", "Shared 补丁", "双流微测基线", "双流微测补丁",
           "IPC 基线", "IPC 补丁", "链路基线", "链路补丁", "链路净省"], rows)
    wall160 = [read_rows(solo / f"{v}_chain160.log", 0, (24,), 15)[24]["ms"] for v in variants]
    table(["M=24", "aux 基线", "after_router 补丁", "净省"],
          [["160L", *wall160, wall160[0] - wall160[1]]])

    print("### 双卡显式 Cold-L2，40 层，单位 ms\n")
    for folder, op, samples in ((pair, "DeepEP IPC", 11), (pair_chain, "含跨卡 IPC 的链路", 15)):
        print(f"**{op}**\n")
        ranks = [read_rows(folder / f"{v}.log", rank, SHAPES, samples)
                 for v in variants for rank in (0, 1)]
        rows = []
        for m in SHAPES:
            rr = [r[m] for r in ranks]
            assert all(r["world"] == 2 for r in rr)
            if folder == pair:
                assert all(r["rotation"] == 40 for r in rr)
                assert [r["oracle"] for r in rr] == ["saved", "saved", "exact", "exact"]
            edges = [median(max(a, b) for a, b in zip(rr[i]["samples"], rr[i+1]["samples"]))
                     for i in (0, 2)]
            rows.append([m, *[r["ms"] for r in rr], *edges, edges[0] - edges[1]])
        table(["M", "基线 r0", "基线 r1", "补丁 r0", "补丁 r1", "基线逐轮较慢 rank",
               "补丁逐轮较慢 rank", "净省"], rows)

    print("### 单卡 hipprof，M=24、40 层，单位 ms\n")
    rows = []
    for v in variants:
        t = (solo / f"{v}_timeline.log").read_text()
        stats = json.loads(t[t.index("{"):])
        with gzip.open(solo / f"{v}_hipprof.json.gz", "rt") as f:
            events = json.load(f)["traceEvents"]
        hip = [e["name"].lower() for e in events if e.get("cat") == "HIP"]
        assert hip and not any("alloc" in name for name in hip), hip
        assert stats["layers"] == 40 and stats["kernels"] == 400
        rows.append([v, *[stats[k] for k in ("router_ms", "shared_window_ms", "dispatch_ms", "combine_ms",
                                              "combine_shared_ms", "ipc_exposed_to_shared_ms", "gpu_span_ms")]])
    table(["版本", "Router", "Shared 总窗", "Dispatch", "Combine", "Combine ∩ Shared",
           "IPC 未被 Shared 覆盖", "GPU 首尾跨度"], rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "ipc_pair", "chain_pair"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    render(args.solo, args.ipc_pair, args.chain_pair)
