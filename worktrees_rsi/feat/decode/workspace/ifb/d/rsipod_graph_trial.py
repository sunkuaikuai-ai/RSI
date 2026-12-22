"""Verify target model graph replay before, during, and after the DP8 marker edit."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

from adapter.client import send
from adapter.dp_graph_probe import BUCKET, MODULE, TARGET, plan
from rsipod_trial import RANKS, completion


def run(control, root):
    def save(name, value):
        (root / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        print(name, flush=True)
        return value

    def rpc(name, op, **kwargs):
        reply = save(name, send(control, {"op": op, **kwargs}, timeout=300))
        if not reply.get("ok") or reply.get("held"):
            raise RuntimeError(f"{op} failed, inspect {name}.json")
        return reply

    def probe(name):
        rows = rpc(name, "graph_probe")["ranks"]
        by_rank = {row["rank"]: row for row in rows}
        if len(rows) != 8 or set(by_rank) != RANKS or len({row["pid"] for row in rows}) != 8:
            raise RuntimeError(f"missing worker identities in {name}")
        if len({row["descriptor"] for row in rows}) != 1:
            raise RuntimeError(f"inconsistent batch descriptor in {name}")
        return by_rank

    def core_pids(name):
        groups = rpc(name, "ping")["groups"]
        pids = {int(rank): row["pid"] for rank, row in groups.items()}
        if set(pids) != RANKS or len(set(pids.values())) != 8:
            raise RuntimeError(f"missing EngineCore identities in {name}")
        return pids

    rng = random.Random(42)
    prompts = [[rng.randint(100, 30000) for _ in range(4096)] for _ in range(8)]

    def requests(name):
        with ThreadPoolExecutor(max_workers=8) as pool:
            save(name, list(pool.map(completion, enumerate(prompts))))

    def replay_delta(before, after, hot=False):
        for rank in RANKS:
            prev, curr = before[rank], after[rank]
            for key in ("pid", "descriptor", "graph_id", "base_graph_id", "python_capture_calls"):
                if prev[key] != curr[key]:
                    raise RuntimeError(f"DP{rank} {key} changed during replay")
            replays = curr["replays"] - prev["replays"]
            marker_writes = curr["gpu_marker"] - prev["gpu_marker"]
            if replays <= 0 or marker_writes != (replays if hot else 0):
                raise RuntimeError(f"DP{rank} replay count {replays}, GPU marker delta {marker_writes}")
        return {rank: after[rank]["replays"] - before[rank]["replays"] for rank in RANKS}

    pids = core_pids("initial-ping")
    baseline_before = probe("baseline-before")
    requests("baseline-outputs")
    baseline_after = probe("baseline-after")
    baseline_replays = replay_delta(baseline_before, baseline_after)

    edit = plan()
    save("plan", edit)
    reply = rpc("hot-commit", "txn", plan=edit)
    receipt = reply["receipt"]
    try:
        rebuilt = receipt["rebuild"]
        if reply["outcome"] != "committed" or not rebuilt["ok"] or set(map(int, rebuilt["ranks"])) != RANKS:
            raise RuntimeError("missing DP capture receipts")
        hot_before = probe("hot-before")
        for rank, row in hot_before.items():
            original = baseline_after[rank]
            captures = rebuilt["ranks"][str(rank)]
            if ([item[:2] for item in captures["captured"]] != [["FULL", BUCKET]]
                    or captures["pid"] != original["pid"] or row["pid"] != original["pid"]
                    or row["base_graph_id"] != original["graph_id"]
                    or row["graph_id"] in (None, original["graph_id"])
                    or row["python_capture_calls"] != original["python_capture_calls"] + 1):
                raise RuntimeError(f"DP{rank} did not build the expected graph")
        requests("hot-outputs")
        hot_after = probe("hot-after")
        hot_replays = replay_delta(hot_before, hot_after, hot=True)
        # The generic RSI proof counts Python calls. Device deltas above are the
        # replay acceptance check, and this receipt records capture-only calls.
        proof = save("hot-proof", send(control, {"op": "prove", "txn": edit["id"]}, timeout=300))
        proof_receipt = proof["receipt"]
        witness_key = f"{MODULE}:{TARGET[0]}:{TARGET[1]}"
        for rank in RANKS:
            worker = f"workers-dp{rank}/rank0"
            if (proof_receipt["witness_capture"][worker].get(witness_key) != 1
                    or proof_receipt["witness"][worker].get(witness_key, 0) != 0):
                raise RuntimeError(f"DP{rank} did not report capture-only Python execution")
    finally:
        rollback = rpc("rollback", "undo", txn=edit["id"])
    expected = {f"{role}-dp{rank}" for rank in RANKS for role in ("core", "workers")}
    if rollback["status"] != "undone" or set(rollback["participants"]) != expected:
        raise RuntimeError("incomplete DP rollback")

    restored_before = probe("restored-before")
    for rank, row in restored_before.items():
        original = baseline_after[rank]
        if row["pid"] != original["pid"] or row["graph_id"] != original["graph_id"]:
            raise RuntimeError(f"DP{rank} did not restore the original graph")
    requests("restored-outputs")
    restored_after = probe("restored-after")
    restored_replays = replay_delta(restored_before, restored_after)
    base = rpc("restored-at-base", "at_base")["participants"]
    for rank in RANKS:
        worker, = base[f"workers-dp{rank}"]["ranks"]
        current, original = worker.get("modules", {}).get(MODULE, (None, None))
        if worker["pid"] != baseline_before[rank]["pid"] or not current or current != original or worker["journal_len"]:
            raise RuntimeError(f"DP{rank} did not restore the original probe code")
    if core_pids("restored-ping") != pids:
        raise RuntimeError("EngineCore process changed during the trial")
    save("result", {"status": "passed", "target": TARGET, "graph_mode": "FULL", "bucket": BUCKET,
                    "recapture_s": receipt["recapture_s"], "engine_core_pids": pids,
                    "worker_pids": {rank: row["pid"] for rank, row in restored_after.items()},
                    "replays": {"baseline": baseline_replays, "hot": hot_replays, "restored": restored_replays}})


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
