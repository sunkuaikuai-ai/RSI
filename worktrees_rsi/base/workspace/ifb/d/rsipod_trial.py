"""D-side graph-external scheduler hot update and explicit rollback smoke."""
import ast
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
import random
import sys
from urllib.request import Request, urlopen

from adapter.client import send
from kernel.locate import text_hash

MODULE = "vllm.v1.core.sched.scheduler"
RANKS = set(range(8))


def plan():
    root = Path(find_spec("vllm").origin).parent
    source = (root / "v1/core/sched/scheduler.py").read_text()
    owner = next(node for node in ast.parse(source).body
                 if isinstance(node, ast.ClassDef) and node.name == "Scheduler")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef)
                  and node.name == "schedule")
    first = method.body[int(ast.get_docstring(method) is not None)]
    lines = source.splitlines(keepends=True)
    lines.insert(first.lineno - 1, " " * first.col_offset + "_rsipod_trial_marker = True\n")
    return {"id": "d-scheduler-smoke", "modules": {MODULE: {
        "on": ["core"], "base_hash": text_hash(source), "source": "".join(lines),
        "targets": [["Scheduler.schedule", method.lineno]],
    }}}


def completion(item):
    rank, prompt = item
    request = Request("http://127.0.0.1:6543/v1/completions", method="POST",
                      data=json.dumps({"model": "dsv41-flash-d", "prompt": prompt,
                                       "temperature": 0, "seed": 42, "max_tokens": 16,
                                       "ignore_eos": True, "return_token_ids": True,
                                       "add_special_tokens": False}).encode(),
                      headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)})
    with urlopen(request, timeout=180) as response:
        data = json.load(response)
    tokens = data["choices"][0]["token_ids"]
    if len(tokens) != 16:
        raise RuntimeError(f"expected 16 generated tokens, got {len(tokens)}")
    return tokens


def run(control, root):
    def save(name, value):
        (root / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        print(name, flush=True)
        return value

    def rpc(name, op, **kwargs):
        reply = save(name, send(control, {"op": op, **kwargs}, timeout=180))
        if not reply.get("ok") or reply.get("held"):
            raise RuntimeError(f"{op} failed, inspect {name}.json")
        return reply

    def pids(name):
        groups = rpc(name, "ping")["groups"]
        if set(map(int, groups)) != RANKS:
            raise RuntimeError("expected exactly eight DP groups")
        result = {rank: row["pid"] for rank, row in groups.items()}
        if len(set(result.values())) != 8:
            raise RuntimeError("expected eight EngineCore processes")
        return result

    rng = random.Random(42)
    prompts = [[rng.randint(100, 30000) for _ in range(4096)] for _ in range(8)]

    def phase(name):
        with ThreadPoolExecutor(max_workers=8) as pool:
            return save(name, list(pool.map(completion, enumerate(prompts))))

    edit = plan()
    identity = pids("initial-ping")
    # Requests exercise the scheduler. Synthetic KV output is smoke evidence only.
    phase("baseline-outputs")
    commit = rpc("hot-commit", "txn", plan=edit)
    expected = {f"{role}-dp{rank}" for role in ("core", "workers") for rank in RANKS}
    active = True
    try:
        if commit.get("outcome") != "committed" or set(commit["receipt"]["participants"]) != expected:
            raise RuntimeError("missing DP commit receipts")
        phase("hot-outputs")
        proof = rpc("hot-proof", "prove", txn=edit["id"])
        witness = (proof.get("receipt") or {}).get("witness", {})
        (target, line), = edit["modules"][MODULE]["targets"]
        witness_key = f"{MODULE}:{target}:{line}"
        calls = {rank: witness.get(f"core-dp{rank}", {}).get(witness_key, 0) for rank in identity}
        if any(count <= 0 for count in calls.values()):
            raise RuntimeError("scheduler witness missing on one or more DP groups")
        if pids("hot-ping") != identity:
            raise RuntimeError("EngineCore identity changed after commit")
        undo = rpc("rollback", "undo", txn=edit["id"])
        active = False
        if undo.get("status") != "undone" or set(undo["participants"]) != expected:
            raise RuntimeError("missing DP rollback receipts")
    finally:
        if active:
            rpc("cleanup-rollback", "undo", txn=edit["id"])
    phase("restored-outputs")
    restored = rpc("restored-at-base", "at_base")["participants"]
    for rank, pid in identity.items():
        row = restored.get(f"core-dp{rank}", {})
        current, base = row.get("modules", {}).get(MODULE, (None, None))
        if row.get("pid") != pid or not current or current != base or row.get("journal_len") != 0:
            raise RuntimeError(f"scheduler baseline not restored on DP rank {rank}")
    save("result", {"status": "passed", "engine_core_pids": identity, "scheduler_calls": calls,
                    "requests_per_phase": 8, "tokens_per_request": 16,
                    "scope": "graph-external scheduler hot update and rollback"})


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
