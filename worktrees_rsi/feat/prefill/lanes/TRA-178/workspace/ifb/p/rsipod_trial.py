"""Single-service FP4 dispatch A/B/A for prefill-opt's rsipod_p entry."""

import gzip
import json
import os
import random
import re
import sys
import urllib.request
import uuid
from pathlib import Path


MODULE = "hcu_vllm_das.fp4_indexer_lightop"
BASE_LINE = "                lengths = ke - ks\n"
BASE_URL = "http://127.0.0.1:1659"
RANKS = list(range(8))


def bootstrap(private):
    private = Path(private).resolve(strict=True)
    if private.stat().st_uid != os.getuid() or private.stat().st_mode & 0o077:
        raise RuntimeError("RSI Box bootstrap directory must be private")
    (private / "sitecustomize.py").write_text(
        "from hcu_adapter.infra.bootstrap import install\n"
        "install()\n"
        "import adapter.host\n"
    )


def post(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BASE_URL + path, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=240) as response:
        raw = response.read()
    return json.loads(raw) if raw else None


def patched(source, op):
    if source.count(BASE_LINE) != 1:
        raise RuntimeError("FP4 prefill length expression changed")
    expression = "ke - ks" if op == "sub" else "torch.add(ke, torch.neg(ks))"
    replacement = (f'                with torch.profiler.record_function("ifb.rsipod.fp4.{op}"):\n'
                   f"                    lengths = {expression}\n")
    return source.replace(BASE_LINE, replacement, 1)


def inspect_traces(trace_dir, phase, op):
    traces = sorted(trace_dir.glob(f"{phase}_*.pt.trace.json*"))
    if len(traces) != len(RANKS):
        raise RuntimeError(f"{phase}: expected 8 traces, found {len(traces)}")
    expected = ("aten::neg", "aten::add") if op == "add" else ("aten::sub",)
    marker_name = f"ifb.rsipod.fp4.{op}"
    results = {}
    for trace in traces:
        opener = gzip.open if trace.suffix == ".gz" else open
        with opener(trace, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        markers = [event for event in events if event.get("name") == marker_name
                   and event.get("ph") == "X"]
        inside = [event for event in events if event.get("name") in expected
                  and event.get("ph") == "X" and any(
                      event["tid"] == mark["tid"] and event["pid"] == mark["pid"]
                      and mark["ts"] <= event["ts"] < mark["ts"] + mark["dur"]
                      for mark in markers)]
        runtimes = [event.get("args", {}) for event in events
                    if event.get("cat") in {"cuda_runtime", "cuda_driver"}]
        gpu_events = [event for event in events if event.get("cat") == "kernel"]
        kernels = {}
        for operator in expected:
            external_ids = {event.get("args", {}).get("External id") for event in inside
                            if event["name"] == operator} - {None, 0}
            correlations = {args.get("correlation") for args in runtimes
                            if args.get("External id") in external_ids} - {None, 0}
            names = {event["name"] for event in gpu_events
                     if (event.get("args", {}).get("External id") in external_ids
                         or event.get("args", {}).get("correlation") in correlations)}
            if not names:
                raise RuntimeError(f"{trace.name}: no GPU kernel correlated to {marker_name}/{operator}")
            kernels[operator] = sorted(names)
        rank_match = re.search(r"_rank(\d+)\.", trace.name)
        if rank_match is None or rank_match[1] in results:
            raise RuntimeError(f"Unrecognized or duplicate trace rank: {trace.name}")
        results[rank_match[1]] = kernels
    if sorted(map(int, results)) != RANKS:
        raise RuntimeError(f"{phase}: missing trace ranks")
    return results


def run(repo, ctl, run_dir, model, source_path):
    sys.path[:0] = [str(Path(repo) / "repos/vllm/livelab"), str(Path(repo) / "core/livelab")]
    from adapter import client
    from kernel.locate import text_hash
    from transformers import AutoTokenizer

    run_dir = Path(run_dir)
    trace_dir = run_dir / "torch_profiler"

    def save(name, value):
        (run_dir / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")

    def rpc(name, op, **fields):
        receipt = client.send(ctl, {"op": op, **fields}, timeout=120)
        save(name, receipt)
        if not receipt.get("ok"):
            raise RuntimeError(f"RSI Box {op} failed, see {name}.json")
        return receipt

    def install(name, old, new):
        response = rpc(name, "txn", plan={"modules": {MODULE: {
            "on": ["worker"], "base_hash": text_hash(old), "source": new,
        }}})
        if response.get("outcome") != "committed":
            raise RuntimeError(f"RSI Box {name} did not commit")
        return response["txn"]

    def worker_pids(name):
        response = rpc(name, "fingerprint", modules=[MODULE])
        ranks = response["workers"]["ranks"]
        if sorted(rank["rank"] for rank in ranks) != RANKS or any(not rank.get("ok") for rank in ranks):
            raise RuntimeError("Expected fingerprint replies from every worker")
        pids = {str(rank["rank"]): rank["pid"] for rank in ranks}
        if len(set(pids.values())) != len(RANKS):
            raise RuntimeError("Expected one distinct PID per worker")
        return pids

    def prove(name, txn):
        receipt = rpc(name, "prove", txn=txn)
        witness = receipt["receipt"]["witness"]
        for rank in RANKS:
            count = sum(value for key, value in witness[f"workers/rank{rank}"].items()
                        if key.startswith(f"{MODULE}:execute:"))
            if count <= 0:
                raise RuntimeError(f"rank {rank} did not execute FP4 execute")

    ping = rpc("ping", "ping")
    if ping["parallel"]["dp"] != 1 or ping["parallel"]["expected"] != RANKS:
        raise RuntimeError(f"Unexpected topology: {ping['parallel']}")
    tokenizer = AutoTokenizer.from_pretrained(model)
    special = set(tokenizer.all_special_ids)
    tokens = [token for token in range(tokenizer.vocab_size) if token not in special]
    prompt = random.Random(42).choices(tokens, k=4096)
    source = Path(source_path).read_text()
    sub, add = patched(source, "sub"), patched(source, "add")
    save("trial-config", {"prompt_tokens": len(prompt), "completion_tokens": 1,
                          "seed": 42, "module": MODULE, "source_hash": text_hash(source)})

    def phase(name, op):
        print(f"{name}: sending a cold 4096-token prefill request", flush=True)
        post("/start_profile", {"profile_prefix": name, "max_iterations": 3})
        try:
            reply = post("/v1/completions", {"model": "dsv41-flash", "prompt": prompt,
                         "temperature": 0, "max_tokens": 1, "seed": 42,
                         "return_token_ids": True, "add_special_tokens": False,
                         "cache_salt": uuid.uuid4().hex})
            save(f"{name}-completion", reply)
        finally:
            post("/stop_profile")
        usage = reply["usage"]
        output = reply["choices"][0]["token_ids"]
        if (usage["prompt_tokens"] != 4096 or usage["completion_tokens"] != 1
                or len(output) != 1
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)):
            raise RuntimeError(f"{name}: unexpected prompt/completion/cache shape")
        return output

    pids = worker_pids("before-fingerprint")
    marker_txn = install("baseline-marker", source, sub)
    hot_txn = None
    try:
        baseline = phase("before", "sub")
        prove("before-witness", marker_txn)
        hot_txn = install("hot-install", sub, add)
        hot = phase("hot", "add")
        prove("hot-witness", hot_txn)
        if worker_pids("hot-fingerprint") != pids:
            raise RuntimeError("A worker PID changed during hot update")
        rpc("hot-rollback", "undo", txn=hot_txn)
        hot_txn = None
        restored = phase("restored", "sub")
        if baseline != hot or baseline != restored or worker_pids("restored-fingerprint") != pids:
            raise RuntimeError("Outputs or worker PIDs changed")
        if rpc("end-ping", "ping")["pid"] != ping["pid"]:
            raise RuntimeError("EngineCore PID changed")
    finally:
        if hot_txn is not None:
            rpc("cleanup-hot-rollback", "undo", txn=hot_txn)
        rpc("baseline-marker-rollback", "undo", txn=marker_txn)
    rpc("at-base", "at_base")
    kernels = {name: inspect_traces(trace_dir, name, op)
               for name, op in [("before", "sub"), ("hot", "add"), ("restored", "sub")]}
    for rank in map(str, RANKS):
        before = kernels["before"][rank]["aten::sub"]
        restored = kernels["restored"][rank]["aten::sub"]
        added = set(kernels["hot"][rank]["aten::neg"]) - set(before)
        if before != restored or not added:
            raise RuntimeError(f"Rank {rank} trace does not show the extra neg kernel and its rollback")
    save("result", {"status": "passed", "worker_pids": pids, "engine_core_pid": ping["pid"],
                    "completion_token_ids": baseline, "kernels": kernels})
    print("RSI Box FP4 trial passed with the same eight worker PIDs")


if __name__ == "__main__":
    commands = {"bootstrap": bootstrap, "run": run}
    commands[sys.argv[1]](*sys.argv[2:])
