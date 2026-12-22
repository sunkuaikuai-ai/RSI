import asyncio
import collections
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import orjson
from aiperf.common.models import Turn
from aiperf.endpoints.openai_chat import ChatEndpoint

ORIGINAL = Path("/trace/artifacts/ax64_tra161_formal_bs64_1800s/conc64/profile_export.jsonl")
DATA = Path("/trace/dataset/train_512k_v3.jsonl")
URL = "http://127.0.0.1:1025/v1/chat/completions"
MODEL = SimpleNamespace(primary_model_name="DeepSeek-V4.1-Flash-1017",
                        endpoint=SimpleNamespace(streaming=True, use_legacy_max_tokens=False,
                                                 extra={"ignore_eos": True}, use_server_token_count=True))
ENDPOINT = ChatEndpoint(MODEL)
OUT = Path("/out")


def prepare():
    payload = Path("/manifest.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == "53da9d23df8eb6bb962cdd1413c651f6103818c1219d6314834f48014900568a"
    manifest = orjson.loads(payload)
    assert manifest["window_seconds"] == [1320, 1440]
    raw_export = ORIGINAL.read_bytes()
    assert hashlib.sha256(raw_export).hexdigest() == manifest["export_sha256"]
    lines = raw_export.splitlines()
    jobs = {row["dataset_line"]: row for row in manifest["records"]}
    assert len(jobs) == 545
    digest = hashlib.sha256()
    sequence = collections.Counter()
    history, chains = [], collections.defaultdict(list)
    with DATA.open("rb") as stream:
        for number, raw_line in enumerate(stream, 1):
            digest.update(raw_line)
            raw = orjson.loads(raw_line)
            session = raw["session_id"]
            turn_index = sequence[session]
            sequence[session] += 1
            if number not in jobs:
                continue
            job = jobs[number]
            assert hashlib.sha256(raw_line).hexdigest() == job["dataset_line_sha256"]
            original = orjson.loads(lines[job["profile_export_line"] - 1])
            meta = original["metadata"]
            assert (meta["conversation_id"], meta["turn_index"]) == (session, turn_index)
            assert turn_index == job["turn_index"] and not original.get("error")
            assert job["start_rel_ns"] == meta["request_start_ns"] - manifest["window_start_ns"]
            assert job["end_rel_ns"] == meta["request_end_ns"] - manifest["window_start_ns"]
            assert job["fixed_target"] == (0 <= job["end_rel_ns"] < 120_000_000_000)
            turn = Turn(raw_messages=raw["messages"], raw_tools=raw.get("tools"),
                        max_tokens=raw["output_length"], extra_body=raw.get("extra"))
            info = SimpleNamespace(turns=[turn], model_endpoint=MODEL, system_message=None,
                                   user_context_message=None)
            body = ENDPOINT.format_payload(info)
            assert body["messages"] == raw["messages"] and body.get("tools") == raw.get("tools")
            assert body["max_completion_tokens"] == raw["output_length"] == job["output_length"]
            assert body["ignore_eos"] and body["stream"] and body["stream_options"]["include_usage"]
            assert all(body[name] == value for name, value in (raw.get("extra") or {}).items())
            data = orjson.dumps(body)
            job.update(body=data, sha=hashlib.sha256(data).hexdigest(), ident=job["profile_export_line"],
                       prompt=job["prompt_tokens"], output=job["output_length"], target=job["fixed_target"])
            if job["phase"] == "warmup":
                history.append(job)
            else:
                chains[job["chain"]].append(job)
    assert digest.hexdigest() == manifest["data_sha256"]
    history.sort(key=lambda job: job["chain"])
    assert [job["chain"] for job in history] == list(range(26))
    assert len(chains) == 26
    for prior in history:
        chain = chains[prior["chain"]]
        chain.sort(key=lambda job: job["turn_index"])
        assert chain[0]["phase"] == "carry" and chain[0]["start_rel_ns"] < -240_000_000_000
        for job in chain:
            assert job["turn_index"] == prior["turn_index"] + 1
            assert 0 <= job["start_rel_ns"] - prior["end_rel_ns"] < 1_000_000_000
            prior = job
    fixed = [job for job in jobs.values() if job["target"]]
    assert len(fixed) == 125
    signature = hashlib.sha256()
    with (OUT / "plan.jsonl").open("xb") as stream:
        for job in sorted(jobs.values(), key=lambda row: row["ident"]):
            line = orjson.dumps({key: value for key, value in job.items() if key != "body"}) + b"\n"
            signature.update(line)
            stream.write(line)
    if sys.argv[1] == "run":
        assert (OUT / "plan.jsonl").read_bytes() == Path("/kit/plan/plan.jsonl").read_bytes()
    print("PLAN", signature.hexdigest(), "history", len(history), "slice", sum(map(len, chains.values())),
          "fixed", len(fixed), "historical_p90_s", statistics.quantiles(
              [job["ttft_s"] for job in fixed], n=10, method="inclusive")[8], flush=True)
    return history, sorted(chains.values(), key=lambda lane: lane[0]["start_rel_ns"])


async def run(history, lanes):
    results = []
    timer = time.monotonic
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),
                                     connector=aiohttp.TCPConnector(limit=26),
                                     trust_env=False) as client:
        async def send(job, phase):
            first = last = usage = None
            done = False
            status = None
            error = None
            started = time.time_ns()
            start = timer()
            print(orjson.dumps(dict(ident=job["ident"], phase=phase, start_ns=started)).decode(), file=issued, flush=True)
            try:
                async with client.post(URL, data=job["body"],
                                       headers={"Content-Type": "application/json"},
                                       allow_redirects=False) as response:
                    status = response.status
                    if status != 200:
                        raise RuntimeError("http")
                    async for packet in response.content:
                        received = timer()
                        if not packet.startswith(b"data:"):
                            continue
                        part = packet[5:].strip()
                        if part == b"[DONE]":
                            done = True
                            continue
                        payload = orjson.loads(part)
                        if payload.get("error"):
                            raise RuntimeError("server_sse_error")
                        if payload.get("usage"):
                            usage = payload["usage"]
                        decoded = ENDPOINT._parse_json_response(time.perf_counter_ns(), payload)
                        if decoded and decoded.data:
                            if first is None:
                                first = received
                            last = received
                if not done or usage is None or first is None:
                    raise RuntimeError("incomplete")
                if usage["completion_tokens"] != job["output"] or usage["prompt_tokens"] != job["prompt"]:
                    raise RuntimeError("length_mismatch")
            except Exception as exc:
                error = str(exc) if type(exc) is RuntimeError and str(exc) in (
                    "http", "incomplete", "server_sse_error", "length_mismatch") else type(exc).__name__
            output = (usage or {}).get("completion_tokens", 0)
            result = dict(ident=job["ident"], phase=phase, target=job["target"], start_ns=started,
                          end_ns=time.time_ns(), status=status, error=error, prompt=(usage or {}).get("prompt_tokens"),
                          output=output, ttft=first-start if first is not None else None,
                          tpot=(last-first)*1000/(output-1) if output>1 and first is not None else None)
            print(orjson.dumps(result).decode(), file=log, flush=True)
            results.append(result)
            if error:
                print("ERROR", job["ident"], status, error, flush=True)
                failed.set()
            return not error

        async def chain(lane, epoch):
            for job in lane:
                if failed.is_set():
                    return
                delay = epoch + job["start_rel_ns"] / 1e9 - timer()
                await asyncio.sleep(max(0, delay, (job["previous_gap_ns"] or 0) / 1e9))
                if failed.is_set() or not await send(job, "slice"):
                    return

        failed = asyncio.Event()
        with (OUT / "responses.jsonl").open("x") as log, (OUT / "issued.jsonl").open("x") as issued:
            print("RESTORE", time.time_ns(), flush=True)
            await asyncio.gather(*(send(job, "prefix") for job in history))
            if failed.is_set():
                raise RuntimeError("prefix validation failed")
            earliest = -240_000_000_000
            epoch = timer() - earliest / 1e9
            anchor_ns = time.time_ns() - earliest
            (OUT / "anchor_ns").write_text(str(anchor_ns))
            print("SLICE", time.time_ns(), "anchor_ns", anchor_ns, "lead_s", -earliest / 1e9, flush=True)
            await asyncio.gather(*(chain(lane, epoch) for lane in lanes))
            if failed.is_set() or len(results) != 545:
                raise RuntimeError("slice validation failed")
            print("COMPLETE", time.time_ns(), "keys", len(results),
                  "slice_seconds", timer() - epoch - earliest / 1e9, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("plan", "run")
    history, lanes = prepare()
    if sys.argv[1] == "run":
        asyncio.run(run(history, lanes))
