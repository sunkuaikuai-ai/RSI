import collections
import hashlib
import json
import sys
from pathlib import Path

lane = Path(__file__).resolve().parent
sys.path.insert(0, str(lane.parents[1] / "TRA-158"))
from paired import load, pct

run = lane.parents[3] / "verification" / "ax64_tra161_formal_bs64_1800s"
artifact = Path((run / "path").read_text().strip())
dataset = artifact.parents[2] / "dataset" / "train_512k_v3.jsonl"
source = artifact / "profile_export.jsonl"
fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
assert fingerprint == "cc9a5536b900ddc880f487045b3953815bb5a2bbf62d2db0f649d7da0a7c784b"
jobs = load(run, Path((run / "prefill").read_text().strip()))
with source.open() as stream:
    for number, line in enumerate(stream, 1):
        meta = json.loads(line)["metadata"]
        jobs[meta["conversation_id"], meta["turn_index"]]["export_line"] = number
origin = min(row["start_ns"] for row in jobs.values())
start = origin + 1320 * 10**9
build = start - 240 * 10**9
lead = start - 120 * 10**9
stop = start + 120 * 10**9
chains = collections.defaultdict(list)
for key, row in sorted(jobs.items(), key=lambda item: item[1]["start_ns"]):
    if row["start_ns"] < stop and row["end_ns"] >= build:
        chains[key[0]].append(key)
assert len(chains) == 26
needed = {}
for lane_id, (session, chain) in enumerate(chains.items()):
    initial = chain[0][1]
    assert initial > 0 and jobs[chain[0]]["start_ns"] < build
    assert [key[1] for key in chain] == list(range(initial, initial + len(chain)))
    previous = None
    for key in [(session, initial - 1)] + chain:
        row = jobs[key]
        if key[1] == initial - 1:
            phase = "warmup"
        elif row["start_ns"] < build:
            phase = "carry"
        elif row["start_ns"] < lead:
            phase = "build"
        else:
            phase = "lead" if row["start_ns"] < start else "new"
        gap = None if phase in ("warmup", "carry") else row["start_ns"] - previous
        if gap is not None:
            assert 0 <= gap < 10**9
        previous = row["end_ns"]
        needed[key] = dict(chain=lane_id, turn_index=key[1], profile_export_line=row["export_line"],
                           phase=phase, fixed_target=start <= row["end_ns"] < stop,
                           start_rel_ns=row["start_ns"] - start, end_rel_ns=row["end_ns"] - start,
                           previous_gap_ns=gap, prompt_tokens=row["prompt"], output_length=row["output"],
                           p_miss=row.get("work"), p_queue_s=row.get("queue"), ttft_s=row["ttft"],
                           tpot_ms=row["tpot"])
assert collections.Counter(job["phase"] for job in needed.values()) == {"warmup": 26, "carry": 26, "build": 221, "lead": 150, "new": 122}
index = collections.Counter()
digest = hashlib.sha256()
with dataset.open("rb") as stream:
    for number, raw in enumerate(stream, 1):
        digest.update(raw)
        data = json.loads(raw)
        session = data["session_id"]
        key = (session, index[session])
        index[session] += 1
        if key in needed:
            job = needed[key]
            assert job["output_length"] == data["output_length"] and data["messages"]
            job.update(dataset_line=number, dataset_line_sha256=hashlib.sha256(raw).hexdigest())
assert all("dataset_line" in job for job in needed.values())
selected = [job for job in needed.values() if job["fixed_target"]]
prior = json.loads((lane.parents[1] / "TRA-161/w11_manifest.json").read_text())
assert {job["profile_export_line"] for job in selected} == {job["profile_export_line"] for job in prior["records"] if job["fixed_target"]}
assert all(job["p_miss"] is not None for job in needed.values())
assert len(selected) == 125 and sum(job["ttft_s"] > 20 for job in selected) == 18
assert abs(pct(job["ttft_s"] for job in selected) - 52.4076) < 0.0001
pin = json.loads(Path(str(run) + ".windows.jsonl").read_text().splitlines()[-1])
assert pin["final"] and any(window == 11 and count == 125 and abs(ttft - 52.4076) < .001 and bad
                             for window, count, ttft, _, bad in pin["windows"])
manifest = dict(source_run=run.name, data_file=str(dataset), data_sha256=digest.hexdigest(),
                export_sha256=fingerprint, window_seconds=[1320, 1440], origin_ns=origin,
                window_start_ns=start, window_end_ns=stop, timestamps_relative_to="window_start_ns",
                line_number_base=1, fixed_targets=125, baseline_p90_ttft_s=52.4076,
                scope="Restore one predecessor per chain, release 26 outstanding turns at 18:00, replay arrivals through 24:00. Not a queue snapshot or SLO test.",
                records=list(needed.values()))
payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
output = lane / "manifest.json"
if output.exists():
    assert output.read_bytes() == payload
else:
    with output.open("xb") as stream:
        stream.write(payload)
print("Matched", len(needed), "target", len(selected), "carry", sum(row["start_rel_ns"] < 0 for row in selected),
      "slow_carry", sum(row["start_rel_ns"] < 0 and row["ttft_s"] > 20 for row in selected),
      "p90", pct(row["ttft_s"] for row in selected), "sha256", hashlib.sha256(payload).hexdigest())
