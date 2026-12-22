import json
import sys
from pathlib import Path
from timing import match_admissions

lane = Path(__file__).resolve().parent
sys.path.insert(0, str(lane.parent / "TRA-158"))
from paired import load, pct
from report import read, attach

out = Path(sys.argv[1])
plan = {job["ident"]: job for job in read(out / "plan.jsonl")}
run = out.parent / "ax64_tra161_formal_bs64_1800s"
manifest = json.loads((lane.parent / "TRA-161/w11_manifest.json").read_text())
epoch = manifest["window_start_ns"]
source = load(run, Path((run / "prefill").read_text().strip()))
for number, row in enumerate(read(Path((run / "path").read_text().strip()) / "profile_export.jsonl"), 1):
    meta = row["metadata"]
    item = source[meta["conversation_id"], meta["turn_index"]]
    item.update(number=number, begin=(item["start_ns"] - epoch) / 1e9, end=(item["end_ns"] - epoch) / 1e9)
old = list(source.values())
start = min(row["start_rel_ns"] for row in plan.values() if row["phase"] != "warmup") / 1e9
at_start = [row for row in old if row["begin"] < start <= row["end"]]
match_admissions(at_start, run / "prefill_delta.log")
old_waiting = [row for row in at_start if row["admit"] - row["queue"] <= epoch / 1e9 + start < row["admit"]]
lead = [row for row in old if start <= row["begin"] < 0]
others = [row for row in lead if row["number"] not in plan or plan[row["number"]]["phase"] == "warmup"]
prior = [row for row in others if row["number"] in plan]
anchor = int((out / "anchor_ns").read_text())
events = read(out / "responses.jsonl")
attach(events, out / "prefill_delta.log")
match_admissions(events, out / "prefill_delta.log")
carry = [row for row in events if plan[row["ident"]]["phase"] == "carry"]
assert len(carry) == 19 and all("queue" in row for row in carry)
active = [row for row in carry if row["start_ns"] <= anchor < row["end_ns"]]
waiting = [row for row in active if row["admit"] - row["queue"] <= anchor / 1e9 < row["admit"]]
print(json.dumps(dict(
    lead_start_s=start, original_inflight_at_lead=len(at_start),
    original_waiting_at_lead=len(old_waiting),
    original_waiting_work_at_lead=sum(row["work"] for row in old_waiting),
    original_submissions_during_lead=len(lead), carry_count=len(carry),
    not_replayed_at_original_time=len(others), served_as_prefix=len(prior),
    not_in_plan=len(others) - len(prior), not_at_original_time_work=sum(row["work"] for row in others),
    historical_carry_miss=sum(plan[row["ident"]]["p_miss"] for row in carry),
    replay_carry_miss=sum(row["work"] for row in carry),
    historical_carry_queue90=pct(plan[row["ident"]]["p_queue_s"] for row in carry),
    replay_carry_queue90=pct(row["queue"] for row in carry),
    historical_carry_ttft90=pct(plan[row["ident"]]["ttft_s"] for row in carry),
    replay_carry_ttft90=pct(row["ttft"] for row in carry),
    carry_completed_before_anchor=sum(row["end_ns"] < anchor for row in carry),
    replay_open_inflight=len(active), replay_open_waiting=len(waiting),
    replay_open_miss_waiting=sum(row["work"] for row in waiting)
), indent=2))
