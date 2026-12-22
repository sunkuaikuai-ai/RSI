import hashlib
import json
import sys
from pathlib import Path


lane = Path(__file__).resolve().parent.parent / "TRA-163/live04"
sys.path.insert(0, str(lane.parent))
from timing import match_admissions
sys.path.insert(0, str(lane.parents[1] / "TRA-155"))
from report import attach, pct, read


def describe(rows):
    matched = [row for row in rows if row.get("queue") is not None]
    return {
        "n": len(rows), "matched": len(matched),
        "ttft90": pct(row["ttft"] for row in rows),
        "ttft99": pct((row["ttft"] for row in rows), .99),
        "over20": sum(row["ttft"] > 20 for row in rows),
        "tpot90": pct(row["tpot"] for row in rows),
        "queue90": pct(row["queue"] for row in matched),
        "queue_over20": sum(row["queue"] > 20 for row in matched),
        "miss": sum(row["work"] for row in matched),
        "long": sum(row["work"] > 98304 for row in matched),
        "p_hit_pct": round(100 * (1 - sum(row["work"] for row in matched) /
                                  sum(row["prompt"] - 1 for row in matched)), 3) if matched else None,
    }


def snapshot(rows, offset):
    pending = [row for row in rows if row["begin"] <= offset < row["end"]]
    waiting = [row for row in pending if row["arrival"] <= offset < row["admit"]]
    return dict(offset_s=offset, inflight=len(pending), waiting=len(waiting),
                tokens=sum(row["work"] for row in waiting),
                max_age=round(max((offset - row["arrival"] for row in waiting), default=0), 3))


def occupancy(rows):
    active = peak = 0
    changes = sorted((row[phase], delta) for row in rows for phase, delta in (("begin", 1), ("end", -1)))
    for stamp, delta in changes:
        active += delta
        peak = max(peak, active)
    in_flight = [row for row in rows if row["begin"] < 0 <= row["end"]]
    queued = [row for row in in_flight if row["arrival"] <= 0 < row["admit"]]
    return {"open": len(in_flight), "p_waiting": len(queued), "p_backlog": sum(row["work"] for row in queued),
            "peak": peak, "end_inflight": sum(row["begin"] < 120 <= row["end"] for row in rows)}


def summarize(run):
    assert (run / "exit").read_text().strip() == "0"
    assert (run / "driver.status").read_text().strip() == "0"
    assert hashlib.sha256((run / "plan.jsonl").read_bytes()).hexdigest() == "6f662418ef6bbecf315a12e592b2d10f33b6a606883d99639f65753d43c9ad21"
    plan = {job["ident"]: job for job in read(run / "plan.jsonl")}
    issued = read(run / "issued.jsonl")
    events = read(run / "responses.jsonl")
    assert len(plan) == len(issued) == len(events) == 314
    assert set(plan) == {item["ident"] for item in issued} == {item["ident"] for item in events}
    anchor = int((run / "anchor_ns").read_text())
    log = run / "prefill_verified.log"
    attach(events, log)
    unmatched = [row for row in events if "queue" not in row]
    assert all(row["phase"] == "prefix" and not row["target"] for row in unmatched)
    match_admissions([row for row in events if "queue" in row], log)
    epoch = json.loads((lane.parent / "live02/manifest.json").read_text())["window_start_ns"]
    for row in events:
        job = plan[row["ident"]]
        assert not row["error"] and row["status"] == 200 and row["ttft"] is not None
        assert row["target"] == job["fixed_target"] and row["output"] == job["output_length"]
        assert row["prompt"] == job["prompt_tokens"] and (row["phase"] == "prefix") == (job["phase"] == "warmup")
        row.update(begin=(row["start_ns"] - anchor) / 1e9, end=(row["end_ns"] - anchor) / 1e9,
                   chain=job["chain"], turn=job["turn_index"])
        if "admit" in row:
            row["admit"] -= anchor / 1e9
            row["arrival"] = row["admit"] - row["queue"]
        job.update(begin=job["start_rel_ns"] / 1e9, end=job["end_rel_ns"] / 1e9, work=job["p_miss"],
                   queue=job["p_queue_s"], ttft=job["ttft_s"], tpot=job["tpot_ms"])
        job.update(start_ns=epoch + job["start_rel_ns"], end_ns=epoch + job["end_rel_ns"])
    match_admissions(plan.values(), run.parent / "ax64_tra161_formal_bs64_1800s/prefill_delta.log")
    for job in plan.values():
        job["admit"] -= epoch / 1e9
        job["arrival"] = job["admit"] - job["queue"]
    gaps = []
    for chain in range(21):
        sequence = sorted((row for row in events if row["chain"] == chain), key=lambda row: row["turn"])
        for current, following in zip(sequence, sequence[1:]):
            assert following["turn"] == current["turn"] + 1 and current["end_ns"] <= following["start_ns"]
            if current["phase"] == "slice":
                gaps.append((following["start_ns"] - current["end_ns"]) / 1e6)
    original = [job for job in plan.values() if job["phase"] != "warmup"]
    previous = [job for job in original if job["fixed_target"]]
    current = [row for row in events if row["phase"] == "slice"]
    warmup = [row for row in events if row["phase"] == "prefix"]
    fixed = [row for row in current if row["target"]]
    actual = [row for row in current if 0 <= row["end"] < 120]
    assert len(warmup) == 21 and len(original) == len(current) == 293 and len(fixed) == len(previous) == 125
    assert occupancy(current)["peak"] <= 21
    lag = [row["begin"] - max(-120, plan[row["ident"]]["begin"]) for row in current]
    assert len(gaps) == 272 and min(gaps) >= 0
    assert len({item["ident"] for item in fixed} & {item["ident"] for item in previous}) == 125
    timeline = range(-105, 121, 15)
    phases = ("carry", "lead", "new")
    print(json.dumps(dict(
        unmatched_prefix_ids=[row["ident"] for row in unmatched],
        validated=True, total=len(events), errors=0, cancellations=0,
        interturn_ms=dict(median=pct(gaps, .5), p90=pct(gaps), maximum=round(max(gaps), 4), total=round(sum(gaps), 3)),
        complete_window=max(row["end"] for row in current) >= 120,
        slow_window=describe([row for row in actual if row["ttft"] > 20]),
        original_slow_replayed=describe([row for row in fixed if plan[row["ident"]]["ttft"] > 20]),
        original_slow_in_window=sum(row["ttft"] > 20 and row["target"] and plan[row["ident"]]["ttft"] > 20 for row in actual),
        from_earlier_window=sum(plan[row["ident"]]["end"] < 0 for row in actual),
        from_later_window=sum(plan[row["ident"]]["end"] >= 120 for row in actual),
        historical_fixed=describe(previous), actual_fixed=describe(fixed), actual_end_window=describe(actual),
        same_keys_in_window=sum(row["target"] for row in actual),
        fixed_before_window=sum(row["end"] < 0 for row in fixed),
        fixed_after_window=sum(row["end"] >= 120 for row in fixed),
        historical_slice=describe(original), actual_slice=describe(current), warmup=describe(warmup),
        historical_open=occupancy(original), actual_open=occupancy(current),
        historical_timeline=[snapshot(original, offset) for offset in timeline],
        actual_timeline=[snapshot(current, offset) for offset in timeline],
        historical_work={phase: describe([row for row in original if row["phase"] == phase]) for phase in phases},
        actual_work={phase: describe([row for row in current if plan[row["ident"]]["phase"] == phase]) for phase in phases},
        late_lead=sum(row["begin"] >= 0 and plan[row["ident"]]["phase"] == "lead" for row in current),
        slow_key_overlap=sum(row["ttft"] > 20 and plan[row["ident"]]["ttft"] > 20 for row in fixed),
        lag_s=[round(min(lag), 4), pct(lag), round(max(lag), 4)],
        restore_s=round(max(row["end"] for row in warmup) - min(row["begin"] for row in warmup), 3),
        slice_s=round(max(row["end"] for row in current) - min(row["begin"] for row in current), 3),
        total_s=round(max(row["end"] for row in events) - min(row["begin"] for row in events), 3)
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
