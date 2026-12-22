import collections
import datetime
import json
import re
import sys
from pathlib import Path

lanes = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(lanes / "TRA-155"))
from report import attach, pct, read

root = lanes.parents[1] / "verification"
official = root / "ax64_tra161_formal_bs64_1800s"
manifest = json.loads((lanes / "TRA-161/w11_manifest.json").read_text())
timezone = datetime.timezone(datetime.timedelta(hours=8))
pattern = re.compile(r"Worker_PCP0_EP0 .*?INFO (\d+-\d+ \d+:\d+:\d+) .*?AXMEM pre rows=(\d+) reqs=(\d+)")


def shapes(log, anchor):
    steps = []
    for line in log.open(errors="replace"):
        match = pattern.search(line)
        if match is None:
            continue
        stamp, rows, requests = match.groups()
        observed = datetime.datetime.strptime("2026-" + stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone)
        offset = observed.timestamp() - anchor
        if 0 <= offset < 120:
            steps.append((round(offset, 1), int(rows), int(requests)))
    assert steps
    return dict(samples=len(steps), full=sum(rows == 32768 for _, rows, _ in steps),
                min_rows=min(rows for _, rows, _ in steps),
                requests=dict(collections.Counter(requests for _, _, requests in steps)),
                steps=steps)


def tails(group):
    slow = [item for item in group if item["ttft"] > 20]
    assert all("work" in item and "queue" in item for item in group)
    return dict(n=len(group), slow=len(slow), ttft90=pct(row["ttft"] for row in group),
                queue_over20=sum(row["queue"] > 20 for row in slow),
                slow_above96k=sum(row["work"] > 98304 for row in slow),
                slow_median_ttf_s=pct((row["ttft"] for row in slow), .5),
                slow_median_q_s=pct((row["queue"] for row in slow), .5),
                slow_median_nonqueue_s=pct((row["ttft"]-row["queue"] for row in slow), .5),
                slow_median_miss=pct((row["work"] for row in slow), .5),
                slow_share_of_miss=round(sum(row["work"] for row in slow) / sum(row["work"] for row in group), 4))


def summarize():
    target = [dict(ttft=row["ttft_s"], queue=row["p_queue_s"], work=row["p_miss"])
              for row in manifest["records"] if row["fixed_target"]]
    answer = {"formal": dict(load=shapes(official / "prefill_delta.log", manifest["window_start_ns"] / 1e9),
                             window=tails(target))}
    slow_sets = []
    for suffix in ("live04", "live04_r2"):
        run = root / ("tra163_w11_" + suffix)
        if not (run / "finish.status").exists():
            continue
        assert (run / "finish.status").read_text().strip() == "0"
        log = run / "prefill_verified.log"
        events = read(run / "responses.jsonl")
        anchor = int((run / "anchor_ns").read_text())
        attach(events, log)
        group = [row for row in events if 0 <= row["end_ns"] - anchor < 120 * 10**9]
        fixed = [row for row in events if row["target"]]
        assert len(fixed) == 125
        slow_sets.append({row["ident"] for row in fixed if row["ttft"] > 20})
        answer[suffix] = dict(load=shapes(log, anchor / 1e9), window=tails(group), fixed=tails(fixed))
    if len(slow_sets) == 2:
        answer["slow_in_both_fixed"] = len(slow_sets[0] & slow_sets[1])
    return answer


print(json.dumps(summarize(), indent=2))
