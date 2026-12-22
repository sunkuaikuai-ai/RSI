import collections
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

lanes = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(lanes / "TRA-159"))
sys.path.insert(0, str(lanes / "TRA-158"))
from cadence import read_steps
from paired import load
from prefix import counters
from report import pct


def analyze(directory):
    prefill = Path((directory / "prefill").read_text().strip())
    report = Path((directory / "path").read_text().strip())
    raw = (report / "console.log").read_text(errors="replace")
    sent = re.findall(r"Phase profiling .*sending complete .*?sent=([\d,]+)", raw)
    assert len(sent) == 1
    coverage = json.loads((directory / "coverage.json").read_text())
    total = int(sent[0].replace(",", ""))
    assert total == coverage["runner_completed"] + coverage["runner_cancelled"] + coverage["runner_errors"]
    print("audit", {key: coverage[key] for key in ("good", "runner_errors", "runner_cancelled",
          "output_mismatch", "above256K", "incomplete", "duplicate_turns")}, "sent", total)
    for role in ("prefill", "decode"):
        counts = counters(report / ("final_" + role + ".prom")) - counters(report / ("baseline_" + role + ".prom"))
        hits = counts["prefix_cache_hits_total"]
        queries = counts["prefix_cache_queries_total"]
        print(role, "hit_pct", round(100 * hits / queries, 3), "miss", queries - hits,
              "preempt", counts["num_preemptions_total"])
    log = directory / "prefill_delta.log"
    if not log.exists():
        log = prefill / "startup.log"
    steps = read_steps(log)
    if steps:
        limit = steps[0]["ts"] + 178
        full = [(after["ts"] - before["ts"]) * 1000
                for index, (before, after) in enumerate(zip(steps, steps[1:]))
                if index >= 6 and before["rows"] == 32768 and after["ts"] < limit]
        if full:
            print("32k", len(full), "median_ms", round(median(full), 3), "mean_ms",
                  round(mean(full), 3), "p90_ms", pct(full), "last_step", steps[-1]["step"])
    members = load(directory, prefill)
    groups = collections.defaultdict(list)
    for row in members.values():
        groups[row["window"]].append(row)
    print("window n paired ttft90_s tpot90_ms over20 queue_over20 miss_le4K_4to96K_gt96K over20_by_miss tpot_bad miss_sum")
    for window, rows in sorted(groups.items()):
        good = [row for row in rows if "queue" in row]
        slow = [row for row in good if row["ttft"] > 20]
        def bins(subset):
            return [sum(low < row["work"] <= high for row in subset)
                    for low, high in ((0, 4096), (4096, 98304), (98304, 524288))]
        print(window, len(rows), len(good), pct(row["ttft"] for row in rows), pct(row["tpot"] for row in rows),
              sum(row["ttft"] > 20 for row in rows), sum(row["queue"] > 20 for row in slow), bins(good), bins(slow),
              sum((row["tpot"] or 0) > 30 for row in rows), sum(row["work"] for row in good))
    releases = collections.Counter()
    for line in log.open(errors="replace"):
        if "Released inactive DSV4.1" in line:
            releases[re.search(r"\d\d:\d\d:", line)[0][:-1]] += 1
    print("inactive_release_ranks", sum(releases.values()), "by_minute", dict(sorted(releases.items())))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
