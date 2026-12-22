import collections
import datetime
import json
import re
import statistics
import sys
from pathlib import Path

kit = Path(__file__).resolve().parent
root = kit.parents[2]
sys.path.insert(0, str(kit.parent / 'TRA-159'))
from cadence import read_steps
out = root / "verification/tra164_w11_live04_profile01"
prefill = root / "verification/tra164_w11_prof_p01"
analysis = json.loads((kit / "analysis.json").read_text())
steps = read_steps(prefill / "startup.log")
start = int((out / "anchor_ns").read_text()) / 1e9
target = json.loads((out / "summary.json").read_text())
assert target["validated"] and target["total"] == 314 and target["errors"] == target["cancellations"] == 0
assert len(analysis["step_matches"]) == 1
first = analysis["step_matches"][0]
last = first + analysis["observed_steps"] - 1
zone = datetime.timezone(datetime.timedelta(hours=8))
times = {}
counts = collections.Counter()
promotes = 0
for line in (prefill / "startup.log").open(errors="replace"):
    match = re.search(r"INFO (\d+-\d+ \d+:\d+:\d+) .*AX159 step=(\d+) ts=", line)
    if match:
        stamp = datetime.datetime.strptime("2026-" + match[1], "%Y-%m-%d %H:%M:%S")
        times[int(match[2])] = stamp.replace(tzinfo=zone).timestamp() - start
    sample = re.search(r"Worker_PCP(\d+).*AXMEM pre .*retries=(\d+) ooms=(\d+)", line)
    if sample:
        counts[sample[1], int(sample[2]), int(sample[3])] += 1
    if "AXFAIR promote=1" in line:
        promotes += 1
offsets = [round(times[row["step"]], 3) for row in steps[first:last+1]]
assert len(offsets) == 8 and min(offsets) >= 0 and max(offsets) < 120
reference = collections.defaultdict(list)
for index, (active, following) in enumerate(zip(steps, steps[1:])):
    if first - 5 <= index <= last + 5:
        continue
    offset = times[active["step"]]
    if not -110 <= offset < 110 or active["rows"] < 32000:
        continue
    family = "solo" if active["reqs"] == 1 else "pair" if active["reqs"] == 2 else "mixed"
    reference[family].append((following["ts"] - active["ts"])*1000)
print(json.dumps(dict(profiled_step_offsets_s=offsets, first_step=steps[first]["step"],
                      last_step=steps[last]["step"], unprofiled_near32k={name:dict(n=len(series),
                      median_interval_ms=round(statistics.median(series), 3)) for name,series in reference.items()},
                      rank_memory_samples=[list(key) + [count] for key,count in sorted(counts.items())],
                      fair_promotions=promotes), indent=2))
