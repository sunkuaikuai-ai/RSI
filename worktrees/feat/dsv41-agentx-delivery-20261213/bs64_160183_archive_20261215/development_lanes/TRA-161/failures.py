import collections
import csv
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

lanes = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(lanes / "TRA-158"))
from paired import load

run = Path(sys.argv[1])
art = Path((run / "path").read_text().strip())
records = [json.loads(line) for line in (art / "profile_export.jsonl").open()]
stats = json.loads(Path(str(run) + ".windows.jsonl").read_text().splitlines()[-1])
assert stats["final"]
bad = {item[0] for item in stats["windows"] if item[-1]}
origin = min(row["metadata"]["request_start_ns"] for row in records)
events = load(run, Path((run / "prefill").read_text().strip()))
assert len(events) == len(records)
seen = collections.Counter()
selected = collections.Counter()
requests = []
for number, record in enumerate(records, start=1):
    meta = record["metadata"]
    row = events[meta["conversation_id"], meta["turn_index"]]
    seen[row["prompt"]] += 1
    if row["window"] not in bad:
        continue
    selected[row["window"]] += 1
    requests.append((row["window"], number, round((row["start_ns"] - origin) / 1e9, 6),
                     round((row["end_ns"] - origin) / 1e9, 6), row["prompt"], row["output"],
                     row["work"], row["queue"], row["ttft"], row["tpot"]))
assert all(count == selected[window] for window, count, _, _, failed in stats["windows"] if failed)
print("bad_windows", sorted(bad), "responses", len(requests), "over20", sum(row[8] > 20 for row in requests),
      "wait_over20", sum(row[7] > 20 for row in requests))
with (run / "bad_window_keys.csv").open("x") as output:
    writer = csv.writer(output)
    writer.writerow(("window", "profile_export_line", "start_s", "end_s", "prompt", "output",
                     "p_miss", "p_queue_s", "ttft_s", "tpot_ms"))
    writer.writerows(sorted(requests))
console = (art / "console.log").read_text(errors="replace")
timing, = [dict(re.findall(r"(\w+_ns)=(\d+)", line)) for line in console.splitlines()
           if "PhaseRecordsStats(phase=CreditPhase.PROFILING" in line]
end = int(timing["sent_end_ns"])
deadline = int(timing["requests_end_ns"])
arrivals = []
producers = {}
for line in (run / "prefill_delta.log").open(errors="replace"):
    if "AXPREFIX mode=" in line:
        fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
        stamp = int(fields["wall_ns"])
        if stamp >= origin:
            arrivals.append((int(fields["prompt"]), int(fields["admit"]), stamp, float(fields["queue_ms"])))
    match = re.search(r"window producer=True transfer=(xfer-[0-9a-f-]+) group=1 context_tokens=(\d+)", line)
    if match:
        producers.setdefault(int(match[2]), []).append((match[1], line))
observed = collections.Counter(row[0] + 1 for row in arrivals)
assert len(arrivals) == 5429 and not seen - observed
missing, = (observed - seen).elements()
assert observed[missing] == 1
(prompt, cached, admitted, queue_ms), = [row for row in arrivals if row[0] == missing - 1]
(transfer, producer), = producers[prompt]
decode = run.parent / "tra151_512k_72cu_d01"
received, = [line for line in (decode / "decode.log").open(errors="replace")
             if transfer in line and "Mooncake received " in line]
router, = [line for line in (decode / "proxy.log").open(errors="replace")
           if transfer in line and "PD_ROUTER wall_ns=" in line]
router_ns = int(re.search(r"wall_ns=(\d+)", router)[1])


def seconds_after_deadline(line):
    stamp = datetime.strptime("2026-" + line.split("INFO ", 1)[1][:14], "%Y-%m-%d %H:%M:%S")
    return round(stamp.replace(tzinfo=timezone(timedelta(hours=8))).timestamp() - deadline / 1e9, 3)


print("single_unmatched", dict(prompt_seen_by_p=prompt, cached=cached, missed=prompt-cached,
      router_before_stop_s=round((end-router_ns)/1e9, 4), queue_s=queue_ms/1000,
      admitted_after_stop_s=round((admitted-end)/1e9, 4), grace_remaining_s=round((deadline-admitted)/1e9, 4),
      producer_sec_floor_after_deadline=seconds_after_deadline(producer),
      decoder_sec_floor_after_deadline=seconds_after_deadline(received)))
