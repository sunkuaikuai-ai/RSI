import csv
import json
import re
import statistics
import sys
from pathlib import Path

work, log = map(Path, sys.argv[1:3])
docs = [json.loads(path.read_text()) for path in sorted((work / "parsed").glob("*.summary.json"))]
assert len(docs) == 8
assert {int(re.search(r"_ep(\d+)_", doc["file"])[1]) for doc in docs} == set(range(8))
shapes = [[(item["rows"], item["reqs"]) for item in doc["steps"]] for doc in docs]
assert all(value == shapes[0] for value in shapes)
shapes = shapes[0]
assert len(shapes) >= 2
entries = []
stamp = None
pattern = re.compile(r"AX159 step=(\d+) ts=([\d.]+) rows=(\d+) reqs=(\d+) continued=(\d+) largest=(\d+)")
for line in log.open(errors="replace"):
    if 'POST /start_profile HTTP' in line and '200 OK' in line:
        stamp = len(entries)
    match = pattern.search(line)
    if match:
        step, clock, rows, requests, continued, largest = match.groups()
        entries.append(dict(step=int(step), ts=float(clock), rows=int(rows), reqs=int(requests),
                            continued=int(continued), largest=int(largest)))
matches = [idx for idx in range(len(entries)-len(shapes)+1)
           if [(row["rows"], row["reqs"]) for row in entries[idx:idx+len(shapes)]] == shapes]
if len(matches) > 1 and stamp is not None:
    matches = [idx for idx in matches if abs(idx-stamp) <= 5]
with (work / 'rows.csv').open() as stream:
    rows_by_rank = {(int(item["index"]), int(item["rank"])): item for item in csv.DictReader(stream)}
overlap = {(row["step"], int(re.search(r"_ep(\d+)_", row["rank"])[1])): row
           for row in map(json.loads, (work / "overlap.jsonl").open())}
records = []
for idx, (rows, reqs) in enumerate(shapes[:-1]):
    for rank in range(8):
        record = {key: float(value) for key, value in rows_by_rank[idx, rank].items()}
        record.update({key: overlap[idx,rank][key] for key in ("free_gap","malloc_gap","sync_gap")})
        records.append(record)
def describe(values):
    fields = "cycle gap moe comm gemm mla mhc qrope qcalls gather indexer free_gap malloc_gap sync_gap other".split()
    return {field: round(statistics.median(item[field] for item in values), 3) for field in fields}
groups = []
for index, shape in enumerate(shapes[:-1]):
    subset = [row for row in records if row["index"] == index]
    result = dict(index=index, rows=shape[0], reqs=shape[1], sum_seq=docs[0]["steps"][index]["sum_seq"],
                  medians=describe(subset), max_gap=round(max(row["gap"] for row in subset), 3))
    if len(matches)==1:
        result.update(entries[matches[0]+index])
    groups.append(result)
print(json.dumps(dict(step_matches=matches, start_marker=stamp, observed_steps=len(shapes),
                      complete_steps=len(shapes)-1, ranks=len(docs), shapes=shapes,
                      selected_1to2_near32k=sum(rows>=32000 and 1<=count<=2 for rows,count in shapes[:-1]),
                      medians=describe(records), groups=groups),indent=2))
