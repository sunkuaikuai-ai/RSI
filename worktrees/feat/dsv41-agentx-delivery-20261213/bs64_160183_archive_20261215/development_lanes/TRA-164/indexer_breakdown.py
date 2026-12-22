import collections
import gzip
import json
import statistics
from pathlib import Path

kit = Path(__file__).resolve().parent
results = []
for path in sorted((kit / "parsed").glob("*.kernels.jsonl.gz")):
    with gzip.open(path, "rt") as source:
        steps = list(map(json.loads, source))
    for idx, step in enumerate(steps[:-1]):
        durations = collections.Counter()
        counts = collections.Counter()
        streams = collections.defaultdict(list)
        for begin, end, name, stream in step:
            streams[stream].append(name)
            if "mbtopk::" in name:
                category = "mbtopk"
            elif "fp4_mqa::" in name:
                category = "fp4_mqa"
            elif "_indexer_topk_post" in name:
                category = "post"
            elif "mega_moe_w4a8_kernel" in name:
                category = "mega_moe"
            else:
                continue
            durations[category] += end - begin
            counts[category] += 1
        for names in streams.values():
            for pos, name in enumerate(names):
                if "mbtopk::fill" in name:
                    counts["select"] += 1
                    before = any("fp4_mqa::" in prior for prior in names[max(0, pos - 8):pos])
                    after = any("_indexer_topk_post" in later for later in names[pos + 1:pos + 16])
                    counts["between_mqa_and_post"] += int(before and after)
        results.append(dict(rank=path.name.split(".")[0], step=idx, counts=counts, duration_ms=durations))
assert len(results) == 56
summary = {}
for field in ("counts", "duration_ms"):
    summary[field] = {}
    for key in sorted({key for item in results for key in item[field]}):
        values = [item[field].get(key, 0) for item in results]
        summary[field][key] = dict(median=round(statistics.median(values), 3),
                                   mean=round(statistics.mean(values), 3), total=round(sum(values), 3))
print(json.dumps(dict(summary=summary, per_step_rank=results), indent=2))
