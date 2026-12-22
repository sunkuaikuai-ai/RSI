import collections
import json
import re
import sys
from pathlib import Path


def counters(path):
    stats = collections.Counter()
    for line in path.read_text().splitlines():
        key = line.split("{")[0]
        if key in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
                   "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
                   "vllm:num_preemptions_total"):
            stats[key.split(":")[1]] += int(float(line.split()[-1]))
    return stats


def summarize(art, log):
    stats = {}
    for role in ("prefill", "decode"):
        before = counters(art / f"baseline_{role}.prom")
        after = counters(art / f"final_{role}.prom")
        assert all(after[name] >= value for name, value in before.items())
        change = after - before
        change["hit_pct"] = round(100 * change["prefix_cache_hits_total"] / change["prefix_cache_queries_total"], 4)
        stats[role] = dict(change)
    with (art / "profile_export.jsonl").open() as stream:
        origin = min(json.loads(line)["metadata"]["request_start_ns"] for line in stream)
    with (art / "console.log").open(errors="replace") as stream:
        sent = [int(match[1].replace(",", "")) for line in stream
                if (match := re.search(r"Phase profiling .*sending complete .*?sent=([\d,]+)", line))]
    assert len(sent) == 1
    rows = []
    with log.open(errors="replace") as stream:
        for line in stream:
            if "AXPREFIX mode=" not in line:
                continue
            info = dict(re.findall(r"(\w+)=([\d.]+)", line))
            if int(info["wall_ns"]) < origin:
                continue
            prompt, hit, arrival, seen = [int(info[name]) for name in ("prompt", "admit", "arrival", "seen")]
            rows.append((prompt, hit, prompt - hit, max(0, arrival - hit), max(0, seen - hit), float(info["queue_ms"])))
            if len(rows) == sent[0]:
                break
    assert len(rows) == sent[0]
    total = sum(row[2] for row in rows)
    assert sum(row[1] for row in rows) == stats["prefill"]["prefix_cache_hits_total"]
    assert sum(row[0] for row in rows) == stats["prefill"]["prefix_cache_queries_total"]
    for label, group in (("all", rows), ("at_most_16Ki", [row for row in rows if row[2] <= 16384]),
                         ("over_16Ki", [row for row in rows if row[2] > 16384]),
                         ("over_96Ki", [row for row in rows if row[2] > 98304]),
                         ("queue_over_20s", [row for row in rows if row[5] > 20000])):
        queries, hits, missed, lost, prior = [sum(row[column] for row in group) for column in range(5)]
        stats[label] = dict(n=len(group), prompt=queries, hit=hits, missed=missed,
                            hit_pct=round(100 * hits / max(1, queries), 4),
                            miss_share_pct=round(100 * missed / max(1, total), 4),
                            lost_during_wait=lost, previously_seen_gap=prior)
    return stats


if __name__ == "__main__":
    print(json.dumps(summarize(*map(Path, sys.argv[1:])), indent=2))
