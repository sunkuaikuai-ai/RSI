import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "TRA-155"))
from report import read, pct, attach


def load(run, prefill):
    art = Path((run / "path").read_text().strip())
    records = read(art / "profile_export.jsonl")
    origin = min(record["metadata"]["request_start_ns"] for record in records)
    rows = {}
    for record in records:
        meta = record["metadata"]
        if record.get("error") or meta.get("was_cancelled"):
            continue
        key = (meta["conversation_id"], meta["turn_index"])
        values = record["metrics"]
        assert key not in rows
        rows[key] = dict(start_ns=meta["request_start_ns"], end_ns=meta["request_end_ns"],
                         window=(meta["request_end_ns"] - origin) // 120000000000,
                         prompt=int(values["usage_prompt_tokens"]["value"]),
                         output=int(values["usage_completion_tokens"]["value"]),
                         ttft=values["time_to_first_token"]["value"] / 1000,
                         tpot=values.get("inter_token_latency", {}).get("value"))
    attach(list(rows.values()), prefill / "startup.log")
    return rows


def compare(old, new):
    common = old.keys() & new.keys()
    lengths = lambda row: (row["prompt"], row["output"])
    identical = {key for key in common if lengths(old[key]) == lengths(new[key])}
    print("counts", len(old), len(new), "common", len(common), "length_mismatch", len(common - identical))
    def summarize(title, keys):
        group = keys & identical
        if not group:
            return
        linked = {key for key in group if "queue" in old[key] and "queue" in new[key]}
        result = dict(name=title, target=len(keys), pairs=len(group), paired_queue=len(linked),
                      improved=sum(new[key]["ttft"] < old[key]["ttft"] for key in group))
        for label, source in (("before", old), ("after", new)):
            result[label] = dict(ttft90=pct(source[key]["ttft"] for key in group),
                                 ttft99=pct((source[key]["ttft"] for key in group), .99),
                                 slow=sum(source[key]["ttft"] > 20 for key in group),
                                 over120=sum(source[key]["ttft"] > 120 for key in group),
                                 tpot90=pct(source[key]["tpot"] for key in group),
                                 queue90=pct(source[key]["queue"] for key in linked),
                                 work=sum(source[key]["work"] for key in linked))
        print(json.dumps(result, separators=(",", ":")))
    summarize("all", old.keys())
    for window in (0, 2, 4, 5):
        summarize(f"old_w{window}", {key for key, row in old.items() if row["window"] == window})
    for label, low, high in (("short", 0, 4096), ("medium", 4096, 98304), ("long", 98304, 524288)):
        summarize(label, {key for key, row in old.items() if low < row.get("work", 0) <= high})
    for window in sorted(set(row["window"] for row in new.values())):
        rows = [row for row in new.values() if row["window"] == window]
        late = [row for row in rows if row["ttft"] > 20]
        slow_by_miss = collections.Counter(
            "unknown" if "work" not in row else "short" if row["work"] <= 4096
            else "medium" if row["work"] <= 98304 else "long" for row in late)
        print("end_window", window, len(rows), "over20", len(late), dict(slow_by_miss),
              "queue_over20", sum(row.get("queue", 0) > 20 for row in late),
              "ttft_p90_p99", pct(row["ttft"] for row in rows), pct((row["ttft"] for row in rows), .99))


if __name__ == "__main__":
    older, before, current, after = map(Path, sys.argv[1:])
    compare(load(older, before), load(current, after))
