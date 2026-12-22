import collections
import re


def match_admissions(rows, log):
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[row["prompt"], row["queue"], row["work"]].append(row)
    with log.open(errors="replace") as stream:
        for line in stream:
            if "AXPREFIX mode=" not in line:
                continue
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            stamp = int(fields["wall_ns"]) / 1e9
            queue = float(fields["queue_ms"]) / 1000
            prompt = int(fields["prompt"])
            key = prompt + 1, queue, max(1, prompt - int(fields["admit"]))
            candidates = [row for row in buckets.get(key, ())
                          if -.015 <= stamp - queue - row["start_ns"] / 1e9 < 12
                          and stamp < row["end_ns"] / 1e9 + .025]
            if len(candidates) == 1:
                row, = candidates
                row["admit"] = stamp
                buckets[key].remove(row)
    assert not any(buckets.values()), "Could not disambiguate all P admissions"
