"""Read concatenated torchrun records, fail closed on incomplete runs and mismatched oracles."""
from pathlib import Path
import json
import re
from statistics import median
import sys

def case(log, shape):
    assert log.with_suffix(".rc").read_text().strip() == "0", log
    raw = log.read_text()
    decoder = json.JSONDecoder()
    rows = [decoder.raw_decode(raw[m.start():])[0] for m in re.finditer(r'\{"m":',raw)]
    data = sorted([r for r in rows if r["m"] == shape], key=lambda r:r["rank"])
    if not data:
        return None
    assert [r["rank"] for r in data] == list(range(data[0]["world"]))
    assert all(r["layers"]==40 and r["evict_mib"]==96 and r["replay_alloc"]==0 and len(r["samples"])==15 for r in data)
    if len(data)==1:
        digests = re.findall(rf'outputs_sha256 {shape} \w+ ([a-f0-9]{{64}})', raw)
    else:
        digests = sorted(re.findall(rf'outputs_sha256_rank (\d+) {shape} \w+ ([a-f0-9]{{64}})', raw))
    assert len(digests) == len(data)
    times = [max(t) for t in zip(*(r["samples"] for r in data))]
    return median(times),digests

if __name__ == "__main__":
    root=Path(sys.argv[1])
    oracle = {}
    for rc in sorted(root.glob("*.rc")):
        log = rc.with_suffix(".log")
        if rc.read_text().strip() != "0":
            print(log.stem, "excluded, exit", rc.read_text().strip())
            continue
        cols = []
        for m in (12,18,24,30,48):
            row = case(log,m)
            if row is None: continue
            ms, hashes = row
            assert oracle.setdefault(m,hashes)==hashes
            cols.append(f"{m}={ms:.6f}")
        print(log.stem, *cols)
