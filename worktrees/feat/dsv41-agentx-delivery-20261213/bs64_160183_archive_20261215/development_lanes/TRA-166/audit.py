import collections
import datetime
import json
import re
from pathlib import Path

kit = Path(__file__).resolve().parent
root = kit.parents[2] / "verification"
failed = "tra164_exact_restore_p01"
logs = [failed, "tra161_exact_512k_p01", "tra164_w11_prof_p01", "tra159_p32k_fair90_01",
        "tra157_fair_kv160_512k_p01", "tra157_spf_kv160_512k_p01", "tra151_512k_order12_p01"]
pattern = re.compile(r"Worker_PCP(\d+)_EP\d+ .*?INFO (\d+-\d+ \d+:\d+:\d+).*?\] (AXMEM pre|Released inactive DSV4.1 segments) (.*)")
def elapsed(start, end):
    return int((datetime.datetime.fromisoformat("2026-"+end)-datetime.datetime.fromisoformat("2026-"+start)).total_seconds())
def study(name):
    path = root/name/"startup.log"
    samples = collections.defaultdict(list)
    trims = collections.defaultdict(list)
    fatal = []
    for line in path.open(errors="replace"):
        if "HIP failure:" in line or "EngineCore encountered a fatal error" in line:
            fatal.append(line.strip()[:160])
        match = pattern.search(line)
        if not match:
            continue
        rank, stamp, kind, data = match.groups()
        if kind == "AXMEM pre":
            row = {key:int(value) for key,value in re.findall(r"(\w+)=(\d+)",data)}
            row.update(time=stamp, inactive=row["reserved"]-row["active"], bucket=row["external"]//1280)
            samples[rank].append(row)
        else:
            trims[rank].append([stamp,data])
    stats = {}
    for rank, group in sorted(samples.items()):
        if name == failed:
            group = [row for row in group if row["time"] >= "12-13 20:03:03"]
        if not group:
            continue
        zero = [row["time"] for row in group if not row["free"]]
        recent = []
        for row in reversed(group):
            if row["free"]:
                break
            recent.append(row)
        first, last = group[0], group[-1]
        trim = trims[rank][-1] if trims[rank] else None
        after = [row for row in group if trim is None or row["time"] >= trim[0]]
        stats[rank] = dict(n=len(group), zeros=len(zero), first_zero=zero[0] if zero else None,
                           last_zero=zero[-1] if zero else None, trailing_zero_samples=len(recent),
                           zero_span_s=elapsed(recent[-1]["time"],last["time"]) if recent else 0,
                           trim_count=len(trims[rank]), last_trim=trim, first=first, last=last,
                           after_trim_buckets=sorted(set(row["bucket"] for row in after)),
                           low_512=sum(row["free"] < 512 for row in group),
                           low_1024=sum(row["free"] < 1024 for row in group),
                           mins={key:min(row[key] for row in group) for key in ("alloc","active","reserved","external","free")},
                           maxs={key:max(row[key] for row in group) for key in ("alloc","active","reserved","external","split","retries","ooms")},
                           delta={key:last[key]-first[key] for key in ("alloc","active","reserved","external","free")})
    print(name, "ranks",len(stats),"ranks_reaching_zero",sum(bool(item["zeros"]) for item in stats.values()),
          "zero_samples",sum(item["zeros"] for item in stats.values()),"fatal",len(fatal),flush=True)
    if name == failed:
        assert len(stats)==8 and len(fatal)>=1
        print("rank2",json.dumps(stats["2"]),flush=True)
        with (kit/"timeline.json").open("x") as stream:
            json.dump(dict(samples=samples, trims=trims), stream)
    return dict(ranks=stats, fatal=fatal)
results={name:study(name) for name in logs if (root/name/"startup.log").is_file()}
with (kit/"memory.json").open("x") as stream:
    json.dump(results,stream,indent=2)
