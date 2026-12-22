"""Break down two-rank hipprof dispatches. Intersections use per-device timestamps only."""
from pathlib import Path
import gzip
import json
import sys

def overlap(a,b):
    return sum(max(0,min(e["ts"]+e["dur"],f["ts"]+f["dur"])-max(e["ts"],f["ts"]))
               for e in a for f in b)/1000

def groups(file):
    with gzip.open(file,"rt") as source:
        events=json.load(source)["traceEvents"]
    assert not any("alloc" in e["name"].lower() for e in events if e.get("cat")=="HIP")
    kernels=sorted((e for e in events if e.get("cat")=="HIPOPS"),key=lambda e:e["ts"])
    assert len(kernels)==400
    shared=[e for e in kernels if any(k in e["name"] for k in ("v30_ck","Cijk","swiglu"))]
    assert len(shared)==120 and all("swiglu" in e["name"] for e in shared[1::3])
    result={}
    for name in ("dispatch_send","dispatch_recv","combine_send","combine_recv"):
        group=[e for e in kernels if name in e["name"]]
        assert len(group)==40
        result[name]={"kernel_ms":sum(e["dur"] for e in group)/1000,
                      "overlap_up":overlap(group,shared[::3]),"overlap_down":overlap(group,shared[2::3])}
    result["gateup"]=shared[0]["name"].split("(")[0]
    result["down"]=shared[2]["name"].split("(")[0]
    return result

if __name__=="__main__":
    for name in sys.argv[1:]:
        print(name,json.dumps(groups(Path(name))))
