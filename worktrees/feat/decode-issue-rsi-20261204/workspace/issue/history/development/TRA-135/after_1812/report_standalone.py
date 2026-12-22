"""Summarize all standalone/paired graph shapes while checking raw sample counts."""
from pathlib import Path
from statistics import median
import json
import sys
def render(d):
    labels=("base","checkpoint","candidate")
    rows={}
    for v in labels:
        assert (d/f"{v}.rc").read_text().strip()=="0"
        data=[json.loads(l) for l in (d/f"{v}.log").read_text().splitlines() if l.startswith('{"m":')]
        assert [r["m"] for r in data]==[12,18,24,30,48]
        for r in data:
            assert r["evict_mib"]==96 and r["replay_alloc"]==0 and len(r["samples"])==11
            for i,k in ((1,"shared_solo"),(6,"layer_joined")):
                assert median(s[i] for s in r["samples"])==r["ms"][k]
            rows[v,r["m"]]=r["ms"]
    print("### 独立 SharedExpert 与双流微测，单卡 40L，ms\n")
    print("| M | Shared 基线 | Shared 18:12 | Shared 本轮 | 双流基线 | 双流 18:12 | 双流本轮 |")
    print("|"+"---|"*7)
    for m in (12,18,24,30,48):
        vals=[rows[v,m][k] for k in ("shared_solo","layer_joined") for v in labels]
        print("| "+str(m)+" | "+" | ".join(f"{x:.6f}" for x in vals)+" |")
    print()
if __name__=="__main__":
    render(Path(sys.argv[1]))
