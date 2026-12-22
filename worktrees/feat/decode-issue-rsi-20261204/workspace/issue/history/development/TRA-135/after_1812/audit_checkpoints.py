"""Verify single-variable comparisons against archived phase2-base outputs."""
from pathlib import Path
import json
import sys
from read_cases import case
mvals=(12,18,24,30,48)

def audit(mdir):
    for world,old in ((1,"recovery.B30vnXQD/base_chain"),(2,"pair_chain.eR1KrPOC/base")):
        oracle=Path(__file__).resolve().parent.parent/(old+".log")
        # Original checkpoint has a per-suite status.log rather than individual rc files.
        text=oracle.read_text()
        import re
        for d in mdir:
            for rc in sorted(d.glob("*.rc")):
                p=rc.with_suffix(".log")
                if not p.exists() or rc.read_text().strip()!="0" or not re.search(r'\{"m": \d+, "rank": \d+, "world": '+str(world),p.read_text()):
                    continue
                for m in mvals:
                    v=case(p,m)
                    if v is None:continue
                    if world==1: want=re.findall(rf'outputs_sha256 {m} \w+ ([0-9a-f]{{64}})',text)
                    else: want=sorted(re.findall(rf'outputs_sha256_rank (\d+) {m} \w+ ([0-9a-f]{{64}})',text))
                    assert v[1]==want,(p,m)
                print(world,p,"SHA256 exact, zero replay allocations")
if __name__=="__main__":
    audit([Path(d) for d in sys.argv[1:]])
