"""Wait for HCU 1,2 and retry only failed idle preflights."""
from pathlib import Path
from datetime import datetime
import subprocess
import time
from review_pair_load import cards,idle

d=Path(__file__).resolve().parent
for flavor in ("candidate","checkpoint","base"):
    for existing in sorted(d.glob(f"product_trace_{flavor}.*"),reverse=True):
        if (existing/"evidence.rc").exists() and idle(cards((existing/"release").read_text())):
            break
    else:
        while True:
            smi=subprocess.check_output(["ssh","-n","-o","BatchMode=yes","-o","UpdateHostKeys=no","nmz30","/opt/hyhal/bin/hy-smi"],text=True)
            state=cards(smi)
            with (d/"trace_availability.log").open("a") as log:
                print(datetime.now().isoformat(timespec="seconds"),flavor,state,file=log)
            if not idle(state):
                time.sleep(45)
                continue
            p=subprocess.run(["bash",str(d/"product_trace.sh"),flavor],stdout=subprocess.PIPE,text=True)
            path=Path(p.stdout.strip())
            if p.returncode==0:
                assert (path/"evidence.rc").read_text().strip()=="0"
                break
            raw=(path/"trace.log").read_text()
            assert not idle(cards(raw)) and "product providers" not in raw,(flavor,path)
