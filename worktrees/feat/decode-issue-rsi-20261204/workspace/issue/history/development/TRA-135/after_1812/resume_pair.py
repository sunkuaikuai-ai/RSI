"""Finish missing pair samples after an idle preflight; preserve all attempts."""
from pathlib import Path
import re
import subprocess
import sys
import time
import datetime

here=Path(__file__).resolve().parent
folder=Path(sys.argv[1]).resolve()
def state():
    text=subprocess.check_output(["ssh","-n","-o","BatchMode=yes","-o","UpdateHostKeys=no","nmz30","/opt/hyhal/bin/hy-smi"],text=True)
    cards=[line.split() for line in text.splitlines() if re.match(r"^[12]\s",line.strip())]
    assert len(cards)==2,cards
    return cards

def free(rows):
    return all(row[5]=="0%" and float(row[6].rstrip("%"))==0 for row in rows)

def archive(tag):
    flags=folder/(tag+".log")
    rows=[line.split() for line in flags.read_text().splitlines() if re.match(r"^[12]\s",line.strip())]
    # Only a pre-launch device refusal can be retried automatically.
    assert len(rows)==2 and not free(rows) and "providers" not in flags.read_text(),tag
    expired=folder/("preflight_"+str(time.time_ns()))
    expired.mkdir()
    for f in folder.glob(tag+".*"):
        f.rename(expired/f.name)

for tag,v in (("base_2","base"),("candidate_2","candidate"),("checkpoint_2","checkpoint"),
              ("checkpoint_2_repeat","checkpoint"),("candidate_2_repeat","candidate"),("base_2_repeat","base")):
    while True:
        rc=folder/(tag+".rc")
        if rc.exists():
            if rc.read_text().strip()=="0": break
            archive(tag)
        assert not (folder/(tag+".log")).exists(),f"{tag} is already running"
        rows=state()
        with (folder/"pair_availability.log").open("a") as f:
            print(datetime.datetime.now().isoformat(timespec="seconds"),tag,[(r[0],r[5],r[6]) for r in rows],file=f)
        if not free(rows):
            time.sleep(15)
            continue
        subprocess.run(["bash",str(here/"product_case.sh"),str(folder/tag),"2",v],check=False)
