"""Extract evidence of device availability at entry and exit of each two-rank run."""
from pathlib import Path
import re
import sys
def cards(text):
    a={}
    for line in text.splitlines():
        if re.match(r'^[12]\s',line.strip()):
            fields=line.split()
            a[fields[0]]=(fields[5],fields[6])
    assert set(a)=={'1','2'}
    return a
def idle(data):
    return all(vram=="0%" and float(busy.rstrip("%"))==0 for vram,busy in data.values())
if __name__=="__main__":
    for name in sys.argv[1:]:
        for release in Path(name).glob("*.release"):
            tag=release.with_suffix("")
            rc=int(tag.with_suffix(".rc").read_text())
            before=cards(tag.with_suffix(".log").read_text())
            after=cards(release.read_text())
            print(tag,rc,before,after)
