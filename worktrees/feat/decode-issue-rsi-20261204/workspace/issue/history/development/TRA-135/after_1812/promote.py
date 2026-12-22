"""Install only the two qualified source files, keeping checkpoint and final patches recoverable."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

here=Path(__file__).resolve().parent
dev=here.parent
lane=(dev/"../_lanes/TRA-135").resolve()
files={"adapter-das":"hcu_adapter/bridges/vllm_scaled_mm.py",
       "vllm-hcu":"adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py"}
def patch(root):
    return subprocess.check_output(["git","-C",str(root),"diff","phase2-base"])
for repo in files:
    prior=(dev/f"{repo}_inc.patch").read_bytes()
    new=(here/"patches_product"/f"{repo}_inc.patch").read_bytes()
    assert patch(lane/"checkpoint_1812"/repo)==prior
    assert patch(lane/"bridge_1812"/repo)==new
    assert patch(lane/repo) in (prior,new),repo
for repo,name in files.items():
    target=lane/repo/name
    source=lane/"bridge_1812"/repo/name
    if source.read_bytes()!=target.read_bytes():
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as t:
            tmp=Path(t.name)
        try:
            shutil.copy2(source,tmp)
            os.replace(tmp,target)
        finally:
            tmp.unlink(missing_ok=True)
    assert patch(lane/repo)==(here/"patches_product"/f"{repo}_inc.patch").read_bytes(),repo
    print(repo,name,"source diff byte-identical to checked patch")
