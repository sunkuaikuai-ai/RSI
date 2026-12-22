"""Use the product after_router SharedExpert callback in the checkpoint's link benchmark."""
from pathlib import Path
import sys
source,out=map(Path,sys.argv[1:])
s=source.read_text()
marker="        def fork():"
assert s.count(marker)==1 and s.count("                return shared()")==1
s=s.replace(marker,"        def shared_input(_):\n            return shared()\n"+marker)
s=s.replace("                return shared()",'''                if mode=="after_router":
                    return _after_router_shared(shared_input, x)
                return shared()''')
s=s.replace("import argparse","from hcu_vllm_das.moe.ct_w4a8_overlap import _after_router_shared\nimport argparse",1)
out.write_text(s)
