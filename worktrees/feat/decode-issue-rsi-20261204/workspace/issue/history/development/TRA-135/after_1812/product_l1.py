"""Use the standard bridge + CT callback for the candidate and phase2-base for the oracle."""
import os
from pathlib import Path
import sys
from importlib import import_module
dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
import bench_ab
from hcu_adapter.bridges import vllm_scaled_mm
from hcu_vllm_das.moe.ct_w4a8_overlap import _after_router_shared
vllm_scaled_mm.install()
backend=import_module("vllm.model_executor.kernels.linear.scaled_mm.triton")
assert getattr(backend,vllm_scaled_mm._MARKER)[0] is backend.triton_scaled_mm
# Load the checkpoint's test definitions without its final main() invocation.
path=dev/"l1_tail.py"
src=path.read_text()
assert src.endswith("\nmain()\n")
ns=dict(__name__="tra135_product_l1")
exec(compile(src[:-len("main()\n")],str(path),"exec"),ns)
oracle=ns["gemm"]
def gemm(provider,a,w,sa,sw):
    if provider is ns["base"]:
        return oracle(provider,a,w,sa,sw)
    return _after_router_shared(lambda x: backend.triton_scaled_mm(x,w.t(),sa,sw,bench_ab.torch.bfloat16),a)
ns["gemm"]=gemm
ns["main"]()
