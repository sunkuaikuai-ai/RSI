"""Assert scoped provider order, full CT output parity, and cold-plan fallback."""
from collections import Counter
from importlib import import_module
import os
from pathlib import Path
import runpy
import sys
dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
import bench_ab
from bench_ab import hip, vendor, torch
from hcu_adapter.bridges import vllm_scaled_mm as bridge
from hcu_vllm_das.moe.ct_w4a8_overlap import _after_router_shared

calls=[]
force_miss=False
def instrument(provider,name):
    original=getattr(provider,name)
    def invoke(a,w,*args,**kwargs):
        scoped=bridge._ll_shared.get()
        miss=force_miss and scoped and provider is vendor
        y=None if miss else original(a,w,*args,**kwargs)
        calls.append((a.shape[0],w.shape[0],scoped,"vendor" if provider is vendor else "native",y is not None))
        return y
    setattr(provider,name,invoke)

instrument(hip,"try_hip_scaled_mm")
instrument(vendor,"try_scaled_mm")
bridge.install()
backend=import_module("vllm.model_executor.kernels.linear.scaled_mm.triton")
assert getattr(backend,bridge._MARKER)[0] is backend.triton_scaled_mm

def mm(a,w,sa,sw,kid=None):
    assert kid is None
    return backend.triton_scaled_mm(a,w.t(),sa,sw,torch.bfloat16)
bench_ab.mm=mm
runpy.run_path(str(dev/"validate_overlap_entry.py"),run_name="__main__")
c=Counter(calls)
for n in (4608,5120):
    assert c[48,n,True,"vendor",True] and c[48,n,False,"native",True],c
    assert c[24,n,False,"native",True] and not c[24,n,True,"vendor",True],c
print("normal CT entry PASS",c,flush=True)
try:
    def fail(t):
        assert bridge._ll_shared.get()
        raise LookupError("test")
    _after_router_shared(fail,torch.empty(48,1))
except LookupError as e:
    assert e.args==("test",) and not bridge._ll_shared.get()
else: raise AssertionError("exception was suppressed")

force_miss=True
calls.clear()
runpy.run_path(str(dev/"validate_overlap_entry.py"),run_name="__main__")
for n in (4608,5120):
    selected=[p for m,nc,scoped,*p in calls if m==48 and nc==n and scoped]
    assert selected and selected[::2]==[["vendor",False]]*(len(selected)//2),selected
    assert selected[1::2]==[["native",True]]*(len(selected)//2),selected
print("cold/missing vendor fallback and scope restoration PASS",flush=True)
