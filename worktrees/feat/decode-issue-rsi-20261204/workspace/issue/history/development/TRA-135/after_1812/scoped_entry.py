"""Check normal CT selection, numerical parity through the vLLM bridge, and exceptions."""
import os
import runpy
import sys
from pathlib import Path
from collections import Counter
dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
import bench_ab
from bench_ab import torch, hip, fuse_silu_mul_clamp_quant
from hcu_vllm_das.moe.ct_w4a8_overlap import _after_router_shared
from hcu_adapter.bridges import vllm_scaled_mm as bridge
from importlib import import_module

paths=Counter()
original=hip.try_hip_scaled_mm
def record(a,w,*args,**kwargs):
    out=original(a,w,*args,**kwargs)
    paths[(a.shape[0],w.shape[0],hip._overlapping_ll_shared.get(),out is None)]+=1
    return out
hip.try_hip_scaled_mm=record
runpy.run_path(str(dev/"validate_overlap_entry.py"),run_name="__main__")
for n in (4608,5120):
    assert paths[48,n,True,True] and paths[48,n,False,False], paths
    assert paths[24,n,False,False] and not paths[24,n,True,True], paths
print("CT path selection OK",dict(paths), flush=True)

@torch.inference_mode()
def verify():
    s=torch.cuda.Stream()
    with torch.cuda.stream(s):
        x=torch.zeros(48,5120,device="cuda",dtype=torch.bfloat16)
        def abort(_):
            assert hip._overlapping_ll_shared.get()
            raise ValueError("injected")
        try: _after_router_shared(abort,x)
        except ValueError as err: assert str(err)=="injected"
        else: raise AssertionError("lost exception")
        assert not hip._overlapping_ll_shared.get()
        bridge.install()
        triton=import_module("vllm.model_executor.kernels.linear.scaled_mm.triton")
        assert getattr(triton,bridge._MARKER)[0] is triton.triton_scaled_mm
        torch.manual_seed(1866)
        a=torch.randint(-127,128,(48,5120),device="cuda",dtype=torch.int8)
        w,d=[torch.randint(-127,128,shape,device="cuda",dtype=torch.int8) for shape in ((4608,5120),(5120,2304))]
        sa,su,sd=[torch.rand(n,1,device="cuda")*.004 for n in (48,4608,5120)]
        def layer(_):
            up=triton.triton_scaled_mm(a,w.t(),sa,su,torch.bfloat16)
            q,scale=fuse_silu_mul_clamp_quant(up,10.)
            down=triton.triton_scaled_mm(q,d.t(),scale,sd,torch.bfloat16)
            return up,q,scale,down
        _after_router_shared(layer,x)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=s):
            ys=_after_router_shared(layer,x)
        for _ in range(5):
            a.random_(-127,128)
            ref=layer(x)
            before=torch.cuda.memory_stats()["allocation.all.allocated"]
            g.replay();s.synchronize()
            assert before==torch.cuda.memory_stats()["allocation.all.allocated"]
            assert all(torch.equal(t,r) for t,r in zip(ys,ref))
        print("official triton_scaled_mm binding M=48: GateUp, INT8, scale, Down exact; 5 replay_alloc=0; scope restored",flush=True)
verify()
