import importlib.util
import os
from pathlib import Path
import sys

from bench_ab import torch,project

source=Path(os.environ["LANE"])/"ext_cache/adapter_base/router_stagger_triton.py"
spec=importlib.util.spec_from_file_location("tra135_router_reference",source)
base=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=base
spec.loader.exec_module(base)
@torch.inference_mode()
def run(m):
    s=torch.cuda.Stream()
    with torch.cuda.stream(s):
        torch.manual_seed(135+m)
        x=torch.randn(m,5120,device="cuda",dtype=torch.bfloat16)
        w=torch.randn(384,5120,device="cuda",dtype=torch.bfloat16)
        project(x,w)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=s):
            y=project(x,w)
        for amp in (.01,1.,8.):
            x.normal_(std=amp)
            w.normal_()
            w[:32].copy_(w[-1].expand(32,-1))
            ref=base.project(x,w)
            before=torch.cuda.memory_stats()["allocation.all.allocated"]
            g.replay()
            s.synchronize()
            assert before==torch.cuda.memory_stats()["allocation.all.allocated"]
            assert torch.equal(y,ref)
            print(m,amp,"FP32 exact, replay_alloc=0",flush=True)
for m in (12,18,24,30,48):run(m)
