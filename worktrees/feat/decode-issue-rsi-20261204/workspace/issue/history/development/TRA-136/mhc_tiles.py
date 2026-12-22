"""Compare actual checkpoint seams with 32/64-wide tiles using the same Stage-2 provider."""
import inspect
import os
import statistics
import torch
from bench import mhc
from checkpoint_seams import calls_for
from lightop.attention import mhc as native
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

path,=(Path(os.environ['LANE'])/'build_lightop/columns_exact').glob('_mhc_stage2_dual*.so')
spec=spec_from_file_location('tra136._mhc_stage2_dual',path)
mod=module_from_spec(spec)
spec.loader.exec_module(mod)
native._stage2_dual_native=lambda:mod

source=inspect.getsource(mhc.boundary_with_norm.__wrapped__)
target='block_m, warps = 16, 2'
assert source.count(target)==1
torch.manual_seed(136)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream),torch.inference_mode(False):
    flush=torch.ones(64<<20,device='cuda')
    for m in (24,12,18,30,48):
        calls=calls_for(m,False)
        for bk,bm,warps in ((32,16,2),(32,16,4),(32,32,4),(32,32,2),(64,16,2),(64,16,4),(64,32,4),(64,32,8),(64,16,8)):
            src=source.replace(target,f'block_m, warps = {bm}, {warps}').replace('block_k = 32',f'block_k = {bk}')
            namespace=dict(mhc.__dict__)
            exec(src,namespace)
            mhc.boundary_with_norm=namespace['boundary_with_norm']
            from checkpoint_seams import weights
            for _,(fn,*_) in weights(): mhc._pack_fn(fn,bk)
            for f in calls: f()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                for f in calls: f()
            ts=[]
            for _ in range(15):
                flush.add_(1)
                a,b=torch.cuda.Event(True),torch.cuda.Event(True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b))
            print('tiles',m,bk,bm,warps,'ms',statistics.median(ts),flush=True)
