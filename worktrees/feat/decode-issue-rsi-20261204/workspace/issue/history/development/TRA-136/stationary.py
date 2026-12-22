"""Test the built Stage-2 export against phase2-base, then time the normal 79-call path."""
import importlib.util
from pathlib import Path
import os
import sys
import torch
from lightop.attention import mhc
from bench import mhc_call
from bench import measure

base = mhc._stage2_dual_native()
so, = (Path(os.environ['LANE'])/'build_lightop'/os.getenv('STAGE2_VARIANT','stationary')).glob('_mhc_stage2_dual*.so')
spec = importlib.util.spec_from_file_location('tra136._mhc_stage2_dual', so)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print('extensions', base.__file__, module.__file__, flush=True)
assert base.__file__ != module.__file__
torch.manual_seed(136)
with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
    for m in (12,18,24,30,48):
        for norm,emit in [(False,False),(True,False),(True,True)]:
            mix = torch.randn(160,m,24,device='cuda')
            sq = torch.rand(160,m,device='cuda')*128
            scale = torch.randn(3,device='cuda')
            bias = torch.randn(24,device='cuda')
            x = torch.randn(m,5120,dtype=torch.bfloat16,device='cuda') if norm else None
            w = torch.ones_like(x[0]) if norm else None
            for iters in (1,2,5,20,64):
                def run(): return module.mhc_stage2_dual(mix,sq,scale,bias,x,w,1e-20,1e-6,2.,1e-6,iters,emit)
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    out=run()
                for spread in (0.,.1,5.,80.):
                    bias.normal_().mul_(spread)
                    ref=base.mhc_stage2_dual(mix,sq,scale,bias,x,w,1e-20,1e-6,2.,1e-6,iters,emit)
                    before=torch.cuda.memory_stats()['allocation.all.allocated']
                    graph.replay()
                    torch.cuda.current_stream().synchronize()
                    assert before==torch.cuda.memory_stats()['allocation.all.allocated']
                    for i,(a,b) in enumerate(zip(ref,out,strict=True)):
                        if a is not None and not torch.equal(a.view(torch.uint8),b.view(torch.uint8)):
                            delta=(a.float()-b.float()).abs().nan_to_num()
                            print('difference',m,norm,emit,iters,spread,i,'max',delta.max().item(),
                                  'mismatches',(a!=b).sum().item(), 'ref',a.flatten()[:16].tolist(),
                                  'candidate',b.flatten()[:16].tolist(),flush=True)
                            raise AssertionError('bitwise mismatch')
                        assert (a is None) == (b is None)
        print('Stage2 exact',m,flush=True)
for m in (12,18,24,30,48):
    calls=[mhc_call(m, bool(i%2), False) for i in range(79)]
    with torch.inference_mode():
        for name, provider in [('base',base), ('candidate',module)]:
            mhc._stage2_dual_native = lambda: provider
            print(name,m,measure(calls),flush=True)
