"""Compare all 79 checkpoint seams, with changing residuals and frozen model parameters."""
from pathlib import Path
import os
import importlib.util
import torch
from bench import mhc, rand
from checkpoint_seams import weights
from mhc_probe import prepare
from lightop.attention import mhc as light_mhc

base = light_mhc._stage2_dual_native()
path, = (Path(os.environ['LANE'])/'build_lightop'/os.getenv('STAGE2_VARIANT','stationary')).glob('_mhc_stage2_dual*.so')
spec = importlib.util.spec_from_file_location('tra136._mhc_stage2_dual',path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
torch.manual_seed(136)
stream=torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    layers=weights()
    for m in (12,18,24,30,48):
        failures = []
        worst = 0
        for idx,(add,(fn,scale,bias,norm)) in enumerate(layers):
            res,xa,xb = rand(m,4,5120,bf=True),rand(m,5120,bf=True),rand(m,5120,bf=True) if add else None
            prev,post,comb = rand(m,4).sigmoid(),rand(m,4,1).sigmoid()*2,rand(m,4,4).softmax(-1)
            fused = prepare(res,fn,scale,bias,prev,xa,xb,post,comb,norm,True)
            def native():
                return mhc.boundary_with_norm(res,fn,scale,bias,prev,xa+xb if add else xa,
                                              post,comb,norm_weight=norm,emit_int8=True)
            mhc._pack_fn(fn)
            with torch.inference_mode():
                light_mhc._stage2_dual_native = lambda:candidate
                native()
                fused()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    shipped,one=native(),fused()
                light_mhc._stage2_dual_native = lambda:base
                for rep in range(2):
                    res.normal_().mul_(1. if rep==0 else .25)
                    ref=native()
                    before=torch.cuda.memory_stats()['allocation.all.allocated']
                    graph.replay()
                    stream.synchronize()
                    assert before == torch.cuda.memory_stats()['allocation.all.allocated']
                    for col,(r,y,v) in enumerate(zip(ref,shipped,one,strict=True)):
                        assert torch.equal(r.view(torch.uint8),y.view(torch.uint8)),(m,idx,col,'shipped')
                        if col in (5,6):
                            if not torch.equal(v,r): failures.append((idx,rep,col))
                        else:
                            def ordered(t):
                                bits=t.bfloat16().view(torch.int16).int()
                                return torch.where(bits<0,-32768-bits,bits)
                            distance=int((ordered(v)-ordered(r)).abs().max())
                            worst=max(worst,distance)
                            if distance>1: failures.append((idx,rep,col))
        print('M',m,'79 seams × 2 shipped bitwise PASS','one-kernel max BF16 ULP',worst,
              'failures',len(failures),failures[:8],flush=True)
        assert not failures, (m, failures[:8])
