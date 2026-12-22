"""Audit the exact GateUp operands of the M=48, rank-0 chain for the packed fusion."""
from pathlib import Path
import os
import sys
sys.path.insert(0,os.environ["DEV"])
from bench_ab import torch,mm,fuse_silu_mul_clamp_quant
from fusion import fused,pack

def ulp(a,b):
    def ordered(x):
        t=x.view(torch.int16).int() if x.dtype==torch.bfloat16 else x.view(torch.int32).long()
        return torch.where(t<0, torch.iinfo(torch.int16 if x.dtype==torch.bfloat16 else torch.int32).min-t,t)
    return (ordered(a)-ordered(b)).abs().max().item()

@torch.inference_mode()
def main():
    m=48
    torch.manual_seed(135+m)
    def ints(shape):return torch.randint(-96,96,shape,device="cuda",dtype=torch.int8)
    x=torch.randn(m,5120,device="cuda",dtype=torch.bfloat16)
    a=ints((m,5120));rw=torch.randn(40,384,5120,device="cuda",dtype=torch.bfloat16)
    uw,dw=ints((40,4608,5120)),ints((40,5120,2304))
    sa,su,sd=[(torch.rand(n,1,device="cuda")+.01)*.005 for n in (m,4608,5120)]
    stream=torch.cuda.Stream();torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for i in range(40):
            q0,s0=fuse_silu_mul_clamp_quant(mm(a,uw[i],sa,su),10.)
            q,s=fused(a,pack(uw[i],9),sa,pack(su,9),9)
            y0=mm(q0,dw[i],s0,sd); y=mm(q,dw[i],s,sd)
            print(i,"INT8_mismatch",q.ne(q0).sum().item(),"scale_ulp",ulp(s,s0),"down_ulp",ulp(y,y0),flush=True)
main()
