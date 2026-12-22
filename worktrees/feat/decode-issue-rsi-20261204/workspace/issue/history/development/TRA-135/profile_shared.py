import ctypes
import os
import torch
from bench_ab import mm, fuse_silu_mul_clamp_quant
from fusion import fused, pack

@torch.inference_mode()
def main():
    m=24
    mode=int(os.environ["PACK_FUSED"])
    torch.manual_seed(135+m)
    s=torch.cuda.Stream()
    with torch.cuda.stream(s):
        def i8(*shape):
            return torch.randint(-128,128,shape,device="cuda",dtype=torch.int8)
        up=i8(40,4608,5120)
        down=i8(40,5120,2304)
        a=i8(m,5120)
        sa,su,sd=[torch.rand(n,1,device="cuda")*.004 for n in (m,4608,5120)]
        if mode:
            up=torch.stack([pack(w,mode) for w in up])
            su=pack(su,mode)
        def layer(i):
            if mode: q,scale=fused(a,up[i],sa,su,mode)
            else: q,scale=fuse_silu_mul_clamp_quant(mm(a,up[i],sa,su),10.)
            return mm(q,down[i],scale,sd)
        layer(0)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=s):
            for i in range(40): out=layer(i)
        g.replay()
        s.synchronize()
        hip=ctypes.CDLL("libamdhip64.so")
        before=torch.cuda.memory_stats()["allocation.all.allocated"]
        assert hip.hipProfilerStart()==0
        g.replay()
        s.synchronize()
        assert hip.hipProfilerStop()==0
        assert before==torch.cuda.memory_stats()["allocation.all.allocated"]
        print("mode",mode,"replay allocation delta",0,flush=True)
main()
