from bench_ab import torch, mm, graph, fuse_silu_mul_clamp_quant
import os
from fusion import fused,pack

@torch.inference_mode()
def run():
    for m in [12,18,24,30,48]:
        torch.manual_seed(m)
        a=torch.randint(-128,128,(m,5120),device="cuda",dtype=torch.int8)
        w=torch.randint(-128,128,(4608,5120),device="cuda",dtype=torch.int8)
        sa=torch.rand(m,1,device="cuda")*.004
        sw=torch.rand(4608,1,device="cuda")*.004
        packed=int(os.getenv("PACK_FUSED","0"))
        kernel_w=pack(w,packed) if packed else w
        kernel_sw=pack(sw,packed) if packed in (3,4,5,6,8,9) else sw
        s=torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            q,scale=fused(a,kernel_w,sa,kernel_sw,packed)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=s):
                q,scale=fused(a,kernel_w,sa,kernel_sw,packed)
            for step in range(5):
                a.random_(-128,128)
                a[0].zero_()
                a[1].fill_(-128 if step%2 else 127)
                expected,refscale=fuse_silu_mul_clamp_quant(mm(a,w,sa,sw),10.)
                before=torch.cuda.memory_stats()["allocation.all.allocated"]
                g.replay()
                s.synchronize()
                assert before==torch.cuda.memory_stats()["allocation.all.allocated"]
                err=(scale.view(torch.int32)-refscale.view(torch.int32)).abs().max().item()
                mismatch=q.ne(expected).sum().item()
                print(m,step,mismatch,err,flush=True)
                assert mismatch==0 and err<=1
run()
