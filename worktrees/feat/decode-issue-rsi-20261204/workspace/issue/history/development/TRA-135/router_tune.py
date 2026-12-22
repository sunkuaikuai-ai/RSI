"""Same accumulation order, different Split-K CTA order/tile sizes. An auxiliary head prevents host submission skew."""
from itertools import product
import json
from statistics import median
from bench_ab import torch,graph,mm,fuse_silu_mul_clamp_quant
from hcu_adapter.kernels import router_stagger_triton as router

@torch.inference_mode()
def run(m):
    torch.manual_seed(135)
    a=torch.randn(m,5120,device="cuda",dtype=torch.bfloat16)
    w=torch.randn(40,384,5120,device="cuda",dtype=torch.bfloat16)
    def ints(shape):
        return torch.randint(-96,96,shape,device="cuda",dtype=torch.int8)
    u,d=ints((40,4608,5120)),ints((40,5120,2304))
    x=ints((m,5120))
    sa,su,sd=[(torch.rand(n,1,device="cuda")+.01)*.005 for n in (m,4608,5120)]
    main,aux=torch.cuda.Stream(),torch.cuda.Stream()
    def shared(n):
        for i in range(n):
            up=mm(x,u[i%40],sa,su)
            q,s=fuse_silu_mul_clamp_quant(up,10.)
            mm(q,d[i%40],s,sd)
    torch.cuda.synchronize()
    with torch.cuda.stream(aux):
        shared(1)
    torch.cuda.synchronize()
    head=graph(aux,lambda:shared(40))
    hot=graph(aux,lambda:shared(160))
    default=router._select_splitk_config
    ref=router.project(a,w[0])
    s,r,e,h,end=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    bm0,bn0,bk,sk,nw,ns,order=default(m)
    configs=[default(m),*[(bm,bn,bk,sk,warps,ns,swiz) for bm,bn,warps,swiz in
                          product([16,32],[16,32,64],[2,4],[0,1])]]
    for cfg in dict.fromkeys(configs):
        router._select_splitk_config=lambda _:cfg
        y=router.project(a,w[0])
        if not torch.equal(y,ref):
            print("different",m,cfg,flush=True)
            continue
        g=graph(main,lambda:[router.project(a,wi) for wi in w])
        samples=[]
        for i in range(13):
            with torch.cuda.stream(aux):
                head.replay()
                s.record()
                hot.replay()
                h.record()
            with torch.cuda.stream(main):
                main.wait_event(s)
                r.record()
                g.replay()
                e.record()
                main.wait_event(h)
                end.record()
            end.synchronize()
            if i>=3:
                samples.append([r.elapsed_time(e),s.elapsed_time(h),s.elapsed_time(end),s.elapsed_time(r)])
        print(json.dumps(dict(m=m,cfg=cfg,router_ms=median(x[0] for x in samples),aux160_ms=median(x[1] for x in samples),
                              joined_ms=median(x[2] for x in samples),start_lag_ms=median(x[3] for x in samples))),flush=True)
    router._select_splitk_config=default

if __name__=="__main__": run(24)
