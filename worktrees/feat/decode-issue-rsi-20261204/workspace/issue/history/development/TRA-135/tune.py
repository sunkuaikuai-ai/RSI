from bench_ab import torch, mm, median, graph, hip
@torch.inference_mode()
def tune(m,n,k):
    sa=torch.rand(m,1,device="cuda")*.01
    sw=torch.rand(n,1,device="cuda")*.01
    a=torch.randint(-128,128,(m,k),dtype=torch.int8,device="cuda")
    weights=torch.randint(-128,128,(8,n,k),dtype=torch.int8,device="cuda")
    s=torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        ref=mm(a,weights[0],sa,sw)
        options=[None, *range(14,23)] if "TAIL" in __import__("os").environ else [None, *range(14)]
        if "DOUBLE_A" in __import__("os").environ:
            first=23+6*((m-1)//16)
            options=[None,*range(first,first+6)]
        for kid in options:
            y=mm(a,weights[0],sa,sw,kid)
            # Ordered ULP distance (the largest accumulators remain INT32).
            def ordered(t):
                v=t.view(torch.int16).int()
                return torch.where(v<0,-32768-v,v)
            err=(ordered(y)-ordered(ref)).abs().max().item()
            g=graph(s,lambda:[mm(a,w,sa,sw,kid) for w in weights])
            t,u=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            sample=[]
            for i in range(13):
                t.record()
                for _ in range(5):
                    g.replay()
                u.record()
                u.synchronize()
                if i>=3:
                    sample.append(t.elapsed_time(u))
            print(m,n,k,kid,round(median(sample),5),err,flush=True)

for m in [12,18,24,30,48]:
    for n,k in [(4608,5120),(5120,2304)]:
        tune(m,n,k)
