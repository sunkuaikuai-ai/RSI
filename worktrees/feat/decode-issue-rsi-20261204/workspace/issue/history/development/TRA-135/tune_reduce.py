from bench_ab import torch,graph,median
from hcu_adapter.kernels import router_stagger_triton as rt
import triton

@torch.inference_mode()
def run(m):
    s=torch.cuda.Stream()
    torch.manual_seed(135+m)
    with torch.cuda.stream(s):
        a=torch.randn(m,5120,device="cuda",dtype=torch.bfloat16)
        ws=torch.randn(40,384,5120,device="cuda",dtype=torch.bfloat16)
        base=rt._router_splitk_reduce_kernel
        ref=rt.project(a,ws[0])
        configs=[(512,4),(256,2),(256,4),(128,1),(128,2),(64,1),(64,2),(256,1),(512,2)]
        def make(block,warps):
            class Launch:
                def __getitem__(self,grid):
                    def call(p,y,total,sk,unused,**kwargs):
                        return base[(triton.cdiv(total,block),)](p,y,total,sk,block,num_warps=warps)
                    return call
            return Launch()
        graphs=[]
        for block,warps in configs:
            rt._router_splitk_reduce_kernel=make(block,warps)
            assert torch.equal(rt.project(a,ws[0]),ref)
            graphs.append(graph(s,lambda:[rt.project(a,w) for w in ws]))
        rt._router_splitk_reduce_kernel=base
        t,u=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        samples=[[] for g in graphs]
        for rep in range(20):
            for j in range(len(graphs)):
                i=(rep+j)%len(graphs)
                t.record()
                graphs[i].replay()
                u.record()
                u.synchronize()
                if rep>=5: samples[i].append(t.elapsed_time(u))
        for cfg,vals in zip(configs,samples):
            print(m,*cfg,median(vals),flush=True)
for m in (12,18,24,30,48): run(m)
