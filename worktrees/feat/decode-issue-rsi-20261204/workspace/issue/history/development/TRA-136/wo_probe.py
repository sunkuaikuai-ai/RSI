import ctypes as ct
import torch
import os

from mhc_probe import execute


def prepare(x, w, s):
    m = x.shape[0]
    name = os.getenv('TRA136_WO_KERNEL','wo_coop')
    if name == 'wo_fused_triton':
        from wo_fused_triton import prepare as fused
        return fused(x, w, s)
    if name.startswith('wo_packed'):
        tiles = w.view(512,16,64,2,4,8)
        layout = (2,0,4,1,3,5) if name in ('wo_packed_wave','wo_packed_prefetch','wo_packed_ticket') else (0,2,4,1,3,5)
        w = tiles.permute(*layout).contiguous()
    counters = torch.zeros(4, dtype=torch.int32, device=x.device) if name.endswith('_ticket') else None
    def run():
        aq = torch.empty((((m+15)//16)*16,8,4096), dtype=torch.int8, device=x.device)
        scales = s.new_empty(m,8)
        tmp = x.new_empty(m,8192)
        z = torch.empty_like(tmp, dtype=torch.int8)
        zs = s.new_empty(m,1)
        args = [ct.c_void_p(t.data_ptr()) for t in (x,w,s,aq,scales,tmp,z,zs)]
        execute(name,args + [ct.c_int(m)] + ([ct.c_void_p(counters.data_ptr())] if counters is not None else []))
        return z,zs
    return run


if __name__ == '__main__':
    from bench import wo, rand
    torch.manual_seed(136)
    for m in (5,6,12,18,24,30,48):
        x = rand(m,8,4096,bf=True)
        x[0].zero_()
        w = torch.randint(-128,128,(8192,4096),device='cuda',dtype=torch.int8)
        s = rand(8192)
        run = prepare(x,w,s)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                out = run()
            for i in range(3):
                x[-1].normal_()
                ref = wo.grouped_projection_quantized(x,w,s)
                allocations = torch.cuda.memory_stats()['allocation.all.allocated']
                graph.replay()
                stream.synchronize()
                assert torch.cuda.memory_stats()['allocation.all.allocated'] == allocations
                for a,b in zip(ref,out):
                    assert torch.equal(a,b), (m,i,(a!=b).sum(),(a.float()-b.float()).abs().max())
        print('WO-A exact, stream graph',m,flush=True)
