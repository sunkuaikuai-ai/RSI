"""gfx938 FP32 uniform simulation. Preserve RNG by using the original torch.rand call."""
import torch
import triton
import triton.language as tl

@triton.jit
def _route(V, IDs, W, I, K:tl.constexpr):
    row=tl.program_id(0)
    offset=tl.arange(0,32)
    idx=tl.load(IDs+row*K+offset,mask=offset<K,other=0)
    val=tl.load(V+row*K+offset,mask=offset<K,other=-1.)
    for level in tl.static_range(1,6):
        for step in tl.static_range(level-1,-1,-1):
            stride=1<<step
            peer=offset^stride
            other=tl.gather(val,peer,0)
            other_i=tl.gather(idx,peer,0)
            left=(offset&stride)==0
            descending=(offset&(1<<level))==0
            # Native bitonicSwap swaps equal valid keys in a descending comparator.
            lhs=tl.where(left,val,other)
            rhs=tl.where(left,other,val)
            swap=tl.where(descending,lhs<=rhs,lhs>rhs)
            val=tl.where(swap,other,val)
            idx=tl.where(swap,other_i,idx)
    tl.store(I+row*K+offset,idx,mask=offset<K)
    tl.store(W+row*K+offset,1.,mask=offset<K)

def finish(values,ids,dtype=torch.long):
    rows,_=values.shape
    out=torch.empty(rows,6,device=values.device,dtype=dtype)
    w=torch.empty_like(out,dtype=torch.float32)
    _route[(rows,)](values,ids,w,out,6,num_warps=1)
    return w,out

def run(scores,dtype=torch.long):
    v,i=torch.topk(scores,6,sorted=False)
    return finish(v,i,dtype)

if __name__=='__main__':
    from bench import measure
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for m in (12,18,24,30,48):
            x=torch.zeros(m,384,device='cuda')
            f=lambda:run(x)
            f()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                weights,got=f()
            for rep in range(100):
                x.uniform_()
                if rep<=12:
                    # Both paths must see the same native gather when keys tie.
                    v,i=torch.topk((x*rep).floor_(),6,sorted=False)
                    order=v.sort(dim=-1,descending=True).indices
                    assert torch.equal(finish(v,i)[1],i.gather(1,order)),(m,rep)
                # Unique scores give a deterministic end-to-end baseline.
                x.copy_(torch.rand(m,384,device=x.device).argsort(1))
                ref=torch.topk(x,6).indices
                graph.replay()
                if not torch.equal(got,ref):
                    row=(got!=ref).any(-1).nonzero()[0].item()
                    print('mismatch',m,rep,ref[row].tolist(),got[row].tolist(),
                          'unsorted',torch.topk(x,6,sorted=False).indices[row].tolist(),flush=True)
                    raise AssertionError('selection differs')
                assert bool((weights==1).all())
            print('exact',m,flush=True)
            def choose(fused):
                sc=torch.rand(m,384,device='cuda')
                return run(sc) if fused else (torch.ones(m,6,device='cuda'),torch.topk(sc,6).indices)
            for fused in (False,True):
                print('simulation',m,fused,measure([lambda:choose(fused) for _ in range(40)]),flush=True)
