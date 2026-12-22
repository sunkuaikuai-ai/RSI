"""gfx938 FP32 uniform simulation. Preserve RNG by using the original torch.rand call."""
import torch
import triton
import triton.language as tl

@triton.jit
def _route(S, W, I, K:tl.constexpr, N:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,512)
    scores=tl.load(S+row*N+col,mask=col<N,other=-1.0)
    # kth threshold. The native gather writes all greater values in index order
    # before filling the remaining entries with the first matching equal values.
    top=tl.topk(scores,8)
    cutoff=tl.sum(tl.where(tl.arange(0,8)==K-1,top,0.))
    greater=scores>cutoff
    equal=scores==cutoff
    ng=tl.sum(greater.to(tl.int32),0)
    pos=tl.where(greater,tl.cumsum(greater.to(tl.int32))-1,ng+tl.cumsum(equal.to(tl.int32))-1)
    offset=tl.arange(0,32)
    # Reduce each destination independently. Selected indices are unique.
    src=tl.where((greater|equal)[:,None] & (pos[:,None]==offset[None,:]),col[:,None],0)
    idx=tl.max(src,0)
    val=tl.load(S+row*N+idx,mask=offset<K,other=-1.)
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

def run(scores,dtype=torch.long):
    rows,n=scores.shape
    out=torch.empty(rows,6,device=scores.device,dtype=dtype)
    w=torch.empty_like(out,dtype=torch.float32)
    _route[(rows,)](scores,w,out,6,n,num_warps=4)
    return w,out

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
                if rep<=12: x.mul_(rep).floor_()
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
