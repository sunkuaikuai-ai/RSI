import torch, triton, statistics, itertools
from hcu_adapter.kernels import dsv41_grouped_int8_triton as op
from triton.language.extra import libdevice
import triton.language as tl
print(op.__file__, torch.__version__, triton.__version__, torch.cuda.get_device_properties(0), flush=True)
assert torch.cuda.device_count()==1
@triton.jit
def quant(X,Q,S,in_pitch:tl.constexpr,pitch:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    k=tl.arange(0,4096)
    x=tl.load(X+row[:,None]*in_pitch+k[None,:]).to(tl.float32)
    am=tl.maximum(tl.max(tl.abs(x),1),1e-10)
    tl.store(Q+row[:,None]*pitch+k[None,:],libdevice.nearbyint(x*(127/am)[:,None]).to(tl.int8))
    tl.store(S+row,am/127)
def bench(f):
    f(); f()
    return triton.testing.do_bench_cudagraph(f,rep=15)
def run(m):
    pitch=4160 if m>=2048 else 4096
    empty=lambda sh,dt: torch.empty(sh,device='cuda',dtype=dt)
    x=empty((m,8,4096),torch.bfloat16).normal_()
    q=empty((m*8,pitch),torch.int8)
    s=empty(m*8,torch.float32)
    w=empty((8192,4096),torch.int8).random_(-127,128)
    t=empty((8192,1),torch.float32).uniform_()
    y=empty((m,8,1024),torch.bfloat16)
    for r,warps in [(1,8),(1,1),(1,2),(1,4),(2,2),(4,4),(4,8),(8,8),(8,4)]:
        f=lambda:quant[(m*8//r,)](x,q,s,4096,pitch,r,num_warps=warps,num_stages=1)
        print('quant',m,r,warps,bench(f))
    for bm,bn,bk,warps,mi in [(128,256,64,8,16),(128,256,128,8,16),(128,128,128,4,16),(128,128,128,8,16),(64,128,128,4,16),(64,256,128,8,16),(128,128,64,4,16),(128,256,64,8,32),(128,256,128,8,32),(128,128,128,4,32),(64,64,128,4,16),(32,64,128,4,16),(32,128,128,4,16),(64,128,64,4,32),(128,128,256,8,16),(64,128,256,4,16),(64,256,128,4,32),(256,128,64,8,16)]:
        f=lambda:op._grouped_int8[(triton.cdiv(m,bm),1024//bn,8)](q,w,s,t,y,m,pitch,8,1024,4096,bm,bn,bk,num_warps=warps,matrix_instr_nonkdim=mi)
        try: print('gemm',m,bm,bn,bk,warps,mi,bench(f))
        except triton.runtime.errors.OutOfResources as e: print(e)
with torch.cuda.stream(torch.cuda.Stream()):
    for m in [4096,512,64,2048,8192]:run(m)
