import torch, triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def quant(X,Q,S,sm:tl.constexpr,sg:tl.constexpr, qm:tl.constexpr,qg:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    k=tl.arange(0,4096)
    x=tl.load(X+((row//8)*sm+(row%8)*sg)[:,None]+k[None,:]).to(tl.float32)
    am=tl.maximum(tl.max(tl.abs(x),1),1e-10)
    tl.store(Q+((row//8)*qm+(row%8)*qg)[:,None]+k[None,:],libdevice.nearbyint(x*(127/am)[:,None]).to(tl.int8))
    tl.store(S+row,am/127)

@triton.jit
def mm(Q,W,S,T,Y, rows:tl.constexpr, qm:tl.constexpr,qg:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr, CL:tl.constexpr, GROUP_FAST:tl.constexpr):
    pid=tl.program_id(0)
    if GROUP_FAST:
        g=pid%8
        pid=pid//8
    else:
        g=tl.program_id(1)
    ms=tl.cdiv(rows,BM)
    ns=1024//BN
    base=pid//(CL*ns)*CL
    size=tl.minimum(ms-base,CL)
    m=(base+pid% (CL*ns)%size)*BM+tl.arange(0,BM)
    n=(pid% (CL*ns)//size)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    a=Q+m[:,None]*qm+g*qg+k[None,:]
    b=W+(g*1024+n[:,None])*4096+k[None,:]
    acc=tl.full((BM,BN),0,tl.int32)
    for _ in range(4096//BK):
        if rows%BM==0:
            av=tl.load(a)
        else:
            av=tl.load(a,m[:,None]<rows,0)
        bv=tl.load(b)
        acc=tl.dot(av,tl.trans(bv),acc)
        a+=BK
        b+=BK
    xs=tl.load(S+m*8+g,m<rows,0)
    ws=tl.load(T+g*1024+n)
    tl.store(Y+(m[:,None]*8+g)*1024+n[None,:],acc.to(tl.float32)*xs[:,None]*ws[None,:],m[:,None]<rows)

if __name__=='__main__':
    import sys
    assert torch.cuda.device_count()==1
    with torch.cuda.stream(torch.cuda.Stream()):
        for m in map(int,sys.argv[1:]):
            pitch=4160 if m>=2048 else 4096
            def empty(shape,dtype): return torch.empty(shape,device='cuda',dtype=dtype)
            x=empty((m*8,4096),torch.bfloat16).normal_()
            q=empty((m*8,pitch),torch.int8)
            s=empty(m*8,torch.float32)
            w=empty((8192,4096),torch.int8).random_(-127,128)
            t=empty(8192,torch.float32).uniform_()
            y=empty((m,8,1024),torch.bfloat16)
            for group_major in [0,1]:
                qm,qg=(pitch,m*pitch) if group_major else (8*pitch,pitch)
                def run(f):
                    f()
                    return round(triton.testing.do_bench_cudagraph(f,rep=10),6)
                for r,warps in [(1,1),(1,2),(4,4)]:
                    f=lambda:quant[(m*8//r,)](x,q,s,32768,4096,qm,qg,r,num_warps=warps,num_stages=1)
                    print('q',m,group_major,r,warps,run(f))
                for bm,bn,bk,warps in [(128,256,64,8),(128,128,128,8),(128,128,128,4),(128,256,128,8),(64,128,128,4)]:
                    for cl,fast in [(1,0),(4,0),(8,0),(32,0),(4,1)]:
                        grid=(triton.cdiv(m,bm)*(1024//bn)*(8 if fast else 1),1 if fast else 8)
                        f=lambda:mm[grid](q,w,s,t,y,m,qm,qg,bm,bn,bk,cl,fast,num_warps=warps,matrix_instr_nonkdim=16)
                        print('g',m,group_major,bm,bn,bk,warps,cl,fast,run(f))
