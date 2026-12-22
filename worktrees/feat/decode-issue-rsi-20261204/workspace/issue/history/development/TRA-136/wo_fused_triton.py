"""One ordinary HIP dispatch. The nonblocking producers take admission tickets first."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def _wo(X,W,SW,A,AS,P,Z,ZS,S,M:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SK:tl.constexpr):
    ntiles: tl.constexpr = 1024 // BN
    producers: tl.constexpr = 8*M
    products: tl.constexpr = 8*ntiles*SK
    ticket = tl.atomic_add(S,1,sem="relaxed")
    if ticket < producers:
        # Tickets issue in group-major order, allowing a projection group to start
        # when its M row scales are ready.
        input_group = ticket // M
        input_m = ticket % M
        row = input_m*8 + input_group
        input_k=tl.arange(0,4096)
        x=tl.load(X+row*4096+input_k).to(tl.float32)
        input_max=tl.maximum(tl.max(tl.abs(x),0),1.e-10)
        tl.store(A+row*4096+input_k,libdevice.nearbyint(x*(127./input_max)).to(tl.int8))
        tl.store(AS+row,input_max/127.)
        tl.debug_barrier()
        tl.atomic_add(S+1+input_group,1,sem="acq_rel")
    elif ticket < producers+products:
        task=ticket-producers
        g=task//(SK*ntiles)
        n=task%ntiles*BN+tl.arange(0,BN)
        sk=(task//ntiles)%SK
        while tl.atomic_add(S+1+g,0,sem="acquire") < M:
            pass
        m=tl.arange(0,BM)
        k=sk*(4096//SK)+tl.arange(0,BK)
        a=A+(m[:,None]*8+g)*4096+k[None,:]
        b=W+(g*1024+n[None,:])*4096+k[:,None]
        acc=tl.full((BM,BN),0,tl.int32)
        for i in range(4096//(SK*BK)):
            av=tl.load(a+i*BK,mask=m[:,None]<M,other=0)
            bv=tl.load(b+i*BK)
            acc=tl.dot(av,bv,acc,out_dtype=tl.int32)
        tl.store(P+(sk*M+m[:,None])*8192+g*1024+n[None,:],acc,mask=m[:,None]<M)
        tl.debug_barrier()
        tl.atomic_add(S+9,1,sem="acq_rel")
    else:
        row=ticket-producers-products
        while tl.atomic_add(S+9,0,sem="acquire") < products:
            pass
        cols=tl.arange(0,8192)
        full=tl.full((8192,),0,tl.int32)
        for part in tl.static_range(SK):
            full+=tl.load(P+(part*M+row)*8192+cols)
        v=(full.to(tl.float32)*tl.load(AS+row*8+cols//1024)*tl.load(SW+cols)).to(tl.bfloat16).to(tl.float32)
        output_max=tl.max(tl.abs(v),0)
        tl.store(Z+row*8192+cols,libdevice.nearbyint(v*tl.where(output_max==0,0.,127./output_max)).to(tl.int8))
        tl.store(ZS+row,output_max/127.)
        tl.debug_barrier()
        if tl.atomic_add(S+10,1,sem="acq_rel")==M-1:
            i=tl.arange(0,16)
            tl.store(S+i,0)

def prepare(x,w,s):
    import os
    m=x.shape[0]
    bm=max(16,triton.next_power_of_2(m))
    bn,bk,sk=map(int,os.getenv('TRA136_WO_TILES','128,256,2').split(','))
    counters=torch.zeros(16,device=x.device,dtype=torch.int32)
    def run():
        codes=x.new_empty((m,8,4096),dtype=torch.int8)
        scales=s.new_empty((m,8))
        partial=x.new_empty((sk,m,8192),dtype=torch.int32)
        z=x.new_empty((m,8192),dtype=torch.int8)
        zs=s.new_empty((m,1))
        _wo[(9*m+8*(1024//bn)*sk,)](x,w,s,codes,scales,partial,z,zs,counters,m,bm,bn,bk,sk,
                                     num_warps=4,num_stages=1,matrix_instr_nonkdim=16)
        return z,zs
    return run
