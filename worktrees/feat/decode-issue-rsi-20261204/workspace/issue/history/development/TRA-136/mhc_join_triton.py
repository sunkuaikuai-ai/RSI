import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from hcu_adapter.kernels.mhc_boundary_triton import _pack_fn,_mix_row

@triton.jit
def _partials(
    tile, slice_id, xb_ptr, ADD: tl.constexpr,
    x_ptr,
    res_ptr,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_packed_ptr,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    M,
    H: tl.constexpr,
    x_stride_m,
    res_stride_m,
    HC: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_POST: tl.constexpr,
    HAS_COMBINE: tl.constexpr,
):
    """Fused Stage 1 over packed fn [SLICES, 4, BLOCK_K, 32] FP32."""
    tl.static_assert(HC == 4, "HC must be 4")
    pid_m = tile
    pid_t = slice_id
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_h = pid_t * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, MIX_PAD)
    mask_n = offs_n < MIX
    m2 = mask_m[:, None]

    if HAS_POST:
        xa = tl.load(x_ptr + offs_m[:, None] * x_stride_m + offs_h[None, :], mask=m2, other=0.0).to(tl.float32)
        if ADD:
            xb=tl.load(xb_ptr + offs_m[:, None] * H + offs_h[None, :],mask=m2,other=0).to(tl.float32)
            xa=(xa+xb).to(tl.bfloat16).to(tl.float32)
        r_off = offs_m[:, None] * res_stride_m + offs_h[None, :]
        r0 = tl.load(res_ptr + r_off + 0 * H, mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(res_ptr + r_off + 1 * H, mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(res_ptr + r_off + 2 * H, mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(res_ptr + r_off + 3 * H, mask=m2, other=0.0).to(tl.float32)
        cj = tl.arange(0, HC)
        post_tile = tl.load(post_in_ptr + offs_m[:, None] * HC + cj[None, :], mask=m2, other=0.0).to(tl.float32)
        cc = tl.arange(0, HC * HC)
        comb_tile = tl.load(comb_in_ptr + offs_m[:, None] * (HC * HC) + cc[None, :], mask=m2, other=0.0).to(tl.float32)
    if HAS_COMBINE:
        pj = tl.arange(0, HC)
        pre_tile = tl.load(pre_prev_ptr + offs_m[:, None] * HC + pj[None, :], mask=m2, other=0.0).to(tl.float32)
        y = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)

    acc = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    w_base = (w_packed_ptr + pid_t * (HC * BLOCK_K * MIX_PAD)
              + tl.arange(0, BLOCK_K)[:, None] * MIX_PAD + offs_n[None, :])
    for k in tl.static_range(HC):
        if HAS_POST:
            pk = tl.sum(tl.where((cj == k)[None, :], post_tile, 0.0), axis=1)
            c0 = tl.sum(tl.where((cc == 0 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c1 = tl.sum(tl.where((cc == 1 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c2 = tl.sum(tl.where((cc == 2 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c3 = tl.sum(tl.where((cc == 3 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            mixed = tl.fma(r0, c0[:, None], 0.0)
            mixed = tl.fma(r1, c1[:, None], mixed)
            mixed = tl.fma(r2, c2[:, None], mixed)
            mixed = tl.fma(r3, c3[:, None], mixed)
            v = mixed + xa * pk[:, None]
            vb = v.to(res_out_ptr.dtype.element_ty)
            tl.store(
                res_out_ptr + offs_m[:, None] * (HC * H) + k * H + offs_h[None, :],
                vb,
                mask=m2,
            )
            xt = vb.to(tl.float32)
        else:
            xt = tl.load(
                res_ptr + offs_m[:, None] * res_stride_m + k * H + offs_h[None, :],
                mask=m2,
                other=0.0,
            ).to(tl.float32)
        if HAS_COMBINE:
            pp = tl.sum(tl.where((pj == k)[None, :], pre_tile, 0.0), axis=1)
            y += pp[:, None] * xt
        w_tile = tl.load(w_base + k * (BLOCK_K * MIX_PAD))
        acc += tl.dot(xt, w_tile, input_precision='ieee')
        sq += tl.sum(xt * xt, axis=1)
    tl.store(
        part_mix_ptr + (pid_t * M + offs_m[:, None]) * MIX + offs_n[None, :],
        acc,
        mask=m2 & mask_n[None, :],
    )
    tl.store(part_sq_ptr + pid_t * M + offs_m, sq, mask=mask_m)
    if not HAS_COMBINE:
        if HAS_POST:
            flat = tl.load(res_out_ptr+offs_m[:,None]*HC*H+offs_h[None,:],mask=m2,other=0)
        else:
            flat = tl.load(res_ptr+offs_m[:,None]*HC*H+offs_h[None,:],mask=m2,other=0)
        tl.store(y_ptr+offs_m[:,None]*H+offs_h[None,:],flat,mask=m2)
    if HAS_COMBINE:
        tl.store(
            y_ptr + offs_m[:, None] * H + offs_h[None, :],
            y.to(y_ptr.dtype.element_ty),
            mask=m2,
        )


@triton.jit
def _norm(row,layer,w,y,q,qs,emit:tl.constexpr):
    # Eight sequential FP32 products per virtual thread. Adjacent pairs
    # reduce first, both within each wave and among the ten wave partials.
    k=tl.arange(0,1024)
    acc=tl.full((1024,),0,tl.float32)
    for j in tl.static_range(8):
        v=tl.load(layer+row*5120+k*8+j,mask=k<640,other=0).to(tl.float32)
        acc=tl.fma(v,v,acc)
    for step in tl.static_range(10):
        acc+=tl.gather(acc,k^(1<<step),0)
    ir=tl.rsqrt(tl.sum(tl.where(k==0,acc,0.),0)/5120.+1.e-6)
    h=tl.arange(0,8192)
    v=tl.load(layer+row*5120+h,mask=h<5120,other=0).to(tl.float32)
    weight=tl.load(w+h,mask=h<5120,other=0).to(tl.float32)
    z=(v*ir*weight).to(tl.bfloat16)
    tl.store(y+row*5120+h,z,mask=h<5120)
    if emit:
        mx=tl.max(tl.abs(z.to(tl.float32)),0)
        inv=tl.where(mx==0.,0.,127./mx)
        tl.store(q+row*5120+h,libdevice.nearbyint(z.to(tl.float32)*inv).to(tl.int8),mask=h<5120)
        tl.store(qs+row,mx/127.)

@triton.jit
def _joined(x,xb,res,post,comb,prev,fn,updated,layer,mix,sq,scale,base,w,y,q,qs,pre_out,post_out,comb_out,scratch,state,
            M:tl.constexpr,POST:tl.constexpr,ADD:tl.constexpr,COMBINE:tl.constexpr,NORM:tl.constexpr,EMIT:tl.constexpr):
    tiles:tl.constexpr=triton.cdiv(M,16)
    producers:tl.constexpr=160*tiles
    consumers:tl.constexpr=M*(1+NORM)
    ticket=tl.atomic_add(state,1,sem="relaxed")
    if ticket<producers:
        _partials(ticket%tiles,ticket//tiles,xb,ADD,x,res,post,comb,prev,fn,updated,layer,mix,sq,
                  M,5120,5120,20480,4,24,32,16,32,POST,COMBINE)
        tl.debug_barrier()
        tl.atomic_add(state+1,1,sem="acq_rel")
    else:
        while tl.atomic_add(state+1,0,sem="acquire") < producers:
            pass
        task=ticket-producers
        if task<M:
            _mix_row(task,mix,sq,scratch,scale,base,pre_out,post_out,comb_out,M,
                     1./20480,1.e-20,24,4,160,256,20,1.e-6,2.)
        elif NORM:
            _norm(task-M,layer,w,y,q,qs,EMIT)
        tl.debug_barrier()
        if tl.atomic_add(state+2,1,sem="acq_rel")==consumers-1:
            tl.store(state+tl.arange(0,4),0)

def prepare(res,fn,scale,base,prev,xa,xb,post,comb,norm,emit):
    state=torch.zeros(4,device=res.device,dtype=torch.int32)
    fn=_pack_fn(fn)
    m=res.shape[0]
    def run():
        updated=torch.empty_like(res) if xa is not None else res
        layer=res.new_empty(m,5120)
        y=torch.empty_like(layer) if norm is not None else layer
        q=torch.empty_like(layer,dtype=torch.int8) if emit else None
        qs=scale.new_empty(m,1) if emit else None
        mix,sq=scale.new_empty(160,m,24),scale.new_empty(160,m)
        out=[scale.new_empty(shape) for shape in ((m,4),(m,4,1),(m,4,4))]
        scratch=scale.new_empty(m,32)
        ptrs=[xa,xb,res,post,comb,prev,fn,updated,layer,mix,sq,scale,base,norm,y,q,qs,*out,scratch,state]
        _joined[(160*triton.cdiv(m,16)+m*(1+int(norm is not None)),)](
            *(v if v is not None else res for v in ptrs),m,xa is not None,xb is not None,prev is not None,
            norm is not None,emit,num_warps=2,num_stages=1,matrix_instr_nonkdim=16,enable_fp_fusion=False)
        return updated,out[1],out[2],y,out[0],q,qs
    return run
