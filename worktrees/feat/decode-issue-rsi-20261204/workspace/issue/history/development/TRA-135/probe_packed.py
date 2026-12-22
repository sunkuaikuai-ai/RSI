from fusion import *
from bench_ab import mm,fuse_silu_mul_clamp_quant
for mode in (2,7):
    m=12
    torch.manual_seed(12)
    a=torch.randint(-128,128,(m,5120),device="cuda",dtype=torch.int8)
    w=torch.randint(-128,128,(4608,5120),device="cuda",dtype=torch.int8)
    sa=torch.rand(m,1,device="cuda")*.004
    sw=torch.rand(4608,1,device="cuda")*.004
    pw=pack(w,mode)
    y=mm(a,w,sa,sw)
    g,u=y.chunk(2,dim=1)
    act=(torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)).contiguous()
    tmp=torch.full_like(act,float("nan"))
    ref,rs=fuse_silu_mul_clamp_quant(y,10.)
    q=torch.empty_like(ref)
    scales=torch.empty_like(rs)
    rc=lib.launch(torch.cuda.current_stream().cuda_stream,*[t.data_ptr() for t in (a,pw,sa,sw,tmp,q,scales)],m,mode)
    torch.cuda.synchronize()
    print(mode,rc,'activation errors per row',tmp.ne(act).sum(1).tolist(),'quant errors',q.ne(ref).sum(1).tolist(),'scale',scales.flatten().tolist(),rs.flatten().tolist(),flush=True)
    for i in range(2):
        print(tmp[i,:24].tolist(),act[i,:24].tolist())
