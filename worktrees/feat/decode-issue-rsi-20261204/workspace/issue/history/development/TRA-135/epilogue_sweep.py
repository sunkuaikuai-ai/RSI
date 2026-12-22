from bench_ab import *
@torch.inference_mode()
def run():
    m,n,k=48,4608,5120
    totals=[0,0,0]
    for seed in range(128):
        torch.manual_seed(seed+135)
        if seed==0:
            a=torch.randint(-128,128,(m,k),device='cuda',dtype=torch.int8)
            w=torch.randint(-128,128,(n,k),device='cuda',dtype=torch.int8)
        sa=torch.rand(m,1,device='cuda')*.004
        sw=torch.rand(n,1,device='cuda')*.004
        y=vendor.try_scaled_mm(a,w,sa,sw)
        if seed==0: acc=(a.double()@w.double().T).float()
        for i,z in enumerate((acc*sa*sw.T,acc*sw.T*sa,acc*(sa*sw.T))):
            b=z.bfloat16()
            totals[i]+=b.ne(y).sum().item()
    print("sa_first, sw_first, both_first deviations",totals,flush=True)
run()
