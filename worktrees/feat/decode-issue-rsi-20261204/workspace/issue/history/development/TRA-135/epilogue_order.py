from bench_ab import *
@torch.inference_mode()
def run():
    m,n,k=48,4608,5120
    for seed in range(3):
        torch.manual_seed(seed+135)
        a=torch.randint(-128,128,(m,k),device='cuda',dtype=torch.int8)
        w=torch.randint(-128,128,(n,k),device='cuda',dtype=torch.int8)
        sa=torch.rand(m,1,device='cuda')*.004
        sw=torch.rand(n,1,device='cuda')*.004
        y=vendor.try_scaled_mm(a,w,sa,sw)
        acc=(a.double()@w.double().T).float()
        for label,z in [('sa_first',acc*sa*sw.T),('sw_first',acc*sw.T*sa),('both_first',acc*(sa*sw.T))]:
            b=z.bfloat16()
            print(seed,label,'bf16_differences',b.ne(y).sum().item(),'quant_differences',
                  fuse_silu_mul_clamp_quant(b,10.)[0].ne(fuse_silu_mul_clamp_quant(y,10.)[0]).sum().item(),flush=True)
run()
