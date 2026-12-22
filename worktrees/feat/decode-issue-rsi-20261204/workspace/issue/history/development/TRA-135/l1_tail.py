import importlib.util
import os
from pathlib import Path
from bench_ab import torch, hip, vendor, graph, fuse_silu_mul_clamp_quant

path = Path(os.environ["LANE"]) / "ext_cache/adapter_base/int8_hip_gemm.py"
spec = importlib.util.spec_from_file_location("phase2_base_gemm", path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

def gemm(provider, a, w, sa, sw):
    y = provider.try_hip_scaled_mm(a, w, sa, sw)
    return vendor.try_scaled_mm(a, w, sa, sw) if y is None else y

def ordered(x):
    b = x.view(torch.int16).int()
    return torch.where(b < 0, -32768-b, b)

@torch.inference_mode()
def main():
    for m in (12, 18, 24, 30, 48):
        torch.manual_seed(135+m)
        s=torch.cuda.Stream()
        with torch.cuda.stream(s):
            def i8(shape):
                return torch.randint(-128,128,shape,device="cuda",dtype=torch.int8)
            a=i8((m,5120))
            up=i8((4608,5120))
            down=i8((5120,2304))
            sa,su,sd=[torch.rand(n,1,device="cuda")*.004 for n in (m,4608,5120)]
            def layer(provider):
                pre=gemm(provider,a,up,sa,su)
                q,scale=fuse_silu_mul_clamp_quant(pre,10.)
                return pre,q,scale,gemm(provider,q,down,scale,sd)
            layer(base)
            layer(hip)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=s):
                tested=layer(hip)
            for step in range(5):
                a.random_(-128,128)
                a[0].zero_()
                ref=layer(base)
                allocations=torch.cuda.memory_stats()["allocation.all.allocated"]
                g.replay()
                s.synchronize()
                assert allocations==torch.cuda.memory_stats()["allocation.all.allocated"]
                errors=[(ordered(tested[i])-ordered(ref[i])).abs().max().item() for i in (0,3)]
                assert torch.equal(tested[1],ref[1]) and torch.equal(tested[2],ref[2])
                assert max(errors)<=1, errors
                print(m,step,"gate/down ULP",*errors,"INT8/scale exact, replay_alloc=0",flush=True)
main()
