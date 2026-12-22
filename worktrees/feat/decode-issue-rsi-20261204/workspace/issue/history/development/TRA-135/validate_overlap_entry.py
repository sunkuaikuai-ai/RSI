"""Exercise the patched CT entry and owned stream events with captured router and GEMM."""
import os
from types import SimpleNamespace
from bench_ab import torch, project, mm, fuse_silu_mul_clamp_quant
from hcu_vllm_das.moe.ct_w4a8_overlap import apply_ll_overlap, StreamBranch, active_forward
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder

@torch.inference_mode()
def test(m):
    os.environ["HCU_DSV41_LL_SHARED_OVERLAP"]="after_router"
    torch.manual_seed(135+m)
    stream=torch.cuda.Stream()
    aux=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x=torch.randn(m,5120,device="cuda",dtype=torch.bfloat16)
        w=torch.randn(384,5120,device="cuda",dtype=torch.bfloat16)
        a=torch.randint(-128,128,(m,5120),device="cuda",dtype=torch.int8)
        wu=torch.randint(-128,128,(4608,5120),device="cuda",dtype=torch.int8)
        wd=torch.randint(-128,128,(5120,2304),device="cuda",dtype=torch.int8)
        sa,su,sd=[torch.rand(n,1,device="cuda")*.004 for n in (m,4608,5120)]
        def shared_layer(_):
            y=mm(a,wu,sa,su)
            codes,scales=fuse_silu_mul_clamp_quant(y,10.)
            return mm(codes,wd,scales,sd)
        shared=SimpleNamespace(_hcu_ct_dispatch_branch=StreamBranch(aux),_layer=shared_layer,
                               _output=[None],_output_idx=0,
                               _determine_shared_experts_order=lambda _:SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
        prepare=SimpleNamespace(sbo=None)
        def routed(**kw):
            assert kw["shared_experts"] is None
            f=active_forward()
            assert f.prepare is prepare and f.shared_output is not None
            return kw["logits"].square()
        kernel=SimpleNamespace(prepare_finalize=prepare,apply=routed)
        def forward():
            logits=project(x,w)
            y=apply_ll_overlap(kernel,dict(hidden_states=x,logits=logits,shared_experts=shared,shared_experts_input=x))
            h=shared._output[0]
            shared._output[0]=None
            assert active_forward() is None
            return y,h.clone()
        forward()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            y,h=forward()
        for i in range(3):
            x.normal_()
            a.random_(-128,128)
            ref=project(x,w).square(),shared_layer(x)
            before=torch.cuda.memory_stats()["allocation.all.allocated"]
            g.replay()
            stream.synchronize()
            assert before==torch.cuda.memory_stats()["allocation.all.allocated"]
            assert torch.equal(y,ref[0]) and torch.equal(h,ref[1])
        print("CT apply_ll_overlap",m,"PASS exact, replay_alloc=0",flush=True)
for rows in (12,18,24,30,48): test(rows)
