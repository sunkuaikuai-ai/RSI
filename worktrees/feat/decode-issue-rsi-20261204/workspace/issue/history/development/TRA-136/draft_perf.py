import argparse
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
from bench import measure, rand


def projection(x,w):
    return torch.mm(x,w.T,out_dtype=torch.float32)


def native_topk(x, logits, bias):
    return fused_topk_bias(x, logits, 'sqrtsoftplus', bias, 3, True)


def native_norm(x,w):
    y = torch.empty_like(x)
    ops.rms_norm(y,x,w,1e-6)
    q,s,_ = ops.scaled_int8_quant(y,None,None,symmetric=True)
    return y,q,s


def functions(m, candidate):
    from hcu_adapter.kernels import router_stagger_triton as router
    x, gw, bias = rand(m,5120,bf=True), rand(128,5120,bf=True)*.014, rand(128)*.01
    weight = rand(5120,bf=True)
    if not candidate:
        return lambda: native_norm(x,weight), lambda: native_topk(x,projection(x,gw),bias)
    from hcu_adapter.kernels.rms_int8_cpp import module
    from hcu_adapter.kernels.draft_router_triton import vllm_top3
    fused = module().apply
    return lambda: fused(x,weight,1e-6), lambda: vllm_top3(router.project(x,gw),bias,torch.int32,1.)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',action='store_true')
    args=parser.parse_args()
    torch.manual_seed(136)
    with torch.inference_mode():
        for m in (5,6,12,18,24,30,48):
            pairs=[functions(m,args.candidate) for _ in range(3)]
            for label,calls in zip(('Norm','Router'),zip(*pairs)):
                print(label,m,measure(calls),flush=True)
