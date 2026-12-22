"""Execute with run_single_gpu.sh; --probe selects the arithmetic smoke matrix."""
import os
from pathlib import Path
import torch
assert os.environ['HIP_VISIBLE_DEVICES']=='6' and torch.cuda.device_count()==1
from hcu_adapter.kernels.rms_int8_cpp import module
print(torch.__version__,torch.cuda.get_device_properties(0),flush=True)
extension=module()
assert Path(extension.__file__).resolve().is_relative_to(Path(os.environ['TORCH_EXTENSIONS_DIR']))
rms=extension.apply
from statistics import median
import lightop.quant
lightop.quant.__path__.insert(0,str(Path(os.environ['LANE'])/'lightop/python/lightop/quant'))
from lightop.quant.silu_clamp_int8 import silu_clamp_per_token_quant_int8
from vllm import _custom_ops as ops
from functools import cache
from lightop.quant import per_token_quant_int8
from lightop import op
MODE={'core':0,'smooth':1,'token':2}

@cache
def ones(k):
    return torch.ones(k,device='cuda')

def quant(y, mode):
    if not y.shape[0]:
        return (torch.empty_like(y,dtype=torch.int8),
                torch.empty((0,1),device=y.device,dtype=torch.float32))
    if mode=='core':
        return ops.scaled_int8_quant(y)[:2]
    if mode=='token':
        return per_token_quant_int8(y)
    q=torch.empty_like(y,dtype=torch.int8)
    s=torch.empty((len(y),1),device=y.device,dtype=torch.float32)
    op.per_token_dynamic_quant_int8(q,y,s,ones(y.shape[1]),False,-1.)
    return q,s

def act_ref(x):
    y=x.new_empty((len(x),x.shape[1]//2))
    if len(x):
        torch.ops._C.silu_and_mul_with_clamp(y,x,10.,1.,0.)
    return y

def norm_ref(x,w):
    y=torch.empty_like(x)
    if len(x):
        ops.rms_norm(y,x,w,1e-6)
    return y

def inputs(m,k,act):
    x=torch.randn((m,k*(2 if act else 1)),device='cuda',dtype=torch.bfloat16)
    if m>=6:
        x[0].zero_()
        x[1].fill_(1.e-12)
        x[2,:5]=x.new_tensor([127.,1.5,-1.5,2.5,-2.5])
        x[3,::2]=torch.finfo(x.dtype).max
        x[3,1::2]=-torch.finfo(x.dtype).max
        x[4].fill_(torch.finfo(x.dtype).tiny)
        x[4,::2]=0
        if act: x[4,k:]=1.
        x[5,:5]=x.new_tensor([9.9375,10.,10.0625,-10.,-10.0625])
    return x

def compare(name, actual, expected):
    assert actual.shape==expected.shape and actual.dtype==expected.dtype,name
    dtype={torch.float32:torch.int32,torch.bfloat16:torch.int16}.get(actual.dtype,actual.dtype)
    a,b=actual.view(dtype),expected.view(dtype)
    if torch.equal(a,b):return
    mask=a!=b
    flat = int(mask.flatten().to(torch.uint8).argmax())
    idx=tuple(int(i) for i in torch.unravel_index(torch.tensor(flat),mask.shape))
    print('MISMATCH',name,idx,actual[idx].item(),expected[idx].item(),
          'exact',1-mask.sum().item()/a.numel(),flush=True)
    raise AssertionError(name)

def numeric(m,k,act,mode):
    x=inputs(m,k,act)
    w=torch.randn(k,device='cuda',dtype=x.dtype)
    y=act_ref(x) if act else norm_ref(x,w)
    q,s=quant(y,mode)
    if act:
        cq,cs=silu_clamp_per_token_quant_int8(x,mode=mode)
    else:
        cy,cq,cs=rms(x,w,1.e-6,MODE[mode])
        compare('norm',cy,y)
    compare('scale',cs,s)
    compare('codes',cq,q)
    print('EXACT', 'A' if act else 'B',m,k,mode,'ulp=0 max_abs=0 max_rel=0 codes=1',flush=True)

def benchmark(m,k,act):
    x=inputs(m,k,act)
    w=torch.randn(k,device='cuda',dtype=x.dtype)
    base=lambda: quant(act_ref(x) if act else norm_ref(x,w),'smooth')
    candidate=(lambda: silu_clamp_per_token_quant_int8(x,mode='smooth')) if act else (
        lambda: rms(x,w,1.e-6,MODE['smooth']))
    tb,tc=measure(base,candidate)
    print('TIMING', 'A' if act else 'B',m,k,'base_ms',tb,'fused_ms',tc,
          'per_step_ms',(tb-tc)*(40 if act else 81),flush=True)

def measure(base,candidate):
    for _ in range(5):
        base()
        candidate()
    torch.cuda.synchronize()
    pairs=[[],[]]
    for i in range(25):
        for j in (i%2,1-i%2):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            (base,candidate)[j]()
            b.record()
            pairs[j].append((a,b))
    torch.cuda.synchronize()
    return [median(a.elapsed_time(b) for a,b in group) for group in pairs]

def run_ops():
    for mode in MODE:
        for n in (0,17,257):
            for k in (2304,2048,4096,5120):
                numeric(n,k,k==2304,mode)
        if mode != 'smooth':
            # K=2303 is outside the native smooth bridge; CT falls back to Core.
            numeric(259,2303,True,mode)
    for n in (4096,16384,32768,65536):
        for k in (2304,5120,4096,2048):
            for mode in ('smooth','token'):
                numeric(n,k,k==2304,mode)
            benchmark(n,k,k==2304)

def bare(cls):
    instance = object.__new__(cls)
    torch.nn.Module.__init__(instance)
    return instance


def shared_projection(cls, k, widths):
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import Int8ScaledMMLinearLayerConfig
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    from hcu_vllm_das.quantization.dsv41_int8_linear import HcuDSV41Int8LinearMethod, CompressedTensorsW8A8Int8
    layer = bare(cls)
    n = sum(widths)
    layer.tp_rank, layer.tp_size = 0, 1
    layer.logical_widths = layer.output_partition_sizes = widths
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.skip_bias_add = layer.gather_output = layer.reduce_results = False
    layer.input_is_parallel = layer.return_bias = True
    layer.bias = layer.input_scale = layer.input_zero_point = None
    layer.weight = torch.nn.Parameter(torch.randint(-63, 64, (n, k), dtype=torch.int8, device="cuda"), False)
    layer.weight_scale = torch.nn.Parameter(torch.rand(n, 1, device="cuda") / 512, False)
    layer.scheme = CompressedTensorsW8A8Int8("channel", False, True)
    layer.scheme.kernel = TritonInt8ScaledMMLinearKernel(
        Int8ScaledMMLinearLayerConfig(False, True, True),
        ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"])
    layer.quant_method = HcuDSV41Int8LinearMethod(None)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def integration():
    """Single-rank consumer fixture with real CT post-load, activation and GEMMs."""
    from types import SimpleNamespace
    from vllm import ir
    from vllm.config import CompilationMode
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from hcu_adapter import rms_int8_scope as scope
    from hcu_adapter.bridges import vllm_input_quant_int8_lightop as bridge
    from hcu_vllm_das.prefill_int8 import SharedDownInput, install_prefill_int8

    bridge.install(ops)
    cfg=SimpleNamespace(parallel_config=SimpleNamespace(
        prefill_context_parallel_size=8,tensor_parallel_size=1),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        model_config=SimpleNamespace(enforce_eager=True))
    mlp=bare(DeepseekV4MLP)
    mlp._gateup_scale=None
    mlp.gate_up_proj=shared_projection(MergedColumnParallelLinear,5120,[2304,2304])
    mlp.down_proj=shared_projection(RowParallelLinear,2304,[5120])
    act=mlp.act_fn=bare(SiluAndMulWithClamp)
    act.swiglu_limit,act.alpha,act.beta=10.,1.,0.
    act.op=torch.ops._C.silu_and_mul_with_clamp
    act._forward_method=act.forward_hip
    norm=bare(RMSNorm)
    norm.hidden_size,norm.variance_epsilon,norm.variance_size_override=5120,1e-6,None
    norm.pass_weight=norm.pass_weight_add=norm.has_weight=True
    norm.weight=torch.nn.Parameter(torch.randn(5120,device='cuda',dtype=torch.bfloat16),False)
    norm._forward_method=norm.forward_cuda

    class Decoder(torch.nn.Module):
        def forward(self,x):
            y=self.ffn_norm(x)
            return y,mlp(y)
    layer=Decoder()
    layer.attn_norm=layer.attn=None
    layer.ffn_norm=norm
    layer.mono=None
    layer.use_sequence_parallel=layer.fuse_seam_norm=False
    layer.ffn=SimpleNamespace(shared_experts=mlp,use_mega_moe=False,
                              fuse_heterogeneous_shared_expert=False)
    original_norm,original_act=norm.forward,act.forward
    x=inputs(257,5120,False)
    with ir.ops.rms_norm.set_priority(['vllm_c']):
        ref=layer(x)
        install_prefill_int8(cfg,[layer])
        seen=[]
        def gate_hook(proj,args):
            seen.append(scope.lookup(args[0],proj) is not None)
        def down_hook(proj,args):
            seen.append(isinstance(args[0],SharedDownInput))
        gh=mlp.gate_up_proj.register_forward_pre_hook(gate_hook)
        dh=mlp.down_proj.register_forward_pre_hook(down_hook)
        cy,co=layer(x)
        compare('BF16 side branch',cy,ref[0])
        compare('shared down GEMM',co,ref[1])
        assert seen==[True,True] and scope.lookup(cy,mlp.gate_up_proj) is None
        # TRA-123 publishes gate operands in a nested scope during this forward.
        q,s=quant(cy,'smooth')
        seen.clear()
        with scope.attention_norm_scope():
            scope.publish(cy,q,s)
            compare('nested gate and fused down',mlp(cy),co)
            assert seen==[True,True] and scope.lookup(cy)[0] is q
        gh.remove()
        dh.remove()
        # Nonaligned storage offset and a residual call retain the native provider.
        misaligned=x.new_empty(x.numel()+1)[1:].view_as(x).copy_(x)
        with scope.attention_norm_scope():
            y=norm(misaligned)
            compare('misaligned fallback',y,original_norm(misaligned))
            assert scope.lookup(y,mlp.gate_up_proj) is None
            skip=torch.randn_like(x)
            ref_y,ref_r=original_norm(x.clone(),skip.clone())
            y,r=norm(x.clone(),skip.clone())
            compare('residual normalized',y,ref_y)
            compare('residual updated',r,ref_r)
            for a,b in zip(quant(y,'smooth'),quant(ref_y,'smooth')):
                compare('fused-add fallback quant',a,b)
        odd=inputs(259,5119,False)
        odd_norm=bare(RMSNorm)
        odd_norm.hidden_size,odd_norm.variance_epsilon,odd_norm.variance_size_override=5119,1e-6,None
        odd_norm.weight=torch.nn.Parameter(torch.ones(5119,device='cuda',dtype=odd.dtype),False)
        odd_norm.pass_weight=odd_norm.pass_weight_add=odd_norm.has_weight=True
        odd_norm._forward_method=odd_norm.forward_cuda
        odd_layer=Decoder()
        odd_layer.attn=odd_layer.attn_norm=odd_layer.mono=None
        odd_layer.use_sequence_parallel=odd_layer.fuse_seam_norm=False
        odd_layer.ffn_norm=odd_norm
        odd_layer.ffn=SimpleNamespace(shared_experts=None)
        install_prefill_int8(cfg,[odd_layer])
        with scope.attention_norm_scope():
            actual=odd_norm(odd)
            reference=norm_ref(odd,odd_norm.weight)
            compare('odd width norm',actual,reference)
            for a,b in zip(quant(actual,'core'),quant(reference,'core')):
                compare('odd width quant',a,b)
            assert scope.lookup(actual,mlp.gate_up_proj) is None
        print('INTEGRATION PASS native CT GEMMs, identity, nested scope, residual and offset')
        for n in (4096,16384,32768,65536):
            x=inputs(n,5120,False)
            gu=inputs(n,2304,True)
            down=mlp.down_proj
            gate=mlp.gate_up_proj
            def norm_consume():
                with scope.attention_norm_scope():
                    return gate(norm(x))
            for label,base,fused,count in (
                ('norm_to_gate_gemm',lambda:gate(original_norm(x)),norm_consume,81),
                ('act_to_down_gemm',lambda:down(original_act(gu)),lambda:down(act(gu)),40)):
                compare(label,base()[0],fused()[0])
                tb,tc=measure(base,fused)
                print('CONSUMER',label,n,tb,tc,'per_step_ms',(tb-tc)*count,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--probe',action='store_true',help='257-row arithmetic probe only')
    args=parser.parse_args()
    torch.manual_seed(131)
    with torch.inference_mode():
        if args.probe:
            for mode in MODE:
                for k in (2304,2048,4096,5120):
                    numeric(257,k,k==2304,mode)
        else:
            run_ops()
            integration()
