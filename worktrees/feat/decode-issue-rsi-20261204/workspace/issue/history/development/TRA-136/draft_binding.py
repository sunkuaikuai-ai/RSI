"""Instantiate the native three-layer draft, omitting only the multi-rank expert bank."""
import os
import json
from safetensors import safe_open
import tempfile
from pathlib import Path
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
from unittest.mock import patch
import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import (init_distributed_environment, initialize_model_parallel,
                              destroy_distributed_environment, destroy_model_parallel)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.utils import get_draft_quant_config
from vllm.utils.torch_utils import set_default_torch_dtype
from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM as Draft
from hcu_vllm_das.rms_int8 import PairedAttentionRMSNorm
from hcu_vllm_das.swa_decode import DecodeBuilder
from hcu_adapter import rms_int8_scope as scope
from hcu_adapter.kernels.router_stagger_triton import supported

model = '/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head'
cfg = EngineArgs(model=model, max_model_len=4096, max_num_batched_tokens=256,
                 block_size=64, max_num_seqs=8, enable_chunked_prefill=True,
                 compilation_config={'mode':0,'custom_ops':['all']},
                 speculative_config={'method':'dspark','num_speculative_tokens':5},
                 enforce_eager=True).create_engine_config()
cfg.quant_config = get_draft_quant_config(cfg)
print('config', type(cfg.quant_config).__name__, flush=True)
configure_quant_config(cfg.quant_config, Draft)
# Mirror WorkerBase.__init__ before constructing the draft.
cfg.kernel_config.ir_op_priority.set_default()

from vllm.model_executor.layers.fused_moe.router.router_factory import create_fused_moe_router
weight_map = json.loads((Path(model)/'model.safetensors.index.json').read_text())['weight_map']

def read(key):
    with safe_open(str(Path(model)/weight_map[key]), framework='pt', device='cpu') as source:
        return source.get_tensor(key)

class ExpertBank(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        assert kwargs['num_experts'] == 128 and kwargs['top_k'] == 3
        self.router = create_fused_moe_router(kwargs['top_k'], kwargs['num_experts'],
            e_score_correction_bias=kwargs['e_score_correction_bias'], renormalize=kwargs['renormalize'],
            routed_scaling_factor=kwargs['routed_scaling_factor'],
            scoring_func=kwargs['scoring_func'], hash_indices_table=kwargs['hash_indices_table'],
            bias_vl=kwargs['bias_vl'], image_sentinel_lo=kwargs['image_sentinel_lo'])

with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp, set_current_vllm_config(cfg):
    init_distributed_environment(1, 0, f'file://{tmp}/dist', 0, backend='nccl')
    initialize_model_parallel()
    try:
        with (torch.device('cuda'), set_default_torch_dtype(torch.bfloat16), torch.inference_mode(),
              patch('vllm.models.deepseek_v4.amd.model.FusedMoEFactory', ExpertBank)):
            draft = Draft(vllm_config=cfg)
            assert len(draft.model.layers) == 3
            for i,layer in enumerate(draft.model.layers):
                gate = layer.ffn.gate
                x = torch.randn(6,5120,device='cuda',dtype=torch.bfloat16)
                proj = layer.attn.fused_wqa_wkv
                status = {'query':hasattr(layer.attn,'_hcu_native_qkv'),
                          'gate':hasattr(gate,'_hcu_stagger_router_binding') and supported(x,gate.weight),
                          'norm':isinstance(layer.attn_norm, PairedAttentionRMSNorm),
                          'swa':layer.attn.swa_cache_layer.get_attn_backend().get_builder_cls() is DecodeBuilder}
                print(layer.attn.prefix, status, type(proj.quant_method), type(layer.attn_norm),
                      type(proj.scheme.kernel), flush=True)
                from vllm import ir
                from hcu_vllm_das import rms_int8
                print('policy', ir.ops.rms_norm.get_priority(), cfg.compilation_config.mode,
                      type(layer), type(layer.forward), layer.mono is None, layer.fuse_seam_norm,
                      layer.use_sequence_parallel, rms_int8.rms_norm_enabled(), layer.attn_norm.pass_weight,
                      getattr(layer.attn, '_wqa_wkv_scale', None) is None,
                      proj.scheme.strategy, proj.scheme.is_static_input_scheme, proj.scheme.input_symmetric,
                      flush=True)
                assert all(status.values())
                from hcu_adapter.kernels import draft_router_triton
                prefix=f'mtp.{i}.'
                gate.weight.copy_(read(prefix+'ffn.gate.weight'))
                gate.e_score_correction_bias.copy_(read(prefix+'ffn.gate.bias'))
                if gate.bias_vl is not None:
                    gate.bias_vl.copy_(read(prefix+'ffn.gate.bias_vl'))
                layer.attn_norm.weight.copy_(read(prefix+'attn_norm.weight'))
                for part, name in enumerate(('wq_a','wkv')):
                    for attr in ('weight','weight_scale'):
                        parameter=getattr(proj,attr)
                        parameter.weight_loader(parameter,read(prefix+'attn.'+name+'.'+attr),part)
                proj.quant_method.process_weights_after_loading(proj)
                logits=gate(x)
                if isinstance(logits,tuple):
                    logits=logits[0]
                router=layer.ffn.experts.router
                native_logits=gate._hcu_stagger_router_binding[0](x)
                if isinstance(native_logits,tuple):
                    native_logits=native_logits[0]
                assert type(router) is FusedTopKBiasRouter
                tokens=torch.arange(6,device='cuda')
                with patch.object(draft_router_triton,'vllm_top3',wraps=draft_router_triton.vllm_top3) as select:
                    w,ids = router._compute_routing(x,logits,torch.int32,input_ids=tokens)
                    select.assert_called_once()
                ref_w,ref_ids=FusedTopKBiasRouter._compute_routing(router,x,native_logits,torch.int32,input_ids=tokens)
                assert torch.equal(ids,ref_ids)
                torch.testing.assert_close(w,ref_w,rtol=1e-6,atol=1e-7)
                print('instance Top-3 selection passed',layer.attn.prefix,flush=True)
                with scope.attention_norm_scope():
                    y = layer.attn_norm(x)
                    assert scope.lookup(y) is not None
                    assert proj.quant_method._paired_input_supported(proj,y,None)
                    actual=proj(y)[0]
                expected=proj(y)[0]
                assert torch.equal(actual,expected)
                print('checkpoint fused norm -> CT projection exact',layer.attn.prefix,flush=True)
                assert scope.lookup(y) is None
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
