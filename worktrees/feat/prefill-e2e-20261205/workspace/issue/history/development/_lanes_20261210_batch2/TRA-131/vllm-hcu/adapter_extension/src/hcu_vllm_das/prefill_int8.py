# SPDX-License-Identifier: Apache-2.0
"""Pair the owned V4.1 prefill decoder's norms and shared activation with CT."""
import os
from functools import partial
import weakref

import torch
from vllm import _custom_ops as ops, envs, ir
from vllm.config import CompilationMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

from hcu_adapter import rms_int8_scope as scope
from hcu_adapter.bridges.vllm_input_quant_int8_lightop import native_quant_binding
from hcu_adapter.features.ct_w4a8.lightop_int8_linear import HcuLightopInt8LinearMethod
from hcu_adapter.features.dsv41.dsv41_int8_linear import HcuDSV41Int8LinearMethod, SharedDownInput
from .environment import rms_norm_enabled
from .moe.shared_act_quant import _activation_contract
from .rms_int8 import _load_fused
from .rms_norm import HcuRMSNorm

_METHODS = (HcuDSV41Int8LinearMethod, HcuLightopInt8LinearMethod)


def _quant_mode(layer):
    method = layer.quant_method
    if type(method) is HcuLightopInt8LinearMethod:
        if getattr(layer, '_hcu_lightop_int8_witness', None) is None:
            return None
        method._check_witness(layer)
        return 'token'
    if type(method) is not HcuDSV41Int8LinearMethod:
        return None
    native = native_quant_binding(ops)
    code = getattr(native, '__code__', None)
    if code is None or not code.co_filename.endswith('/vllm/_custom_ops.py'):
        return None
    return 'core' if native is ops.scaled_int8_quant else 'smooth'


def _eligible(x):
    return (x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16
            and x.is_contiguous() and x.shape[0] > 256
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and x.device.index == torch.cuda.current_device())


def _shared_activation(original, down_ref, quantize, x):
    down = down_ref()
    if (down is None or not _eligible(x) or x.shape[1] != 4608
            or down.weight.device != x.device or type(down.quant_method) not in _METHODS
            or not down.quant_method.supports_shared_expert_prequantized(down)):
        return original(x)
    mode = _quant_mode(down)
    if mode is None:
        return original(x)
    q, s = quantize(x, mode=mode)
    return SharedDownInput(down, q, s)


def _paired_norm(original, norm, linear_ref, fused, x, residual=None):
    linear = linear_ref()
    if (residual is not None or linear is None or not scope.active()
            or not _eligible(x) or not scope.supported(x, norm.weight, norm.variance_epsilon)
            or rms_norm_enabled() or envs.VLLM_BATCH_INVARIANT
            or ir.ops.rms_norm.get_priority()[:1] != ['vllm_c']
            or type(linear.quant_method) not in _METHODS
            or not linear.quant_method._paired_input_supported(linear, x, linear.bias)):
        return original(x, residual)
    mode = _quant_mode(linear)
    if mode is None:
        return original(x, residual)
    y, q, s = fused(x, norm.weight, norm.variance_epsilon,
                    {'core': 0, 'smooth': 1, 'token': 2}[mode])
    scope.publish(y, q, s, consumer=linear)
    return y


def install_prefill_int8(config, layers):
    if (config.parallel_config.prefill_context_parallel_size <= 1
            or config.parallel_config.tensor_parallel_size != 1
            or config.compilation_config.mode != CompilationMode.NONE
            or not config.model_config.enforce_eager
            or not torch.cuda.is_available()
            or torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0] != 'gfx938'):
        return
    enable_act = os.getenv('HCU_DSV41_PREFILL_SHARED_ACT_INT8', '1') == '1'
    enable_norm = os.getenv('HCU_DSV41_PREFILL_RMS_INT8', '1') == '1'
    if not (enable_act or enable_norm):
        return
    try:
        from lightop.quant.silu_clamp_int8 import silu_clamp_per_token_quant_int8
    except ImportError:
        enable_act = False
    for layer in layers:
        moe = getattr(layer, 'ffn', None)
        mlp = getattr(moe, 'shared_experts', None)
        shared = (type(mlp) is DeepseekV4MLP and not moe.use_mega_moe
                  and not moe.fuse_heterogeneous_shared_expert)
        if shared and enable_act:
            down, act = mlp.down_proj, mlp.act_fn
            if (type(down) is RowParallelLinear and down.input_is_parallel and down.tp_size == 1
                    and down.bias is None and type(down.quant_method) in _METHODS
                    and _activation_contract(act) and act.swiglu_limit == 10.):
                act.forward = partial(_shared_activation, act.forward, weakref.ref(down),
                                      silu_clamp_per_token_quant_int8)
        if (not enable_norm or moe is None or layer.use_sequence_parallel
                or layer.mono is not None or layer.fuse_seam_norm):
            continue
        pairs = []
        if getattr(layer.attn, '_wqa_wkv_scale', None) is None:
            pairs.append((layer.attn_norm, getattr(layer.attn, 'fused_wqa_wkv', None)))
        # TRA-123 can produce gate operands on the routed staging stream.
        if shared and os.getenv('HCU_DSV41_MEGA_SHARED_INT8', '0') != '1' and mlp._gateup_scale is None:
            pairs.append((layer.ffn_norm, mlp.gate_up_proj))
        bound = False
        for norm, linear in pairs:
            if (type(norm) not in (HcuRMSNorm, RMSNorm) or not norm.pass_weight
                    or norm.hidden_size != 5120 or norm.variance_size_override is not None
                    or type(getattr(linear, 'quant_method', None)) not in _METHODS):
                continue
            fused = _load_fused()
            if fused is not None:
                norm.forward = partial(_paired_norm, norm.forward, norm, weakref.ref(linear), fused)
                bound = True
        if bound:
            layer.forward = scope.attention_norm_scope()(layer.forward)
            if hasattr(layer, 'write_kv'):
                layer.write_kv = scope.attention_norm_scope()(layer.write_kv)
