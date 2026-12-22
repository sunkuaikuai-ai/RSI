"""Use each actual Target seam's projection, scale, bias and RMS weight."""
import json
import torch
from pathlib import Path
from functools import cache
from safetensors import safe_open
from bench import mhc_call

MODEL = Path('/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head')

@cache
def weights():
    mapping = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    result = []
    for i in range(40):
        for kind in ('attn','ffn'):
            if i == 0 and kind == 'attn':
                continue
            prefix = f'layers.{i}.'
            keys = [prefix+f'hc_{kind}_'+suffix for suffix in ('fn','scale','base')]
            keys.append(prefix+kind+'_norm.weight')
            vals = []
            for key in keys:
                with safe_open(str(MODEL/mapping[key]), framework='pt') as f:
                    vals.append(f.get_tensor(key).cuda())
            fn,scale,base,norm = vals
            assert fn.shape == (24,20480) and norm.shape == (5120,)
            result.append((kind=='attn',(fn.float(),scale.float(),base.float(),norm.bfloat16())))
    return result

def calls_for(m, candidate):
    return [mhc_call(m, add, candidate, tensors) for add,tensors in weights()]

@cache
def wo_weights():
    mapping = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    layers = []
    for layer in range(40):
        tensors = []
        for suffix in ('weight','weight_scale'):
            key = f'layers.{layer}.attn.wo_a.{suffix}'
            with safe_open(str(MODEL/mapping[key]),framework='pt') as handle:
                tensors.append(handle.get_tensor(key).cuda())
        weight, scale = tensors
        assert weight.shape == (8192,4096) and weight.dtype == torch.int8
        layers.append((weight,scale.float()))
    return layers
