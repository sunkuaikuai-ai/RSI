"""Load the ordinary package in its own CPU-only interpreter."""
from pathlib import Path
import os
import torch
import lightop
from lightop.kvcache.topk_workspace import _get_workspace_native
root = Path(os.environ['OUT_DIR'])/'build/package'
assert Path(lightop.__file__).resolve().is_relative_to(root)
native = _get_workspace_native()
assert Path(native.__file__).resolve().is_relative_to(root)
for name in ['fp8_fp4_mqa_logits', 'dsv4_dequantize_sparse_topk_out', 'dsv4_dequantize_sparse_topk_unpadded_out']:
    assert callable(getattr(native, name))
x = torch.empty(0)
for name in ['dsv4_dequantize_sparse_topk_out','dsv4_dequantize_sparse_topk_unpadded_out']:
    try:
        getattr(native, name)(x,x,x,x,x,1,32,fp8_fnuz=False)
    except RuntimeError as err:
        assert 'selection inputs must share a GPU' in str(err), str(err)
    else:
        raise AssertionError(name)
print('PASS production package', lightop.__file__, native.__file__)
