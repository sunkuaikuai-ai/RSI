"""Check saved phase2-base extensions against the independent git-archive rebuild."""
import importlib
import importlib.util
from pathlib import Path
from unittest.mock import patch
import torch
from bench import flash_args, index_layer
from l1 import base_adapter, oracle


def clean(package):
    path = next(Path('py_overlay/base',package).glob('_tra134*.so'))
    name = path.name.split('.')[0]
    spec = importlib.util.spec_from_file_location('clean.'+name,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


torch.manual_seed(134)
fa,fb = oracle('flashmla'),clean('flash_mla')
la,lb = oracle('lightop'),clean('lightop')
stager=base_adapter('fp4_staging_triton').stage_decode_pages
selector=base_adapter('indexer_topk_lightop').select_topk
native=importlib.import_module('lightop.fuse_topk_transform')
for bs in (2,3,4,5,8):
    args=flash_args(bs)
    left=fa.sparse_decode_fwd(*args)
    right=fb.sparse_decode_fwd(*args)
    assert torch.equal(left[0].view(torch.int16),right[0].view(torch.int16))
    assert torch.equal(left[1].contiguous().view(torch.int32),right[1].contiguous().view(torch.int32))
    for width,records in ((4097,32),(131072,64)):
        run,lens=index_layer(bs,width,records)
        with patch.object(native,'op',la):
            logits,ids=run(la,selector,stager)
            ref=logits.clone()
        with patch.object(native,'op',lb):
            val,out=run(lb,selector,stager)
        assert torch.equal(val.view(torch.int32),ref.view(torch.int32)) and torch.equal(out,ids)
    print(f'bs={bs} independent phase2-base rebuild matches saved oracle bit-for-bit',flush=True)
