"""40-layer timing for identical ordered selectors, in explicit and expanded layouts."""
import json
import os
import torch
from bench import flash_args, measure, fm

for bs in (2,3,4,5,8):
    torch.manual_seed(13400+bs)
    layers=[flash_args(bs) for _ in range(40)]
    def run():
        for a in layers:
            fm.sparse_decode_fwd(*a)
    for mode in ('broadcast','explicit'):
        for a in layers:
            for k in (2,8):
                v=a[k][:,:1].expand_as(a[k])
                a[k]=v if mode=='broadcast' else v.contiguous()
        for flag in ('0','1'):
            os.environ['FLASH_MLA_SQ6_SHARED_KV']=flag
            print(json.dumps(dict(bs=bs,layout=mode,flag=flag,**measure(run))),flush=True)
