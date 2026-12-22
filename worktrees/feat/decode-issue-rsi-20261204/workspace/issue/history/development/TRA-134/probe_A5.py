import os
import json
import torch
from bench import flash_args, measure, fm
from l1 import oracle,same
base=oracle('flashmla')
for bs in (2,3,4,5,8):
    torch.manual_seed(13400+bs)
    layers=[flash_args(bs) for _ in range(40)]
    def run():
        for a in layers:
            fm.sparse_decode_fwd(*a)
    for mode in ('base','one','two','four'):
        os.environ['FLASH_MLA_SQ6_SHARED_KV']='0' if mode=='base' else '1'
        if mode=='one': os.environ['FLASH_MLA_SQ6_GROUP1']='1'
        else: os.environ.pop('FLASH_MLA_SQ6_GROUP1',None)
        if mode=='four':
            os.environ['FLASH_MLA_SQ6_GROUP4']='1'
        else:
            os.environ.pop('FLASH_MLA_SQ6_GROUP4',None)
        ref=base.sparse_decode_fwd(*layers[0])
        out=fm.sparse_decode_fwd(*layers[0])
        diff=[same(x,y) for x,y in zip(ref[:2],out[:2])]
        print(json.dumps(dict(bs=bs,mode=mode,diff=diff,**measure(run,3,4))),flush=True)
