import argparse
import json
import os
import torch
from bench import flash_args, fm, index_layer, measure

arg=argparse.ArgumentParser()
arg.add_argument('track',choices=['A','B'])
arg.add_argument('--bs',nargs='+',type=int,default=[2,3,4,5,8])
opt=arg.parse_args()
for bs in opt.bs:
    torch.manual_seed(13400+bs)
    if opt.track=='B':
        calls=[index_layer(bs,131072,32 if i<3 else 64)[0] for i in range(8)]
        def run():
            for layer in calls:
                layer()
        for wave,raw in ((0,0),(0,1),(1,1)):
            os.environ.update(LIGHTOP_FP4_PAGE_WAVE=str(wave),LIGHTOP_INDEXER_RAW_TOPK512=str(raw))
            print(json.dumps(dict(bs=bs,wave=wave,raw=raw,**measure(run))),flush=True)
    else:
        layers=[flash_args(bs) for _ in range(40)]
        def run():
            for a in layers:
                fm.sparse_decode_fwd(*a)
        for enabled in (0,1):
            os.environ['FLASH_MLA_SQ6_SHARED_KV']=str(enabled)
            for split in ([0] if enabled==0 else [0,1,2,3,4,5]):
                if split: os.environ['FLASH_MLA_FP8_FIXED_SPLITS']=str(split)
                else: os.environ.pop('FLASH_MLA_FP8_FIXED_SPLITS',None)
                print(json.dumps(dict(bs=bs,enabled=enabled,split=split,**measure(run,3,4))),flush=True)
        os.environ.pop('FLASH_MLA_FP8_FIXED_SPLITS',None)
