import os
import torch
from bench import flash_args, fm, measure
from l1 import oracle,same
base=oracle('flashmla')
for bs in (2,3,4,5,8):
    torch.manual_seed(13400+bs)
    layers=[flash_args(bs) for _ in range(40)]
    os.environ.pop('FLASH_MLA_FP8_FIXED_SPLITS',None)
    ref=base.sparse_decode_fwd(*layers[0])
    def run():
        for a in layers: fm.sparse_decode_fwd(*a)
    for split in (1,2,3,4,5):
        os.environ['FLASH_MLA_FP8_FIXED_SPLITS']=str(split)
        r=fm.sparse_decode_fwd(*layers[0])
        print(bs,split,[same(x,y) for x,y in zip(r[:2],ref[:2])],measure(run,3,4)['median_ms'],flush=True)
