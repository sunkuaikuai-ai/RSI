import os
import json
import torch
from bench import index_layer,measure
for bs in (2,3,4,5,8):
    torch.manual_seed(13400+bs)
    layers=[index_layer(bs,131072,32 if i<3 else 64)[0] for i in range(8)]
    def run():
        for stage in layers:
            stage()
    for packed,words,raw in ((0,0,0),(0,0,1),(0,1,1),(1,1,1)):
        os.environ.update(LIGHTOP_FP4_PACKED_REDUCE=str(packed), LIGHTOP_FP4_WORD_STAGE=str(words),
                          LIGHTOP_INDEXER_RAW_TOPK512=str(raw))
        print(json.dumps(dict(bs=bs,packed=packed,words=words,raw=raw,**measure(run))),flush=True)
