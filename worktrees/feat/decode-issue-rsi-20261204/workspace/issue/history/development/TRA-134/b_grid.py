import os
import torch
from bench import index_layer, measure
for bs in (2,3,4,5,8):
    torch.manual_seed(13400+bs)
    calls=[index_layer(bs,131072,32 if i<3 else 64)[0] for i in range(8)]
    def run():
        for f in calls: f()
    for ctas in (128,192,256,384,512,768,1024):
        os.environ['TRA134_TUNE_CTAS']=str(ctas)
        print(bs,ctas,measure(run,3,4)['median_ms'],flush=True)
