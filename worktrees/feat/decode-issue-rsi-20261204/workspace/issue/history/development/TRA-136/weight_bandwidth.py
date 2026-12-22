import ctypes
from statistics import median
import torch
from mhc_probe import execute

with torch.cuda.stream(torch.cuda.Stream()):
    weights = [torch.randint(-128,128,(8192,4096),device='cuda',dtype=torch.int8) for _ in range(40)]
    outputs = [torch.empty(262144,device='cuda',dtype=torch.int32) for _ in weights]
    flush = torch.ones(64<<20,device='cuda')
    for blocks in (0,-1,128,256,512,1024):
        calls = [[ctypes.c_void_p(t.data_ptr()) for t in (w,o)]+[ctypes.c_int(blocks)] for w,o in zip(weights,outputs)]
        def run():
            for args in calls:
                execute('weight_bandwidth',args)
        run()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            run()
        times=[]
        for _ in range(31):
            flush.add_(1)
            a,b=torch.cuda.Event(True),torch.cuda.Event(True)
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
        ms=median(times)
        print('blocks',blocks,'40 launches ms',ms,'TB/s',40*(32<<20)/(ms*1e9) if blocks>0 else 0,flush=True)
