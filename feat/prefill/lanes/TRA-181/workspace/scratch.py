"""Isolate the transient and retained cost of the eager y output."""
import json,torch
from hcu_adapter.kernels.mhc_mega import MhcMegaRuntime
import hcu_adapter.kernels.mhc_mega as source
print(source.__file__)
runtime=MhcMegaRuntime(None,None)
stream=torch.cuda.current_stream()
x=torch.empty((4096,4,5120),device='cuda',dtype=torch.bfloat16)
base=torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
for n in (1,64,65,4096,128,256,512,1024,2048,3072,4096,65,1):
    y=runtime._y_scratch(x[:n],stream)
    assert y.shape==(n,5120)
    del y
    torch.cuda.synchronize()
    print(json.dumps(dict(rows=n,live=torch.cuda.memory_allocated()-base,
                          peak=torch.cuda.max_memory_allocated()-base)))
print(runtime.cache_stats())
