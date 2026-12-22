import os
import torch

def eviction_buffer():
    if os.getenv("EVICT_L2")!="1":
        return None
    buf=torch.zeros(96*1024*1024//4,device="cuda",dtype=torch.int32)
    torch.cuda.synchronize()
    return buf

def evict(buf):
    if buf is not None:
        buf.add_(1)
