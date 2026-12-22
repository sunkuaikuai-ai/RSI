import ctypes
import os
from pathlib import Path
import torch

lib=ctypes.CDLL(str(Path(os.environ["LANE"])/"build_lightop/fused_gate.so"))
lib.launch.argtypes=[ctypes.c_void_p]*8+[ctypes.c_int]*2
lib.launch.restype=ctypes.c_int

def pack(w,mode=1):
    if mode==7:
        return w.reshape(2,144,16,160,4,8).permute(1,3,4,2,0,5).contiguous().view_as(w)
    if mode in (3,4,5,6,8,9):
        half = 24 if mode in (3,6,8,9) else 48
        return w.reshape(2,2304//half,half,-1).transpose(0,1).contiguous().view_as(w)
    # Each wave reads all 64 int2 operands for one dot from consecutive addresses.
    return w.reshape(2,144,16,160,4,8).permute(1,3,0,4,2,5).contiguous().view_as(w)

def fused(a,w,sa,sw,packed=False):
    m=a.shape[0]
    assert w.shape==(4608,5120) and a.shape==(m,5120)
    assert all(t.is_contiguous() and t.device==a.device for t in (w,sa,sw))
    assert sa.numel()==m and sw.numel()==4608 and a.dtype==w.dtype==torch.int8
    assert sa.dtype==sw.dtype==torch.float32
    if packed in (5,6):
        temp=torch.empty((m,96 if packed==6 else 48),dtype=torch.float32,device=a.device)
    else:
        temp=torch.empty((m,2304),dtype=torch.bfloat16,device=a.device)
    q=torch.empty((m,2304),dtype=torch.int8,device=a.device)
    scale=torch.empty((m,1),dtype=torch.float32,device=a.device)
    if packed in (8,9):
        stream=torch.cuda.current_stream()
        counter=ticket_counters.get((a.device,stream.cuda_stream))
        if counter is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm per-stream ticket workspace before capture")
            counter=torch.zeros(48,device=a.device,dtype=torch.int32)
            ticket_counters[a.device,stream.cuda_stream]=counter
        f=ticket_lib(packed).launch
        rc=f(stream.cuda_stream,*[t.data_ptr() for t in (a,w,sa,sw,temp,q,scale,counter)],m)
        if rc: raise RuntimeError(f"ticket launch HIP error {rc}")
        return q,scale
    provider=lib
    if int(packed) in (3,4,5,6):
        provider=ck_lib()
    code=provider.launch(torch.cuda.current_stream().cuda_stream,
                    *[t.data_ptr() for t in (a,w,sa,sw,temp,q,scale)],m,int(packed))
    if code:
        raise RuntimeError(f"cooperative gate launch returned HIP error {code}")
    return q,scale


from functools import lru_cache
@lru_cache(maxsize=1)
def ck_lib():
    provider=ctypes.CDLL(str(Path(os.environ["LANE"])/"build_lightop/ck_fused.so"))
    provider.launch.argtypes=lib.launch.argtypes
    provider.launch.restype=ctypes.c_int
    return provider


# The offline harness replays each graph exclusively on its owning stream.
ticket_counters={}
@lru_cache(maxsize=1)
def ticket_lib(mode):
    dso=ctypes.CDLL(str(Path(os.environ["LANE"])/"build_lightop"/("ticket.so" if mode==8 else "vector_ticket.so")))
    dso.launch.argtypes=[ctypes.c_void_p]*9+[ctypes.c_int]
    dso.launch.restype=ctypes.c_int
    return dso
