"""Replay only the requested IPC/local slots on one GPU. No peer handles opened."""
from contextlib import ExitStack
from deepgemm.mega import _C
import json,torch
def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]
def allocate(capacities):
    initial=free()
    assert initial>25*2**30
    with ExitStack() as stack:
        live=[]
        requested=0
        for cap in capacities:
            ipc,local,_=_C.get_symm_buffer_size_for_w4a8_mega_moe(8,448,cap,6,5120,2304)
            for slot in range(2):
                for name,size in [('ipc',ipc),('local',local)]:
                    allocate=getattr(_C,'allocate_hip_'+name+'_buffer')
                    release=getattr(_C,'free_hip_'+name+'_buffer')
                    result=allocate(size)
                    stack.callback(release,result[1])
                    live.append(result[0])
                    requested+=size
                    print(json.dumps(dict(cap=cap,slot=slot,kind=name,size=size,free=free())))
                    del result
        peak=initial-free()
        del live
    print(json.dumps(dict(capacities=capacities,requested=requested,observed_delta=peak,
                          free_before=initial,free_after=free())))
print(torch.cuda.get_device_properties(0))
# Prime lazy runtime/IPC setup before measuring deltas.
a,p,h=_C.allocate_hip_ipc_buffer(2**20)
del a
_C.free_hip_ipc_buffer(p)
allocate([4608,256])
allocate([2048])
