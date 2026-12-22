"""Real single-device IPC/local allocation probes. Only one slot live at once."""
import torch,json
from deepgemm.mega import _C
def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]
print(torch.cuda.get_device_properties(0))
sizes={}
for cap in (4608,256,2048):
    ipc,local,_ = _C.get_symm_buffer_size_for_w4a8_mega_moe(8,448,cap,6,5120,2304)
    sizes[cap] = ipc+local
    print('plan',cap,ipc,local,flush=True)
    if free() < ipc + local + 8*2**30:
        print('skipped allocation: low free memory')
        continue
    for slot in (0,1):
        stats={'capacity':cap,'slot':slot,'before':free()}
        share,ptr,handle = _C.allocate_hip_ipc_buffer(ipc)
        try:
            stats['after_ipc']=free()
            temp,tmp_ptr = _C.allocate_hip_local_buffer(local)
            try:
                stats['after_local']=free()
            finally:
                del temp
                _C.free_hip_local_buffer(tmp_ptr)
                stats['released_local']=free()
        finally:
            del share
            _C.free_hip_ipc_buffer(ptr)
            stats['released_all']=free()
        print(json.dumps(stats),flush=True)
print('two-slot sum, excluding signals etc.', 2*(sizes[4608]+sizes[256]),2*sizes[2048])
