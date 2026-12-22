"""Single-card WQ_B output allocation audit, no model or service started."""
import json, os, torch
from lightop._lmslim_native.quantize.quant_ops import hipblaslt_w8a8_channelwise_gemm
from hcu_vllm_das.dsv41.w4a8_profile import contiguous_workspace_bytes
GIB = 2**30
def mem():
    torch.cuda.synchronize()
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                free=torch.cuda.mem_get_info()[0],peak=torch.cuda.max_memory_allocated())
def run(rows):
    torch.cuda.empty_cache()
    assert torch.cuda.mem_get_info()[0] > 7*GIB
    k,n = 1280,64*512
    a,b = (torch.ones((x,k),device='cuda',dtype=torch.int8) for x in (rows,n))
    sa,sb = (torch.ones((x,1),device='cuda',dtype=torch.float32) for x in (rows,n))
    torch.cuda.reset_peak_memory_stats()
    if os.getenv('RESERVE_W4A8')=='1':
        assert torch.cuda.mem_get_info()[0] > 12*GIB
        buf=torch.empty(contiguous_workspace_bytes(rows,6,56,2304,5120), device='cuda',dtype=torch.uint8)
    before=mem()
    ok,y=hipblaslt_w8a8_channelwise_gemm(a,b,sa,sb,rows,n,k,'NT',torch.bfloat16)
    after=mem()
    addr=y.data_ptr()
    matches=[]
    for seg in torch.cuda.memory_snapshot():
        for block in seg['blocks']:
            if block['address']==addr and block['state']=='active_allocated':
                matches.append({t:block[t] for t in ('requested_size','size','frames')})
    size=y.numel()*y.element_size()
    print(json.dumps(dict(rows=rows,k=k,n=n,dtype=str(y.dtype),shape=list(y.shape),bytes=size,
          w4a8_bound=contiguous_workspace_bytes(rows,6,56,2304,5120),before=before,after=after,
          allocated_delta=after['allocated']-before['allocated'],allocation=matches)),flush=True)
    assert ok and y.shape[-2:]==(rows,n) and size==rows*n*2 and y.dtype==torch.bfloat16
    assert len(matches)==1 and matches[0]['requested_size']==size
    assert y[0,0,0].item()==k and y[0,-1,-1].item()==k
    del y
    print('after dropping output',rows,mem(),flush=True)
print(torch.cuda.get_device_properties(0))
torch.cuda.memory._record_memory_history(max_entries=2048,stacks='python')
for r in [32768,24576,16384]:
    run(r)
torch.cuda.memory._record_memory_history(enabled=None)
