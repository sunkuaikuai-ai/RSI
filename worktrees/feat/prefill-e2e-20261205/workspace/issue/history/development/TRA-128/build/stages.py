import torch,triton,itertools
from hcu_adapter.kernels import dsv41_grouped_int8_triton as op
assert torch.cuda.device_count()==1
with torch.cuda.stream(torch.cuda.Stream()):
    for m in (4096,768,512,2048,8192):
        pitch=4160 if m>=2048 else 4096
        def empty(shape,dtype):return torch.empty(shape,device='cuda',dtype=dtype)
        q=empty((m*8,pitch),torch.int8)
        s=empty(m*8,torch.float32)
        w=empty((8192,4096),torch.int8)
        t=empty(8192,torch.float32)
        y=empty((m,8,1024),torch.bfloat16)
        for bm,bn,bk,warps in [(128,256,64,8),(128,128,64,4),(128,128,128,8),(256,128,64,8),(128,256,64,4),(64,256,64,4)]:
            for stages,pack,waves in [(2,1,0),(1,1,0),(2,2,0),(1,2,0),(3,2,0),(2,1,2)]:
                f=lambda:op._grouped_int8[(triton.cdiv(m,bm),1024//bn,8)](q,w,s,t,y,m,pitch,8,1024,4096,bm,bn,bk,num_warps=warps,matrix_instr_nonkdim=16,num_stages=stages,kpack=pack,waves_per_eu=waves)
                try:
                    f()
                    print('stages',m,bm,bn,bk,warps,stages,pack,waves,round(triton.testing.do_bench_cudagraph(f,rep=10),6))
                except triton.runtime.errors.OutOfResources as e: print(e)
