import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_tra128 import profile_pairs
import torch,triton
from hcu_adapter.kernels import dsv41_grouped_int8_triton as op

assert torch.cuda.device_count()==1
with torch.cuda.stream(torch.cuda.Stream()):
    w=torch.randint(-128,128,(8192,4096),device='cuda',dtype=torch.int8)
    t=torch.rand(8192,device='cuda')
    for m in [512,640,768,2048,4096,8192]:
        pitch=4160 if m>=2048 else 4096
        q=torch.randint(-127,128,(m*8,pitch),dtype=torch.int8,device='cuda')
        s=torch.rand(m*8,device='cuda')
        y=torch.empty((m,8,1024),device='cuda',dtype=torch.bfloat16)
        def launch(bm,bn,bk,warps):
            op._grouped_int8[(triton.cdiv(m,bm),1024//bn,8)](q,w,s,t,y,m,pitch,8,1024,4096,bm,bn,bk,num_warps=warps,matrix_instr_nonkdim=16,num_stages=2)
        for cfg in [(128,128,128,8),(256,128,64,8),(128,128,64,4),(256,256,128,8),(256,256,128,16)]:
            a,b=profile_pairs(lambda:launch(128,256,64,8),lambda:launch(*cfg))
            print('tile',m,*cfg,a,b)
