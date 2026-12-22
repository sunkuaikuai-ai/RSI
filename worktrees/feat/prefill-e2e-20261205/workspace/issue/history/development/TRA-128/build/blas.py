import ctypes as ct
import statistics
import torch, triton
import triton.language as tl
from hcu_adapter.kernels import dsv41_grouped_int8_triton as op

@triton.jit
def epilogue(C,X,W,Y,block:tl.constexpr):
    i=tl.program_id(0)*block+tl.arange(0,block)
    v=tl.load(C+i).to(tl.float32)*tl.load(X+i//1024)*tl.load(W+i%8192)
    tl.store(Y+i,v)

with torch.cuda.stream(torch.cuda.Stream()):
    assert torch.cuda.device_count()==1
    lib=ct.CDLL('librocblas.so')
    p=ct.c_void_p
    i=ct.c_int
    l=ct.c_int64
    handle=p()
    assert lib.rocblas_create_handle(ct.byref(handle))==0
    assert lib.rocblas_set_stream(handle,p(torch.cuda.current_stream().cuda_stream))==0
    api=lib.rocblas_gemm_strided_batched_ex
    api.argtypes=[p,i,i,i,i,i,p,p,i,i,l,p,i,i,l,p,p,i,i,l,p,i,i,l,i,i,i,i,i]
    one,zero=ct.pointer(i(1)), ct.pointer(i(0))
    for m in (768,4096):
        pitch=4160 if m>=2048 else 4096
        q=torch.randint(-127,128,(m,8,pitch),device='cuda',dtype=torch.int8)
        w=torch.randint(-127,128,(8192,4096),device='cuda',dtype=torch.int8)
        sx=torch.rand((m,8),device='cuda'); ws=torch.rand(8192,device='cuda')
        c=torch.empty((m,8,1024),device='cuda',dtype=torch.int32)
        y=torch.empty_like(c,dtype=torch.bfloat16); ref=torch.empty_like(y)
        def gemm():
            return api(handle,112,111,1024,m,4096,one,w.data_ptr(),160,4096,1024*4096,
                       q.data_ptr(),160,8*pitch,pitch,zero,c.data_ptr(),162,8192,1024,
                       c.data_ptr(),162,8192,1024,8,162,0,0,0)
        status=gemm()
        if status:
            print('blas',m,'status',status); continue
        def total():
            assert gemm()==0
            epilogue[(y.numel()//1024,)](c,sx,ws,y,1024)
        total()
        op._grouped_int8[(triton.cdiv(m,128),4,8)](q,w,sx,ws,ref,m,pitch,8,1024,4096,128,256,64,num_warps=8)
        def time_on_handle_stream(fn):
            samples = []
            for repeat in range(20):
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(8):
                    fn()
                end.record()
                end.synchronize()
                if repeat >= 5:
                    samples.append(start.elapsed_time(end)/8)
            return statistics.median(samples)
        print('blas',m,'matches',torch.equal(ref,y),'GEMM',time_on_handle_stream(gemm),
              'with epilogue',time_on_handle_stream(total))
    assert lib.rocblas_destroy_handle(handle)==0
