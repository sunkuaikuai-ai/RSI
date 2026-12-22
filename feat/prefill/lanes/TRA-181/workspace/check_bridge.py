"""Real adapter OOT + HIP entries in a single process. No model weights."""
import os, torch, sys, json, time
from collections import Counter
from mega_mhc_reference import delayed_seam_reference, calc_diff
from hcu_adapter.bridges import vllm_mhc as br
from hcu_adapter.kernels import mhc_mega
import deepgemm
from vllm.model_executor.layers.mhc import MHCPreDelayedOp
torch.manual_seed(1219)
mode=os.environ.get('HCU_VLLM_MHC_MEGA','default')
print('bridge',br.__file__,mhc_mega.__file__,mode,br.selected_mega(),torch.cuda.get_device_properties(0))
assert br.selected_mega() == (mode=='1')
print('install',br.install())
from vllm.config import VllmConfig, set_current_vllm_config
ctx=set_current_vllm_config(VllmConfig())
ctx.__enter__()
op=MHCPreDelayedOp()
print(type(op))
assert type(op).__name__=='HcuMHCPreDelayedOp'
counts=Counter()
failures=[]
def observe(frame,event,arg):
    if event=='call':
        if frame.f_code is deepgemm.mega_mhc.__code__: counts['deepgemm']+=1
        if frame.f_code is mhc_mega.MhcMegaRuntime.seam.__code__: counts['seam']+=1
    if event=='c_call' and arg is deepgemm.op.mega_mhc: counts['native']+=1
def rnd(*shape):
    return torch.randn(*shape,device='cuda')
@torch.no_grad()
def case(n,norm):
    torch.cuda.empty_cache()
    assert torch.cuda.mem_get_info()[0] > 4*2**30
    h=5120
    r=rnd(n,4,h).bfloat16()
    fn=rnd(24,4*h)*.001
    scale=rnd(3)*.2
    base=rnd(24)*.3
    nw=(1+rnd(h)*.1).bfloat16() if norm else None
    args=(fn,scale,base,1e-6,1e-6,1e-6,2.,20)
    carry=post=comb=sub=None
    for depth in range(2):
        kw=dict(pre_mix=carry,sublayer_out=sub,post_layer_mix=post,comb_res_mix=comb,norm_weight=nw)
        def call():
            return op.forward_hip(r,*args,**kw)
        got=call()
        torch.cuda.synchronize()
        counts.clear()
        sys.setprofile(observe)
        try: call()
        finally: sys.setprofile(None)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        m=torch.cuda.memory_allocated()
        t=time.perf_counter()
        for _ in range(5): call()
        torch.cuda.synchronize()
        us=(time.perf_counter()-t)*2e5
        p=torch.cuda.max_memory_allocated()
        if nw is None: kw['norm_weight']=torch.ones(h,device='cuda',dtype=torch.bfloat16)
        ref,diag=delayed_seam_reference(r,*args,**kw,with_diagnostics=True)
        if nw is None: ref=(*ref[:3],diag['u_bf16'],ref[-1])
        diff={}
        nonfinite={}
        for k,a,b in zip(['residual','post','comb','layer','next_pre'],got,ref,strict=True):
            assert a.shape==b.shape and a.dtype==b.dtype, (k,a.shape,b.shape,a.dtype,b.dtype)
            nonfinite[k]=int((~torch.isfinite(a)).sum())
            # Chunk the largest tensors to avoid a multi-GiB FP64 temporary.
            if a.numel()>8*1024**2:
                num=den=0.
                for x,y in zip(a.flatten().split(2**20), b.flatten().split(2**20)):
                    x,y=x.double(),y.double()
                    num+=(x-y).square().sum()
                    den+=x.square().sum()+y.square().sum()
                diff[k]=float(num/den)
            else:
                diff[k]=float(calc_diff(a,b))
        print(json.dumps(dict(mode=mode,rows=n,norm=norm,depth=depth,counters=counts,
              us=us,peak=p,increment=p-m,nonfinite=nonfinite,diff=diff)),flush=True)
        if not all(abs(v)<5e-5 for v in diff.values()):
            failures.append((n,norm,depth))
            got=ref  # keep testing downstream cases on known-good carry
        expected=int(mode=='1' and depth==1 and os.getenv('VLLM_HCU_USE_AITER_TILELANG_MHC')=='0')
        if os.getenv('VLLM_HCU_USE_AITER_TILELANG_MHC')=='0':
            assert counts['seam']==counts['deepgemm']==expected
        r,post,comb,_,carry=got
        sub=rnd(n,h).bfloat16()
        del got,ref,diag,a,b
for rows in (1,64,65,4096):
    for norm in (False,True): case(rows,norm)
print("failed cases",failures)
assert not failures
print("PASS",mode)
ctx.__exit__(None,None,None)
