"""Cold rotating weights; independent stream windows and their common joined wall."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median

import torch
from cold_l2 import eviction_buffer, evict
from hcu_adapter.kernels import int8_hip_gemm as hip
if os.environ.get("ADAPTER_BASE")=="1":
    import importlib.util
    spec=importlib.util.spec_from_file_location("phase2_base_gemm", Path(os.environ["LANE"])/"ext_cache/adapter_base/int8_hip_gemm.py")
    hip=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hip)
from hcu_adapter.kernels import int8_scaled_mm_cpp as vendor
from hcu_adapter.kernels.router_stagger_triton import project
if os.environ.get("ADAPTER_BASE")=="1":
    import sys
    router_spec=importlib.util.spec_from_file_location("phase2_base_router",Path(os.environ["LANE"])/"ext_cache/adapter_base/router_stagger_triton.py")
    router_base=importlib.util.module_from_spec(router_spec)
    sys.modules[router_spec.name]=router_base
    router_spec.loader.exec_module(router_base)
    project=router_base.project
from lightop.fuse_silu_mul_quant import fuse_silu_mul_clamp_quant

class VendorPath(type(Path())):
    @classmethod
    def home(cls):
        return Path(os.environ["LANE"]) / "ext_cache"

vendor.Path = VendorPath  # baseline vendor helper uses Path.home() for its DSO
def mm(a, w, sa, sw, kid=None):
    y = hip.try_hip_scaled_mm(a, w, sa, sw, kernel_id=kid)
    if y is None:
        assert kid is None
        y = vendor.try_scaled_mm(a, w, sa, sw)
    assert y is not None
    return y

def aux_stream(reserve):
    if not reserve:
        return torch.cuda.Stream()
    total = torch.cuda.get_device_properties(0).multi_processor_count
    assert 0 < reserve < total
    mask = (ct.c_uint32 * ((total + 31) // 32))()
    for i in range(total):
        if i * reserve // total == (i+1) * reserve // total:
            mask[i // 32] |= 1 << (i % 32)
    ptr = ct.c_void_p()
    lib = ct.CDLL("libamdhip64.so")
    assert lib.duExtStreamCreateWithCUMask(ct.byref(ptr), len(mask), mask, 1) == 0
    stream = torch.cuda.ExternalStream(ptr.value)
    stream.tra135_mask_ptr = ptr
    return stream

def graph(s, fn):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    return g

@torch.inference_mode()
def measure(m, reserve, layers, kid_up, kid_down, fusion=False):
    torch.manual_seed(135 + m)
    dev = dict(device="cuda")
    main, aux = torch.cuda.Stream(), aux_stream(reserve)
    rot = 40
    def ints(shape):
        return torch.randint(-128,128,shape, dtype=torch.int8, **dev)
    rw = torch.randn(rot,384,5120,dtype=torch.bfloat16, **dev)
    uw, dw = ints((rot,4608,5120)), ints((rot,5120,2304))
    x, a = torch.randn(m,5120,dtype=torch.bfloat16, **dev), ints((m,5120))
    sa, su, sd = [(torch.rand(n,1, **dev) + .01)*.006 for n in (m,4608,5120)]
    if fusion and int(os.getenv("PACK_FUSED","0")):
        from fusion import pack
        mode=int(os.environ["PACK_FUSED"])
        uw=torch.stack([pack(w,mode) for w in uw])
        su=pack(su,mode) if mode in (3,4,5,6,8,9) else su
    def shared(i):
        if fusion:
            from fusion import fused
            q, qs = fused(a,uw[i],sa,su,int(os.getenv("PACK_FUSED","0")))
        else:
            up = mm(a,uw[i],sa,su,kid_up)
            q, qs = fuse_silu_mul_clamp_quant(up,10.)
        return mm(q,dw[i],qs,sd,kid_down)
    torch.cuda.synchronize()
    with torch.cuda.stream(aux):
        shared(0)
    with torch.cuda.stream(main):
        project(x,rw[0])
    torch.cuda.synchronize()
    def repeat(op):
        for i in range(layers):
            op(i % rot)
    r = graph(main,lambda: repeat(lambda i: project(x,rw[i])))
    h = graph(aux,lambda: repeat(shared))
    def paired():
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            for i in range(layers):
                shared(i % rot)
        repeat(lambda i: project(x,rw[i]))
        main.wait_stream(aux)
    # Vendor fallback can reserve separate capture handles per stream and graph.
    both = graph(main,paired)
    def per_layer():
        for i in range(layers):
            aux.wait_stream(main)
            with torch.cuda.stream(aux):
                shared(i % rot)
            project(x,rw[i % rot])
            main.wait_stream(aux)
    wave = graph(main,per_layer)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    cache_scrub=eviction_buffer()
    def timed(g, s):
        with torch.cuda.stream(s):
            evict(cache_scrub)
            ev[0].record()
            g.replay()
            ev[1].record()
        ev[1].synchronize()
        return ev[0].elapsed_time(ev[1])
    def concurrent():
        t, rs, re, ae, end = ev
        with torch.cuda.stream(main):
            evict(cache_scrub)
        t.record(main)
        aux.wait_event(t)
        with torch.cuda.stream(aux):
            h.replay()
            ae.record()
        with torch.cuda.stream(main):
            rs.record()
            r.replay()
            re.record()
            main.wait_event(ae)
            end.record()
        end.synchronize()
        return [rs.elapsed_time(re),t.elapsed_time(ae),t.elapsed_time(end)]
    rows = []
    for i in range(15):
        v = [timed(r,main),timed(h,aux),*concurrent(),timed(both,main),timed(wave,main)]
        if i >= 4:
            rows.append(v)
    before = torch.cuda.memory_stats()
    for _ in range(5):
        wave.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    assert after["allocation.all.allocated"] == before["allocation.all.allocated"]
    keys = "router_solo shared_solo router_conc shared_conc joined graph_joined layer_joined".split()
    print(json.dumps(dict(m=m,layers=layers,reserve=reserve,kid_up=kid_up,kid_down=kid_down,
                          fused=fusion,evict_mib=96 if cache_scrub is not None else 0,replay_alloc=0,ms=dict(zip(keys,map(median,zip(*rows)))),
                          samples=rows)),flush=True)
    if reserve:
        del both, wave, r, h
        assert ct.CDLL("libamdhip64.so").hipStreamDestroy(aux.tra135_mask_ptr) == 0

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,nargs="+",default=[12,18,24,30,48])
    p.add_argument("--reserve",type=int,default=0)
    p.add_argument("--layers",type=int,default=40)
    p.add_argument("--up",type=int)
    p.add_argument("--down",type=int)
    p.add_argument("--fused",action="store_true")
    args=p.parse_args()
    for m in args.m:
        measure(m,args.reserve,args.layers,args.up,args.down,args.fused)
