import ctypes as ct
import os
from functools import cache

import torch


@cache
def library(name):
    lib = ct.CDLL(os.path.join(os.environ['LANE'], 'build_lightop', name + '.so'))
    lib.launch.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
    return lib


def execute(name, values):
    params = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
    err = library(name).launch(params, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f'{name}: HIP error {err}')


def prepare(res, fn, scale, base, prev, xa, xb, post, comb, norm, emit):
    if os.getenv('TRA136_MHC_KERNEL') == 'mhc_join_triton':
        from mhc_join_triton import prepare as fused
        return fused(res,fn,scale,base,prev,xa,xb,post,comb,norm,emit)
    p = fn.new_zeros(32, 20480)
    p[:24] = fn
    name = os.getenv('TRA136_MHC_KERNEL','mhc_coop')
    packed = p.view(2, 16, 4, 64, 2, 5, 4, 2).permute(3, 2, 4, 5, 0, 6, 1, 7).contiguous()
    if name.startswith('mhc_row'):
        packed = fn.view(24,4,640,2,4).permute(0,1,3,2,4).contiguous()
    if name.startswith('mhc160'):
        packed = p.view(2,16,4,160,4,4,2).permute(3,2,4,0,5,1,6).contiguous()
    m = res.shape[0]
    flags = sum(1 << i for i, v in enumerate([xa, xb, prev, norm, emit or None]) if v is not None)

    counters = torch.zeros(4, dtype=torch.int32, device=res.device) if name.endswith('_ticket') else None
    def run():
        updated = torch.empty_like(res) if xa is not None else res
        out = res.new_empty(m, 5120)
        layer = torch.empty_like(out) if norm is not None and not name.startswith('mhc_row') else None
        part = scale.new_empty(160 if name.startswith('mhc160') else 64, m, 32) if not name.startswith('mhc_row') else None
        q = torch.empty_like(out, dtype=torch.int8) if emit else None
        qs = scale.new_empty(m, 1) if emit else None
        pre_out, post_out, comb_out = (scale.new_empty(shape) for shape in [(m,4),(m,4,1),(m,4,4)])
        ptrs = [xa, xb, res, post, comb, prev, packed, scale, base, norm, updated, layer,
                part, out, q, qs, pre_out, post_out, comb_out]
        args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in ptrs]
        execute(name, args + [ct.c_int(flags), ct.c_int(m), ct.c_float(1e-20),
            ct.c_float(1e-6), ct.c_float(2), ct.c_float(1e-6), ct.c_int(20)] + ([ct.c_void_p(counters.data_ptr())] if counters is not None else []))
        return updated, post_out, comb_out, out, pre_out, q, qs
    return run


if __name__ == '__main__':
    from itertools import product
    from bench import rand, mhc
    torch.manual_seed(136)
    for m in (12,18,24,30,48):
        for post, add, combine, norm, emit in product((False,True), repeat=5):
            if (add and not post) or (emit and not norm):
                continue
            if os.getenv('TRA136_MHC_KERNEL') in ('mhc_prefetch_ticket','mhc160','mhc160_ticket','mhc160_exact','mhc_static','mhc_row','mhc_row_exact') and not (post and combine and norm and emit):
                continue
            r, f, s, b = rand(m,4,5120,bf=True), rand(24,20480)*.02, rand(3)*.1, rand(24)*.1
            p = rand(m,4)*.25 if combine else None
            x = rand(m,5120,bf=True) if post else None
            y = rand(m,5120,bf=True) if add else None
            po = rand(m,4,1) if post else None
            co = rand(m,4,4)*.25 if post else None
            n = rand(5120,bf=True) if norm else None
            fn = prepare(r,f,s,b,p,x,y,po,co,n,emit)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    actual = fn()
                for replay in range(3):
                    if replay:
                        r.normal_().mul_(.2 if replay == 1 else 2.)
                    ref = mhc.boundary_with_norm(r,f,s,b,p,x+y if add else x,po,co,
                                                 norm_weight=n,emit_int8=emit)
                    before = torch.cuda.memory_stats()['allocation.all.allocated']
                    graph.replay()
                    stream.synchronize()
                    assert before == torch.cuda.memory_stats()['allocation.all.allocated']
                    for i, (v, expected) in enumerate(zip(actual,ref,strict=True)):
                        key = (m,post,add,combine,norm,emit,replay,i)
                        if expected is None:
                            assert v is None, key
                        elif i in (5,6):
                            assert torch.equal(v,expected), (key,(v!=expected).sum().item())
                        else:
                            if expected.dtype == torch.float32:
                                torch.testing.assert_close(v,expected,rtol=1e-5,atol=4e-7)
                            def ordered(t):
                                bits = t.bfloat16().view(torch.int16).int()
                                return torch.where(bits < 0, -32768 - bits, bits)
                            ulps = (ordered(v)-ordered(expected)).abs().max().item()
                            assert ulps <= 1, (key,ulps)
        print('mHC L1, dynamic graph x3',m,'PASS',flush=True)
