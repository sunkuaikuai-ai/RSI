"""40 cold layers, real Router/TopK, LL dispatch/combine and SharedExpert. Routed FFN input to combine is synthetic."""
from hcu_vllm_das.moe.ct_w4a8_overlap import _after_router_shared
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import torch
from cold_l2 import eviction_buffer, evict
from bench_ab import mm, fuse_silu_mul_clamp_quant, project
from bench_ipc import setup, deep_ep, dist

def profile(graph, main, dest):
    if os.environ.get("EXTERNAL_HIPPROF")=="1":
        import ctypes
        import time
        hip=ctypes.CDLL("libamdhip64.so")
        assert hip.hipProfilerStart()==0
        with torch.cuda.stream(main):
            graph.replay()
        main.synchronize()
        time.sleep(.15)
        assert hip.hipProfilerStop()==0
        return {}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
        with torch.cuda.stream(main):
            graph.replay()
        main.synchronize()
    filename=Path(os.environ["LANE"])/"ext_cache"/"chain_trace.json"
    p.export_chrome_trace(str(filename))
    data=json.loads(filename.read_text())
    events=[(e["name"],e["ts"],e["ts"]+e["dur"],e["args"].get("stream")) for e in data["traceEvents"] if e.get("cat")=="kernel" and e.get("dur",0)>0]
    def sum_ms(terms):
        return sum(b-a for n,a,b,s in events if any(x in n for x in terms))/1000
    def intersect(terms):
        comm=[(a,b) for n,a,b,s in events if any(x in n for x in terms)]
        comp=[(a,b) for n,a,b,s in events if any(x in n for x in ["v30_ck","swiglu","Cijk","Cijk_","gemm_ex"])]
        return sum(max(0,min(b,d)-max(a,c)) for a,b in comm for c,d in comp)/1000
    metrics=dict(kernels=len(events),router_nodes=sum("router_splitk" in x[0] for x in events),ipc_nodes=sum("_ipc_fast_kernel" in x[0] for x in events),router_ms=sum_ms(["router_splitk"]),shared_ms=sum_ms(["v30_ck","swiglu","Cijk"]),
                 combine_ms=sum_ms(["combine_send_ipc_fast","combine_recv_ipc_fast"]),
                 combine_shared_overlap_ms=intersect(["combine_send_ipc_fast","combine_recv_ipc_fast"]))
    with gzip.open(dest,"wt") as f:
        json.dump(events,f)
    return metrics

@torch.inference_mode()
def run(buf,m,args):
    world = dist.get_world_size()
    rank = dist.get_rank()
    torch.manual_seed(135+m+rank)
    main,aux=torch.cuda.Stream(),torch.cuda.Stream()
    def ints(shape):
        return torch.randint(-96,96,shape,device="cuda",dtype=torch.int8)
    x=torch.randn(m,5120,device="cuda",dtype=torch.bfloat16)
    a=ints((m,5120))
    rw=torch.randn(40,384,5120,device="cuda",dtype=torch.bfloat16)
    uw,dw=ints((40,4608,5120)),ints((40,5120,2304))
    sa,su,sd=[(torch.rand(n,1,device="cuda")+.01)*.005 for n in (m,4608,5120)]
    nlocal = 384 // world
    exp=torch.randn(nlocal,1,5120,device="cuda",dtype=torch.bfloat16)
    eout=[exp.expand(nlocal,64*world,5120).contiguous() for _ in range(4)]
    dst=torch.empty_like(x)
    outputs=[torch.empty_like(x) for _ in range(args.layers)]
    ids=torch.rand(40,m,384,device="cuda").topk(6).indices.contiguous()
    scores=torch.rand(40,m,6,device="cuda").softmax(dim=-1)

    def layer(layer_idx,mode):
        i = layer_idx % 40
        def up_quant():
            up=mm(a,uw[i],sa,su)
            return fuse_silu_mul_clamp_quant(up,10.)
        def shared():
            up=mm(a,uw[i],sa,su)
            q,scale=fuse_silu_mul_clamp_quant(up,10.)
            return mm(q,dw[i],scale,sd)
        def shared_input(_):
            return shared()
        def fork():
            aux.wait_stream(main)
            with torch.cuda.stream(aux):
                if mode=="after_router":
                    return _after_router_shared(shared_input, x)
                return shared()
        if mode=="aux":
            sh=fork()
        logits=project(x,rw[i])
        if args.uniform:
            # Wave 4 used uniform_random routing. Pre-generate all route tables
            # so random-number generation is outside the measured IPC window.
            idx,weights=ids[i],scores[i]
        else:
            score,idx=logits.topk(6)
            weights=score.softmax(dim=-1)
        if mode=="after_router":
            sh=fork()
        if mode=="split":
            aux.wait_stream(main)
            with torch.cuda.stream(aux):
                q,scale=up_quant()
        _,_,handle,_,recv=buf.low_latency_dispatch(x,idx,weights,64,384,quant_type=1,quant_group_size=0,return_recv_hook=True)
        recv()
        if mode=="combine":
            sh=fork()
        if mode=="split":
            aux.wait_stream(main)
            with torch.cuda.stream(aux):
                sh=mm(q,dw[i],scale,sd)
        _,_,recv=buf.low_latency_combine(eout[i%4],idx,weights,handle,return_recv_hook=True,out=dst)
        recv()
        main.wait_stream(aux)
        torch.add(dst,sh,out=outputs[layer_idx])
    torch.cuda.synchronize()
    with torch.cuda.stream(main):
        layer(0,args.modes[0])
    main.synchronize()
    modes=args.modes
    refs=None
    graphs={}
    for mode in modes:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=main):
            for i in range(args.layers):
                layer(i,mode)
        with torch.cuda.stream(main):
            g.replay()
        main.synchronize()
        actual=torch.stack(outputs).cpu()
        if refs is None:
            refs=actual
        else:
            assert torch.equal(actual,refs)
        digest=hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest()
        if world == 1:
            print("outputs_sha256",m,mode,digest,flush=True)
        else:
            print(f"outputs_sha256_rank {rank} {m} {mode} {digest}", flush=True)
        graphs[mode]=g
    cache_scrub=eviction_buffer()
    samples={k:[] for k in modes}
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(20):
        for mode in modes[::1 if i%2 else -1]:
            with torch.cuda.stream(main):
                evict(cache_scrub)
                start.record()
                graphs[mode].replay()
                end.record()
            end.synchronize()
            if i>=5:
                samples[mode].append(start.elapsed_time(end))
    for mode in modes:
        before=torch.cuda.memory_stats()["allocation.all.allocated"]
        graphs[mode].replay()
        torch.cuda.synchronize()
        assert before==torch.cuda.memory_stats()["allocation.all.allocated"]
        metrics = {}
        if m == 48 and not args.timing_only:
            with torch.cuda.stream(main):
                evict(cache_scrub)
            main.synchronize()
            metrics = profile(graphs[mode], main, Path(os.environ["DEV"]) / f"timeline_{args.tag}_{m}_{mode}.json.gz")
        print(json.dumps(dict(m=m,rank=rank,world=world,layers=args.layers,mode=mode,evict_mib=96 if cache_scrub is not None else 0,ms=median(samples[mode]),samples=samples[mode],replay_alloc=0,**metrics)),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,nargs="+",default=[12,18,24,30,48])
    p.add_argument("--layers",type=int,choices=(40,160),default=40)
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--timing-only", action="store_true", help="Skip profiler initialization and collect only event timing and numerical gates.")
    p.add_argument("--tag",default="candidate")
    p.add_argument("--modes",nargs="+",default=["aux","combine","after_router"])
    args=p.parse_args()
    rank,world=setup()
    assert world == 2 and os.getenv('EXTERNAL_HIPPROF') == '1'
    size=deep_ep.Buffer.get_low_latency_rdma_size_hint(64,5120,world,384)
    buf=deep_ep.Buffer(dist.group.WORLD,num_rdma_bytes=size,low_latency_mode=True,num_qps_per_rank=384//world,explicitly_destroy=True)
    try:
        buf.set_low_latency_layout_num_experts(384)
        buf.clean_low_latency_buffer(64,5120,384,quant_group_size=0,num_topk=6)
        for m in args.m: run(buf,m,args)
    finally:
        buf.destroy()
        dist.destroy_process_group()
