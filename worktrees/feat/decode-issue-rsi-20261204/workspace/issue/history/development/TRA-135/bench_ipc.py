import argparse
import os
import json
from pathlib import Path
from statistics import median

import torch
from cold_l2 import eviction_buffer, evict
import torch.distributed as dist
if os.getenv("IPC_BASE")=="1":
    import sys
    sys.path.insert(0,str(Path(os.environ["LANE"])/"build_deepep/phase2_base"))
if os.getenv("IPC_VARIANT"):
    import sys
    sys.path.insert(0,str(Path(os.environ["LANE"])/"build_deepep"/os.environ["IPC_VARIANT"]))
import deep_ep

def setup():
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    os.environ.setdefault("ROCSHMEM_BACKEND","ipc")
    os.environ.setdefault("MASTER_ADDR","127.0.0.1")
    os.environ.setdefault("MASTER_PORT",str(29000 + os.getpid()%1000))
    world = int(os.environ.get("WORLD_SIZE",1))
    dist.init_process_group("nccl",rank=rank,world_size=world)
    return rank, world

@torch.inference_mode()
def run(buf,m,rank,world,save,overlap):
    cap, hidden, experts, k = 64,5120,384,6
    device = dict(device="cuda")
    torch.manual_seed(135+m+rank)
    x=torch.randn(m,hidden,dtype=torch.bfloat16,**device)
    ids=torch.rand(m,experts,**device).topk(k).indices.contiguous()
    weights=torch.rand(m,k,**device)
    nloc=experts//world
    row=torch.randn(nloc,1,hidden,dtype=torch.bfloat16,**device)
    # A row's expert output is independent of packing order. Rotate six separate
    # full-sized buffers to evict previously used expert rows from L2.
    rotation=int(os.getenv("IPC_ROTATION","6"))
    eo=[row.expand(nloc,cap*world,hidden).contiguous() for _ in range(rotation)]
    out=torch.empty_like(x)
    local=torch.empty_like(x)
    shared=torch.randn_like(x)
    main,aux=torch.cuda.Stream(),torch.cuda.Stream()
    torch.cuda.synchronize()
    def layer(i):
        packed,counts,handle,_,hook=buf.low_latency_dispatch(
            x,ids,weights,cap,experts,quant_type=1,quant_group_size=0,
            return_recv_hook=True)
        hook()
        if overlap:
            aux.wait_stream(main)
            with torch.cuda.stream(aux):
                torch.mul(x,shared,out=local)
        out1,_,recv=buf.low_latency_combine(eo[i%rotation],ids,weights,handle,
                                               return_recv_hook=True,out=out)
        recv()
        if overlap:
            main.wait_stream(aux)
        return packed,counts,handle
    with torch.cuda.stream(main):
        packed,counts,handle=layer(0)
    torch.cuda.synchronize()
    # Stable ordering by (local expert, source rank, source token).
    segments=handle[6].cpu().reshape(nloc,world).tolist()
    src=handle[0]
    slots=[]
    for e, segments_e in enumerate(segments):
        for packed_range in segments_e:
            count=packed_range & 0xffffffff
            if count:
                offset=packed_range >> 32
                token=src[e,offset:offset+count]
                order=token.argsort()
                slots.append((e,offset+order))
    ei=torch.cat([torch.full_like(order,e) for e,order in slots])
    si=torch.cat([order for e,order in slots])
    evidence=dict(q=packed[0][ei,si].cpu(),scale=packed[1][ei,si].cpu(),
                  tokens=src[ei,si].cpu(),counts=counts.cpu(),experts=ei.cpu(),
                  segments=handle[6].cpu() & 0xffffffff,combined=out.cpu())
    oracle_dir = Path(os.environ.get("IPC_ORACLE_DIR", Path(os.environ["LANE"]) / "build_deepep"))
    path = oracle_dir / f"oracle_{world}_{rank}_{m}.pt"
    if save:
        torch.save(evidence,path)
    else:
        ref=torch.load(path)
        for name,value in evidence.items():
            assert torch.equal(value,ref[name]), (rank,m,name)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=main):
        for i in range(40):
            layer(i)
    t,u=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    cache_scrub=eviction_buffer()
    times=[]
    for i in range(16):
        with torch.cuda.stream(main):
            evict(cache_scrub)
            t.record()
            g.replay()
            u.record()
        u.synchronize()
        if i>=5:
            times.append(t.elapsed_time(u))
    b=torch.cuda.memory_stats()["allocation.all.allocated"]
    g.replay()
    torch.cuda.synchronize()
    assert b==torch.cuda.memory_stats()["allocation.all.allocated"]
    assert torch.equal(out.cpu(),evidence["combined"])
    if overlap:
        assert torch.equal(local,x*shared)
    print(json.dumps(dict(rank=rank,world=world,m=m,rotation=rotation,oracle="saved" if save else "exact",
                          overlap=overlap,evict_mib=96 if cache_scrub is not None else 0,ms=median(times),samples=times,replay_alloc=0)),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    p.add_argument("--overlap",action="store_true")
    args=p.parse_args()
    rank,world=setup()
    print(deep_ep.deep_ep_cpp.__file__,flush=True)
    size=deep_ep.Buffer.get_low_latency_rdma_size_hint(64,5120,world,384)
    buf=deep_ep.Buffer(dist.group.WORLD,num_rdma_bytes=size,low_latency_mode=True,
                       num_qps_per_rank=384//world,explicitly_destroy=True)
    try:
        buf.set_low_latency_layout_num_experts(384)
        buf.clean_low_latency_buffer(64,5120,384,quant_group_size=0,num_topk=6)
        for m in [12,18,24,30,48]:
            run(buf,m,rank,world,args.save,args.overlap)
    finally:
        buf.destroy()
        dist.destroy_process_group()
