"""Compare dispatched rows and reductions for source-dependent expert values."""
from bench_ipc import setup, deep_ep, dist, torch, os, Path
import sys
@torch.inference_mode()
def test(buf,rank,world,m,trial,save):
    hidden,experts,cap,k=5120,384,64,6
    n=experts//world
    torch.manual_seed(491+trial+m)
    xs=torch.randn(world,cap,hidden,device="cuda",dtype=torch.bfloat16)
    all_ids=torch.rand(world,m,experts,device="cuda").topk(k).indices
    if trial:
        # Force all ranks and many tokens through the same expert. Use distinct
        # negative/no-route slots while keeping each token's nonnegative IDs unique.
        all_ids[:,:,0]=all_ids[:,:,1]
        all_ids[:,:,1]=-1
        all_ids[:,:,2:]=torch.arange(4,device="cuda")
        all_ids[:,:,0]=experts-1
    ids=all_ids[rank].contiguous()
    weights=torch.rand(world,m,k,device="cuda").softmax(dim=-1)[rank].contiguous()
    x=xs[rank,:m].contiguous()
    (qx,sc),counts,h,_,hook=buf.low_latency_dispatch(x,ids,weights,cap,experts,quant_type=1,quant_group_size=0,return_recv_hook=True)
    hook()
    eo=torch.empty(n,cap*world,hidden,device="cuda",dtype=torch.bfloat16)
    values=[]
    for e,parts in enumerate(h[6].cpu().reshape(n,world).tolist()):
        for r,part in enumerate(parts):
            count=part & 0xffffffff
            if not count: continue
            start=part>>32
            tokens=h[0][e,start:start+count].long()
            order=tokens.argsort()
            ix=tokens[order]
            assert torch.equal(ix,torch.where((all_ids[r]==rank*n+e).any(dim=1))[0])
            rows=xs[r,tokens].float()+(rank*n+e)*.003
            eo[e,start:start+count].copy_(rows.bfloat16())
            values.append((qx[e,start:start+count][order],sc[e,start:start+count][order]))
    out,_,recv=buf.low_latency_combine(eo,ids,weights,h,return_recv_hook=True)
    recv()
    got=[torch.cat([t[i] for t in values]).cpu() for i in range(2)] if values else []
    got += [counts.cpu(),out.cpu()]
    oracle_dir = Path(os.environ.get("IPC_ORACLE_DIR", Path(os.environ["LANE"]) / "build_deepep"))
    file = oracle_dir / f"routes_{world}_{rank}_{m}_{trial}.pt"
    if save:torch.save(got,file)
    else:
        ref=torch.load(file)
        assert len(got)==len(ref) and all(torch.equal(a,b) for a,b in zip(got,ref))
    print(rank,world,m,trial,"saved" if save else "INT8 FP32 BF16 exact",flush=True)

rank,world=setup()
size=deep_ep.Buffer.get_low_latency_rdma_size_hint(64,5120,world,384)
buf=deep_ep.Buffer(dist.group.WORLD,num_rdma_bytes=size,low_latency_mode=True,num_qps_per_rank=384//world,explicitly_destroy=True)
try:
    buf.set_low_latency_layout_num_experts(384)
    buf.clean_low_latency_buffer(64,5120,384,quant_group_size=0,num_topk=6)
    for m in (12,18,24,30,48):
        for trial in range(2): test(buf,rank,world,m,trial,'--save' in sys.argv)
finally:
    buf.destroy()
    dist.destroy_process_group()
