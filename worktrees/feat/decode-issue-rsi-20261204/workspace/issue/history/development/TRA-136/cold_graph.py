"""Flush L2 before each graph using a separate 256 MiB read/write on the timing stream."""
import argparse
import os
import statistics
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("tracks", nargs="+", choices=("A", "B", "C1", "C2", "S"))
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--candidate", action="store_true")
mode.add_argument("--shipped", action="store_true")
parser.add_argument("--checkpoint", action="store_true")
args = parser.parse_args()
root = Path(os.environ["LANE"])
src = root if (args.candidate or args.shipped) else root / "build_lightop/base"
sys.path[:0] = [str(src / "adapter-das"), str(src / "vllm-hcu/adapter_extension/src"), str(src / "vllm-hcu")]
if sys.flags.no_site:
    import site
    site.main()
import torch
from bench import mhc_call, wo_call, qkv_call, mhc, wo
from draft_perf import functions
from hcu_vllm_das import qkv_split
for mod in (mhc, wo, qkv_split):
    print(mod.__file__, flush=True)
    assert Path(mod.__file__).is_relative_to(src)
if 'A' in args.tracks:
    from lightop.attention import mhc as lightop_mhc
    provider = Path(lightop_mhc._stage2_dual_native().__file__).resolve()
    print('Stage2',provider,flush=True)
    assert (os.getenv('STAGE2_VARIANT','stationary') in provider.parts) == args.shipped
assert torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
l2 = getattr(props, 'L2_cache_size', getattr(props, 'l2_cache_size', 0))
size = max(256 << 20, 4 * l2)
print('device', props, 'cache sweep bytes', size, flush=True)
torch.manual_seed(136)
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    buf = torch.ones(size // 4, dtype=torch.float32, device='cuda')

    def bench(label, calls):
        with torch.inference_mode():
            for op in calls:
                op()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for op in calls:
                    op()
            graph.replay()
            samples = []
            for _ in range(31):
                buf.add_(1.)
                a, b = torch.cuda.Event(True), torch.cuda.Event(True)
                before = torch.cuda.memory_stats()['allocation.all.allocated']
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                assert before == torch.cuda.memory_stats()['allocation.all.allocated']
                samples.append(a.elapsed_time(b))
            print(label, m, 'ms', round(statistics.median(samples), 6), 'range',
                  round(min(samples), 6), round(max(samples), 6), flush=True)

    for track in args.tracks:
        for m in ((12,18,24,30,48) if track in ('A','S') else (5,6,12,18,24,30,48)):
            if track == 'A' and args.checkpoint:
                from checkpoint_seams import calls_for
                bench(track, calls_for(m, args.candidate))
            elif track == 'A':
                assert mhc.stage2_lightop_available()
                bench(track, [mhc_call(m, bool(i % 2), args.candidate) for i in range(79)])
            elif track == 'B' and args.checkpoint:
                from checkpoint_seams import wo_weights
                bench(track, [wo_call(m,args.candidate,pair) for pair in wo_weights()])
            elif track == 'B':
                bench(track, [wo_call(m, args.candidate) for i in range(40)])
            elif track == 'S':
                from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import RoutingSimulatorRouter
                with torch.inference_mode():
                    routers=[RoutingSimulatorRouter(6,384,None) for _ in range(40)]
                    if args.shipped:
                        from hcu_vllm_das.moe.uniform_router import bind_uniform_router
                        assert all(bind_uniform_router(r) for r in routers)
                    xs=[torch.empty(m,5120,dtype=torch.bfloat16,device='cuda') for r in routers]
                    logits=[torch.empty(m,384,device='cuda') for r in routers]
                    bench('Uniform', [lambda r=r,x=x,l=l:r._compute_routing(x,l,torch.int64)
                                      for r,x,l in zip(routers,xs,logits,strict=True)])
            elif track == 'C1':
                bench(track, [qkv_call(m, args.candidate or args.shipped) for _ in range(3)])
            else:
                pairs = [functions(m, args.candidate or args.shipped) for _ in range(3)]
                for label, calls in zip(('Norm','Router'), zip(*pairs)):
                    bench(label, calls)
