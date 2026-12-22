"""Warmed native resolver benchmark with an explicit relative baseline gate."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from hcu_adapter.kernels.hisparse import ensure_hisparse_ops

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--library', help='Explicit staged native artifact; otherwise installed provider')
    parser.add_argument('--reference', help='Same-machine original provider JSON')
    parser.add_argument('--min-speedup', type=float, default=4.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    ensure_hisparse_ops(args.library)
    op = torch.ops._C_cache_ops.hisparse_resolve_residency
    out = []
    for batch, queries, shift in [(4, 1, 0), (4, 6, 0), (4, 6, 128), (64, 6, 0)]:
        topk, size, block, width, per_req = 2048, 14336, 64, 16, 65536
        host = torch.empty((block + batch * per_req, width), dtype=torch.bfloat16, pin_memory=True)
        hot = torch.empty((1 + batch * size // block, block, width), dtype=torch.bfloat16, device="cuda")
        table = torch.arange(1, 1 + batch * size // block, dtype=torch.int32, device="cuda").view(batch, -1)
        dgi = torch.full((64, size), -1, dtype=torch.int32, device="cuda")
        dgi[:batch] = block + torch.arange(size, dtype=torch.int32, device="cuda")[None, :] + torch.arange(batch, dtype=torch.int32, device="cuda")[:, None] * per_req
        lru = torch.arange(size, dtype=torch.int16, device="cuda").repeat(64, 1)
        logical = (torch.zeros((batch, 1, 1), dtype=torch.int32, device="cuda")
                   + torch.arange(queries, dtype=torch.int32, device="cuda")[None, :, None] * shift
                   + torch.arange(topk, dtype=torch.int32, device="cuda")[None, None, :]).reshape(-1, topk)
        requests = torch.arange(batch, dtype=torch.int32, device="cuda").repeat_interleave(queries)
        source = torch.arange(1, 1 + batch * per_req // block, dtype=torch.int32, device="cuda").view(batch, -1)
        states = torch.arange(64, dtype=torch.int32, device="cuda")
        indices = torch.empty_like(logical)
        attention = torch.empty_like(logical)
        counts = torch.empty(batch * queries, dtype=torch.int32, device="cuda")
        globals_out, sh, sd = [torch.empty_like(logical) for _ in range(3)]
        swaps = torch.empty_like(counts)

        def launch():
            op(host, hot, table, logical, indices, dgi, lru, states, size, size,
               None, None, attention, block, requests, source, block,
               globals_out, counts, sh, sd, swaps, None, 0, 0)

        expected = logical + requests[:, None] * size + block
        launch()
        torch.cuda.synchronize()
        torch.testing.assert_close(indices, expected, rtol=0, atol=0)
        torch.testing.assert_close(attention, expected, rtol=0, atol=0)
        assert bool((counts == topk).all()) and bool((swaps == 0).all())
        for _ in range(3):
            launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        for label, fn in [("native_eager_launch", launch), ("same_native_graph_replay", graph.replay)]:
            samples, host_ms = [], []
            for _ in range(12):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                start = time.perf_counter()
                fn()
                host_ms.append((time.perf_counter() - start) * 1000)
                b.record()
                b.synchronize()
                samples.append(a.elapsed_time(b))
            out.append(dict(batch=batch, queries=queries, topk=topk, hot_size=size,
                            query_shift=shift, mode=label,
                            median_gpu_event_ms=statistics.median(samples),
                            median_host_enqueue_ms=statistics.median(host_ms)))
        del graph, host, hot, dgi, lru
    from hcu_adapter.kernels import hisparse as provider
    library = provider._LIBRARY
    result = dict(native_library=library,
                  native_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest() if library else None,
                  arch=torch.cuda.get_device_properties(0).gcnArchName, results=out,
                  correctness="Exact all-hit mapping/counts/no-swaps verified for four geometries before timing",
                  scope="Existing installed native resolver only, synthetic metadata with model-sized topk/hot buffer. "
                        "Native launch versus same-op Graph comparison; no full-model Eager run or whole-model throughput claim.")
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if args.reference:
        reference = json.loads(Path(args.reference).read_text())
        assert reference['arch'] == result['arch'], 'Baseline hardware differs'
        def key(item):
            return tuple(item[k] for k in ('batch', 'queries', 'topk', 'hot_size', 'query_shift', 'mode'))
        baseline = {key(item): item for item in reference['results']}
        ratios = [baseline[key(item)]['median_gpu_event_ms'] / item['median_gpu_event_ms']
                  for item in result['results'] if item['mode'] == 'same_native_graph_replay']
        print('Graph resolver relative speedups:', ratios, flush=True)
        assert min(ratios) >= args.min_speedup, (ratios, args.min_speedup)


if __name__ == "__main__":
    main()
