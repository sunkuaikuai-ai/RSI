"""Inspect the captured HIP graph directly without attaching a profiler to a live graph."""
import ctypes as ct
import os
from pathlib import Path
from collections import Counter
import torch
from bench import mhc_call, wo_call, qkv_call
from draft_perf import functions

hip = ct.CDLL('libamdhip64.so')
hip.hipGraphGetNodes.argtypes = (ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t))
hip.hipGraphNodeGetType.argtypes = (ct.c_void_p, ct.POINTER(ct.c_int))

if os.environ.get('HIP_GRAPH_ACCUMULATE_DISPATCH') != '0':
    raise RuntimeError('Set HIP_GRAPH_ACCUMULATE_DISPATCH=0 before process startup to inspect ungrouped HIP nodes')

def audit(name, calls, expected):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        for call in calls:
            call()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            outputs = [call() for call in calls]
        handle = graph.raw_cuda_graph()
        path = Path(os.environ['TMPDIR']) / ('nodes_'+name.replace(' ','_')+'.dot')
        dump = hip.hipGraphDebugDotPrint(ct.c_void_p(handle), os.fsencode(path), ct.c_uint(1))
        if dump == 0:
            print(name, 'DOT', path, flush=True)
        count = ct.c_size_t()
        assert hip.hipGraphGetNodes(handle, None, ct.byref(count)) == 0
        nodes = (ct.c_void_p * count.value)()
        assert hip.hipGraphGetNodes(handle, nodes, ct.byref(count)) == 0
        types = Counter()
        for node in nodes:
            kind = ct.c_int()
            assert hip.hipGraphNodeGetType(node, ct.byref(kind)) == 0
            types[kind.value] += 1
        graph.instantiate()
        before = torch.cuda.memory_stats()['allocation.all.allocated']
        for _ in range(5):
            graph.replay()
        stream.synchronize()
        delta = torch.cuda.memory_stats()['allocation.all.allocated'] - before
        print(name, 'HIP node types', dict(types), 'PyTorch allocation delta', delta, flush=True)
        # HIP enumeration 0 is a GPU kernel. This also excludes allocation/free nodes.
        assert types == {0: expected} and delta == 0, (name, types, delta)

torch.manual_seed(136)
audit('mHC', [mhc_call(24, bool(i%2), True) for i in range(79)], 79)
audit('WO-A', [wo_call(24, True) for _ in range(40)], 40)
audit('Draft QKV', [qkv_call(6, True) for _ in range(3)], 3)
norm, router = zip(*(functions(6, True) for _ in range(3)))
audit('Draft RMSNorm', norm, 3)
audit('Draft Router', router, 9)
