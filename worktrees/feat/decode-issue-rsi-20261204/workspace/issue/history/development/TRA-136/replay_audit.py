"""Count captured kernel nodes and check recorded HIP allocation APIs during replay."""
import json
import os
import re
import tempfile
from pathlib import Path
import torch
from torch.profiler import profile, record_function, ProfilerActivity
from bench import mhc_call, wo_call, qkv_call
from draft_perf import functions

def audit(name, calls, expected_nodes):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        for fn in calls:
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for fn in calls:
                fn()
        graph.replay()
        stream.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True) as prof:
            with record_function(name):
                alloc = torch.cuda.memory_stats()['allocation.all.allocated']
                graph.replay()
                stream.synchronize()
                assert alloc == torch.cuda.memory_stats()['allocation.all.allocated']
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as folder:
            path = Path(folder)/'replay.json'
            prof.export_chrome_trace(str(path))
            events=json.loads(path.read_bytes())['traceEvents']
        mark, = [e for e in events if e.get('name') == name]
        def during(e):
            return mark['ts'] <= e.get('ts',0) < mark['ts']+mark['dur']
        launches = [e for e in events if during(e) and e.get('name') == 'hipGraphLaunch']
        assert len(launches) == 1, (name,[e.get('name') for e in events if during(e)][:30])
        cid = launches[0]['args']['correlation']
        kernels = [e['name'] for e in events if e.get('cat')=='kernel' and
                   e.get('args',{}).get('correlation')==cid]
        allocations = [e['name'] for e in events if during(e) and re.search(
            r'^hip(?:Ext)?(?:Malloc|Free|HostMalloc|HostFree|MemAlloc|MemCreate|MemMap)', e.get('name',''))]
        print(name, 'hipGraphLaunch',len(launches),'kernels',len(kernels),
              'allocator_delta',0,'hip_memory_apis',allocations,flush=True)
        assert not allocations and len(kernels)==expected_nodes

torch.manual_seed(136)
audit('mHC_79', [mhc_call(24,bool(i%2),True) for i in range(79)], 79)
audit('WOA_40', [wo_call(24,True) for _ in range(40)],40)
audit('DraftQKV_3', [qkv_call(6,True) for _ in range(3)],3)
with torch.inference_mode():
    pairs=[functions(6,True) for _ in range(3)]
    norm,router = zip(*pairs)
    audit('DraftNorm_3',norm,3)
    audit('DraftRouter_3',router,9)
