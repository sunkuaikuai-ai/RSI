"""Inspect only recorded GPU graph launches, keyed by rank-local correlation IDs."""
import collections
import gzip
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for path in sorted((root/'torch_profiler').glob('dp*.gz')):
    events = json.load(gzip.open(path))['traceEvents']
    launched = {e['args']['correlation']: e['ts'] for e in events if e.get('name')=='hipGraphLaunch'}
    groups = collections.defaultdict(list)
    ops = [e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
    for e in ops:
        cid = e.get('args',{}).get('correlation')
        if cid is not None:
            groups[cid].append(e)
    contexts = sorted((e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('execute_context')),key=lambda e:e['ts'])
    rank = int(path.name.split('_')[0][2:])
    for step,ctx in enumerate(contexts[:3]):
        cid, = [i for i,t in launched.items() if ctx['ts']<=t<ctx['ts']+ctx['dur']]
        graph = [e for e in groups[cid] if e['cat']=='kernel']
        start = min(e['ts'] for e in graph)
        end = max(e['ts']+e['dur'] for e in graph)
        prev_draft = max((e['ts']+e['dur'] for i,g in groups.items() if len(g)>100 and len(g)<250
                          for e in g if e['ts']+e['dur']<=start),default=start)
        outside = [e for e in ops if prev_draft<=e['ts']<start and e['args'].get('correlation') not in launched]
        worst = max(graph,key=lambda e:e['dur'])
        def count(seq,token):
            matched = [e for e in seq if token in e['name']]
            return (len(matched),round(sum(e['dur'] for e in matched)/1000,4))
        print(rank,step,ctx['name'],cid,'target_ms',round((end-start)/1000,3),'gap_ms',
              round((start-prev_draft)/1000,3),'longest',worst['name'].split('(')[0][:60],round(worst['dur']/1000,3))
        if rank==0:
            print(' gap', {k:count(outside,k) for k in ('index_put','Memcpy HtoD','Memcpy DtoH','_zero_kv_blocks','Memcpy DtoD','ragged')})
            print(' target',{k:count(graph,k) for k in ('FillFunctor<float>','CUDAFunctor_add','DeepseekV4QNorm','_boundary_partials_packed','mhc_stage2_dual','uniform_and_transform')})
            if step + 1 < len(contexts):
                nxt = contexts[step + 1]
                ncid, = [i for i,t in launched.items() if nxt['ts'] <= t < nxt['ts'] + nxt['dur']]
                nstart = min(e['ts'] for e in groups[ncid] if e['cat']=='kernel')
                cycle = [e for e in ops if start <= e['ts'] < nstart and e['args'].get('correlation') not in launched]
                print(' target_to_next_target_non_graph', {k:count(cycle,k) for k in ('Memcpy DtoD','ragged')})
            drafts = sorted((min(e['ts'] for e in g), i) for i,g in groups.items()
                            if i in launched and 100 < len(g) < 250 and min(e['ts'] for e in g) >= end)
            if drafts:
                dstart,dcid=drafts[0]
                pair = [e for e in ops if prev_draft <= e['ts'] < dstart and e['args'].get('correlation') not in launched]
                print(' draft_end_to_next_draft_start_non_graph', {k:count(pair,k) for k in ('Memcpy DtoD','ragged')})
