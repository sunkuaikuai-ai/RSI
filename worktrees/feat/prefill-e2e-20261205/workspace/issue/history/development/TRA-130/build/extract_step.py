"""Extract one GPU annotation, excluding overlapping duplicate annotations."""
import collections
import gzip
import json
import statistics
import sys
trace=json.load(gzip.open(sys.argv[1]))['traceEvents']
window=next(e for e in trace if e.get('cat')=='gpu_user_annotation' and e['ts']==5877950490740.964 and e['name']=='execute_context_6(32768)_generation_0(0)')
start=window['ts']
gpu=sorted((e for e in trace if e.get('cat') in ('kernel','gpu_memcpy') and start<=e['ts']<start+window['dur']), key=lambda e:e['ts'])
runtime={e['args'].get('correlation'):e for e in trace if e.get('cat')=='cuda_runtime'}
scopes=[e for e in trace if e.get('cat')=='python_function' and e['name'].endswith(': try_sparse_dequant_compressed')]
rows=collections.defaultdict(list)
sparse=collections.defaultdict(list)
copies=collections.defaultdict(list)
for i,e in enumerate(gpu):
    name=e['name']
    grid=e['args'].get('grid',[0])[0]
    if name=='_gather_paged_fp4_prefill_kernel': gather=grid
    if 'fill_unwritten_logits_kernel' in name: t=grid
    if 'persistent128_q16' in name:
        tail=name.split('kernel<')[1].split('>')[0]
        length=gather*16
        # Aligned tail fixes L exactly. A nonaligned gather fixes a 16-row interval.
        width=next((v['args']['grid'][1]*4096 for v in gpu[i+1:i+8] if v['name']=='_topk_native_scores'),0)
        rows[t,length,tail,grid,width].append(e['dur'])
    if name=='_build_full_ids_kernel': ids_tiles=grid
    if 'dsv4_mark_bitmap_gfx936' in name: mark_grid=grid
    if ('dsv4_mark_bitmap_gfx936' in name or 'dequantize_selected_wave' in name):
        key='bitmap' if 'mark_bitmap' in name else 'dequant'
        sparse[mark_grid,ids_tiles*256,key].append(e['dur'])
    if 'Memcpy DtoD' in name:
        event=runtime[e['args']['correlation']]
        if any(p['ts']<=event['ts']<p['ts']+p['dur'] for p in scopes):
            copies[e['args']['bytes']].append(e['dur'])
def stats(samples):
    return dict(count=len(samples),sum_ms=sum(samples)/1000,median_ms=statistics.median(samples)/1000)
print(json.dumps(dict(start=start,mqa=[dict(t=t,k_upper=k,tail=tail,grid=g,width_upper=w,**stats(v)) for (t,k,tail,g,w),v in rows.items()],sparse=[dict(q_grid=q,n_upper=n,kernel=name,**stats(v)) for (q,n,name),v in sparse.items()],padding_copies=[dict(bytes_each=b,**stats(v)) for b,v in copies.items()]),indent=2))
