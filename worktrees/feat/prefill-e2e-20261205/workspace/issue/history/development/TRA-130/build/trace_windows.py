import gzip,json,sys,collections,bisect,statistics
ev=json.load(gzip.open(sys.argv[1]))['traceEvents']
gpu=sorted([e for e in ev if e.get('cat') in ('kernel','gpu_memcpy')],key=lambda e:e['ts'])
rt={e['args'].get('correlation'):e for e in ev if e.get('cat') in ('cuda_runtime','hip_runtime') and 'args' in e}
py=sorted([e for e in ev if e.get('cat')=='python_function' and 'sparse_kv_dequant' in e['name']],key=lambda e:e['ts'])
for w in ev:
 if 'execute_context_' not in w['name'] or 'dur' not in w:continue
 vals=collections.defaultdict(list); dto=collections.Counter()
 for i,e in enumerate(gpu):
  if not w['ts']<=e['ts']<w['ts']+w['dur']:continue
  n=e['name'];grid=e['args'].get('grid',[0])[0]
  if 'persistent128_q16' in n:
   t=next((a['args']['grid'][0] for a in reversed(gpu[max(0,i-15):i]) if 'fill_unwritten_logits' in a['name']),0)
   vals[('mqa',t,grid,n.split('kernel<')[1].split('>')[0])].append(e['dur'])
  elif 'dequantize_selected_wave' in n or 'dsv4_mark_bitmap_gfx' in n or 'dsv4_clear_bitmap' in n:
   vals[(n.split('::')[-1].split('(')[0][:37],grid)].append(e['dur'])
  elif 'Memcpy DtoD' in n:
   r=rt.get(e['args'].get('correlation'))
   if r:
    scope=[a['name'].split(')')[-1] for a in py if a['ts']<=r['ts']<a['ts']+a['dur']]
    dto[tuple(scope),e['args']['bytes']]+=1
 print(w['cat'],w['name'],w['ts'],[(k,len(v),round(sum(v)/1000,3)) for k,v in vals.items()],dto)
