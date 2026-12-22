import gzip,json,sys,collections,bisect
ev=json.load(gzip.open(sys.argv[1]))['traceEvents']
ev=[e for e in ev if 'dur' in e]
for name,cats in collections.Counter(e['name'] for e in ev if e.get('cat') in ['user_annotation','gpu_user_annotation']).most_common(35): print(name,cats)
targets=['persistent128_q16','dequantize_selected_wave','dsv4_mark_bitmap_gfx','Memcpy DtoD']
ks=[e for e in ev if any(s in e['name'] for s in targets)]
cpu=sorted((e for e in ev if e.get('cat')=='cpu_op'),key=lambda e:e['ts']); ts=[e['ts'] for e in cpu]
runtime={e.get('args',{}).get('correlation'):e for e in ev if e.get('cat') in ['cuda_runtime','hip_runtime']}
for e in ev:
 if 'step' in e['name'].lower() and e['dur']>40000:
  sub=[k for k in ks if e['ts']<=k['ts']<e['ts']+e['dur']]
  print('WINDOW',e['name'],e['ts'],e['dur'],[(len(a),round(sum(k['dur'] for k in a)/1000,3)) for s in targets for a in [[k for k in sub if s in k['name']]]])
seen=set()
for e in ks:
 n=e['name'];grid=e['args'].get('grid',[0])[0]
 if (n,grid) in seen or 'Memcpy' in n:continue
 seen.add((n,grid))
 rt=runtime.get(e['args'].get('correlation'))
 if not rt:continue
 j=bisect.bisect_left(ts,rt['ts']);near=cpu[j-8:j+4]
 print('NEAR',n[:72],grid,[(a['name'], a['args'].get('Input Dims'), a['args'].get('Concrete Inputs')) for a in near])
