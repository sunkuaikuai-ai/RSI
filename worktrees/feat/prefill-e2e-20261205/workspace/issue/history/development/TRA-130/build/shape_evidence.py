import gzip, json, sys, collections
ev=json.load(gzip.open(sys.argv[1]))['traceEvents']
start=5877950490740.964
w=next(e for e in ev if e.get('cat')=='gpu_user_annotation' and e['ts']==start)
gpu=sorted([e for e in ev if e.get('cat') in ('kernel','gpu_memcpy') and start<=e['ts']<start+w['dur']],key=lambda e:e['ts'])
for i,e in enumerate(gpu):
 if 'persistent128_q16' in e['name'] or 'dsv4_mark_bitmap_gfx' in e['name']:
  print(i, e['args']['grid'][0], e['name'].split('(')[0], [(a['name'][:95],a['args'].get('grid',a['args'].get('bytes'))) for a in gpu[max(0,i-8):i]])
print('cats',collections.Counter(e.get('cat') for e in ev))
print('cpu shapes example', next(e for e in ev if e['name']=='aten::empty')['args'])
