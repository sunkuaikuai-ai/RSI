import gzip,json,glob,collections
from pathlib import Path
p=next((Path(__file__).resolve().parents[5]/'ifb/p/test_prof_p/20261208_205917_WVzNWl/torch_profiler').glob('*rank0*'))
events=json.load(gzip.open(p))['traceEvents']
cpu={x['args']['External id']:x for x in events if x.get('cat')=='cpu_op' and 'External id' in x.get('args',{})}
pcp=[x for x in events if x.get('cat')=='python_function' and 'pcp_fork.py' in x['name'] and '_fused_qnorm_rope_kv_insert' in x['name']]
for step in sorted((x for x in events if x.get('cat')=='user_annotation' and x['name'].startswith('execute_context_')),key=lambda x:x['ts']):
 rows=collections.defaultdict(list)
 for e in events:
  if e.get('cat')!='kernel':continue
  n=e['name']
  if 'inv_rope_kernel' not in n and 'fusedDeepseekV4QNormRopeKVRopeQuantInsert' not in n:continue
  c=cpu[e['args']['External id']]
  if not step['ts']<=c['ts']<step['ts']+step['dur']:continue
  route=any(a['tid']==c['tid'] and a['ts']<=c['ts']<a['ts']+a['dur'] for a in pcp)
  rows[(c['name'],n.split('<',1)[1].split('>')[0],route,e['args']['grid'][0])].append(e['dur'])
 print(step['name'],step['ts'])
 for key,ds in sorted(rows.items()):print(key,len(ds),round(sum(ds)/1000,5))
