import json,sys,gzip,pathlib,collections,statistics,math,re
from statistics import median
root=pathlib.Path(sys.argv[1]); files=sorted(root.glob("*.summary.json"))
docs=[json.loads(path.read_text()) for path in files]
streams=[[json.loads(line)for line in gzip.open(str(path).replace('.summary.json','.kernels.jsonl.gz'),'rt')] for path in files]
indices=[idx for idx,row in enumerate(docs[0]["steps"]) if row['complete'] ]
def union(values):
 prev=total=0
 for low,high in sorted(values):
  if high>prev:
   total+=high-max(prev,low);prev=high
 return total
def family(name):
 label=name.lower()
 if 'mega_moe_w4a8' in label:return 'moe'
 if 'nccl' in label or 'rccl' in label or 'alltoall' in label:return 'comm'
 if 'fuseddeepseekv4qnormropekv' in label or '_packed_forward_kernel' in label:return 'qrope'
 if 'mega_mhc' in label or '_hc_head' in label or 'mhc' in label:return 'mhc'
 if 'mls512' in label or 'flash_fwd_mla' in label:return 'mla'
 if 'mqa' in label or 'topk' in label:return 'index'
 if 'cijk' in label or 'gemm' in label or 'matmul' in label:return 'gemm'
 if 'quantize_and_gather' in label or 'gather_k_one_pass' in label or 'gather_compressed' in label:return 'gather'
 if 'memcpy' in label or 'memset' in label:return 'mem'
 return 'other'
def step(rank,idx):return docs[rank]['steps'][idx]
def med(series):return round(median(series),2)
def per(rank,idx):
 items=streams[rank][idx];cpu=step(rank,idx)
 seen=collections.defaultdict(list);tot=0
 for start,end,name,stream in items:
  seen[family(name)].append((start,end));tot+=end-start
 info={name:union(parts) for name,parts in seen.items()}
 info['gap']=cpu['gap_ms'];info['cycle']=cpu['cycle_ms'];info['cpu']=cpu['cpu_ms'];info['overlap']=tot+cpu['gap_ms']-cpu['cycle_ms']
 return info
rows=[]
for idx in indices:
 for rank in range(8):
  values=per(rank,idx)
  calls=streams[rank][idx]
  values['attention_index']=values.get('index',0)
  values.update(index=idx,rank=rank,qcalls=sum(family(event[2])=='qrope' for event in calls),
      packed_calls=sum(family(event[2])=='qrope' and "BFloat16, 64, false, false>" in event[2] for event in calls))
  rows.append(values)
assert len(files)==8 and len(rows)==8*len(indices) and len(indices)>0
def csv(row):
 return ','.join(str(round(value,5)) if isinstance(value,float) else str(value)for value in row)
columns="index rank cycle gap overlap cpu moe comm qrope qcalls packed_calls gemm mla mhc gather indexer mem other".split()
for row in rows:
 row['indexer']=row.pop('attention_index',0)
print(csv(columns))
for row in rows:
 print(csv([row.get(name,0) for name in columns]))
