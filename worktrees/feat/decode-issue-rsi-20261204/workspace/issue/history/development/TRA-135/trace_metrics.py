"""Measure execution and intersection of GPU dispatch intervals in hipprof Chrome traces."""
import argparse
import json
from pathlib import Path

def merged(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:
            out.append((a,b))
    return out

def length(intervals):
    return sum(b-a for a,b in merged(intervals))/1000

def analyze(path):
    events=json.loads(path.read_text())["traceEvents"]
    pids={e["pid"] for e in events if e.get("name")=="process_name" and
          "Compute on Device" in e.get("args",{}).get("name","")}
    gpu=[e for e in events if e["pid"] in pids and e.get("dur",0)>0]
    def spans(*names):
        return sorted((e["ts"],e["ts"]+e["dur"]) for e in gpu if any(n in e["name"] for n in names))
    router=spans("router_splitk"); shared=spans("v30_ck","swiglu_clamp_quant","Cijk")
    combine=spans("combine_send_ipc_fast","combine_recv_ipc_fast")
    dispatch=spans("dispatch_send_ipc_fast","dispatch_recv_ipc_fast")
    layers=len(router)//2
    assert layers and len(gpu)==10*layers and len(shared)==3*layers and len(combine)==len(dispatch)==2*layers
    def shared_overlap(other):
        return length([(max(a,c),min(b,d)) for a,b in shared for c,d in other if max(a,c)<min(b,d)])
    windows=[(shared[i][0],shared[i+2][1]) for i in range(0,len(shared),3)]
    router_queues=sorted({e["tid"] for e in gpu if "router_splitk" in e["name"]})
    shared_queues=sorted({e["tid"] for e in gpu if any(k in e["name"] for k in ("v30_ck","swiglu_clamp_quant","Cijk"))})
    return dict(router_queues=router_queues,shared_queues=shared_queues,layers=layers,kernels=len(gpu),router_ms=length(router),shared_ms=length(shared),
                shared_window_ms=length(windows),dispatch_ms=length(dispatch),combine_ms=length(combine),
                combine_shared_ms=shared_overlap(combine),dispatch_shared_ms=shared_overlap(dispatch),
                ipc_exposed_to_shared_ms=length(dispatch+combine)-shared_overlap(dispatch+combine),gpu_span_ms=(max(e["ts"]+e["dur"] for e in gpu)-min(e["ts"] for e in gpu))/1000)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    for f in p.parse_args().paths:
        print(f, json.dumps(analyze(f)))
