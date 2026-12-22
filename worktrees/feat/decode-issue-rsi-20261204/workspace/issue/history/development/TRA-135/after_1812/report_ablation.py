from pathlib import Path
from read_cases import case
import json
from summarize_trace import groups
from review_pair_load import cards, idle

d=Path(__file__).resolve().parent
matrix=d/"matrix.GHtETkxF"
print("### M=48 双卡归因\n")
print("每项独立进程捕获，均按原始顺序经过五档 M。除首行外均用新 Router，最后一列为相对 18:12 同轮复测的墙钟净省。\n")
def table(headers,rows):
    print("| "+" | ".join(headers)+" |")
    print("|"+"---|"*len(headers))
    for row in rows:
        print("| "+" | ".join(f"{x:.6f}" if isinstance(x,float) else str(x) for x in row)+" |")
    print()
ck=case(matrix/"checkpoint.log",48)[0]
rows=[]
for g,m,ipc,p in [
 ("vendor / vendor","aux","base",matrix/"baseline.log"),
 ("原生 / 原生","after_router","补丁",matrix/"checkpoint.log"),
 ("原生 / 原生","aux","补丁",matrix/"early.log"),
 ("vendor / vendor","aux","补丁",matrix/"vendor_early.log"),
 ("原生 / vendor","after_router","补丁",d/"mixed.CnluXFhK/native_up.log"),
 ("vendor / 原生","after_router","补丁",d/"mixed.CnluXFhK/native_down.log"),
 ("vendor / vendor","after_router","补丁",matrix/"vendor_late.log"),
 ("vendor / vendor","dispatch","补丁",d/"dispatch.KT98oVvZ/vendor.log"),
 ("原生 / 原生","after_router","base",matrix/"oldipc_late.log")]:
    val=case(p,48)[0]
    rows.append([g,m,ipc,val,ck-val])
table(["GateUp / Down","时序","DeepEP","40L ms","相对 18:12 净省 ms"],rows)
print("hipprof 在两个 rank 分别记录本设备上的 400 个 GPU kernel。下表拆分的是同一张图的时间交集，每列仅使用本 rank 的时钟。\n")
rows=[]
for flavor in ("base","checkpoint","candidate"):
    usable=[p for p in d.glob(f"product_trace_{flavor}.*") if (p/"evidence.rc").exists()]
    folder=max(usable,key=lambda p:(idle(cards((p/"release").read_text())), p.stat().st_mtime))
    assert (folder/"evidence.rc").read_text().strip()=="0"
    for rank in (0,1):
        path=folder/f"rank{rank}.metrics"
        tx=path.read_text()
        t=json.loads(tx[tx.index("{"):])
        comp=groups(folder/f"rank{rank}.json.gz")
        rows.append([flavor,rank,t["router_ms"],t["shared_window_ms"],comp["dispatch_send"]["kernel_ms"],comp["dispatch_send"]["overlap_up"],t["dispatch_ms"],t["combine_ms"],t["combine_shared_ms"],t["gpu_span_ms"]])
table(["版本","rank","Router","Shared 总窗","dispatch_send","send ∩ GateUp","两段 dispatch","两段 combine","combine ∩ Shared","GPU 跨度"],rows)
