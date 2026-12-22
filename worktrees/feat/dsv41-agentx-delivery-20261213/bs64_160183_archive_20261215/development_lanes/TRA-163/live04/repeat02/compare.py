import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "TRA-155"))
from report import read, pct, attach
root=Path(__file__).resolve().parents[5] / "verification"
plan={row["ident"]:row for row in read(Path(__file__).resolve().parents[2] / "live02/plan/plan.jsonl")}
data={}
for label in ['formal','live02','live03','live04','live04_r2']:
    run=root/('tra163_w11_'+label)
    def positions():
        if label=='formal':
            return {key:(row['start_rel_ns']/1e9,row['end_rel_ns']/1e9) for key,row in plan.items()}
        anchor=int((run/"anchor_ns").read_text())
        return {row['ident']:((row['start_ns']-anchor)/1e9,(row['end_ns']-anchor)/1e9) for row in read(run/'responses.jsonl') if row['ident'] in plan}
    if label!='formal' and not (run/'exit').exists():continue
    intervals=positions()
    assert len(intervals)==314
    groups=[]
    for chain in range(21):
        groups.append(sorted([key for key,row in plan.items() if row['chain']==chain and row['phase']!='warmup'],key=lambda key:plan[key]['turn_index']))
    gap=[(intervals[after][0]-intervals[before][1])*1000 for group in groups for before,after in zip(group,group[1:])]
    assert len(gap)==272 and min(gap)>=0
    stats=dict(median_ms=pct(gap,.5),p90_ms=pct(gap),max_ms=round(max(gap),3),total_ms=round(sum(gap),2))
    for sec in [-120,0]:
        overlap=lambda begin,end:max(0,min(end,sec+120)-max(begin,sec))
        busy=sum(overlap(begin,end) for begin,end in intervals.values())
        idle=sum(overlap(intervals[before][1],intervals[after][0]) for group in groups for before,after in zip(group,group[1:]))
        stats[str(sec)]=dict(inflight_mean=round(busy/120,3),client_waiting_mean=round(idle/120,3))
    if label == 'formal':
        items = [dict(ident=key, ttft=row["ttft_s"], queue=row["p_queue_s"], work=row["p_miss"]) for key,row in plan.items()]
    else:
        items = read(run/'responses.jsonl')
        attach(items,run/'prefill_verified.log')
        items = [row for row in items if row['ident'] in plan]
    assert len(items)==314 and all("queue" in row for row in items)
    original = [row for row in items if plan[row["ident"]]["target"]]
    slow = [row for row in original if row["ttft"] > 20]
    original_slow = [row for row in original if plan[row["ident"]]["ttft_s"] > 20]
    assert len(original)==125 and len(original_slow)==18
    stats['fixed'] = dict(over20=len(slow), over20_queue=sum(row["queue"] > 20 for row in slow),
                          ttft90=pct(row["ttft"] for row in original),
                          slow_overlap=sum(row["ttft"] > 20 for row in original_slow),
                          slow_with_queue90s=sum(row["queue"] >= 90 for row in slow),
                          original_slow_miss=sum(row["work"] for row in original_slow),
                          original_slow_queue_median=pct((row["queue"] for row in original_slow), .5),
                          original_slow_ttft_median=pct((row["ttft"] for row in original_slow), .5))
    stats['all_293'] = dict(ttft90=pct(row["ttft"] for row in items if plan[row['ident']]['phase']!='warmup'),
                            over20=sum(row['ttft']>20 for row in items if plan[row['ident']]['phase']!='warmup'),
                            miss=sum(row["work"] for row in items if plan[row['ident']]['phase']!='warmup'))
    data[label]=stats
print(json.dumps(data,indent=2))
