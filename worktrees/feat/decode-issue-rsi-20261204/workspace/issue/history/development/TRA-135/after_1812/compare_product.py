"""Recompute the matched 40L and 160L public-entry comparisons from successful processes."""
import json
from pathlib import Path
import re
from statistics import median
import sys

def check(path,flavor,shapes,world,layers=40):
    assert path.with_suffix(".rc").read_text().strip()=="0",path
    s=path.read_text()
    assert "product providers" in s and "chain driver" in s
    assert f"chain_1812_warm_{'scoped' if flavor=='candidate' else 'plain'}.py" in s
    provider={"candidate":"bridge_1812/adapter-das","checkpoint":"TRA-135/adapter-das","base":"ext_cache/l0-base.JztsryJi"}[flavor]
    paths=[provider]
    if flavor=="checkpoint":
        paths.append("checkpoint_1812/adapter-das")
    assert any(prefix+"/hcu_adapter/bridges/vllm_scaled_mm.py" in s for prefix in paths)
    decoder=json.JSONDecoder()
    rows=[decoder.raw_decode(s[m.start():])[0] for m in re.finditer(r'\{"m":',s)]
    assert len(rows)==len(shapes)*world,path
    data={}
    for m in shapes:
        rs=sorted([r for r in rows if r["m"]==m],key=lambda r:r["rank"])
        assert [r["rank"] for r in rs]==list(range(world)),path
        for r in rs:
            assert r["layers"]==layers and r["world"]==world and r["evict_mib"]==96
            assert r["mode"]==("aux" if flavor=="base" else "after_router")
            assert len(r["samples"])==15 and r["ms"]==median(r["samples"]) and r["replay_alloc"]==0
        if world==2:
            h=sorted(re.findall(rf'outputs_sha256_rank ([01]) {m} \w+ ([0-9a-f]{{64}})',s))
        else:
            h=re.findall(rf'outputs_sha256 {m} \w+ ([0-9a-f]{{64}})',s)
        assert len(h)==world
        data[m]=(median(map(max,zip(*(r["samples"] for r in rs)))),h)
    return data

def render(folder, long_folder=None):
    all_m=(12,18,24,30,48)
    for world,suffix,layers,shapes,variants in (
        (1,"1",40,all_m,("base","checkpoint","candidate")),
        (2,"2",40,all_m,("base","checkpoint","candidate")),
        (2,"2_repeat",40,all_m,("base","checkpoint","candidate")),
        (1,"160",160,(24,48),("base","candidate"))):
        root=long_folder if layers==160 and long_folder is not None else folder
        sets={v:check(root/f"{v}_{suffix}.log",v,shapes,world,layers) for v in variants}
        run_label = "，首轮" if suffix == "2" else "，反序复测" if suffix == "2_repeat" else ""
        print(f"**{world} 卡，{layers} 层{run_label}**\n")
        print("| M | "+" | ".join(variants)+" | 相对基线净省 |"+(" 相对 18:12 净省 |" if "checkpoint" in sets else ""))
        print("|"+"---|"*(len(variants)+2+int("checkpoint" in sets)))
        for m in shapes:
            assert all(sets[v][m][1]==sets["base"][m][1] for v in variants), (world,suffix,m)
            vs=[sets[v][m][0] for v in variants]
            print("| "+str(m)+" | "+" | ".join(f"{t:.6f}" for t in vs+[vs[0]-vs[-1]]+([vs[1]-vs[-1]] if "checkpoint" in sets else []))+" |")
        print()
if __name__=="__main__":
    render(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
