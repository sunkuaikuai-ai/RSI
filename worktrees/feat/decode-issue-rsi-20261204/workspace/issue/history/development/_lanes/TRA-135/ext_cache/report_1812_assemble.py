from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import os
import sys
d=Path(sys.argv[1]).resolve();lane=Path(sys.argv[2]).resolve();cache=lane/"ext_cache"
sys.path.insert(0,str(d))
from compare_product import check,render
from report_standalone import render as standalone
# report_ablation prints its table directly. Capture it separately after validation.
p=d/"product.ZG7W7UMZ";s=d/"long_product.FFhsrdeO"
shapes=(12,18,24,30,48)
def values(world,suffix,m):
    return [check(p/f"{v}_{suffix}.log",v,shapes,world)[m][0] for v in ("base","checkpoint","candidate")]
b1,k1,c1=values(1,'1',48); b,k,c=values(2,'2',48); b2,k2,c2=values(2,'2_repeat',48)
r1=values(1,'1',24);r2=values(2,'2',24);r3=values(2,'2_repeat',24)
f=lambda x:f"{x:.6f}"
summary=f"""# TRA-135 · M=48 双卡回退归因与保留版本

**M=48 双卡回退已在 nmz30 的 40L 离线代理链路中消除。原工单 M=24 累计 2.2–3.2 ms 门禁仍未达到。**

| M=48 正常 vLLM 入口，40L，ms | phase2-base | 18:12 补丁 | 本轮保留版本 | 相对 18:12 净省 | 相对基线净省 |
|---|---:|---:|---:|---:|---:|
| 单卡 | {f(b1)} | {f(k1)} | {f(c1)} | {f(k1-c1)} | {f(b1-c1)} |
| 双卡，首轮 | {f(b)} | {f(k)} | {f(c)} | {f(k-c)} | {f(b-c)} |
| 双卡，反序复测 | {f(b2)} | {f(k2)} | {f(c2)} | {f(k2-c2)} | {f(b2-c2)} |

M=24 单卡基线 {f(r1[0])} ms，候选 {f(r1[2])} ms，净省 **{f(r1[0]-r1[2])} ms**。双卡首轮较基线慢 {f(r2[2]-r2[0])} ms，反序复测净省 {f(r3[0]-r3[2])} ms。新分派只在 M=48 触发。M=24 的轮间差异不能记作本轮源码收益。原八卡模型未运行。

"""
out=io.StringIO()
with redirect_stdout(out):render(p,s)
with redirect_stdout(out):standalone(d/"standalone.cwIGGB8I")
get=lambda name:(cache/name).read_text()
summary+=get('report_1812_method.md')+'\n\n## 正常入口墙钟\n\n'+out.getvalue()
summary+="[逐轮样本与卡状态](product.ZG7W7UMZ/) · [160L 样本](long_product.FFhsrdeO/) · [独占与双流微测](standalone.cwIGGB8I/)\n\n"
summary+=get('report_1812_design.md')+'\n'+get('ablation1812_current.md')+'\n'+get('report_1812_interpret.md')+'\n'+get('report_1812_gates.md')+'\n'+get('report_1812_repro.md')
tmp=d/'.summary_1812.tmp'
tmp.write_text(summary)
os.replace(tmp,d/'SUMMARY.md')
