import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import median
import sys
lane=Path.cwd()
d=(lane/'../../TRA-135').resolve()
sys.path.insert(0,str(d))
from collect_results import render,scan,digest,timeline,pair

shapes=[12,18,24,30,48]
def nums(file,ncols):
    return [list(map(int,l.split()[:ncols])) for l in (d/file).read_text().splitlines() if l.strip() and l.split()[0].isdigit()]
for n in ['ticket_l1','vector_ticket_l1','final_lds_l1']:
    rows=nums(n+'.log',4)
    assert len(rows)==25 and all(a==b==0 for _,_,a,b in rows),n
assert sum('gate/down ULP 0 0 INT8/scale exact' in l for l in (d/'shape48_l1.log').read_text().splitlines())==25
assert (d/'l1_router.log').read_text().count('FP32 exact, replay_alloc=0')==15
assert (d/'overlap_entry.log').read_text().count('PASS exact, replay_alloc=0')==5
assert (d/'routes_accepted_1.log').read_text().count('INT8 FP32 BF16 exact')==10
assert (d/(pair('routes_accepted_2')+'.log')).read_text().count('INT8 FP32 BF16 exact')==20
assert 'PASS zero additional FAIL' in (d/'l0_compare.log').read_text()
assert (d/'apply_check.log').read_text().count('git apply --check PASS')==3
assert '37 passed, 34 skipped' in (d/'units_adapter.log').read_text()
assert '122 passed, 380 skipped' in (d/'units_v5.log').read_text()
table=io.StringIO()
with contextlib.redirect_stdout(table):render()
base=scan('scrub_base_chain')[24]['ms']; final=scan('scrub_accepted_chain')[24]['ms']
t0=timeline('delivery_base');t1=timeline('delivery_accepted')
stats={}
for n in ('base','accepted'):
    runs=[timeline('delivery_'+n)]+[timeline('trace_'+n+rep) for rep in ('2','3')]
    stats[n]={k:median([r[k] for r in runs]) for k in ('router_ms','shared_window_ms','combine_shared_ms','gpu_span_ms','ipc_exposed_to_shared_ms')}
ref,cand=stats['base'],stats['accepted']
shared_delta=cand['shared_window_ms']-ref['shared_window_ms']
r=scan('ticket_ab')[24]['ms']['shared_solo'];r9=scan('vector_ticket_ab')[24]['ms']['shared_solo']
b=scan('wave_base_ab')[24]['ms']['shared_solo']
guard='通过' if shared_delta<=0 else '未通过'
target='达到' if cand['router_ms']<=.5 else '未达到'
head=f"""# TRA-135 Phase-2 离线验收

**累计性能门禁未通过。** nmz30 HCU[1]，M=24，显式 Cold-L2 的 40 层 LL 代理链路从 **{base:.6f} ms** 降至 **{final:.6f} ms**，净省 **{base-final:.6f} ms**。基线和候选的五档结果均逐位一致。原 Wave 4、dp0 step_0 的 10.06 ms 来自工单；本次硬件与代理负载不能给出该八卡链路的耗时。

| Track | 改动和结果 | 验收判断 |
|---|---|---|
| A · Router / aux | `after_router` 在 CT 获得路由结果后启动共享专家，并按已有事件合流。Router reduce 对 M≤48 使用 256 元素 block，累加顺序相同。三次硬件时间线中位数为 {ref['router_ms']:.6f} → {cand['router_ms']:.6f} ms，共享分支总窗 {ref['shared_window_ms']:.6f} → {cand['shared_window_ms']:.6f} ms | Router {target} 0.50 ms 上沿；共享窗不劣化门禁{guard} |
| B · SharedExpert | 单 launch 融合通过 L1，GateUp + 激活 + 量化原先的两个核合为一个；40 层含 Down 从 120 个核降至 80 个核。M=24 计数方案 {r:.6f} ms，分组向量方案 {r9:.6f} ms，原路径 {b:.6f} ms。交付 M=48 双缓冲尾波调优 | 融合性能未达 0.8–1.4 ms 节省，保持实验实现 |
| C · DeepEP / Combine | 多 rank 去掉每个专家一次冗余的完成计数原子操作；单 rank split 路径用本地 slot 计数，利用 send/hook 的流顺序。三次 M=24 时间线 Combine 与共享计算交集中位数 {ref['combine_shared_ms']:.6f} → {cand['combine_shared_ms']:.6f} ms | 观察到真重叠；8-rank 信号合并的可合入收益尚未验证 |

### 测量口径

- BW1100/gfx938，64 CU，8 MiB L2。Router 为 BF16 [M,5120] × [384,5120]，SharedExpert 使用 INT8 [4608,5120] GateUp、clamp=10 的 SwiGLU/逐 token 量化和 INT8 [5120,2304] Down。LL 为 384 experts、top-6、capacity 64、INT8 dispatch / BF16 combine。
- 双流在显式创建的非默认 HIP stream 捕获。五档 M 使用独立 inputs 与可复现种子，计时事件位于起始流并等待两支完成。代理图真实执行 Router、共享专家和 LL，uniform routing 预生成，routed FFN 用合成专家输出替代；没有整模型 TPOT 或原始八卡 step 数据。多 graph 共存的 `final_compare_a.log` 曾发生同一进程内队列分配导致的墙钟回退，正式 A/B 每种模式单独起进程。
- 三次 hipprof 完整图的记录均保留。以首次记录作为下表单次明细。另两轮见 `trace_{{base,accepted}}{{2,3}}_timeline.log`。重复测量的 GPU 首尾跨度中位数 {ref['gpu_span_ms']:.6f} → {cand['gpu_span_ms']:.6f} ms。性能表使用无 profiler 计时；两类测量分开列示。

"""
extra=f"""
## 取舍与历史参考

- 共享专家在 M=24、40 层中轮转的两组 INT8 权重共 1,415,577,600 字节。去掉 [24,4608] BF16 写回和再读可少传 17,694,720 字节。单 launch 已通过实测，行最大值的跨 CTA 同步、临时读写与最后量化仍有开销。逐行计数方案保留 [M,2304] BF16 激活；LDS 方案只跨 CTA 交换局部最大值。实测核名及数量见 `shared_launch_counts.log`，所有融合原型均未进入默认调用路径。
- M=48 的两个投影按 48 行、80 列、双缓冲 A 计算。128 组 scale 的对照中，先乘两个 scale 后乘累加值与 vendor BF16 有 0 处差异；另两种乘法顺序分别有 171 和 172 处差异。保留 bias-free 精确形状限定。证据见 `epilogue_sweep.log`、`tune_double.log` 和 `shape48_l1.log`。
- 限制辅助流 CU 的一组候选在 M=24 可缩短单独发射的 Router 事件窗，但逐层合流墙钟或共享专家存在回退，详见 `mask_nb*.log`、`router_tune.log`。单独延后到 Combine 再启动共享专家的方案在多档 M 也出现回退，保留 `experiments/combine_timing.patch`。
- TRA-108-v4 的 `buffer.py` 与本基线内容相同。`deep_ep.cu` 引入独立 cached workspace 与本地 rank-signal 开关，`internode_ll.cu` 扩展清理路径，`internode_ll_ipc_fast.cuh` 的末 CTA / grid barrier 发布和接收协议必须配套。上游参考中 rank-signal 判定依赖本 rank 的 stats 参数；混合开关或不对称 stats 未从该实现获得互操作证明。`probe_barrier.cu` 的局部屏障实验不能证明远端 payload 可见性。只读核对见 `reference_audit.log`。
- 在两卡上，`experiments/group_v4.patch` 的整组发布对齐通过，但 M=24 约 3.026 ms，基线约 1.821 ms。独立接收侧按 rank 合并计数的 `experiments/recv_group.patch` 在 40 组缓冲的两卡 M=24 最慢 rank 为 1.7987 ms，同轮保留方案 1.7488 ms；每 token 合并六个 flag 等待的 `experiments/token_v6.patch` 也慢于保留方案。八卡不据此推算。详见 `final_pair_group.log`、`cold_recv_group_2_try1.log` 和 `cold_token_v*_2_attempt1.log`。
"""
summary=head+table.getvalue()+extra+'\n'+(lane/'ext_cache/report_tail.md').read_text()
(d/'SUMMARY.md').write_text(summary)
