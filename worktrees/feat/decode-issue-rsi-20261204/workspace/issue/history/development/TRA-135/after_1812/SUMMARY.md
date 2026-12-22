# TRA-135 · M=48 双卡回退归因与保留版本

**M=48 双卡回退已在 nmz30 的 40L 离线代理链路中消除。原工单 M=24 累计 2.2–3.2 ms 门禁仍未达到。**

| M=48 正常 vLLM 入口，40L，ms | phase2-base | 18:12 补丁 | 本轮保留版本 | 相对 18:12 净省 | 相对基线净省 |
|---|---:|---:|---:|---:|---:|
| 单卡 | 4.754397 | 4.548482 | 3.928484 | 0.619998 | 0.825913 |
| 双卡，首轮 | 5.252160 | 5.709754 | 5.101113 | 0.608641 | 0.151047 |
| 双卡，反序复测 | 5.218092 | 5.248794 | 4.782075 | 0.466719 | 0.436017 |

M=24 单卡基线 3.545437 ms，候选 3.091524 ms，净省 **0.453913 ms**。双卡首轮较基线慢 0.613274 ms，反序复测净省 0.343854 ms。新分派只在 M=48 触发。M=24 的轮间差异不能记作本轮源码收益。原八卡模型未运行。

## 测量与归因

使用 nmz30 的 HCU[1]，跨 rank IPC 对照才临时使用 HCU[1,2]。每次双卡启动前，runner 锁内检查两张卡的显存占用和利用率。18:54 一次前检见 HCU[2] 显存 78%，该次没有发起容器计算；日志保留在 [前检记录](matrix.GHtETkxF/preflight.7dSMsPXb/)。每次成功批次的 `.rc`、每轮样本和双卡释放状态独立归档。18:12 的 [FINAL_REPORT 副本](FINAL_REPORT_at_1812.md)、[SHA-256 清单](checkpoint.sha256) 和[上轮总结](../SUMMARY.md)保留。

正式测试使用容器已安装的 vLLM `triton_scaled_mm` 入口，并检查实际绑定了 adapter custom op。三种版本依次为六个 Phase-1 PR 的 `phase2-base`（`aux`）、18:12 的三个补丁（`after_router`）和本轮候选（`after_router`）。输入、权重生成、40 组轮转权重、Top-6、384 个专家、hidden=5120、capacity=64、真实 LL send/recv、逐层 join 与原代理相同，routed FFN 输出仍为合成值。各版本先用将要捕获的调度做一次 eager 预热，再在非默认流捕获 HIP Graph。每轮在计时流上先读改写 96 MiB，随后记录 event，缓存清理耗时在窗口之外。40L 和 160L 均预热 5 次、正式测 15 次。双卡先取同一轮两个 rank 的较大耗时，再取 15 轮中位数。第二轮双卡的版本顺序反转。每个 rank 单独比对所有层输出的 SHA-256。


## 正常入口墙钟

**1 卡，40 层**

| M | base | checkpoint | candidate | 相对基线净省 | 相对 18:12 净省 |
|---|---|---|---|---|---|
| 12 | 3.050557 | 2.702241 | 2.714404 | 0.336153 | -0.012163 |
| 18 | 3.368958 | 3.009121 | 2.977284 | 0.391674 | 0.031837 |
| 24 | 3.545437 | 3.115841 | 3.091524 | 0.453913 | 0.024317 |
| 30 | 3.647037 | 3.212161 | 3.193924 | 0.453113 | 0.018237 |
| 48 | 4.754397 | 4.548482 | 3.928484 | 0.825913 | 0.619998 |

**2 卡，40 层，首轮**

| M | base | checkpoint | candidate | 相对基线净省 | 相对 18:12 净省 |
|---|---|---|---|---|---|
| 12 | 3.160000 | 4.238075 | 3.746555 | -0.586555 | 0.491520 |
| 18 | 3.564799 | 4.173116 | 3.817915 | -0.253116 | 0.355201 |
| 24 | 3.791520 | 3.906716 | 4.404794 | -0.613274 | -0.498078 |
| 30 | 3.970720 | 4.459355 | 4.714714 | -0.743994 | -0.255359 |
| 48 | 5.252160 | 5.709754 | 5.101113 | 0.151047 | 0.608641 |

**2 卡，40 层，反序复测**

| M | base | checkpoint | candidate | 相对基线净省 | 相对 18:12 净省 |
|---|---|---|---|---|---|
| 12 | 3.152968 | 2.987357 | 2.987997 | 0.164971 | -0.000640 |
| 18 | 3.546250 | 3.189436 | 3.241917 | 0.304333 | -0.052481 |
| 24 | 3.765290 | 3.391676 | 3.421436 | 0.343854 | -0.029760 |
| 30 | 3.944809 | 3.568156 | 3.615675 | 0.329134 | -0.047519 |
| 48 | 5.218092 | 5.248794 | 4.782075 | 0.436017 | 0.466719 |

**1 卡，160 层**

| M | base | candidate | 相对基线净省 |
|---|---|---|---|
| 24 | 14.122432 | 12.403515 | 1.718917 |
| 48 | 18.949484 | 15.735193 | 3.214291 |

### 独立 SharedExpert 与双流微测，单卡 40L，ms

| M | Shared 基线 | Shared 18:12 | Shared 本轮 | 双流基线 | 双流 18:12 | 双流本轮 |
|---|---|---|---|---|---|---|
| 12 | 1.463038 | 1.463519 | 1.463515 | 2.244638 | 2.251838 | 2.242552 |
| 18 | 1.655198 | 1.654559 | 1.656154 | 2.266878 | 2.255039 | 2.277432 |
| 24 | 1.684318 | 1.686719 | 1.685914 | 2.302077 | 2.300959 | 2.311990 |
| 30 | 1.728798 | 1.726879 | 1.726873 | 2.358077 | 2.350878 | 2.361112 |
| 48 | 2.236157 | 2.138879 | 2.141272 | 2.937276 | 2.811198 | 2.795510 |

[逐轮样本与卡状态](product.ZG7W7UMZ/) · [160L 样本](long_product.FFhsrdeO/) · [独占与双流微测](standalone.cwIGGB8I/)

## 保留的源码改动

- 18:12 的 `v30_ck_2buf` 48×80 tile 在独占运行时有用。保留这项调优，只在 CT 的 `after_router` 共享分支处理 M=48 时，用 `ContextVar` 标记本次调用。现有的 scaled-mm bridge 在无 bias、GateUp 权重为 (4608,5120) 或 Down 权重为 (5120,2304) 时优先使用厂商 GEMM。计算完成或抛出异常都会恢复前一上下文；自定义 op 仍使用原有 PIECEWISE 分组与 plan 管理。
- 已加载的 bridge 提供可选能力，旧版 adapter 继续使用原有分派。若厂商 plan 冷启动或资源不足返回未命中，新 bridge 在该形状回退到原生 tile。模拟 plan 未命中的正式 CT 测试逐次验证了先尝试 vendor 再回退 native 的顺序。全新进程故意仅预热 `aux` 后直接捕获 `after_router`，也能正确退出并回放；要得到上表的命中性能，应按部署方式预热实际捕获的分支。[正常与未命中对照](product_contract.6lDmrUTV/check.log) · [冷缓存采集](cold_plan.0ILxAiro/candidate.log)
- 相对 18:12，新增源码改动只有 `adapter-das/hcu_adapter/bridges/vllm_scaled_mm.py` 和 `vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py`。原有 router reduce、M=48 原生 kernel 以及 DeepEP 完成计数优化继续保留。lightop 源码无改动。

### M=48 双卡归因

每项独立进程捕获，均按原始顺序经过五档 M。除首行外均用新 Router，最后一列为相对 18:12 同轮复测的墙钟净省。

| GateUp / Down | 时序 | DeepEP | 40L ms | 相对 18:12 净省 ms |
|---|---|---|---|---|
| vendor / vendor | aux | base | 5.278075 | 0.112800 |
| 原生 / 原生 | after_router | 补丁 | 5.390875 | 0.000000 |
| 原生 / 原生 | aux | 补丁 | 5.518876 | -0.128001 |
| vendor / vendor | aux | 补丁 | 5.273572 | 0.117303 |
| 原生 / vendor | after_router | 补丁 | 5.379035 | 0.011840 |
| vendor / 原生 | after_router | 补丁 | 4.981283 | 0.409592 |
| vendor / vendor | after_router | 补丁 | 4.803359 | 0.587516 |
| vendor / vendor | dispatch | 补丁 | 4.619997 | 0.770878 |
| 原生 / 原生 | after_router | base | 5.485461 | -0.094586 |

hipprof 在两个 rank 分别记录本设备上的 400 个 GPU kernel。下表拆分的是同一张图的时间交集，每列仅使用本 rank 的时钟。

| 版本 | rank | Router | Shared 总窗 | dispatch_send | send ∩ GateUp | 两段 dispatch | 两段 combine | combine ∩ Shared | GPU 跨度 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 1.365458 | 2.969800 | 0.889451 | 0.000000 | 2.835236 | 1.475219 | 0.000000 | 6.398323 |
| base | 1 | 1.319216 | 2.948837 | 0.846572 | 0.000000 | 1.718905 | 1.528337 | 0.000000 | 5.260548 |
| checkpoint | 0 | 0.583200 | 2.560638 | 1.613279 | 0.929120 | 2.762238 | 1.420960 | 0.000000 | 5.484478 |
| checkpoint | 1 | 0.573280 | 2.574559 | 1.628159 | 0.955040 | 2.717759 | 1.394559 | 0.000000 | 5.393438 |
| candidate | 0 | 0.574240 | 2.837920 | 1.269280 | 1.146880 | 1.764160 | 1.841760 | 0.808960 | 4.887840 |
| candidate | 1 | 0.569920 | 2.691040 | 1.262560 | 1.142720 | 1.802240 | 1.871360 | 0.666560 | 4.933280 |


**回退主要发生在原生 GateUp 与 dispatch_send 并发时。** 在资源空闲的首组独立进程中，M=48 的两张图将上轮回退复现为 **5.278075 → 5.390875 ms**。固定新 Router、DeepEP 和 after_router，只替换 GateUp 便净省 0.409592 ms，只替换 Down 净省 0.011840 ms，两者替换净省 0.587516 ms。单独改变 Shared 启动位置不能消除回退。保留原生投影、换回旧 DeepEP 还会从 5.390875 增至 5.485461 ms。[固定因素对照](matrix.GHtETkxF/) · [两次投影拆分](mixed.CnluXFhK/) · [数值核对](ablation_numerics.log)

首组低层 trace 的 rank 0 上，基线 dispatch_send 为 0.886 ms，与 GateUp 的交集为 0；18:12 版本为 1.626 ms，其中 0.960 ms 与 GateUp 相交。正常入口保留版本将两段 dispatch 降至 1.764160 ms，并恢复了 0.808960 ms 的 Combine/Shared 真重叠。厂商 GateUp 本身仍与 dispatch_send 同时运行，收益来自这一对内核更适合并发。现有 trace 未拆出 CU、HBM 及等待对端的各自贡献。[首组基线](trace_base_base_base_aux.7oQqiKKA/) · [首组 18:12](trace_new_new_new_after_router.QItqCAwU/) · [保留版本两卡 trace](product_trace_candidate.rrBhzyfM/)

双卡首轮候选在 M=48 的逐轮慢 rank 样本为 4.795–8.466 ms；M=24 也出现了 3.428–10.298 ms 的大幅波动。基线与 18:12 的两份正式 hipprof 在进程退出后记录到 HCU[2] 显存 33%；其跨度仅用于参考。首组低层 trace 以及保留版本正式 trace 在启动与释放时均为空闲。正式计时保留全部样本，收益以两轮墙钟分别报告，不把重叠区间、核时间或 160L 收益加到 40L 上。[基线正式 trace](product_trace_base.zJBVcYSj/) · [18:12 正式 trace](product_trace_checkpoint.jRxR6sCZ/) · [反序复测期间的卡状态](product.ZG7W7UMZ/device_samples.log)

M=48 改成 dispatch 时序并对两次投影用 vendor，在两卡消融中为 4.619997 ms，比 after_router 的 4.803359 ms 更快；单卡为 3.999517 ms，比 after_router 的 3.970877 ms 更慢。本轮保留原有 after_router 调度语义及同时改善两种拓扑的投影策略。独占 M=48 SharedExpert 为基线 2.236157、18:12 版本 2.138879、本轮 2.141272 ms。

## 数值门禁与未保留的实验

- 正常入口逐层对照覆盖 M=12、18、24、30、48，各 5 组变化输入。GateUp / Down 对 phase2-base 的 BF16 最大误差均为 0 ULP；INT8、FP32 scale 逐位一致。Router 的 15 组 FP32 对拍相同；单 rank DeepEP 的普通路由、热点及负槽对照通过。正式 40L/160L 输出均核验各层 SHA-256，PyTorch replay 分配计数增量为 0。[L1 原始记录](l1_product.bZcPSo1R/) · [入口及异常恢复](product_contract.6lDmrUTV/check.log)
- 新源码上的既有 adapter 测试为 37 passed / 34 skipped；Router、LightOp、vLLM overlap 合计 122 passed / 380 skipped；DeepEP 既有 parity、布局切换和变化输入 replay 通过。历史 TRA-121 实验入口的导入错误仍见上轮报告。adapter 严格 L0 基线和保留版本均退出 1，唯一 FAIL 为既有的 `int8_hip_gemm.py` 命名项，新增 0。[原始单测](units_product.nk4AS6dP/) · [基线 L0](l0_base.log) · [本轮 L0](l0_product.log)
- 单卡 M=24 的正式 hipprof 中，Router 为 1.064159 → 0.545600 ms，Shared 逐层总窗为 2.212158 → 2.336958 ms，Combine 与 Shared 的真实交集从 0.002720 增至 0.940639 ms。严格的 Router ≤0.5 ms 和共享总窗零回退均未通过。八卡原图的 3.21 ms IPC 与 10.06 ms 工单参考值仍需在原拓扑对照。[两侧时间线](product_trace24.hK27gxu9/)
- 在 M=48 的双卡完整代理链路上试减 dispatch / combine CTA。原生投影保持不变，dispatch 48 / combine 64 为 5.648156 ms，64 / 48 为 6.405068 ms，32 / 64 为 5.558235 ms，48 / 48 为 6.641753 ms。均慢于本轮原生 64 / 64 的 5.390875 ms；网格实验没有进入 DeepEP 交付补丁。[网格样本](grid.q1nPa8MI/)
- 单 launch 的四组计数向量量化移入 40L 链路后，M=24 单卡为 3.181282 ms，对照为 3.095838 ms；M=48 链路的输出摘要不一致。对相同种子、相同 40 层 GateUp 权重逐层检查，层号 35 存在 1 个 INT8 编码差异。小样本融合 L1 通过不足以覆盖这个输入。未保留融合 kernel。[链路](fused_link.6lHk9fBj/) · [40 层定位](fusion_l1_40.PxCoedTI/l1.log)
- 把 vendor GateUp 扩展到 M≤32，单卡 M=24 从 3.095838 增至 3.312797 ms；M=12 和 18 的链路 SHA-256 也发生改变。新策略仅在已验证的 M=48 分支生效。[小 M 样本](small_gate_link.0HAOtTVx/vendor.log)
- 中途的 provider 原型在未预热 vendor 的 capture 上触发断言。该次退出及没有完整 trace 的 hipprof 尝试已保留，未参与最终性能表。正式实现增加了 plan 未命中时的原生回退。另有一次实验驱动 shell 中断，缺少真实退出码，也未进入统计。[原型失败记录](qualification_scoped.Ewz6lNXZ/pair.log) · [失败 trace](trace_scoped_new_new_new_after_router.lQzyam8o/trace.log) · [驱动中断说明](matrix.GHtETkxF/checkpoint_shell_interrupted.note)
- M=24 另试了保持 Split-K=8 及累加顺序的两种 Router CTA 安排，FP32 逐位一致。单卡 40L 对照为 3.110716 ms，N tile 64 为 3.156477 ms，K 优先网格为 3.103838 ms。后者只有一次 0.006878 ms 差异，未计入保留收益。[调度试验](router24.JNA9gtsk/)

## 补丁与复现

三个文件都是对各仓 `phase2-base` 的**完整增量**。旧版文件保留在上一级目录。每份新补丁都执行了 `git diff --check phase2-base`、`git diff phase2-base` 导出、独立基线快照的 `git apply --check`、实际应用及逐文件 `cmp`；DeepEP 补丁与 18:12 逐字节一致。[重验及 SHA-256](apply_product.log)

| 仓库 / 基线 | 相对 phase2-base 的源码清单 | 补丁 |
|---|---|---|
| adapter-das · `e68cfe07b53b1a1e639b81a196a60b876bcee3fe` | `hcu_adapter/bridges/vllm_scaled_mm.py`、`hcu_adapter/kernels/int8_hip_gemm.hip`、`hcu_adapter/kernels/int8_hip_gemm.py`、`hcu_adapter/kernels/router_stagger_triton.py` | [adapter-das_inc.patch](patches_product/adapter-das_inc.patch) |
| vllm-hcu · `c795fd35bf922405f8bb185c78706ea575d24226` | `adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py`、`adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py` | [vllm-hcu_inc.patch](patches_product/vllm-hcu_inc.patch) |
| DeepEP · `b8db0b95593a03de832cad678dbcf7d1bd719c76` | `csrc/kernels/internode_ll_ipc_fast.cuh` | [DeepEP_inc.patch](patches_product/DeepEP_inc.patch) |
| lightop · `5081646e4149ac367d21a8f694f56b2764b5f5c4` | 源码 diff 为空 | 无 |

在本文所在目录运行。脚本使用现有 lane 的基线与 accepted DeepEP DSO、lightop overlay 和隔离缓存；需要重建这些依赖时，入口见 [18:12 报告](../SUMMARY.md)。`checkpoint_1812` 保存 18:12 源码，`bridge_1812` 保存本轮验收源码。重放时每个实验创建新的日志目录。

```bash
bash prepare_replay.sh
bash product_matrix.sh
bash product_trace.sh candidate
bash product_trace24.sh
# 对本次产物校验退出码、两侧摘要、样本中位数、分配计数并重建表格
python3 -B compare_product.py product.ZG7W7UMZ long_product.FFhsrdeO
python3 -B report_ablation.py
```

## 八卡待验项

本轮未在 nmz10 执行命令。原模型需单独复测八卡普通、热点及空专家路由，覆盖 M=24 和 M=48、真实 routed FFN 与 TopK、Target/Draft 切换、FULL/PIECEWISE 实际 capture 顺序及 vendor plan 未命中情形。各 rank 记录 GateUp / Down 内核名称、Router 与 Shared 窗口、四个 IPC 核、Combine 与计算的交集，另外用无 profiler 墙钟核验关键路径。原 Wave 4 的 10.06 ms 和累计净省 2.2–3.2 ms 仍以这次八卡对照为准。

已将两处保留改动同步到本 lane 的默认 `adapter-das` 与 `vllm-hcu` 源码目录，再从这两个工作树重新导出、校验补丁。18:12 的源码另存于 lane 下 `checkpoint_1812`，上一级三个补丁和两个原报告的哈希均已复核。[默认工作树核验](primary_apply_check.log) · [保留文件](promote.log) · [旧交付完整性](old_delivery_hash_check.log)

同步后使用默认容器 PYTHONPATH 再跑 M=24 和 M=48，确认加载的是 lane 内正式源码，两档输出摘要与已验收版本相同。[默认入口复测](promoted_entry.psfUhNxa/normal.log) · [末次设备状态](final_devices.log) · [TRA-135 剩余远端计算进程](final_lane_processes.log)
