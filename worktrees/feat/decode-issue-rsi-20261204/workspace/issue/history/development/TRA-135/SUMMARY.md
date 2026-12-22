# TRA-135 Phase-2 离线验收

**累计收益门禁未通过。** nmz30、M=24、40 层、显式 Cold-L2 的完整代理链路，单卡墙钟 **3.544477 → 3.111362 ms，净省 0.433115 ms（12.22%）**。含真实跨卡 IPC 的双卡链路按每轮较慢 rank 取中位数，**3.796797 → 3.408477 ms，净省 0.388320 ms**。单卡 160L 净省 1.813416 ms，测量窗口是 40L 的四倍。八卡 Wave 4 对照尚无补丁侧实测，原图的 2.2–3.2 ms 收益不能签收。

## 计时口径与恢复点

- 2026-12-10 17:45:53 +0800 的退出码 143 记录保存在 lane 的 `codex.log`。此前的报告保存在 [SUMMARY_at_1745.md](experiments/SUMMARY_at_1745.md)。本轮从当时的三个补丁恢复，重新导出的文件内容相同。
- 原始数据来自归档的 `m1_wave4_aux/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796773501758959126.pt.trace.json.gz`。在第一个含 40 次 Router stage1 的目标图（correlation 3706）中，Router 核和为 1.025040 ms，Shared GateUp / clamp-quant / Down 分别为 1.065719 / 0.375000 / 0.614360 ms。四个 LL 核合计 3.211678 ms，与这三个 Shared 核的时间交集为 0。工单的 10.06 ms 是原图链路参考值。[归档核对脚本](wave4_reference.py) · [核对结果](wave4_reference.log)
- 离线图使用 BW1100 gfx938（64 CU、8 MiB L2），hidden=5120、384 个专家、Top-6、capacity=64。真实 Router 投影、三段 SharedExpert 和真实 LL dispatch/combine 都参与计时。路由索引和权重预生成，routed experts 输出为合成数据。每层合流后保存相加结果。双卡曲线包含跨 rank 通信。原图另含 routed FFN、TopK 以及其他 scaled_mm 调用。
- 所有 HIP Graph 都显式在非默认流上捕获。每个 replay 计时前在计时流读改写 96 MiB；HIP event 从清缓存完成后开始计时。Shared 与 Router 权重轮转 40 组，独立 IPC 轮转 40 组专家输出。单卡和双卡链路预热 5 次、计时 15 次。独立 IPC 预热 5 次、计时 11 次。双流微测预热 4 次、计时 11 次。表中“净省”为基线减候选，墙钟已经包含重叠。
- 17:52 的首次候选输出五档结果后，在 NCCL 打印 `Destroy complete` 后报宿主堆错误 `corrupted double-linked list`，退出码 134。根因未定位，该次样本已从正式统计排除。正式墙钟和 hipprof 采集各自在独立进程运行，并检查进程退出状态。另两轮 M=24 独立进程复测的墙钟净省分别为 0.423200、0.449605 ms。[失败日志](resume_1750_accepted_chain.log) · [复测日志](stability.dfdsry0a/) · [正式退出码](recovery.B30vnXQD/status.log)

## 测量结果

双流微测两侧都运行逐层 fork/join 的 Router + SharedExpert，单独观察 kernel 变化。链路表中基线用 `aux`，候选用 `after_router`，再执行 dispatch、combine 与逐层加和。双卡末三列先对每一轮取两个 rank 耗时较大值，再取中位数。

### 单卡显式 Cold-L2，40 层，单位 ms

| M | Shared 基线 | Shared 补丁 | 双流微测基线 | 双流微测补丁 | IPC 基线 | IPC 补丁 | 链路基线 | 链路补丁 | 链路净省 |
|---|---|---|---|---|---|---|---|---|---|
| 12 | 1.462719 | 1.463202 | 2.149597 | 2.168802 | 1.290719 | 1.087200 | 3.006877 | 2.707682 | 0.299195 |
| 18 | 1.655838 | 1.654721 | 2.254878 | 2.252803 | 1.338879 | 1.136320 | 3.359516 | 2.994563 | 0.364953 |
| 24 | 1.685438 | 1.684642 | 2.288637 | 2.285122 | 1.630719 | 1.393119 | 3.544477 | 3.111362 | 0.433115 |
| 30 | 1.728478 | 1.726401 | 2.341278 | 2.337762 | 1.568958 | 1.341280 | 3.668637 | 3.229923 | 0.438714 |
| 48 | 2.234077 | 2.140163 | 2.891677 | 2.792963 | 1.935358 | 1.647200 | 4.755516 | 4.592484 | 0.163032 |

| M=24 | aux 基线 | after_router 补丁 | 净省 |
|---|---|---|---|
| 160L | 14.121746 | 12.308330 | 1.813416 |

### 双卡显式 Cold-L2，40 层，单位 ms

**DeepEP IPC**

| M | 基线 r0 | 基线 r1 | 补丁 r0 | 补丁 r1 | 基线逐轮较慢 rank | 补丁逐轮较慢 rank | 净省 |
|---|---|---|---|---|---|---|---|
| 12 | 1.439839 | 1.436318 | 1.351038 | 1.355039 | 1.439839 | 1.355359 | 0.084480 |
| 18 | 1.613439 | 1.604958 | 1.572478 | 1.568959 | 1.613439 | 1.572958 | 0.040481 |
| 24 | 1.864958 | 1.860478 | 1.813119 | 1.815518 | 1.864958 | 1.816639 | 0.048319 |
| 30 | 1.894718 | 1.889118 | 1.826398 | 1.827199 | 1.894718 | 1.827838 | 0.066880 |
| 48 | 2.521278 | 2.521918 | 2.427198 | 2.425118 | 2.522878 | 2.428318 | 0.094560 |

**含跨卡 IPC 的链路**

| M | 基线 r0 | 基线 r1 | 补丁 r0 | 补丁 r1 | 基线逐轮较慢 rank | 补丁逐轮较慢 rank | 净省 |
|---|---|---|---|---|---|---|---|
| 12 | 3.168637 | 3.171357 | 2.979997 | 2.983998 | 3.171357 | 2.985117 | 0.186240 |
| 18 | 3.559517 | 3.558077 | 3.223837 | 3.225277 | 3.559996 | 3.225277 | 0.334719 |
| 24 | 3.796797 | 3.796317 | 3.404317 | 3.408476 | 3.796797 | 3.408477 | 0.388320 |
| 30 | 3.967196 | 3.967196 | 3.606236 | 3.606716 | 3.967196 | 3.607996 | 0.359200 |
| 48 | 5.269114 | 5.271994 | 5.388795 | 5.384955 | 5.271994 | 5.390715 | -0.118721 |

### 单卡 hipprof，M=24、40 层，单位 ms

| 版本 | Router | Shared 总窗 | Dispatch | Combine | Combine ∩ Shared | IPC 未被 Shared 覆盖 | GPU 首尾跨度 |
|---|---|---|---|---|---|---|---|
| base | 1.066240 | 2.328320 | 1.092318 | 0.756639 | 0.001440 | 0.844637 | 3.576317 |
| accepted | 0.539840 | 2.344797 | 0.865438 | 0.920480 | 0.920480 | 0.000000 | 3.326397 |

以上原始事件、每轮样本与退出码分别见 [HCU 1](recovery.B30vnXQD/)、[双卡 IPC](pair_cold.i9LTjOGH/) 和 [双卡链路](pair_chain.eR1KrPOC/)。正式墙钟来自 HIP events。区间分解来自独立的 hipprof 进程，两者不要求数值相等。

## 三项优化的取舍

**A · Router 与辅助流。** 新增可选模式 `HCU_DSV41_LL_SHARED_OVERLAP=after_router`，CT 收到路由 ID 和权重后发起 SharedExpert，dispatch hook 跳过已经发起的计算，消费前用事件合流。小桶 Router reduce 的 block 从 512 调整为 256，保留 FP32 分段累加顺序。单卡 trace 的 Router 核和减少 **0.526400 ms**，从 1.066240 降至 **0.539840 ms**；Shared 逐层总窗增加 **0.016477 ms**。链路墙钟有收益，严格的 Router ≤0.50 ms 和 Shared 总窗零回退两项均未通过。此前保留 4–24 个 CU 的掩码实验在 M=24 的逐层双流图耗时为 2.788–2.834 ms，轮转基线为 2.302 ms。[完整 trace](recovery.B30vnXQD/accepted_hipprof.json.gz) · [CU mask 示例](mask_nb8.log)

**B · SharedExpert。** 源码补丁为无 bias 的 M=48 GateUp / Down 选择 48 行 × 80 列 tile，双缓冲 A，并按原 vendor 的次序乘两个 scale。显式 Cold-L2 的独占 Shared 窗口在 M=48 净省 **0.093914 ms**，M=24 仅省 **0.000796 ms**。融合实验中，40 层 Shared 分支的 launch 数从 120 降到 80。M=24 同用 40 组轮转权重、不加显式 scrub 时，基线、CK 协作融合、LDS 融合、逐行计数、四组计数配向量量化依次为 **1.666878 / 2.693757 / 2.941277 / 2.134085 / 1.910878 ms**。最后一种在五档共 25 组变化输入上对原基线 INT8、FP32 scale 均逐位相同，但仍须跨 CTA 做行归约，且写读 `[M,2304]` scratch。融合未通过性能门禁，交付补丁保留分离的 clamp-quant。[launch 计数](shared_launch_counts.log) · [融合数值](fusion_gate.JhAOqnPk/vector_l1.log) · [融合墙钟](recovery.B30vnXQD/vector_ticket_ab.log)

**C · DeepEP。** 分段单 rank dispatch 在同一 launch stream 上直接计数和消费，本地无统计的分段 combine 省去冗余等待。多 rank dispatch 将等式改为“clean tag + 已发送 token 数”，省去每专家一次原子加，保留对端发布前的完成检查。M=24 单卡独立 IPC 净省 **0.237600 ms**，双卡按逐轮慢 rank 净省 **0.048319 ms**。单卡完整代理图里，Combine 从 0.756639 增至 0.920480 ms，与 Shared 的实际交集由 0.001440 增至 **0.920480 ms**。收益来自关键路径缩短，Combine 自身执行时间增加。

只读 TRA-108-v4 中 `buffer.py` 与集成基线相同，`deep_ep.cu` / `internode_ll.cu` 额外管理本地 cached workspace 及 ping-pong 清零，`internode_ll_ipc_fast.cuh` 实现 last-CTA 的 peer 通知。独立 barrier 探针衡量局部同步成本。整段 IPC 中，尝试最后一个 CTA 发布信号的候选在 M=24、双卡 rank 0 从 **1.821438 增至 3.022877 ms**，单卡从 **1.608958 增至 2.245117 ms**。进一步裁剪单卡空闲 CTA 的版本，M=24 测得 1.396803 ms，当前补丁为 1.393119 ms。跨 rank 合并信号方案未收入补丁，八卡目标 2.0–2.4 ms 待测。[历史实现核对](reference_audit.log) · [信号合并实验补丁](experiments/group_v4.patch) · [双卡实验](final_pair_group.log) · [CTA 裁剪](stability.dfdsry0a/trim_idle_ipc.log)

**M=48 的回退。** 正式双卡链路从 5.271994 增至 5.390715 ms，慢 0.118721 ms。另用同一候选二进制、同一进程捕获两张图并交替 replay，单卡 `aux / after_router` 为 4.787835 / 4.573916 ms，双卡逐轮较慢 rank 为 5.564155 / 6.230554 ms；两个模式输出逐位一致。两种拓扑的时序收益方向相反，八卡 M=48 必须单独验收。双图实验仅作同进程时序对照，其绝对值未并入单图墙钟统计。[单卡时序对照](m48_solo_schedule.s6ackNsL/compare.log) · [双卡时序对照](m48_ipc_schedule.KKJ4PRw7/compare.log)

## 数值、回放和既有测试

| 验收对象 | 实际结果与覆盖 |
|---|---|
| SharedExpert 与 v30 尾块 | M=12/18/24/30/48，每档 5 次变化输入。与基线提供方对比，GateUp、Down 的 BF16 最大误差均为 0 ULP，INT8 和 FP32 scale 逐位相同。包含零输入行。[逐层记录](recovery.B30vnXQD/l1_tail.log) |
| Router | 五档 M、三种幅度，含重复专家权重行。15 次 FP32 输出逐位相同。[逐层记录](recovery.B30vnXQD/l1_router.log) |
| DeepEP 路由 | 五档 M，各测普通 Top-6 和包含负槽、热点专家的路由。按源 rank / token 检查 slot 并恢复顺序，比较 packed INT8、scale、计数和源 token 相关的 BF16 combine；单卡和双卡对照均逐位相同。[单卡两侧](routes_solo.8Ydj9u6m/) · [双卡基线](routes_base_2_try1.log) · [双卡候选](resume_1750_routes_accepted_2_try1.log) |
| 整图与分配 | 单卡五档 40L、M=24 的 160L、双卡五档 40L 的全部逐层输出 SHA-256 在两侧相同。完整 replay 的 PyTorch `allocation.all.allocated` 增量为 0；M=24 单卡两份 hipprof 各覆盖 400 个核，replay 内未见 HIP 分配 API。[单卡记录](recovery.B30vnXQD/) · [双卡记录](pair_chain.eR1KrPOC/) |
| 正常 CT 入口 | 真实 `apply_ll_overlap`、SharedExpert、非默认流及事件，routed 分支由测试替身提供。五档都检查提前启动、输出槽、合流及变化输入回放。[入口验证](recovery.B30vnXQD/validate_overlap_entry.log) |
| 既有测试 | 在 accepted DeepEP 上通过既有 parity、Target/Draft 布局切换、fast-path 切换和 5 次变化输入 Graph replay。Router、LightOp clamp 与 vLLM overlap 三组合计 122 passed / 380 skipped；既有 INT8 测试另有 37 passed / 34 skipped。[本轮单测](stability.dfdsry0a/units.log) · [INT8 单测](units_adapter.log) |
| 历史 TRA-121 脚本 | 收集阶段因 `fused_router_gemm_topk_384_k6` 缺失而失败。集成基线同样没有该历史实验入口。此脚本和上表的 skipped 用例未计入通过数。[原始导入错误](unit_router.log) |

## 源码与补丁

| 仓库 / phase2-base | 改动文件 | 重验 |
|---|---|---|
| [adapter-das_inc.patch](adapter-das_inc.patch) · `e68cfe07b53b1a1e639b81a196a60b876bcee3fe` | `hcu_adapter/kernels/int8_hip_gemm.hip`、`hcu_adapter/kernels/int8_hip_gemm.py`、`hcu_adapter/kernels/router_stagger_triton.py` | apply --check PASS |
| [DeepEP_inc.patch](DeepEP_inc.patch) · `b8db0b95593a03de832cad678dbcf7d1bd719c76` | `csrc/kernels/internode_ll_ipc_fast.cuh` | apply --check PASS |
| [vllm-hcu_inc.patch](vllm-hcu_inc.patch) · `c795fd35bf922405f8bb185c78706ea575d24226` | `adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py`、`adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py` | apply --check PASS |
| lightop · `5081646e4149ac367d21a8f694f56b2764b5f5c4` | 融合候选保存在交付实验脚本和 lane 的 build_lightop，源码 diff 为空 | 无增量补丁 |

每个实际改动仓库均使用 `git diff phase2-base` 导出，针对独立的干净基线快照执行 `git apply --check`、实际应用和逐文件 `cmp`。四仓 `git diff --check` 通过，含忽略项在内的未跟踪文件数为 0。补丁 SHA-256、基线和候选 DeepEP 二进制摘要随日志保存。[补丁重验](recovery_apply_check.log) · [源码审计](recovery_source_audit.log)

adapter 严格 L0 基线和补丁均退出 1，唯一 FAIL 均为既有 `int8_hip_gemm.py` 命名项，新增 FAIL 为 0。恢复时系统默认 Python 缺少 tomllib/tomli，正式重验使用 Python 3.11 和 `PYTHONDONTWRITEBYTECODE=1`。[基线](l0_replay_base.log) · [候选](l0_replay_accepted.log) · [退出码](l0_replay_status.log)

## 复现与八卡复测

在本文所在的交付目录执行。脚本使用既定的 nmz30 容器、lane 缓存、非默认流及本地锁，双卡脚本每次启动前用 hy-smi 检查 HCU[1,2] 的利用率和显存。两次双卡正式对照结束后均记录 HCU[1,2] 利用率和显存占用为零。[IPC 释放记录](pair_cold.i9LTjOGH/accepted_after.log) · [链路释放记录](pair_chain.eR1KrPOC/accepted_after.log)

```bash
# 已构建的恢复点直接运行。需要重新构建时使用本目录的 build_matrix.sh、
# build_fusion.sh、build_vector_ticket.sh，均通过 ./run.sh bash "$PWD/<脚本名>" 执行。
bash replay_recovery.sh
bash replay_pair_cold.sh ipc
bash replay_pair_cold.sh chain
bash replay_pair_cold.sh routes
# 对本次已归档结果重新计算表格。重跑后可传入脚本打印的新目录。
python3 -B collect_results.py recovery.B30vnXQD pair_cold.i9LTjOGH pair_chain.eR1KrPOC
```

八卡项保持待验。本轮未在 nmz10 执行命令。后续需在同一原模型、同一 8-rank 拓扑和相同 Wave 4 配置下比较 `aux` 基线与 `after_router` 候选；对齐 dp0 step_0 M=24 以及最慢 rank，保留真实 routed FFN、TopK 与 SharedExpert。先核对普通/倾斜/空专家路由、Target/Draft 布局切换、重复 graph replay 的收发与输出，再用无 profiler 墙钟判定累计收益。独立 trace 检查四个 IPC 核的 payload 可见性、Router 和 Shared 总窗、Combine 与真实计算的区间交集。双卡得出的延迟差不能按 rank 数线性外推。
