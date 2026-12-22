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
