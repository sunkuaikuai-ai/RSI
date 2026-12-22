## 数值、Graph 与回归门禁

| 项目 | 验证输入与判据 | 证据 |
|---|---|---|
| Router | 五档 M，各三组幅值和含重复行的权重，候选 FP32 对基线逐元素相等 | `l1_router.log` |
| SharedExpert | 五档 M，各五轮变化输入，含零行；逐层比 GateUp BF16、量化 INT8、FP32 scale 及 Down BF16 | `shape48_l1.log` |
| 单 launch 融合 | GateUp、clamp、SwiGLU、行量化同核；按量化代码逐元素比较并检查 scale ULP 与重放分配 | `final_lds_l1.log`、`ticket_l1.log`、`vector_ticket_l1.log` |
| DeepEP | 逐专家、源 rank、token 排序后比较 INT8 payload、FP32 scale、计数和 BF16 Combine；另测按源 rank、token、专家生成不同值的 routed 输出、集中路由以及 -1 slot | `bench_ipc.py`、`l1_ipc_routes.py`、`routes_accepted_1.log`、`pair_status.log` 指向的双卡日志 |
| 运行时调度 | 真实 `apply_ll_overlap`、HIP 事件和共享 GEMM，模型包装和 routed 分支用夹具；三次改变输入并检查结果与同流串行结果逐位相等 | `overlap_entry.log` |
| 既有测试 | Router、clamp、vLLM overlap 合计 122 passed / 380 skipped；vendor INT8、capture 和 bridge 合计 37 passed / 34 skipped。DeepEP 既有 suites 覆盖 BF16/INT8、不同 hidden、TopK、384/128 专家交替、fast 开关、分段/完整调用和变化输入的 replay | `units_v5.log`、`units_adapter.log`、`unit_router.log` |
| 严格 L0 | 基线与补丁各 1 FAIL / 0 WARN，均为原有 `hcu_adapter/kernels/int8_hip_gemm.py` 缺少 tier 后缀；新增 FAIL 为 0 | `l0_compare.log` |

历史 `TRA-121/test_tra121.py` 还依赖集成基线没有导出的 `fused_router_gemm_topk_384_k6`，原文件直接收集失败。当前源码的 `tests/kernels/test_router_stagger.py` 19 项通过。上表的 skipped 和历史收集错误均保留原始状态。所有时间均为本次硬件记录；`chain.py` 在每次采样前后等待两个流完成。显存分配门禁使用 PyTorch allocator 的累计分配计数，另对代表性 replay 的 HIP API 时间线核对设备分配调用。

## 源码和补丁

| 仓库及 phase2-base | 更改文件 | 增量补丁 |
|---|---|---|
| adapter-das `e68cfe07b53b` | `hcu_adapter/kernels/int8_hip_gemm.hip`、`int8_hip_gemm.py`、`router_stagger_triton.py`（三者同目录） | [adapter-das_inc.patch](adapter-das_inc.patch) |
| DeepEP `b8db0b95593a` | `csrc/kernels/internode_ll_ipc_fast.cuh` | [DeepEP_inc.patch](DeepEP_inc.patch) |
| vllm-hcu `c795fd35bf92` | `adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py` 和同目录的 `ct_w4a8_prepare.py` | [vllm-hcu_inc.patch](vllm-hcu_inc.patch) |
| lightop `5081646e4149` | 使用基线 clamp/量化实现作为参考。单核融合源码与生成器随实验脚本交付 | 源码树无差异 |

`export_patches.sh` 对每个改动仓执行 `git diff phase2-base`。三个补丁均在 lane 内独立展开的对应基准源码树上通过 `git apply --check`，实际应用后改动文件与开发树逐字节一致。`git diff --check` 通过。实验子目录保存否决版本；三个仓库补丁位于交付目录顶层。完整基准 SHA 与文件差异见 [apply_check.log](apply_check.log)。

## 复现

从交付目录执行下列命令。`run.sh` 固定 nmz30、指定容器和缓存目录，并为 GPU 任务串行加锁。仅双卡 IPC 对拍使用 `--ipc-pair`，每次启动前检查 HCU[1,2] 利用率及显存。隔离 overlay 提供 lane Python 前端和 `lightop.libs` 依赖。正式计时统一使用 `wave.sh` 的三个硬件队列、关闭 graph accumulate dispatch、打开 IPC fast 与本次使用的 ROCSHMEM 配置。

```bash
d=$(pwd -P)
bash "$d/run.sh" --build-only bash "$d/build_matrix.sh"
bash "$d/run.sh" --build-only bash "$d/build_fusion.sh"
bash "$d/run.sh" --build-only bash "$d/build_ticket.sh"
bash "$d/run.sh" bash "$d/wave.sh" python3 -u "$d/l1_tail.py"
bash "$d/run.sh" bash "$d/wave.sh" python3 -u "$d/l1_router.py"
bash "$d/run.sh" env PACK_FUSED=8 bash "$d/wave.sh" python3 -u "$d/l1_fusion.py"
bash "$d/run.sh" env PACK_FUSED=8 bash "$d/wave.sh" python3 -u "$d/bench_ab.py" --fused
bash "$d/explicit_cold.sh"
bash "$d/run_matrix.sh" rerun
bash "$d/cold_ipc.sh" base 2
bash "$d/cold_ipc.sh" accepted 2
bash "$d/run.sh" bash "$d/wave.sh" bash "$d/run_units_final.sh" accepted
bash "$d/run.sh" bash "$d/wave.sh" bash "$d/unit_adapter.sh"
bash "$d/export_patches.sh"
```

## 八卡复测范围

1. 在另行授权的八卡窗口，先跑原始 `m1_wave4_aux`，再运行相同模型、路由、图捕获和 M，单独切换 `after_router` 和 IPC 改动。记录各 rank 中的最慢墙钟和 dp0 step_0，对照原 10.06 ms。
2. 对 8-rank 均匀、倾斜、空 rank、-1 slot、Target/Draft 交替和连续 ping-pong 重放做逐行对拍。包括 stats / 非 stats、split hook / full 及 fast 回退。重点检查所有 rank 都结束同一轮操作且不读取上一轮信号。
3. 用完整 GPU 时间线区分四个 IPC 核、Router 两核、共享 GateUp / SwiGLU / Down 和真实 routed FFN。只计算不同流上真实时间区间的交集，并检查共享总窗、Combine 暴露时间和端到端墙钟。

本次没有在 nmz10 执行命令。8-rank IPC 的 3.21 → 2.0–2.4 ms 与全链路累计目标保留到真实八卡验收。
