# TRA-136 单卡交付报告

**部分通过。** 默认补丁包含 mHC Stage-2 列归约、CT Draft 三层 QKV/Router/RMSNorm 接线、SWA 元数据融合，以及只在 Target 的 `uniform_random` 模拟路由中启用的排序与单位权重写入融合。mHC 和 WO-A 真单核已在 nmz30 HCU[6] 完成 checkpoint 精度与非默认流 HIP Graph 验证；两项的 0.8–1.1 ms / 1.0–1.1 ms 性能门禁仍未通过，默认路径保留已测更快的实现。Target Graph 1.8–2.5 ms 与 Draft/图外稳态 0.5–0.8 ms 的整图目标未获验证。

[17:37 原报告](before_resume_1745/SUMMARY.md)及当时的补丁和合入记录已归档。上一轮按用户要求在 17:45 停止，退出码 143。该轮的空编译日志和只有卡状态的 WO-A 候选日志保留原样，本轮使用[独立日志目录](resume_1750/)和[逐项退出码](resume_1750/exit_codes.tsv)。

## 真实 checkpoint 的 Cold-L2 HIP Graph

单位为 ms。每桶取 31 次 replay 的中位数，每次先在同一非默认流读写 256 MiB 以冲刷 8 MiB L2，计时只包围 Graph。A 使用全部 79 组 checkpoint 参数，含 39 个带 BF16 加法的 seam；B 使用 40 组真实 checkpoint 权重与 scale。激活独立生成。A 的真单核在核内计算可选 BF16 加法，基线和默认补丁从图内单独的 BF16 add 取输入。各次运行的设备、import 路径和 min/max 在原始日志中。

| M | mHC 基线 | mHC 默认补丁（两阶段） | mHC 预取单核原型 | WO-A 基线（默认） | WO-A 单核原型 |
|---:|---:|---:|---:|---:|---:|
| 5 | — | — | — | 1.375519 | 1.365759 |
| 6 | — | — | — | 1.374559 | 1.367838 |
| 12 | 1.552799 | 1.490398 | 1.620159 | 1.401439 | 1.389278 |
| 18 | 1.792319 | 1.723519 | 1.753599 | 1.502078 | 1.936158 |
| 24 | 1.832319 | 1.764799 | 1.818559 | 1.518879 | 1.737758 |
| 30 | 1.850879 | 1.786399 | 1.994079 | 1.547679 | 2.188798 |
| 48 | 2.366239 | 2.299678 | 3.045277 | 1.823358 | 1.961438 |

M=24 的默认 mHC 减少 **0.067520 ms**。预取单核比原始基线少 0.013760 ms，比默认列归约多 0.053760 ms；M=48 退化至 3.045277 ms。WO-A 在 M=24 增加 0.218879 ms。A/B 单核源码、构建和验证脚本保存在交付目录，仅用于复现实验。见 [mHC 基线](checkpoint_base.log)、[默认列归约](checkpoint_columns_exact_cold.log)、[mHC 预取](resume_1750/mhc_cold.log)、[WO-A 基线](wo_cold_checkpoint_base.log)、[WO-A 单核](resume_1750/wo_cold.log)、[A 原型](mhc_prefetch_ticket.cu)、[B 原型](wo_ticket.cu)。

- 通用 mHC 单核在 5 个 M 上各验证 18 种合法开关组合。预取特化只实现 `HAS_POST+HAS_COMBINE+HAS_NORM+EMIT_INT8`，另有 `HAS_ADD` 的开/关两支。实际 79 seam 每桶换两组残差重放，默认列归约七项输出与基线逐位相同，预取单核最大 BF16 差 1 ULP，INT8 code 与 FP32 scale 逐位相同。单独的 Stage-2 检查覆盖 5 种迭代次数、4 种偏置幅度及 3 种 Norm/Quant 模式。见 [全组合](mhc_coop_graph.log)、[预取特化](resume_1750/mhc_l1.log)、[checkpoint 对拍](resume_1750/mhc_checkpoint_l1.log)、[Stage-2](columns_exact_l1.log)。
- WO-A 的 40 个 checkpoint 层、7 个 M、每桶两次动态输入重放共 560 组，含全零 token；code 和 scale 均 exact。节点审计另以 M=24 的 A/B 和 M=6 的 Draft 执行 5 次重放。`HIP_GRAPH_ACCUMULATE_DISPATCH=0` 使驱动逐 kernel 暴露节点；A/B 分别为 79/40 个纯 kernel 节点，Draft QKV/Norm/Router 分别为 3/3/9 个。图内无 HIP 分配/释放节点，PyTorch 累计分配数增量为零。单核使用调用私有、捕获前初始化的计数器。性能表使用驱动默认设置。见 [WO-A 对拍](resume_1750/wo_checkpoint_l1.log)、[最终节点与分配审计](resume_1750/nodes_final_candidates.log)。
- 启动开销单独实测为每 40 次普通空 kernel 0.083200 ms、cooperative 空 kernel 0.830239 ms。独立的 40×32 MiB 权重读取校验在 512 CTA 下为 0.820800 ms。以上是不同工作负载的测点。阶段计数还显示 M=24 的 WO-A GEMM 每 CTA 中位 32,200 cycles，mHC Stage-1 为 18,484 cycles。见 [启动与带宽](weight_bandwidth.log)、[阶段计数](phase_cycles.log)。

## Target 路由模拟器碎核

历史服务日志第 485 行确认 dp0 启用了 `uniform_random`。CT Target 的 384 专家 Top-6 保留原生随机数生成和无序 TopK gather，在匹配的 PyTorch/Core 版本及已测桶上，使用一次 kernel 完成排序、索引输出和独立 FP32 单位权重写入。每个命中层消去单独的 fill；历史 step_0 的 41 个 float fill 中有 40 个层级候选。10 项测试检查 RNG 状态、输出、给定相同 gather 时的并列分数顺序、Graph replay 和回退。数据是同卡 40 层模拟路由微基准，实际专家路由的收益独立计算。见 [测试](target_uniform_tests.log)、[基线](uniform_cold_base.log)、[补丁](uniform_cold_final.log)。

| M | 模拟路由基线 | 默认补丁在模拟模式下 | 减少 ms |
|---:|---:|---:|---:|
| 12 | 2.351998 | 2.124158 | 0.227840 |
| 18 | 2.369598 | 2.163358 | 0.206240 |
| 24 | 2.428478 | 2.203678 | 0.224800 |
| 30 | 2.443358 | 2.214558 | 0.228800 |
| 48 | 2.506398 | 2.269438 | 0.236960 |

## Draft 三层与早期通用单核对照


nmz30，容器 vllm_033_1126_laibao，物理 HCU[6]，BW1100 gfx938，64 CU，8 MiB L2。每个测点先预热，再在非默认流捕获 Graph。每次 replay 前在同一流读写 256 MiB 缓冲，GPU events 仅包围一次 replay，表中单位为 ms，取 31 次中位数。原始范围、设备和实际 import 路径见 [基线](cold_base.log) 与 [候选](cold_candidate.log)。基线从独立 phase2-base 副本导入。A/B 列为早期通用 cooperative 对照，C 列为默认补丁使用的 Draft 算子。每列均为整段基线 → 候选。

| M | A · 79 seam | B · 40 层 | QKV · 3 层 | Router · 3 层 | Norm · 3 层 |
|---:|---:|---:|---:|---:|---:|
| 5 | — | 1.324797 → 1.977437 | 0.065760 → 0.020800 | 0.084800 → 0.044320 | 0.036800 → 0.025440 |
| 6 | — | 1.327837 → 1.979198 | 0.069920 → 0.020800 | 0.084960 → 0.044000 | 0.036800 → 0.025600 |
| 12 | 1.553597 → 3.218876 | 1.371197 → 2.035358 | 0.105760 → 0.022880 | 0.084640 → 0.044160 | 0.036800 → 0.025760 |
| 18 | 1.787356 → 3.325596 | 1.439356 → 2.193437 | 0.165919 → 0.025278 | 0.086239 → 0.045440 | 0.036800 → 0.025920 |
| 24 | 1.830396 → 3.364636 | 1.452477 → 2.222237 | 0.217120 → 0.028480 | 0.086560 → 0.045920 | 0.036800 → 0.026080 |
| 30 | 1.871676 → 3.497756 | 1.473916 → 2.280797 | 0.240800 → 0.029600 | 0.086560 → 0.046400 | 0.036800 → 0.026080 |
| 48 | 2.394234 → 4.623354 | 1.734877 → 3.330716 | 0.383679 → 0.039200 | 0.087360 → 0.049120 | 0.037440 → 0.026720 |

A 使用 79 组独立权重和激活，39 条 seam 带 BF16 add。B 使用 40 组各 32 MiB 的独立权重。在 M=6 单项微基准中，三个 Draft 改动合计节省 0.101280 ms。这是独立测点差值之和。没有在单卡重建 DP8 服务或计量端到端 TPOT。

## 源码和验证

- [adapter-das 增量](adapter-das_inc.patch) 扩展 128×5120 的 BF16 → FP32 路由投影及 128 专家 Top-3。沿用既有自定义算子开关和 384 专家回退。vLLM Top-3 限制为推理、连续 FP32、gfx938、正行数且 M≤48，支持 padding、视觉 bias 和 index dtype；hash 表继续走原路径。
- [vllm-hcu 增量](vllm-hcu_inc.patch) 为 CT Draft 的原生 query attention 补绑 QKV，在每层绑定 GateLinear 并在 decoder forward 内配对 RMSNorm 和动态 INT8。context-KV 预计算仍使用自己的 projection、KV norm 和 slot mapping。单卡 checkpoint 配置真实构造三层，仅用占位对象代替多 rank expert bank，确认第 40、41、42 层的 query、gate、norm 都实际命中。验证采用与服务 WorkerBase 相同的 IR priority 初始化。见 [构造检查](draft_binding_worker.log)。
- 对 Target 的 Fp4Attention 选择 SWA builder。仅在已核对源码摘要的 Core 实现、gfx938、PCP1、window=128、纯 decode 和已测行数上采用融合 kernel。因 noncausal 大桶退化，限 M≤12 且持久 buffer 已存在。直接写 dense、lens、ragged 及 indptr。M=24 causal 每次 build 为 0.026432 → 0.009808 ms。验证了无效 slot、replay 起点、有效 ragged 前缀和持久地址。见 [SWA 基线](swa_base.log) 与 [最终选择](swa_final.log)。
- 通用 coop64 的五个 M 各覆盖 18 种开关组合，每种 capture 后对三组输入 replay。残差、layer 和投影 mixes 按 BF16 相邻码距≤1，FP32 mixes 同时检查 rtol=1e-5、atol=4e-7，INT8 code 和 FP32 量化 scale exact。WO-A 在七个 M 上对动态输入和零行检查 code/scale exact。Graph 前后比较 PyTorch allocator 的累计分配数，该计数覆盖 PyTorch 分配器。见 [A](mhc_coop_graph.log)、[B](wo_l1.log)。
- 三仓增量均已通过独立干净基线上的 `git apply --check`。lightop 的 [列归约补丁](lightop_inc.patch) 直接在行主序 4×4 tile 内配对列元素，保留两次 FP32 乘法之间的舍入点。原先的提前退出版本在实际 checkpoint 上较慢，已从增量中移除。仓库提交、文件清单和 SHA-256 见 [合入检查](apply_check.log)。adapter-das 基线与候选的严格门禁均报告同一项既有 impl-naming FAIL（int8_hip_gemm.py），各自退出码为 1，新增 FAIL 为 0。见 [基线 L0](resume_1750/l0_base_strict.log)、[最终 L0](resume_1750/l0_final_strict.log)。
- 本轮涉及的回归用例共 290 项通过。最终补丁与列归约 overlay 下 vllm-hcu 101 项（含模拟路由新增的 10 项）、adapter-das 34 项，另有 mHC bridge、Stage-2 路由和 SWA 的 155 项。见 [vLLM](resume_1750/vllm_final.log)、[adapter](resume_1750/adapter_final.log)、[补充套件](extra_suites.log)。

## dp0 混入 prefill 与图外开销


对历史 cand_wave4_tra109v4/m1_wave4_aux 中八份 trace 用 rank 内 correlation id 匹配 graph，按设备首末 kernel 时间测量。dp0 step_0 为纯 decode，前一 Draft 结束到 Target 开始相隔 0.652 ms。step_1 为 execute_context_1(6)_generation_4(24)，同一窗口为 18.809 ms。窗口内有 55 次 index_put 合计 3.9804 ms、HtoD 0.8658 ms、DtoH 0.7287 ms、一次清零 KV 块 0.8581 ms。这些是局部设备时间，剩余时间还包括主机侧准备及空档。dp1 同时保持纯 decode，Target 从 42.519 延至 61.519 ms，其中最长的 ncclDevKernel_Generic_4 为 18.110 ms。其余 rank 的按卡值见 [时序审计](trace_cycle.log)。trace 将等待定位到 collective，不能仅凭该符号指定具体 DeepEP 内部 barrier。

**最小调度实验**：使用现有 --prefill-schedule-interval 2 与默认 1 做 DP8 同负载 A/B。DPEngineCoreProc 使用各 rank 对齐的 step_counter；非 cadence 步通过 Scheduler.schedule(throttle_prefills) 推迟 prefill。已有运行中 decode 且未触及 prefill 容量边界才 defer，空闲后首步正常接收。孤立 prefill 仍要执行，可能移到下一节拍，TTFT 可多等一个实际调度步。记录 step_counter、各 rank 的 running/waiting、prefill capacity bound、admission 和第一个 collective 的到达差，并比较 TTFT P95、TPOT 均值/P95 及 ITL P95。此次样本相对稳态多 18.157 ms，只有合并 admission 或把准备移出关键路径才可能回收该次差值，不能据此承诺每步收益。此处未改 scheduler。

dp0 的纯 decode 前置窗口有 21 次 DtoD（step_0 0.0968 ms），Target 起点至下一 Target 起点的整周期有 27 次（step_1/2 各 0.1357 ms）。SWA 可以消除每个命中 builder 的两次 ragged buffer copy；其他 metadata 和跨阶段拷贝仍存在。历史服务启用 VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random，模拟器产生随机打分、排序和单位权重。step_0 有 41 次 float fill（0.1964 ms）和 40 次 uniform kernel，不能将整组 fill 和 Draft sort 列作真实路由收益。40 次 BF16 add（0.1739 ms）处于 routed/shared 合并后，跨层推迟会遇到 Engram 在两个 mHC 子步骤之间读取完整 residual，以及末层/辅助 hidden-state 消费。当前补丁未删这些 add。

原始采集目录为 `workspace/ifb/d/verify_mbu90_20261209/cand_wave4_tra109v4/m1_wave4_aux/`，包含服务日志和各 rank 的 `torch_profiler/dp*.gz`。单卡验证没有启动 DP8 服务，未测端到端 TPOT 或调度改动收益。

## 复现

在交付目录运行下列命令。每项编译和 GPU 测试均经过 `run_card.sh` 的 lane 锁、HCU[6] 0% 检查和规定的 docker exec 环境。构建放在隔离目录，候选 Stage-2 的挂载仅切换本 lane 的 overlay。各次验证新建日志目录；`resume_checks.sh` 的参数须为未使用的目录名。

```bash
bash export.sh
bash verify.sh build
bash verify.sh l1
bash verify.sh cold
bash verify.sh checkpoint
bash verify.sh graph
bash verify.sh binding
bash verify.sh suites
bash verify.sh extra
bash verify.sh swa
bash verify.sh uniform
bash resume_checks.sh repeat_checkpoint
bash l0_compare.sh "$PWD/repeat_checkpoint"
```

初次尝试用本地主机旧 Python 运行 L0 时缺少 `ast.end_lineno`；最终对照用 Python 3.11。曾附加的 torch profiler 在 cooperative replay 中崩溃，最终节点证据来自独立的 HIP Graph API 枚举。见 [原 profiler 日志](replay_audit.log) 和[最终严格门禁](resume_1750/l0_final_strict.log)。
