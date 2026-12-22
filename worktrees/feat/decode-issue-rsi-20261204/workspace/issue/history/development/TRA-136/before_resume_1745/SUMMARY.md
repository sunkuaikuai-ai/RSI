# TRA-136 单卡交付报告

**验收结论：部分通过。** CT Draft 三层的 QKV、Router 和 RMSNorm 已接线。mHC 和 WO-A 的单次 launch 原型通过了动态输入精度检查，但已测试的通用版本在目标桶更慢，未进入服务默认路径。Target Graph 节省 1.8–2.5 ms、Draft/图外稳态节省 0.5–0.8 ms 两项总指标均未获实测验证。

## 同卡 Cold-L2 HIP Graph

nmz30，容器 vllm_033_1126_laibao，物理 HCU[6]，BW1100 gfx938，64 CU，8 MiB L2。每个测点先预热，再在非默认流捕获 Graph。每次 replay 前在同一流读写 256 MiB 缓冲，GPU events 仅包围一次 replay，表中单位为 ms，取 31 次中位数。原始范围、设备和实际 import 路径见 [基线](cold_base.log) 与 [候选](cold_candidate.log)。基线从独立 phase2-base 副本导入。A/B 为候选实验，C 为源码补丁使用的算子。每列均为整段基线 → 候选。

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
- 三仓增量均已通过独立干净基线上的 `git apply --check`。lightop 的 [列归约补丁](lightop_inc.patch) 直接在行主序 4×4 tile 内配对列元素，保留两次 FP32 乘法之间的舍入点。原先的提前退出版本在实际 checkpoint 上较慢，已从增量中移除。仓库提交、文件清单和 SHA-256 见 [合入检查](apply_check.log)。adapter-das 基线与候选的严格门禁均报告同一项既有 impl-naming FAIL（int8_hip_gemm.py），各自退出码为 1，新增 FAIL 为 0。见 [基线 L0](l0_base.log)、[候选 L0](l0_candidate.log)。
- 本轮涉及的回归用例共 280 项通过：vllm-hcu 91 项，adapter-das 34 项，补充的 mHC bridge、Stage-2 路由和 SWA 用例 155 项。见 [vLLM](vllm_tests.log)、[adapter](adapter_tests.log)、[补充套件](extra_suites.log)。

## 实际 checkpoint 的 79 seam 与 40 个 WO-A 层

下表为 79 个实际 checkpoint 的 `fn/scale/base/norm`、独立生成的激活、相同的 Cold-L2 Graph 方法。保留版本是 Phase-1 Stage-1 加改写后的 lightop Stage-2，仍有两个阶段。另有 39 条 seam 在入口对 BF16 两支做加法。数据来自[基线](checkpoint_base.log)与[最终列归约](checkpoint_columns_exact_cold.log)。

| M | 基线 ms | 保留版本 ms | 减少 ms |
|---:|---:|---:|---:|
|12|1.552799|1.490398|0.062401|
|18|1.792319|1.723519|0.068800|
|24|1.832319|1.764799|0.067520|
|30|1.850879|1.786399|0.064480|
|48|2.366239|2.299678|0.066561|

每个 M 的 79 个 seam 均换两组残差做非默认流重放。保留列归约的七项输出与基线逐位一致。coop64 单核的 BF16 最大距离为 1 ULP，INT8 与 scale 相等。对 40 层实际 WO-A checkpoint 的七个 M 各做两次动态输入 replay，code 与 scale 均 exact。单独的 Stage-2 测试覆盖 1、2、5、20、64 次 Sinkhorn、4 种偏置幅度与三种 norm/quant 模式。见 [checkpoint mHC](checkpoint_columns_exact_l1.log)、[checkpoint WO-A](wo_checkpoint_l1.log)、[Stage-2](columns_exact_l1.log)。

直接读取 HIP Graph 节点时，设置 `HIP_GRAPH_ACCUMULATE_DISPATCH=0` 使驱动逐 kernel 暴露节点。mHC/WO-A 单核及 Draft QKV/Norm/Router 分别为 79/40/3/3/9 个 kernel 节点，每项连续 replay 五次，PyTorch 累计分配增量为零，图中没有 HIP 分配或释放节点。默认驱动会把多次派发封装为类型 200 的节点，性能表使用默认驱动设置。曾尝试附加 profiler 时在 hipGraphLaunch 崩溃，节点审计改用 hipGraphGetNodes。见 [节点枚举](graph_nodes_unpacked.log)、[原 profiler 诊断](replay_audit.log)。

40 次空普通 kernel 的 Graph 中位数为 0.083200 ms，40 次空 cooperative kernel 为 0.830239 ms。独立的 40×32 MiB 权重只读校验在 512 CTA 时为 0.820800 ms（1.635 TB/s）。这是两项分别测得的微基准，不能相加作为理论下界。普通单次启动、按进入次序分配任务的原型，在 M=24 的 mHC 79 seam 为 2.010884 ms，WO-A 40 层为 1.718399 ms；隔离状态缓冲在 capture 前初始化。见 [启动与读带宽](weight_bandwidth.log)、[mHC](mhc_ticket_cold.log)、[WO-A](wo_ticket_cold.log)。

## dp0 混入 prefill 与图外开销

对历史 cand_wave4_tra109v4/m1_wave4_aux 中八份 trace 用 rank 内 correlation id 匹配 graph，按设备首末 kernel 时间测量。dp0 step_0 为纯 decode，前一 Draft 结束到 Target 开始相隔 0.652 ms。step_1 为 execute_context_1(6)_generation_4(24)，同一窗口为 18.809 ms。窗口内有 55 次 index_put 合计 3.9804 ms、HtoD 0.8658 ms、DtoH 0.7287 ms、一次清零 KV 块 0.8581 ms。这些是局部设备时间，剩余时间还包括主机侧准备及空档。dp1 同时保持纯 decode，Target 从 42.519 延至 61.519 ms，其中最长的 ncclDevKernel_Generic_4 为 18.110 ms。其余 rank 的按卡值见 [时序审计](trace_cycle.log)。trace 将等待定位到 collective，不能仅凭该符号指定具体 DeepEP 内部 barrier。

**最小调度实验**：使用现有 --prefill-schedule-interval 2 与默认 1 做 DP8 同负载 A/B。DPEngineCoreProc 使用各 rank 对齐的 step_counter；非 cadence 步通过 Scheduler.schedule(throttle_prefills) 推迟 prefill。已有运行中 decode 且未触及 prefill 容量边界才 defer，空闲后首步正常接收。孤立 prefill 仍要执行，可能移到下一节拍，TTFT 可多等一个实际调度步。记录 step_counter、各 rank 的 running/waiting、prefill capacity bound、admission 和第一个 collective 的到达差，并比较 TTFT P95、TPOT 均值/P95 及 ITL P95。此次样本相对稳态多 18.157 ms，只有合并 admission 或把准备移出关键路径才可能回收该次差值，不能据此承诺每步收益。此处未改 scheduler。

dp0 的纯 decode 前置窗口有 21 次 DtoD（step_0 0.0968 ms），Target 起点至下一 Target 起点的整周期有 27 次（step_1/2 各 0.1357 ms）。SWA 可以消除每个命中 builder 的两次 ragged buffer copy；其他 metadata 和跨阶段拷贝仍存在。历史服务启用 VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random，模拟器产生随机打分、排序和单位权重。step_0 有 41 次 float fill（0.1964 ms）和 40 次 uniform kernel，不能将整组 fill 和 Draft sort 列作真实路由收益。40 次 BF16 add（0.1739 ms）处于 routed/shared 合并后，跨层推迟会遇到 Engram 在两个 mHC 子步骤之间读取完整 residual，以及末层/辅助 hidden-state 消费。当前补丁未删这些 add。

## 复现

在本交付目录依次执行下列命令。构建与单卡脚本共用 lane 内的卡锁，在每项编译或测量前检查 HCU[6] 利用率为 0%。`build_base.sh` 在隔离 overlay 中链接 lightop.libs，候选库的临时切换仅作用于该 overlay。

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
```
