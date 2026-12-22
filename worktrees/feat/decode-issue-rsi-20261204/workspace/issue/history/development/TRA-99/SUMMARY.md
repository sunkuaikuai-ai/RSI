# TRA-99 Decode DeepEP low_latency

**状态：离线交付完成，待单卡 Graph mock 与 8 卡整机验证。** 补丁默认关闭，提供一个 shared experts 调度候选和两个合并 DeepEP launch 的候选。实测基线为 **15.8027 ms**，HCUSim 给出的目标区间为 **5.01–8.0 ms**。本轮未取得候选性能数据。

| 范围 | 核对对象 |
|---|---|
| vLLM-HCU lane / 主仓基线 | `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5` |
| Adapter DAS lane / 主仓基线 | `a625e68f65b3170516321d0a6d7059124a37c7a8` |
| 只读 Core 源码 | `opt-aiopt1086-1202/vllm` 的 `c440c089fe9621c5b03e1618cf86a13e95de8bf1` |
| 只读 DeepEP 源码 | `data/reference/codebase/DeepEP` 的 `5926bb02fa64fded2bfde117e3eb50356f87caf6`。基线容器内 DeepEP wheel 的构建 SHA 和二进制仍需在整机验证时确认。 |
| 只读 RSIPod 源码 | `rsibox` 的 `bd7ac16d481190080b712659d080427b2d3476f0` |

## 基线 Trace

按 CPU annotation 的 External ID **39938** 定位 target `hipGraphLaunch` correlation **80989**，再按 correlation 收集三个 GPU stream 的 kernel。这样能保留 stream 688 上的第一层，并排除后续 draft graph launch **81738**。dp2 主干 GPU annotation 为 **65.612210 ms**。同目录保存的 profile 命令为 **131072 ISL / 128 OSL / N=96 / C=12 / seed=0**。同一批归档里的其他压测形态应按各自的命令和 Trace 比较。[dp2 Trace](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/torch_profiler/dp2_pp0_tp0_dcp0_ep2_rank0.1796575684797523204.pt.trace.json.gz) · [profile 命令](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/prof_client_cmd.txt)

| target kernel | 次数 | send | recv | 合计 |
|---|---:|---:|---:|---:|
| `deep_ep::internode_ll::dispatch<5120, 1, 0, 16>` | 80 | 1.3678 ms | 4.4707 ms | 5.8385 ms |
| `deep_ep::internode_ll::combine<false, 5120, 16, 16>` | 80 | 5.7952 ms | 4.1691 ms | 9.9642 ms |
| 合计 | 160 | 7.1630 ms | 8.6398 ms | 15.8027 ms |

- 每类各有 78 次落在 stream 133、2 次落在 stream 688。按同一 stream 的每层 launch 顺序配对，dispatch 两阶段在 Trace 精度内相邻。combine send 结束到 recv 启动的间隔合计 **3.4661 ms**，每层中位 **86.7 µs**。其间有 80 次 `scaled_mm_kernel`、40 次 per-token INT8 quant 和 40 次 SwiGLU clamp quant，对应 shared MLP。
- target graph 还有 1 次 `clean_low_latency_buffer`，**0.2781 ms**。独立 draft graph 有 6 次 dispatch、6 次 combine 和 1 次 clean。统计 target 候选时应单独记录这两次 graph launch。
- 两个 recv 阶段合计约 **8.640 ms**，其中可能包含等其他 rank 的时间。Trace 能量出 kernel 区间和 launch 间隙，无法拆出 IPC 传输、轮询与内部 barrier 的各自时长。

## 调用链和 Graph 顺序

以下 Core MoE 相对路径以 `vllm/model_executor/layers/fused_moe/` 为根，Plugin 路径以 `adapter_extension/src/hcu_vllm_das/` 为根。Core 行号基于表中的只读提交，Plugin 行号基于 TRA-99 lane。

| 环节 | 路径与控制点 |
|---|---|
| 模型与量化 | Core `models/deepseek_v41/amd/model.py:86` 的 V4.1 MoE 复用 ROCm V4 MoE，构造 draft 时使用 128 experts、top-k 3。Core `models/deepseek_v4/amd/model.py:698` 构造 `reduce_results=False` 的 shared MLP，`:749` 把 shared MLP 与 gate 交给 `FusedMoEFactory`，`:787` 进入 forward。Plugin `quantization/ct_w4a8.py:64` 和 `:128` 选择 `HcuCTW4A8MoEMethod`。Target CT INT8 shared MLP 的 HT 专用融合在 `shared_expert_int8.py:19`、`:38` 筛除 LL。 |
| 准备对象与 dispatch 容量 | Plugin `quantization/ct_w4a8_method.py:69` 构造 `FusedMoEKernel`。Plugin `moe/ct_w4a8_runtime.py:144` 调 Core `all2all_utils.py:250`，把 native prepare 替换为 `HcuCTLLPrepareAndFinalize`，保留 buffer、容量和路由表。共享 IPC 准入、缓存键和清理见 `dspark_ll.py:19`、`:35`、`:96`、`:123`。Target 384 experts / top-k 6 用 INT8，draft 128 experts / top-k 3 用 BF16 wire 再做 per-token INT8 receiver quant。两者用同一 native buffer，模型入口各记录一次对应布局的 clean。 |
| Router 与 shared 策略 | Core `runner/moe_runner.py:869` 先判断 shared 的 aux 路径，再运行 gate。 `:616` 处理 `NO_OVERLAP`，`:630` 做 Top-K，`:637` 经 `routed_experts.py:1379` 调 Plugin `HcuCTW4A8MoEMethod.apply`。Core `fused_moe_method_base.py:42`、`modular_kernel.py:1730` 和 `prepare_finalize/deepep_ll.py:222` 使该 prepare 选择 `MK_INTERNAL_OVERLAPPED`。Core `runner/shared_experts.py:120` 按 safety gate → MK → aux stream → 串行选择；aux 分支的 fork、join 和输出消费见 `:142`、`:163`、`:173`，MK 分支在调用方的 current stream 执行。 |
| Dispatch 与 routed experts | Core `modular_kernel.py:1276` 调 Plugin `moe/ct_w4a8_prepare.py` 的 `prepare_async`，得到 `hook, receiver`。Base 传 `async_finish=False, return_recv_hook=True, quant_group_size=0, fp8_round_scale=False`，在 `handles[dbo_current_ubatch_id()]` 记录 handle。非 DBO 紧接着调用 hook，再读 receiver。Core `modular_kernel.py:1563` 进入 Plugin masked experts，`moe/ct_w4a8_runtime.py` 的 `HcuCTMaskedExperts.apply` 用 GPU counts 约束两次 GEMM 和激活量化。 |
| Combine 与输出 | Core `modular_kernel.py:1458` 调 native `finalize_async`，由 `prepare_finalize/deepep_ll.py:368`、`:408` 用同一个 handle、Top-K IDs/weights、`async_finish=False, zero_copy=False, return_recv_hook=True, out=output` 发射 combine send。Base 在 send 与 recv hook 之间运行 shared experts，再调用 receiver。Core `runner/moe_runner.py:645` 仅对 Core aux 模式等待，`:650` 取出并清空 shared slot，`:789` 相加。DBO 下两个 hook 都走 `dbo_register_recv_hook` / `dbo_yield`，见 `modular_kernel.py:1297`、`:1477` 和 `v1/worker/ubatching.py:181`。 |
| FULL 录制与 replay | Core `v1/worker/gpu/cudagraph_utils.py:440` 建 capture 环境，`:496` 在专用 stream 内录制。V2 FULL 的模型内层 forward 传 `CUDAGraphMode.NONE`（`:502`、`:754`）。Plugin 通过实际 stream capture 状态、context 和桶位准入，过滤 PIECEWISE。Core `distributed/parallel_state.py:675`、`:712`、`:1695` 给 TP/PP/DP 复用已同步的 capture stream。Replay 执行图里的 GPU 节点。 |

配套 Python 中，`vllm_hcu/model_executor/layers/fused_moe/deepep_runtime.py:716` 和 `:732` 是另一套 HCU LL ABI 适配，`vllm_hcu/distributed/device_communicators/framework_runtime.py:164`、`:221` 属于 framework manager 适配。当前 IFB 由 `ifb/runtime.sh:67` 加载 `hcu_adapter`，CT 路径走 `adapter_extension` 的 factory。Adapter DAS 的 `hcu_adapter/bridges/sglang_deep_ep.py:20` 是 SGLang 的 ABI bridge，`:86`、`:105` 向下传 hook、async、量化参数。 `hcu_adapter/bridges/_deepinfer/deep_ep.py:20` 为 DeepInfer 选装 EPBuffer provider。指定 LightOp Python 源码的 `moe_fused_gate.py:118` 是 gate 路由入口。本轮改动落在 target CT LL Plugin。

## 优化策略

环境变量 `HCU_DSV41_LL_DISPATCH_MODE` 在录制 forward 时读取，忽略首尾空白及大小写，未知值报错。候选限定已有模型入口 clean 的单机 legacy IPC、DP8/EP8、384 experts 的 target CT LL prepare，排除 DBO、ubatching、PIECEWISE、eager 和非配置桶。移动 shared experts 的两个模式还要求 Core 当前选择 `MK_INTERNAL_OVERLAPPED`。保留同一 native handle、Top-K 路由、wire 格式、接收布局和合并输出。

代码入口位于 `moe/ct_w4a8_runtime.py:176`（factory 准入）、`quantization/ct_w4a8_method.py:96`、`:133`（shared 调度与录制准入），以及 `moe/ct_w4a8_prepare.py:25`、`:236`、`:320`（开关和 native 调用）。

| 值 | target 每层顺序 | 验证预期 |
|---|---|---|
| `off`（默认） | dispatch send/recv → routed GEMM → combine send → shared MLP → combine recv | 80 dispatch + 80 combine |
| `shared-during-dispatch` | dispatch send → shared MLP → dispatch recv → routed GEMM → combine send/recv | 80 + 80。让本地 shared MLP 填入等其他 rank IPC 信号的时间，净收益取决于跨 rank 到达差和失去的 combine 间隙。 |
| `fused-dispatch` | fused dispatch → routed GEMM → combine send → shared MLP → combine recv | 40 + 80。省一次 dispatch kernel launch，legacy fused kernel 增加设备内 grid barrier 与 native stream 事件边，耗时需实测。 |
| `fused-combine` | dispatch send → shared MLP → dispatch recv → routed GEMM → fused combine | 80 + 40。相对于 `shared-during-dispatch` 单独测 combine launch 合并的收益。 |

- Shared 移位沿用现有模块、输入、输出槽和 current stream。Native send 与 recv hook 仍绑定同一 stream。MLP 仅读 target hidden states 和本地权重，输出独立于 IPC receive/专家 workspace。作用域以具体 prepare 实例为键，退出时恢复 ContextVar。回调异常时仍提交原 recv hook，若后续路由专家报错则清理已发布的 shared slot。Graph 重录建立的是 GPU 节点顺序。参考 DeepEP 的 `tests/test_low_latency.py:264`、`:272` 也在 send 与 hook 间放入同流 GEMM。
- 合并 launch 走 DeepEP 原生 `return_recv_hook=False, async_finish=False` 路径。Native comm stream 先等 current stream，发一次 `SEND|RECV`，current stream 随即等 comm stream。 `event.hpp:20`、`:65` 使用预建 stream 和设备事件 record/wait。依赖边覆盖输入写入、通信、输出使用及后续 workspace 重用，插件无新增 host 等待、通信流、event 或 `record_stream`。此处源码合同由 `csrc/deep_ep.cu:1718`、`:1881`、`:2003`、`:2095` 支持，仍需核对生产 wheel 的 HIP capture/replay。
- 当前没有将 shared MLP 放到另一个长期并发的 stream。Legacy combine recv 在 `csrc/kernels/internode_ll.cu:1040` 轮询远端，在 `:1062` 进入全 grid barrier，kernel 在 `:1251` 以 non-cooperative 方式发射。合并 dispatch 在 `:586` 同样有 grid barrier。额外的并发 kernel 可能带来 CU 驻留和调度竞争，静态分析无法确认目标架构上各 rank 的进度保证。

## 其余开销和定位方案

| 项 | 证据与下一轮验证 |
|---|---|
| `zero_()` 与清理 | `csrc/deep_ep.cu:1718`、`:1992` 有内部 `torch::zeros`，`csrc/kernels/internode_ll.cu:46` 使用 grid counter。 `:571`–`:588` 处理 per-expert workspace 和 receive counts。现有模型入口 clean 在 `dspark_ll.py:71`，native `csrc/kernels/internode_ll.cu:179` 处理两份信号区并包含设备侧 barrier。Trace 的通用 INT32 fill 无法仅凭 kernel 名逐个归属。若仍是热点，按 Native API 调用关联 fill，并核对不同桶及 target/draft 交替的计数器与布局生命周期。 |
| `contiguous()` / ID cast / `record_stream` | Plugin CT dispatch、Core LL finalize 的热路径没有独立 `contiguous()` 或 `record_stream()`。Core `deepep_ll.py:148` 向 router 请求 INT64，基线 Trace 的 Top-K kernel 输出模板含 `long`。DTK C++ 在 `deep_ep.cu:1689`、`:1960` 断言连续布局和 INT64 IDs。 `global_to_physical` 非空时 prepare/finalize 各有一次索引映射，应先在对应放置策略下证实两次 kernel 再评估可共享性。 `buffer.py:1203`、`:1281` 的 `EventOverlap` 张量保活用于 `async_finish=True`。 |
| 容量及 buffer | `dspark_graph.py:76` 的 `query_rows=max(active*query,budget)`。归档日志行 38、43 给出 budget=256、每请求 draft query=5、active=51，故 max(255,256)=256。Graph 最大桶 252，某层实际 M=42 不改变 eager / mixed 的 256 合同。EP8 接收 extent 为 2048，target 48 local experts / draft 16。 Core `distributed/device_communicators/all2all.py:327` 用该容量、H5120、EP8、384 experts 算 RDMA size hint，以 48 local experts 作 QPs，NVL bytes 来自 `VLLM_DEEPEP_BUFFER_SIZE_MB`。任何容量 A/B 都要重新协商调度上界、分配和 capture，复核 IPC 缓存键、layout 地址及 252/256 边界。 |
| IPC / MNNVL / transport | Core manager 在 `all2all.py:357` 传 `allow_nvlink_for_low_latency_mode=True` 和 `allow_mnnvl=VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL`。参考 DTK `buffer.py:64` 将后者标记为 unused，实际 MNNVL/IPC 选择见 `:107`–`:125`、`:156`–`:177`；P2P allow 映射到 `DUSHMEM_DISABLE_P2P`。 `:235`–`:250` 对 EP≤8 禁用 layered，和归档的 legacy kernel symbol 一致。保留现有开关。测传输时保存每 rank 拓扑、实际 backend 和生效的 ROCSHMEM 参数。legacy 内核 dispatch / combine CU 配置见 `internode_ll.cu:703`、`:1211`，由 native 几何和设备决定。 |
| FP8 scales / zero-copy / combine SBO | Core 原始 FP8 路径在 `prepare_finalize/deepep_ll.py:294` 下传 `round_scale/use_ue8m0`。DTK 对 `quant_type=3` 要求 group 128 + round scale，见 `deep_ep.cu:1780`。当前 CT target wire 是 INT8，draft BF16。零拷贝 staging 在 `deep_ep.cu:2178` 返回按消息 stride 的 `from_blob`，与当前连续 masked GEMM 输出及 native combine 的连续输入契约不同。Combine SBO 在 `:1938` 要求专用 count、完成信号及 launch 参数。后续如有 native 内核协作，再对其 workspace、地址、位宽和 replay 生命周期做端到端验证。 |

## RSIPod

先在测试部署中装载补丁并用 `off` 启动。热切目标为 worker 已加载的 **`hcu_vllm_das.moe.ct_w4a8_prepare.ll_dispatch_mode`**，以实际模块文件的 `base_hash` 和该函数首行绑定 `targets`（本补丁为 `[["ll_dispatch_mode", 25]]`）。事务把函数体改为直接返回某候选字符串，`on: ["worker"]`，`rebuild: ["recapture"]`，`recapture: {"modes": ["FULL"]}`。所有 8 个 DP worker 同时重录，核对 receipt 中各 rank 的 FULL 桶和实际 kernel 次数。环境变量改动及 Python 函数替换都需要重录已有的 FULL 图。未加载补丁的进程需要先完成部署和 prepare 构造。

性能回退可对成功的事务执行 RSIPod undo，核对旧函数与旧图恢复，也可以用相同的 worker 事务返回 `off` 后重录。发生 capture 失败时保留事务 receipt，按照 DP 控制端的 hold/rollback 状态核对整组一致性，再恢复请求。 `repos/vllm/livelab/adapter/dp.py:61` 校验事务形状，`:141` 聚合所有 worker 的 recapture，`adapter/recapture.py:212` 使用 V2 FULL 路径。离线用本地 `kernel.swap.analyze` 验证了策略切换只定位到目标函数。未执行线上 worker 事务。

## 验证与交付

- [vllm-hcu.patch](vllm-hcu.patch) 仅含 lane 的三个 Plugin Python 文件。已对主 `vllm-hcu` 运行 `git apply --check`，已运行 `git diff --check`。 `adapter-das` 及两棵主工作树没有改动。
- [test_tra99.py](test_tra99.py) 已通过 CPU mock 的 7 项测试和 `python3 -m py_compile`。脚本执行只读 Core 的 Modular Kernel prepare/finalize、native LL finalize 和 SharedExperts 输出行为，用 mock 替代 DeepEP、routed expert math 和 GPU。已覆盖 20 桶 × 4 模式的数值及调用顺序、factory 准入、环境解析、回退、异常后 hook 和 scope 清理、shared 输出释放。可选 `--cuda` 用单卡 PyTorch 图和 mock 的 event fork/join 验证 replay，原生 DeepEP/HIP IPC 需要 8 卡。

在本产物目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 test_tra99.py
python3 -m py_compile test_tra99.py
# 后续获准使用单卡且有 PyTorch 时
python3 test_tra99.py --cuda
```

## 后续 8 卡 A/B

1. 在专用 8 卡验证环境固定 Core、Adapter、DeepEP/DTK、Torch 和模型权重。使用归档的 TP1/DP8/EP8、dspark5、20 个 Graph 桶、budget=256 和原 IPC 参数。保存各 rank 的 wheel 版本、模块源文件及哈希、IPC 模式和 buffer 所有者。服务起好后先跑 `off`，确认 target 和 draft 的布局切换、20 桶录制和重复回放。
2. 逐个开启候选，先做同轮精度。覆盖各桶、DP token 不均衡、空/填充 rank、接近容量上限、target/draft 来回切换；对拍固定请求的 token IDs、可见文本、完成/失败和输出 token 总数，记录完整 HumanEval 164。Capture 失败、hang、非有限结果或数值回归时回退 `off`。
3. 通过精度后，独立跑无 profiler 的 P95 TPOT A/B，固定 benchmark 的 seed、并发、输入输出长度、warmup 和样本量。另跑与归档 `prof_client_cmd.txt` 同口径的 profile 来比较 dp2 同形状，并采全 8 rank。按 launch correlation 分开 target/draft，在 target 比较 80/80、40/80、80/40 三种 kernel 计数，报告 dispatch、combine send/recv、shared GEMM gap、comm stream waits、GPU graph wall time。对 `fused-combine` 增加 `shared-during-dispatch` 作为对照。发送时间差用同一可对齐的时间基准衡量，各 rank 独立 Trace 的本地时间戳须先验证能跨 rank 比较。
4. 若合并阶段后仍明显高于 8 ms，用 DeepEP 原生 LL 测试固定 rank 路由（均匀与偏斜各一组），保持 H5120、top-k 6、384 experts、EP8、capacity=256，比较 hook on/off。需要拆 combine 等待时，在诊断窗口用 `low_latency_combine(..., combine_wait_recv_cost_stats=...)`，按 wheel C++ ABI 分配 device INT64 stats。参考 `deep_ep.cu:1984` 断言是一维 `num_ranks`，读回放到图和计时区间之外。设备侧采样点在 `internode_ll.cu:1045`–`:1059`。随后结合各 rank route histogram、信号到达分布和实际 CU occupancy，定位剩余时间来自 rank skew、IPC copy、轮询或 grid barrier。
