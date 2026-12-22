# TRA-106 Decode 离线交付

**状态：Markov 和 Engram 查表候选已导出补丁，待 nmz16 单卡验证。Quant 和 fill_zeros 完成接口核查，服务路径保留原实现。**

## 基线与核查

主仓与 lane 基线一致，vllm-hcu 为 `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`，adapter-das 为 `a625e68f65b3170516321d0a6d7059124a37c7a8`。只读 LightOp 为 `c43e7fc76f18a756079a44505bd21cf950075860`，用于核对 Core 接口的本地副本为 `647b570b130d2bc2694336dcd958cfe0d15d4288`。镜像中实际可用的二进制入口由部署环境决定。

在 dp2 的 `execute_context_0(0)_generation_7(42)` 中选取 External ID `39938`。主流 133 的标注时长为 **65.612 ms**。按 target Graph correlation `80989` 合并各流的 kernel 时长，复核了 40 次 `_grouped_int8` **1.547 ms**、130 次 `per_token_dynamic_quant_int8` **0.937 ms**、104 次 `FillFunctor<int>` **0.583 ms**。Engram 有一次哈希 **13.599 µs**、两次查表合计 **39.037 µs**、两次 post-WKV 合计 **22.078 µs**。这些是 kernel 时长之和。结束后至尾部最后一次输出写入约 **6.27 ms**，其中 draft Graph correlation `81738` 的五步 Markov 从 anchor 索引到最后一列 draft token 写回占 **0.851 ms**。其中五次 INT8 投影合计 **381.114 µs**，五次 BF16 add 和五次 argmax 合计 **372.470 µs**。[dp2 Trace](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/torch_profiler/dp2_pp0_tp0_dcp0_ep2_rank0.1796575684797523204.pt.trace.json.gz)

| 子项 | 源码结论与接入 |
| --- | --- |
| Markov，目标 CT W4A8 checkpoint | 同轮启动日志确认 `model.markov_head.markov_w2` 走 channel INT8。CT finalize 后 W2 为 INT8 `[256,129280]`，通道 scale 为 FP32。W1 是 BF16 embedding `[129280,256]`。补丁保留 `model.markov_bias` 的动态量化和 GEMM，复用现有 Triton pointwise 将 BF16 add、分段 top-1、输出列写回和下一步 embedding gather 串在同一条流上。相等值和 NaN 采用最小 token ID。准入为 gfx938 64 CU、TP1、rank 256、五步 full-vocab greedy、`1 <= bs <= 42`，并用加载后的权重对拍原 speculator 循环。概率路径、置信度、acceptance estimator、watermark、重映射及 top-k 继续由原路径处理。[启动日志](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L614) · [准入](../_lanes/TRA-106/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_greedy_admission.py#L42) · [pointwise](../_lanes/TRA-106/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_greedy_pointwise.py#L18) |
| Markov，LightOp GEMV / FP8 | `markov_gemv_add_argmax` 适用于 BF16 的 W2 `[V,256]`、latent `[B,256]` 和 BF16/FP32 logits `[B,V]`，接受 step 切片的行间距。补丁只为通过加载后对拍的 BF16 未量化 head 接入该算子，范围为 `B=1..4`，服务门控要求 BF16 logits。该 API 仍会生成完整 corrected logits。FP8 partials 要求两张 E4M3FN 表及两组 FP32 row scales，`B=1..32`，按 FP32 加法归约，现有 CT 动态 INT8 投影与 BF16 add 不满足这组契约。compact/merge 只处理 FP8 partials 的 score/ID pair。保留原 checkpoint dtype 和布局。[LightOp Markov 接口](../../../../../../prefill-e2e-20261205/lightop/python/lightop/sampling/markov.py) · [BF16 接入](../_lanes/TRA-106/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_greedy_admission.py#L221) |
| Engram 查表 | 脚本使用 `cpu_offload=true, dp_shared_memory=false, embedding_across_dp=true`。启动日志记录两个表各约 **11.80 GiB/rank** 的 pinned host allocation，层为 1 和 14。表在 host，GPU 查表读取 UVA 地址，staging、投影和 gate 在设备执行。新入口从 Core 的 `_storage()` 获取真实设备视图，在现有本地 head slice 上调用 `engram_gather_owned_fp8`，把 BF16 结果写回原持久 staging。权重必须为 contiguous E4M3FN `[N,256]`，scale 为 UE8M0 字节 `[N,8]`。同样支持 HBM 本地分片。EDP gather/restore、stream/event 和后续 WKV 保留。packed UINT8、排序、peer rows、共享内存、末端 pad head 和编译中的 fallback 保留原路径。LightOp 加了一次 BF16 copy，且没有 Core background grid 限额，目的机的净收益要实测。[服务参数](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/serve_d.sh#L134) · [host allocation](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L476) · [查表接入](../_lanes/TRA-106/vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_engram_lightop.py#L22) |
| Engram hash | LightOp fixed-block 模式用 `t // block` 和 `[B,3]` 原始 token history，输出 INT64 hash 和 predecessor，局部 PAD 规则固定。Core 用 `query_start_loc`、position、lookback/dead mask 和可选 slot cache，输出 INT32 hash。连续 Decode 桶并不能证明实际 batch 的每行都等价。服务保留 Core hash，脚本对 LightOp fixed-block 契约做独立对拍。[Core hash](../../../../../../prefill-issue-rsi-20261204/vllm/vllm/models/deepseek_v41/common/engram.py#L521) · [LightOp hash](../../../../../../prefill-e2e-20261205/lightop/python/lightop/engram.py#L10) |
| Quant 和 grouped INT8 | Trace 中的 130 次调用已经是 LightOp 动态 per-token INT8 kernel。该入口接受 BF16 当前激活，产出 INT8 token codes 和 FP32 scale，smooth=1 的零行 scale 为 0。 `rope_per_token_quant` 接受三维 head 张量及 position/frequency，INT8 使用 half-away 和 1e-10 floor。 `scale_per_token_quant_int8` 接受三维 INT32 accumulator、token/group scale 和 FP32 channel scale，在 BF16 round 后跨组做 RNE。现有 `_grouped_int8` 在寄存器内完成 INT32 accumulate 和 scale，公开结果是 BF16，接入后者需要新增 accumulator 输出并重新核对下游，当前没有直接替换点。保留现有量化，TRA-105 继续拥有 SwiGLU、RoPE/InvRoPE 和 RMSNorm 融合。[LightOp transforms](../../../../../../prefill-e2e-20261205/lightop/python/lightop/quant/transforms.py#L56) · [grouped INT8](../_lanes/TRA-106/adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py#L13) |
| fill_zeros | Trace 的 `FillFunctor<int>` 为 INT32。LightOp `fill_zeros` 只分派浮点、FP16 和 BF16，写固定长度向量，尾部没有逐元素写掩码。Graph replay 的 kernel 名称也不能证明 104 次的写入值都为零，部分调用紧邻 dispatch/combine 和 ragged metadata。保留原写入。单卡脚本检验 INT32 被拒绝，并在 256 对齐列上对拍浮点清零及 replay。[LightOp native fill](../../../../../../prefill-e2e-20261205/lightop/csrc/kernels/fill_zero.cu#L109) |

## 开关、FULL Graph 与 RSIPod

| 环境变量 | 缺省 / `0` | `armed` | `1` |
| --- | --- | --- | --- |
| `HCU_DSV41_TRA106_MARKOV` | 原 DSpark 逻辑 | 加载后对拍，准入成功则在原 DSpark capture 入口预录 Base 和候选两套 FULL 图，默认 replay Base | 同样预录，并对准入的桶选择候选。超限桶记录原分支 |
| `HCU_DSV41_TRA106_ENGRAM` | 原查表 | 绑定兼容的 owned FP4 decoder 实例，静态条件符合时准备 LightOp 入口，运行 Core 查表 | 对合格的 BF16 staging 查表启用 LightOp，每 rank 限 `M <= 252` 对应的 EDP gather 容量 |

Markov 的两套图使用同一 worker 上的原 DSpark capture、query manager 和持久 IO。实装会增加草稿图录制次数和 graph executable 开销。RSIPod 当前 R1 `_vllm_v2_engine` 绑定的是 target manager。已经通过 `armed` 或 `1` 录好两套图的 worker，使用 DP worker Python 事务替换 `hcu_vllm_das.dspark_greedy_admission.tra106_markov_enabled` 的函数体，返回 `True` 启用，返回 `False` 或 undo 回退。图选择发生在 Python replay 入口，保持两套已录图即可完成切换。所有 DP ranks 同步提交。确认启动日志中各 rank 的 Markov preflight 通过。目标源为运行中的模块，计划依据其原始 `base_hash` 和 `targets: [["tra106_markov_enabled", 17]]`、`on: ["worker"]`。[DSpark 录制与 replay](../_lanes/TRA-106/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_greedy_admission.py#L246) · [RSIPod target recapture](../../../../../rsibox/repos/vllm/livelab/adapter/recapture.py#L212)

Engram 在加载补丁并以 `armed` 或 `1` 启动过的 worker 上，使用 DP worker Python 事务替换 `hcu_vllm_das.v41_engram_lightop.tra106_engram_enabled`，返回 `True` 或 `False`。计划取 live source 的 `base_hash`，使用 `targets: [["tra106_engram_enabled", 12]]` 与 `on: ["worker"]`。如果 target 已运行 FULL 图，事务带 `rebuild: ["recapture"]` 与 `recapture: {"modes": ["FULL"]}`，在 DP 间隙重录所有 FULL 桶。更新 target 其他已经内联查表的图时也需重录相应模式。undo 恢复原函数及对应图。环境变量用于部署和启动，既有进程的 RSIPod 切换以前置装载和绑定为准。[Engram 实例绑定](../_lanes/TRA-106/vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_engram_lightop.py#L58) · [RSIPod DP recapture](../../../../../rsibox/repos/vllm/livelab/adapter/dp.py#L141)

## 单卡验收入口

在 nmz16 的目标镜像内，使用包含本补丁的插件和具备所需 native symbol 的 LightOp wheel，从本产物目录运行

```bash
HIP_VISIBLE_DEVICES=0 \
PYTHONPATH="../_lanes/TRA-106/vllm-hcu/adapter_extension/src${PYTHONPATH:+:$PYTHONPATH}" \
python3 test_tra106.py
```

脚本跑 CT Markov `bs=1,7,14,42` 的五步精确 token 对拍，以及 BF16 LightOp 的 `bs=1..4`。其余项目覆盖服务的全部 20 个桶 `M=6..252`。Engram 使用真实 Core lookup 对拍模拟 EDP8 head slice 上的 HBM 和 pinned/UVA 数据。所有比较走 eager 和改变输入后的 CUDA Graph replay，并以成对 CUDA Event 统计 replay 时延。Quant、hash 和浮点 fill 的基准用于独立契约验证。脚本逐项记录 PyTorch 峰值 allocated 和 reserved bytes，任何一项达到 3,000,000,000 bytes 即失败。脚本读取的 PyTorch 峰值不包含 HIP 运行时开销。可用 `--section markov engram --buckets 6 42 252 --replays 20` 单独验收两条候选路径。

## 已完成的离线验证

- `python3 -m py_compile` 校验脚本及五份插件文件，`--help` 可在未安装 torch 的本机运行。
- 两个 RSIPod 目标函数均通过 `kernel.swap.analyze` 的纯文本验证。CPU mock 验证了 DSpark 两套 graph map 的选择、切回及无 FULL 桶回落。
- `vllm-hcu.patch` 对主仓通过 `git apply --check --whitespace=error-all`，并通过本 lane 的反向 apply check。两个 TRA-105 patch 均可通过在本 lane 的 `git apply --check`。adapter-das lane 无改动。
- 主仓的两个 Git 工作树保持干净。本轮无 GPU 执行，设备对拍、显存实测、单卡耗时、服务 FULL replay 和 RSIPod 实际事务均待验收。
