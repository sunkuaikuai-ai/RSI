# TRA-84 · Compressor KV/score GEMM

**离线止损。** rank0 trace 复现三笔慢 GEMM，共 18.063 ms。拆成两个 512 列的 FP32 输出 GEMM 有可测假设，现有证据仍无法确认 gfx938 对该形状的选核、FP32 累加行为和 ≥5 ms 净收益。本轮交付 trace 与 CPU 数学对拍，暂缓冻结 RSI 替换模块。[Trace 审计](trace-audit.json) · [CPU 对拍](split-n-cpu.json)

## Trace 归因

原始 gzip SHA-256 `a26bd0df7ff185808d1df343de33dad950bcbdf9911a0c80b90ee0fcf8ebfd8d`。在该文件中，`Ev Idx=1008042` 对应 rank0 worker 的 `monotonic`，发生在目标 `execute_context_6(32768)_generation_0(0)` 前约 43.343 ms。原始数组下标 1008042 对应 `shm_broadcast.py(206): wait`，两种索引相差 61 个事件。以 worker 线程内的 step 区间定位，按 `attention.py(1003): compressor_kv_score` → `aten::mm` → `hipExtModuleLaunchKernel` correlation → GPU kernel 关联，避免将同名的调度进程区间混进来。[原始 trace](../../../../ifb/p/test_prof_p/20261205_082152_fMa4FR/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796430623358507395.pt.trace.json.gz) · [提取脚本](audit_trace.py)

| GPU 开始时间，相对步首 | 耗时 | correlation | Kernel tile / ISA | Trace grid |
| ---: | ---: | ---: | --- | --- |
| 96.434 ms | 6.020793 ms | 154781 | `128×64×16 / ISA000` | `2048×64×1` |
| 252.265 ms | 6.020153 ms | 168397 | `128×64×16 / ISA000` | `2048×64×1` |
| 409.712 ms | 6.022553 ms | 182345 | `128×64×16 / ISA000` | `2048×64×1` |
| 560.418 ms | 0.188798 ms | 196159 | `128×128×32 / ISA938` | `1024×32×1` |
| 562.568 ms | 0.106239 ms | 196796 | `128×128×32 / ISA938` | `1024×6×1` |

三个慢区间在该 rank 的记录中没有和其他流 kernel 重叠。其他三个 32768 token step 的慢 GEMM 总和为 18.058–18.062 ms。短的 6656 token step 有对应三笔，共 4.952 ms。Profiler 记录中这批慢 GEMM 的输入维度和 stride 字段缺失。表中 grid 为 trace 原值。[关联结果](trace-audit.json)

## 单层形状和可选改动

- 当前 Core 的 ROCm subclass 进入 `DeepseekV4Attention._run_parallel_input_projections`，再调用 `torch.mm(hidden_states, compressor.fused_wkv_wgate.weight.T, out_dtype=torch.float32)`。`fused_wkv_wgate` 关闭量化、禁用 TP 分片、无 bias。原始运行配置采用 BF16。依源码，输入为 `[M,K]`，权重存储 `[N,K]`，其 `.T` 将连续权重解释为 `[K,N]` 视图。比值 2 通过一笔 GEMM 同时产出 512 列 KV 与 512 列 gate，比值 1 只有 512 列 KV。权重转置处是 view，目标帧内未观察到额外拷贝 GPU kernel。PCP8 的 32768 token profile 报告每 rank 4096 行，慢 kernel 的 tile/grid 与 `M≈4096,N=1024` 一致，第一笔快 kernel 与 `M≈4096,N=512` 一致。`K` 从模型配置读取，本地 DSV4.1 40 层 LayerSplit fixture 用 `K=5120`，CPU 试验沿用此值。原始 trace 没有 checkpoint 配置字段。[Attention 源码](../../../../../../../../vllm/vllm/models/deepseek_v41/attention.py#L981) · [Compressor 源码](../../../../../../../../vllm/vllm/models/deepseek_v41/compressor.py#L279) · [DSV4.1 fixture](../../../../../vllm-hcu/tests/vllm033/test_layer_split_migration.py#L48) · [原始服务日志](../../../../ifb/p/test_prof_p/20261205_082152_fMa4FR/vllm_server.log)
- 三笔慢投影相隔约 156–158 ms，处于不同层的依赖链。每次用当前层 hidden 和独立权重，KV/score 被当前层消费。跨层堆叠 `bmm` 会提前要求后续层的 hidden。KV 与 gate 已合并，复用隐层或输出会改变模型语义。合并 Q/KV 主投影还会混合现有量化路径、FP32 输出和独立流。在现有 Python 热更面中，价格最低的是按 **N** 拆为两个同 K 的 512 列输出并拼回原布局。[ROCm 路径](../../../../../../../../vllm/vllm/models/deepseek_v41/amd/rocm.py#L669)
- 拆 N 保留完整 K 和 FP32 输出。以 CPU FP32 GEMM 重放精确转回 FP32 的 BF16 操作数，`4096×1024×5120` 随机数据及 `64×1024×5120` 抵消用例均逐元素相等。最大 FP64 参考误差分别为 `1.8197e-6`、`9.5367e-7`。CPU Torch 缺少 `out_dtype` 的 CPU dispatch，试验使用显式 BF16→FP32 计算。目标卡上两个 512 列 GEMM 的布局、对齐及调用上下文仍须证实可选同一个快 kernel。不同选核也可能改变 K 归约顺序和后续 score/softmax。[对拍脚本](check_split_n.py)
- 在 `M=4096,K=5120,N=1024` 假设下，每笔为 42.95 GFLOP，6.02 ms 对应 7.13 TFLOP/s。若每个 512 列子 GEMM 真能达到同 trace 的 0.189 ms，三笔的纯 GEMM 差约 16.93 ms。拼回 FP32 输出每次要新分配 16 MiB，并增加至少 32 MiB 读写量。要实收 5 ms，两个子 GEMM、拼接和新增调度合计平均必须 ≤4.35 ms/层。10–14 ms 目标需要约 ≤2.69–1.35 ms/层。这里没有用邻近 `N=512` 的运行时间代替目标形状结果。

源码 SHA-256 与两个固定基线的映射在 [source-binding.json](source-binding.json)。已有 LightOp BF16 group GEMM 接口属于不同调用及布局，离线证据未把它绑定到当前安装且保持本路径 FP32 输出契约。把 FP32 输出降成 BF16 再转回会改变 compressor 的数值。已有 HCU hipBLASLt helper 保留输入布局与 FP32 输出，可作为同形状对照。该 helper 依赖本地 JIT，失败时会回退 `torch.mm`。MMAC 快路径只覆盖 `M≤64`。同形状实际 kernel 与 FP32 值是冻结门槛。保留 Core `ac16089b56` 的三份目标源码也与审计参考的 SHA-256 一致。[Native helper](../../../../../vllm-hcu/vllm_hcu/utils/bf16_fp32_gemm.py) · [并行归档的准入记录](first-gate.md) · [数组索引交叉审计](projection-rank0.json)
