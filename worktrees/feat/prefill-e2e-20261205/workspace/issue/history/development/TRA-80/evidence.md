# TRA-80 离线候选

双仓补丁与 Worker RSI manifest 已冻结。候选通过 CPU BF16 对拍和本地 RSI 安装、命中及撤销。实际 ROCm、RCCL、RPS 和 HumanEval 待服务恢复后验证。旧 `nmz16:1659` 实例已退出，最后一份本地回执显示端口拒绝连接、原 PID 和 RSI 控制目录均不存在。恢复需单独授权。 [RSI manifest](candidate.json) · [离线回执](offline-check.json) · [旧服务状态](../../rps-nmz16-TRA-80-stability-20261206_000220-HVkGlCw7/result.json)

## 源码和执行路径

- Core 补丁基于 `c440c089fe9621c5b03e1618cf86a13e95de8bf1`。已归档的 13 份 `g7364da` wheel 源码均通过 SHA-256 核验，并与该本地提交中的对应文件逐字节一致。该对应关系以文件为单位。Plugin 补丁基于 `8f64168998d838e84b89e733159ee87465141b05`，Adapter 绑定 `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`。三处原 checkout 均干净。补丁通过正向和反向 `git apply --check --whitespace=error-all`。 [Core 补丁](TRA-80-vllm.patch) · [Plugin 补丁](TRA-80-vllm-hcu.patch) · [wheel 记录](installed-source.json) · [源码绑定](source-binding.json) · [Git 检查](checkout-and-apply.log)
- trace 指向原生 `GPUModelRunner.sample_tokens`，经 `hcu_adapter.bridges.vllm_worker.Worker` 继承的官方 Worker 入口。采样前用 global `logits_indices` 查 PCP 既有的 canonical restore map。每卡 gather `[logits_rows, 5120]`，按原 logits 顺序读取正确 owner 的行。仅 `sample()` 使用短行坐标，原 global `InputBatch` 继续供 prompt scoring、状态更新及 draft 消费。 [原生 runner 栈](rank0-frames.txt) · [Core 补丁](TRA-80-vllm.patch)
- draft 工作区内先拼接三份 rank-local BF16 aux 到 `[padded_local_rows, 15360]`。复用原 `ReplicatedLinear` 和 `main_norm` 产出 `[padded_local_rows, 5120]`。本地投影保留齐宽 padding，恢复时只读取 canonical owner。每卡再 gather 一次投影结果并恢复成 `[global_rows, 5120]`。经原 `dspark_graph._patch_draft_batch` wrapper 进入 DFlash `propose()`，`num_speculative_tokens=0` 分支利用 `aux_hidden_states=None` 将已投影结果作为 `last_hidden_states` 写入 context 缓冲。原 positions、slot mappings、rejection 参数和复制写入由原逻辑处理。 [Plugin 补丁](TRA-80-vllm-hcu.patch) · [DFlash 消费点](installed/v1/worker/gpu/spec_decode/dflash/speculator.py#L397)
- 分支只接受无 draft queries、无验证 token、全 prefill、无 prompt logprobs 或固定 token-ID prompt scoring 的全局批次。Plugin 进一步限定 CT W4A8、LayerSplit、eager target/draft、PCP8/EP HT、TP1/DP1/PP1/DCP1 和逐层 BF16 unquantized `ReplicatedLinear`。队列、logits 索引个数和每卡 gather 行数来自共同的批次或 padding 布局。八卡同一份复制权重 ABI 是在线准入条件。其余批次走原 `restore_for_sampling`。Graph 捕获和 replay 走原路径。 [Core 补丁](TRA-80-vllm.patch) · [Plugin 补丁](TRA-80-vllm-hcu.patch)

## 离线复演

- 继承的七个 CPU 布局案例本地复跑逐字节一致。owner-only KV 写法使部分 rank 缺少本地副本。K=15,360 的 FP32 累加次序反例给出 BF16 `0000` 和 `3380`，本实现每个输出行保留完整 K。 [原 CPU 证明](cpu-proof.json) · [本轮复跑](cpu-proof-recheck.json)
- 候选检查取真实 Core/Plugin 方法，使用 CPU Torch BF16、小特征宽度、模拟 gather 和 KV 写入接收端。4K 八请求、64K 单后缀、64K 长度不均以及短 prefill 空 rank 各复演八个 rank。对拍每卡 gather 输入顺序、logits 输入、原 batch 对象和全部 context BF16 行及位置、槽位。另检查 12 种原路径回退，含两类 prompt scoring、混批、验证、draft queries 和 graph。 [离线脚本](run_offline.sh) · [测试源码](check_candidate.py) · [对拍结果](offline-check.json)
- 本地 `RoleEndpoint` 对完整的三份候选源码执行 `prepare`、`validate`、`commit`、`proof`、`undo`。预先绑定的 `sample_tokens` 保留同一 wrapper 并进入热替换的方法体。两个新函数各命中 32 次。撤销后原 code object、模块指纹及基线复演恢复。RSI 回执来自单个本地 Worker participant，八 rank 张量结果来自 CPU 模拟。 [RSI 原始回执](offline-check.json)

## 归档 trace 与通信模型

历史 64K trace 覆盖八个 rank 的五个 prefill 步。每步四次原始 gather，prompt scoring 未调用 logits，draft 未执行 query。每个 32K 步上，四个 gather kernel 时长之和按 rank 分布约为 9.14–20.51 ms，原 `main_proj` GEMM kernel 约为 21.62–22.30 ms。Gather 时长包含跨 rank 等待。各 rank 同步推进，时长不可跨 rank 相加为单步延迟。 [trace 核对](trace-audit.json) · [本轮逐字节一致的重解析](trace-recheck.json) · [逐步统计](trace-and-payload.json)

通信模型用 BF16 每行 10,240 字节计算。每卡向 gather 提交量由 `4 × padded_rows × 10240` 变为 `(padded_rows + logits_rows) × 10240`。64K trace 中 832 行和一条 logits 对应 **32.5 → 8.135 MiB**。4,096 行和五至六条 logits 对应 **160 → 40.049–40.059 MiB**。CPU 模拟的 4K 八请求对应 **160 → 40.078 MiB**。这些是逻辑张量输入量，返回量各乘八。链路流量、实际延迟和显存峰值仍待测。改变 GEMM 的 M 可能改变 ROCm kernel 和累加顺序，CPU BF16 逐字节一致只覆盖本地复演。 [计算与口径](trace-and-payload.json)

## 在线验收

服务恢复经用户批准后，用新实例逐 rank 核对已加载模块、基线哈希、复制投影 ABI 和 RSI 起始事务。`candidate.json` 的空事务列表是离线初值。先在隔离的目标环境用真实权重、相同输入对拍 logits 行、原全局投影与本地投影恢复、context KV 槽值和八卡 collective 顺序。保留差异与显存证据。再按队列要求持双锁，做两轮同版本 A，确认 64K RPS 波动小于 3%。 [队列](../../../codex-next-queue.md) · [RSI manifest](candidate.json)

正式 A/B 使用固定 c16、64 请求、输出 1 token、关闭 profiler 的两套负载。4K 为 4,096 输入、零命中、seed 43。64K 为 65,536 输入、58,880 命中、seed 42，沿用预热。两负载各 64/64 且 RPS 同升，并各自证明八卡命中 `restore_sampled_hidden_states` 与 `_project_pcp_context`。满足后同候选运行完整 HumanEval 164 题、`max_tokens=16000`、关闭 thinking。门槛至少 157/164。保留两负载原始结果、八卡 RSI 回执和逐题输出。失败则撤销并核对八卡恢复。 [正式配置](../../../e2e.md) · [验收规则](../../../codex-rps-goal.md)
