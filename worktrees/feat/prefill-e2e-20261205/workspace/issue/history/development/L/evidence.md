# L · PCP8 压缩 latent 只汇集到源层 owner

目标是提升现有 PCP8/EP8 RSI 服务的 4K 和 64K Prefill RPS。L 基于 Plugin `ae9f97e0e40bfeb7abc396e7251279845790b976` 独立 detached worktree，Adapter 只读参照为 `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`。补丁只修改 Plugin `v41_pcp_layer_split.py`。源码 `base_hash` 为 `3ce276dc4a4bdd38`，候选为 `c6832c5a215f1696`。见 [补丁](L.patch)、[RSI 源码计划](rsi-plan.json) 和 [代码位置](vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py#L26)。

## 数据和准入

每卡 compressor 产出一个 `[本卡 padded rows, 512]` BF16 矩阵。Core `_prepare_and_attn` 将八卡矩阵按 PCP rank 顺序拼接。LayerSplit 在 `insert_cache` 和 indexer `_produce_k` 都按相同的源层将写入限制在 owner。L 用 `dist.gather` 直接收进 owner 上 `[8, rows, 512]` 连续张量的八个视图，随后展平前两维。owner 收到的行序、全局 `cache_positions` 和 dtype 与原 all-gather 相同。其余 rank 保留本地 latent 给 indexer 的调用约定，并继续参加 indexer 与 main KV 广播。压缩环的前驱行 all-gather、SWA KV all-gather、replay cut 的 `forward_kv` 和 PCP 采样输出恢复各沿用已有代码。见 [Core attention](../../../../../../../../vllm/vllm/models/deepseek_v41/attention.py)、[源层写入限制](vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py#L248) 和 [本地输出对照](host-result.json)。

- Aux stream 的来源是 AMD 模型构造器创建的三个流。已存 Prof 的模型类为 `Fp4LayerSplitPcpAttention`。其 `Fp4PcpAttention` 继承了通过 `v41_pcp` 解析的 Adapter `HcuV41PcpAttention`。`6a1648f` 的该构造器在 `super().__init__` 返回后清空 `self.aux_stream_list`，并显式绑定 Core `DeepseekV4Attention.forward`。Core 本身也在 `_prepare_and_attn` 遇到 `self.use_pcp` 时将 compressor 和 Q/KV 准备串行执行。L 因此删去 aux stream 列表为空的准入检查。CPU 对照以三个非空 stream 占位对象运行，基线的 PCP 串行分支实际收到 `stream=None`。见 [FP4 继承关系](vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer.py#L269) 和 [Adapter 绑定](../../../../../adapter-das/hcu_adapter/kernels/pcp_fork.py#L445)。
- 八卡根据同一 `SchedulerOutput`、全局请求页表和独立池子组生成 `by_prefix`。`execute_model` 在进入 Core 的本地 query partition 前为每个 main group 一次绑定全部 prefix。`pool_geometry` 和 `localize` 维持各 rank 独立池的相同块数和段起点。L 只读 compressor prefix 是否存在，采用与 query 行数无关的判断。replay 会替换局部 attention metadata，原 main plan 由同一 `PrefillPages` 作用域保留。dummy/profile、解码混批、未规划目标源和不同的 `_prepare_and_attn_fn` 走基线路径。见 [runner](vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_prefill_runner.py#L181)、[planner](vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_prefill_pages.py#L93) 和 [池几何校验](vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_pools.py#L229)。
- RSI 给已经实例化的 `LayerSplitAttentionMixin` 增加 `forward`，由 `nn.Module` 动态解析。原有实例的 `_prepare_and_attn_fn` 仍保留原绑定，供回退分支使用。RSI 增加的另一个定义是 `_gather_compressor_latent`，它是唯一目标路径计数。在线计数前缀是 `hcu_vllm_das.v41_pcp_layer_split:_gather_compressor_latent`，完整键末尾是 `:26`。`LayerSplitAttentionMixin.forward:66` 同时覆盖回退，只用于确认分发。见 [RSI 计划](rsi-plan.json) 和 [本地 RSI 回执](host-result.json)。

## 预期命中和收益

保存的 nmz10 64K 诊断窗口含五个调度步。八卡均可将每步四个 compressor 后的 BF16 `_allgather_base` 定位到 Core 普通 `_prepare_and_attn`，合计每卡 20 次。对应的 160 次 main KV 广播也都调用了 `PrefillPages.finish_transfer`，确认目标源在八卡 `by_prefix` 中均有计划。4K 的冷 prefill 和 64K 的高命中新请求及续段在 CPU planner 中均进入全局计划，预期每个符合条件的调度步有四次路径命中。见 [八卡原 trace 分析](trace-evidence.json) 和 [分析脚本](check_trace.py)。

每次 PCP8 的逻辑跨卡接收从 56 份输入 shard 降为 7 份，少 87.5%。例如单条完整 4K 输入的 512 行每卡阶段，一个源层的逻辑接收量由 28 MiB 降为 3.5 MiB。原 64K 诊断的满 32K 调度步四个源层共 707 至 714 MiB，替换后估算为 88.375 至 89.25 MiB。数字按原 trace 的 BF16 元素数计算。owner 自身接收的七份 shard 与基线相同，RCCL 点对点实现中的 owner 集中和调用开销仍可能限制关键路径收益。已提供的安装证据显示 Torch `2.13.0`、HIP `7.2.26365` 和 `libtorch_hip.so` 的 `ProcessGroupNCCL::gather` 符号。本轮无候选 RCCL 耗时、在线 RPS 或 HumanEval 实测。见 [已安装接口证据](installed-rccl-gather.log)。

## 历史查重

- C01 处理 fallback 页号并集，C04 `613a4f4` 复用已广播的 main KV。`58d8e83`、`af48886` 和 `6ddced6` 降低 SWA 或页规划的流量，其中 `6ddced6` 已是 `ae9f97e` 祖先。L 改的是写入之前的 BF16 latent PCP 传输。见 [旧 RSI 决策](../../../../../../prefill-issue-rsi-20261204/workspace/issue/history/decisions.tsv)。
- C13 `204bc76` 关闭 LayerSplit，启用 PCP4 全复制 KV。C18 `ad8f06f` 缩小输出恢复的采样行集合。C21 `3cb85d3` 改 PCP4 query 切分。C30 降低 DeepEP 固定发端对齐。C37 `7e126d3` 把 PCP4/EP4 专家通信换成 packed AG/RS。Adapter `024da0a` 归并压缩环前驱历史，`dd100f4` 压缩 Python 对象广播。两仓历史的 compressor/latent gather 修改中，未找到针对源层 latent 的同机制候选。见 [C30 证据](../../../../../../prefill-issue-rsi-20261204/workspace/issue/history/L4-c30-fixed-int8-padding.md)。

## 本地验证

RSI `8436ba2a7a5c5181abf3893ce32a09995bac9ac9` 在八个已经构造 Attention 对象的 CPU 进程内完成 stage、validate、apply、witness 和 undo。测试执行了 Git 基线 Plugin 文件、实际 LayerSplit runner 与页规划器、Core 的真实 `forward` / `_prepare_and_attn`，并通过 Gloo 传输 BF16 张量。projection、cache store 和 attention kernel 使用 CPU 替身。三个 case 分别覆盖 512 / 832 / 4096 行每卡、有非连续输入、不同 owner、空本地 query 元数据、4K 冷请求、64K 高命中新请求及续段。八卡 planner 页号、owner 接收顺序、main/index 数据和模拟 attention 输出通过逐元素零容差对照。无目标源、无计划、dummy 均保持基线行为。每个 rank 的 gather witness 为 3，撤销后恢复原 fingerprint，原实例重新执行基线。`git apply --check` 和 `git diff --check` 通过。见 [验证脚本](check_host.py)、[八卡结果](host-result.json) 和 [执行日志](host.log)。
