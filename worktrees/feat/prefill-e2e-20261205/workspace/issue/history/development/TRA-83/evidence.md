# TRA-83 离线结论

**当前 nmz30 为 No-go，主线可推进队列。** 归档 trace 能解释 92 次的混合统计，但没有暴露可安全热切且有至少 10 ms 收益依据的候选。保留基线按主线确认采用 TRA-80 `txn-a6cf8a0d`，TRA-81 已判负。分析使用保留版本的落盘源码绑定和更早的 nmz30 启动 Prof `20261206_134918_9FHgbQ`。TRA-80 改在采样及 draft context 下游。本报告依据该差分把旧采样从目标统计剔除，启动 Prof 的时长仍属于旧运行。 [八卡汇总](step-summary.log) · [保留事务及源码](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json)

## 92 次和 51.01 ms 的口径

从八份 trace 用 GPU kernel 的 `correlation` 关联 HIP launch、collective 注解和同线程 Python 栈，再按 `Seq` 和 `Comms Id` 配对八 rank。三个 `execute_context_6(32768)_generation_0(0)` 窗口 × 八 rank 都复现 **92 = 59 all-gather + 33 broadcast**。同一阶段还有两次 `all_to_allv`，采样阶段另有 TRA-80 所覆盖的四次旧 all-gather。四类 kernel 共用 `ncclDevKernel_Generic_4` 名称。前一个 `execute_context_5(32768)` 有 52 次 broadcast，合计变成 111，说明 92 随页发布计划变化。 [逐事件栈、参数、序号和源 trace SHA-256](trace-audit-v4.json) · [断言和统计](summarize.py) · [Engram 原始 Python 栈](engram-stack-v3.log)

| 类型 | 每 rank 次数 | 源码位置和数据 |
|---|---:|---|
| SWA KV all-gather | 40 | `hcu_adapter/kernels/pcp_fork.py:510` 或 Core `attention.py:1106`。20 次完整 BF16 `[4096,512]`，20 次短 replay BF16 `[640,512]` 或 `[768,512]`。分支受本地 query 和 Q-RoPE 快路影响，八 rank collective 序列相同。 |
| Compressor CR2 前驱及环行 all-gather | 3 | Core `compressor.py:355`，传当前层 FP32 `kv_score` 选中的环行，供 `fused_save_compress_norm` 和 `save_ring_rows` 消费。 |
| 压缩 latent all-gather | 4 | Core `attention.py:919`，传 BF16 latent，随后供压缩 KV 和 indexer K 写入。 |
| Replay cut KV-only all-gather | 2 | Core `attention.py:717/737`，`forward_kv` 在裁剪前写完 SWA 和 latent。 |
| Metadata all-gather | 8 | Core `sparse_mla.py:78/213` 的 4 次位置和 1 次 slot，`model_state.py:436/659` 的两次布局，Adapter `pcp_dspark.py:63` 的 1 次 CR2 ring keys。 |
| Engram hash all-gather | 2 | Plugin `v41_engram.py:146` 的 `prepare_embeddings`，位于 Core AMD `model.py:688` 内。每次 `int32` 输入 98,304 元素。 |
| LayerSplit broadcast | 33 | `v41_pcp_layer_split.py:112` 的 21 次 SWA 历史，`:31` 的 8 次 index K，以及 `:136` 的 4 次 main KV。三路都调用 `dsa_cache_layer_split.py:564`，按 owner 发布物理页。 |

nmz30 rank0 三个 92 次窗口分别为 **52.528、50.379、50.109 ms** 的 kernel 时长之和。分项为 32.380–34.861 ms all-gather 和 17.667–17.813 ms broadcast。搜索覆盖 nmz30 八 rank 和另外七份 rank0 归档，找到了 92 次的精确调用构成，未找到历史报表绑定的 51.01 ms 原始窗口。已读归档中，单 rank 的 92 次合计随节点和步骤变化。 [逐步校验和历史查找](step-summary.log)

队列记载 `bw1101` HCUSim 40 次 17.39 ms。实测同数量级的可比子集是 40 次 SWA KV gather，四个满步的 rank0 合计 15.751–16.232 ms，每卡范围 15.751–20.058 ms。92 与 40 的差额可拆出 33 次 broadcast、9 次其他层内数据 gather、8 次 metadata gather 和 2 次模型前置 gather。原 HCUSim 输入表与运行参数缺失，40 行的逐层映射与 17.39 ms 未独立复现。用本地 wheel 尝试按 PCP8 形状重放，在加载 `llm_perf_core` 时遇到主机 glibc 2.28 与 wheel 所需 `GLIBC_2.29` 的 ABI 差异。差值 33.62 ms 混合了不同 collective 和到达等待，不能作为可削减预算。 [原始队列](../../../codex-next-queue.md) · [本地重放错误](sim-replay.log)

## 当前候选为什么过不了准入

要检验的前提是「计数超出 40 代表同体积 KV 被重复交换，GPU kernel 总时长可转成端到端节省」。实际调用显示，统计中含不同数据及消费者，且 rank 间到达差占相当一部分时长。四个 32K 步的 40 次 SWA 累计从最后 rank 的 kernel 起点到最晚结束为 **7.322–7.373 ms**，完整批占 5.295–5.304 ms，短 replay 占 2.020–2.069 ms。跨 rank 起点跨度逐次求和为 17.458–18.019 ms。后者不是可累加到请求上的节省，前者也不能给出删除同步之后的严格端到端上界。四个步来自一次 Prof，样本反映该次运行的 rank 和 step 变化。无采样两组各 64/64，Prof 达五步后按设置停止。 [八卡统计](nmz30-first-gate.log) · [采样日志](../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/prof.log)

- **SWA 当前行。** `LayerSplitAttentionMixin._fused_qnorm_rope_kv_insert` 已用同一 gather 结果镜像写 owner 与 peers，并跳过当前写入页的二次发布。输入取自每层新生成的 KV。删除有效远端行会影响分片边界上的窗口、replay halo 或 owner 的跨步 cache。用新协议只传必要行须同时保持这些数据契约。现有 stock 路径没有这样的热切入口。 [SWA 写入与复用](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py#L74) · [当前行写入与历史页发布](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py#L112)
- **AC 完全覆盖 20 次完整 SWA 的预编码方向。** 历史 stock-output shadow 使用原 BF16 collective，对拍 598,016 B 一致。实际候选 `uint8` collective 从未完成，隔离测试首次通信组申请 2 MiB 失败，缩小缓冲后首个 stock BF16 gather 超时。逻辑行宽 1024 → 584 B，即便假定传输成本与字节成正比且编码和 scatter 免费，按本轮完整 SWA 的末卡区间估算，减少量约 2.28 ms。现有影子只证编码等价，无法把旧的 15 ms 左右 kernel 占用解释成净收益。AD 同一路调整空 Q RoPE，仍执行 stock gather，历史八卡路径门槛失败。 [AC 证据和失败日志](../AC/evidence.md) · [AD 结果及回执索引](../../decisions.tsv#L75)
- **压缩和 replay cut。** 其余九次层内 all-gather 在末卡区间合计约 2.86 ms。TRA-70/L 四次 rooted latent gather 与其中四次完全重合，真实 rank0 得到 `NCCL Error 1: unhandled cuda error`，4K 0/64，EngineCore 退出。CPU Gloo 对拍有通过记录。TRA-81 改动整型 metadata 构建，未替代运行时的前驱 `kv_score` 或 latent，因此不能把两者视作同一笔可消除通信。 [L 八卡离线和作用域](../L/evidence.md) · [L 实机失败](../../rps-L-20261205_033754-fvmlvo6q/server-failure-excerpt.log#L101) · [TRA-81 候选](../TRA-81/evidence.md)
- **LayerSplit 历史页。** 33 次来自 owner 对 SWA 历史、main KV 和 index K 的发布。正常三个 92 次步的三组末卡区间各约 0.72–0.76 ms、1.33–1.42 ms、0.96–1.10 ms。首个满步额外 19 次 SWA 历史发布，SWA 末卡区间达到 6.195 ms，仍缺同一可删除路径与重复证据。现有预写合并和 `PrefillPages.ready` 已避免同前缀重复发布。减少跨 rank 发送还需证明完整读入范围不变。TRA-75/X 与 Xwarm 作用于本地 compressed KV 选择和反量化，分别出现 64K −8.30% 与 4K −0.13%，均已撤销。R 的 SWA+TopK selector 复用已保留，复用对象是索引。TRA-82/AA 则试图融合 MoE GEMM2 的 gather 和 DeepEP combine，4K −2.46%，64K +0.62%，已撤销。 [owner 发页源码](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py#L457) · [X/Xwarm 台账](../../decisions.tsv#L60) · [R 台账](../../decisions.tsv#L41) · [AA 台账](../../decisions.tsv#L121)

没有生成 Worker manifest 或新的 stock-output shadow。当前阻塞是缺少能在保留版本上证明等价且具备至少 10 ms 净收益依据的改动。全量事件与日志留在本目录，主线台账由发起方同步。 [交接记录](decisions.tsv) · [工作区快照](checkout.log) · [完整解析日志](trace-audit-v4.log)
