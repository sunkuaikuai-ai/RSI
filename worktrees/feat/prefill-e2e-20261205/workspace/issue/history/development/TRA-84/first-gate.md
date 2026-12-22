# TRA-84 Worker RSI 准入

**最终状态为显存门槛受阻。** 主线运行了之后冻结的 Split-N stock-output 影子，真实命中 rank 0 第 2 层和目标形状。HIP free 为 0，影子返回 stock。两负载各 64/64、零设备故障，八卡恢复 TRA-80。候选 GEMM 耗时及误差均无设备读数。 [交接](handoff.md)

**暂缓冻结 Worker RSI 候选。** nmz10 归档的 `execute_context_6(32768)` 中三笔 CR2 GEMM 分别为 6.020793、6.020153、6.022553 ms，合计 18.063499 ms。nmz30 启动 Prof 的 rank0 四个 32K 步复现同一 kernel，三笔合计 18.057903–18.061583 ms。两份 trace 的 rank0 慢投影都走 stream 101，观测到的同卡跨流重叠为 0。保留 Core `ac16089b56` 的 `attention.py`、`compressor.py`、`amd/rocm.py` 与启动 Core `c440c089fe` 逐文件哈希一致。 [nmz10 关联记录](projection-rank0.json) · [nmz30 关联记录](nmz30-rank0.json) · [保留源码绑定](source-binding-verified.log)

**解锁条件。** 隔离环境先用真实 CR2 BF16 `[4096,5120] @ [5120,1024]` 和 FP32 输出，探测同布局 hipBLASLt 是否命中原生 kernel。三笔替换的总成本须小于 8.06 ms，平均低于约 2.69 ms，才有超过 10 ms 的局部预算。计入布局和临时缓冲成本，验证 kernel、FP32 输出以及 CR2 下游结果。现有 MMAC 只支持 `M≤64`。已有 hipBLASLt helper 失败会回退到 `torch.mm`，因此须保留真正命中新 kernel 的证据。过这道门才冻结单入口补丁，再做保留基线的全步归因。 [任务规则](../../../codex-next-queue.md)
