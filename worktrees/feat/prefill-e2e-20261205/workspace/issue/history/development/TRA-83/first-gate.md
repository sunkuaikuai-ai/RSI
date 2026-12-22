# TRA-83 当前 nmz30 准入结论

**No-go。当前没有达到 10 ms 且可安全冻结的 Worker RSI 候选。主线可推进队列。** TRA-81 已由主线判负，继续以 TRA-80 `txn-a6cf8a0d` 为保留基线。本判断基于 nmz30 的历史启动 Prof 与保留源码。该 Prof 早于 TRA-80，采样段按保留版本的替换范围剔除，现场未访问。 [原始逐调用解析](trace-audit-v2.json) · [八卡逐轮汇总](nmz30-first-gate.log)

- 4 个 32K 步 × 8 rank，各有 63 次带 `_allgather_base` 注解的 GPU kernel。49 次是层内数据：20 次完整 SWA、20 次短 replay SWA、3 次 CR2 前驱及环行、4 次压缩 latent、2 次 replay cut KV-only。余下是 metadata 8 次、Engram hash 2 次、TRA-80 采样恢复旧路径 4 次。GPU kernel 通过 HIP correlation 对到主机 launch 和调用栈，八卡按 collective Seq 对齐。
- SWA 40 次每 rank 累计 15.751–20.058 ms。按同一 Seq 从最后一张卡的 kernel 起点计至最后结束，40 次合计 7.322–7.373 ms，其中完整批 5.295–5.304 ms，短 replay 2.020–2.069 ms。同一 Seq 的启动跨度加总为 17.458–18.019 ms，显示早到 rank 的 kernel 时长含大量到达差。两种时长均是 trace 归因，不能代替关键路径反事实或净 RPS 收益。
- SWA 在 Adapter `pcp_fork.py:510` 或 Core `attention.py:1106` 交换由当前层输入投影得到的 BF16 KV，远端有效行进入本地 SWA cache 写入。`LayerSplitAttentionMixin._fused_qnorm_rope_kv_insert` 在有效页计划下已把同一 gather 用于 owner 与 peer scratch 的写入，并避免再次传输当前写入页。省去远端有效行还需证明窗口 halo、圆环写屏障及 owner 的跨步历史；改用另一笔等价传输仍需付通信成本。没有现成的等价热切入口。
- 另外九次层内通信合计仅约 2.86 ms 的末卡区间。CR2 `compressor.py:355` 传真实 FP32 `kv_score` 前驱及环内容，与 TRA-81 本地重建的整型 ring keys 不同。`attention.py:919` 的四次 latent gather 与 TRA-70/L 重合，实际 rooted gather 曾在 rank0 报 RCCL error 1，4K 0/64 并致服务退出。其余两次是 replay cut 的 `attention.py:717/737`。
- HCUSim 的 40 次/17.39 ms 以及队列 92 次/51.01 ms 原始对账范围仍在追查。当前已能判定它们不能直接给出 25–35 ms 削减预算。没有冻结候选或 stock-output 影子，也没有运行线上验证。 [历史 L 失败栈](../../rps-L-20261205_033754-fvmlvo6q/server-failure-excerpt.log) · [TRA-81 范围](../TRA-81/evidence.md) · [保留版本](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json)
