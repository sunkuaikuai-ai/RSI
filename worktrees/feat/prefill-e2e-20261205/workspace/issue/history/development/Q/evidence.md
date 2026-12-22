# Q 同一 KV 源和调度步内复用显存不足的回退决定

PCP8 高命中 Prefill 的 `prefill_workspace._gather` 为同一源的后续层保留 BF16 读取结果。分配 `torch.empty_like(out)` 抛出 `torch.OutOfMemoryError` 时，当前请求继续使用已有 Core workspace。后续层遇到相同布局会重新申请相同大小的 buffer。

Q 将失败记录在原 `_Source.buffers` 的布局 key 下，下一层继续按原路径 gather 到 Core workspace。保留同一 block table 引用以约束地址复用。新源、新调度步或别的布局继续走原分配逻辑。正常分配、KV gather、SWA 写入和 attention 输入契约沿用现有流程。预期在 64K 高命中负载出现真实失败时减少重复分配；4K 零命中没有此准备路径，预期影响接近零。实际通过门槛仍需两组 RPS 都上升。

恢复实例的 Prof 在 rank 0 看到 76 次 `_gather` 和其中 4 次 `aten::empty_like`。O 的 A/B 窗口有 189 条 256 MiB 分配失败告警，已有日志缺少分配者和抛出位置。Q 用 `_prepared_kv_oom_retry_skipped` 只记录发生过真实 OOM 且再次触及同一 key 的分支。线上若无命中，按门槛撤回。该项调整临时 buffer 的分配回退，I 调整 KV gather kernel 的准入，G 调整层间计划复用。两仓历史未找到相同失败缓存。

源码位置为 `adapter_extension/src/hcu_vllm_das/dsv41/prefill_workspace.py` 的 `_gather`。本地用已存在的 `_gather` 函数对象完成 RSI 安装和撤销。模拟同 key 的重复回退、正常 buffer 复用、SWA 写入、下一源重试和恢复原指纹。目标镜像的真实 OOM 分支和收益仍待线上 A/B。

[独立补丁](Q.patch) · [本地复核](local-check.log) · [RSI 计划](rsi-plan.json) · [O 时段分配告警](../../rps-O-20261205_082304-wrrejntq/allocator-warnings.log)
