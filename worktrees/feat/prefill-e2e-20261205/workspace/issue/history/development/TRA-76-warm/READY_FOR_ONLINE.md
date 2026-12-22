# TRA-76-warm 主验收交接

适用基线 `vllm-hcu 947c66a` / `adapter-das 6a1648f`。Worker-only RSI 编辑 `hcu_adapter.kernels.mla_sparse_prefill_dtk:try_prefill:24`。候选源码与 Y、Y-target 和八组 gfx938 编译回执中的源码 SHA-256 一致。 [冻结 manifest](candidate.json) · [Adapter 补丁](TRA-76-warm-adapter.patch) · [CPU 对拍及撤销回执](offline-check.json)

**正式 A/B 前须完成 4K 和 64K warm 预编译。B 臂须在八个 Worker 安装候选之后预热。**

1. 核对两仓提交、运行时 native FlashMLA provider、gfx938 和八 Worker 加载的 Adapter 源指纹 `651e0e0432082e0b`。使用运行副本设置当前实例实际保留的事务。A 臂先分别走同形状 4K 和 64K 的非计时预热。确保 64K 有固定前缀预热，正式 4K 和 64K 请求继续满足原输入、前缀和输出口径。 [冻结 manifest](candidate.json) · [ABI 与准入](evidence.md)
2. 安装 B 并记录八 Worker committed 回执。在 B 的任何正式计时前，用同目标服务的 4K 和 64K 非计时请求真实触发 `_mask_prefill_selectors`，覆盖请求使用的 `WIDTH=128/640` 及实际指针对齐变体。记录每 rank 的 witness、launch 形状、Triton specialization/cache 条目与编译日志。按相同序列再跑一轮，确认候选已进入热态且没有新编译。若发生重装、进程重启、缓存替换或遇到新 specialization，重做预热及确认。 [gfx938 编译覆盖](../Y-target/installed-compile.json) · [历史冷编译审计](../../rps-Y-20261205_101652-ord1NjpV/triton-cache-audit.log)
3. 正式 A/B 批次分别为 4K/64K 各 64 请求、并发 16、输出每请求 1 token。快照从预热后开始，确认 B 两批均触发掩码且八 rank 全轮均命中。核对正式计时窗口无新增候选编译；发现新编译则该轮重新预热并采样。通用 `compare` 在安装后直接进入 B，主验收轨需在运行编排中插入上述预热阶段。 [通用 A/B 执行顺序](../../rps-tools/run.py#L425) · [历史热态核对](../../rps-Ywarm-20261205_101931-9ku4q9V3/retest.md)
4. 按主验收轨门槛比较同轮 4K/64K RPS，达标后完成 HumanEval 164。若撤销，保留八 rank `undone` 和基线指纹恢复回执，并核对既有事务。 [本地撤销回执](offline-check.json)

首轮 Y 的 4K/64K 为 `−8.58% / +2.75%`。同版已有编译缓存的历史 Ywarm 复测为 `−0.78% / +0.32%`，4K 仍未达当时门槛。本包在线收益以当前基线的完整热态复测为准。 [首轮结果](../../rps-Y-20261205_101652-ord1NjpV/result.json) · [热态复测](../../rps-Ywarm-20261205_101931-9ku4q9V3/result.json)
