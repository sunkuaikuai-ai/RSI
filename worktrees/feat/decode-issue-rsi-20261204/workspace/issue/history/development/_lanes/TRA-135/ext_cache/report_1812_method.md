## 测量与归因

使用 nmz30 的 HCU[1]，跨 rank IPC 对照才临时使用 HCU[1,2]。每次双卡启动前，runner 锁内检查两张卡的显存占用和利用率。18:54 一次前检见 HCU[2] 显存 78%，该次没有发起容器计算；日志保留在 [前检记录](matrix.GHtETkxF/preflight.7dSMsPXb/)。每次成功批次的 `.rc`、每轮样本和双卡释放状态独立归档。18:12 的 [FINAL_REPORT 副本](FINAL_REPORT_at_1812.md)、[SHA-256 清单](checkpoint.sha256) 和[上轮总结](../SUMMARY.md)保留。

正式测试使用容器已安装的 vLLM `triton_scaled_mm` 入口，并检查实际绑定了 adapter custom op。三种版本依次为六个 Phase-1 PR 的 `phase2-base`（`aux`）、18:12 的三个补丁（`after_router`）和本轮候选（`after_router`）。输入、权重生成、40 组轮转权重、Top-6、384 个专家、hidden=5120、capacity=64、真实 LL send/recv、逐层 join 与原代理相同，routed FFN 输出仍为合成值。各版本先用将要捕获的调度做一次 eager 预热，再在非默认流捕获 HIP Graph。每轮在计时流上先读改写 96 MiB，随后记录 event，缓存清理耗时在窗口之外。40L 和 160L 均预热 5 次、正式测 15 次。双卡先取同一轮两个 rank 的较大耗时，再取 15 轮中位数。第二轮双卡的版本顺序反转。每个 rank 单独比对所有层输出的 SHA-256。
