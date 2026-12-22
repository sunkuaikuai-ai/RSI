**回退主要发生在原生 GateUp 与 dispatch_send 并发时。** 在资源空闲的首组独立进程中，M=48 的两张图将上轮回退复现为 **5.278075 → 5.390875 ms**。固定新 Router、DeepEP 和 after_router，只替换 GateUp 便净省 0.409592 ms，只替换 Down 净省 0.011840 ms，两者替换净省 0.587516 ms。单独改变 Shared 启动位置不能消除回退。保留原生投影、换回旧 DeepEP 还会从 5.390875 增至 5.485461 ms。[固定因素对照](matrix.GHtETkxF/) · [两次投影拆分](mixed.CnluXFhK/) · [数值核对](ablation_numerics.log)

首组低层 trace 的 rank 0 上，基线 dispatch_send 为 0.886 ms，与 GateUp 的交集为 0；18:12 版本为 1.626 ms，其中 0.960 ms 与 GateUp 相交。正常入口保留版本将两段 dispatch 降至 1.764160 ms，并恢复了 0.808960 ms 的 Combine/Shared 真重叠。厂商 GateUp 本身仍与 dispatch_send 同时运行，收益来自这一对内核更适合并发。现有 trace 未拆出 CU、HBM 及等待对端的各自贡献。[首组基线](trace_base_base_base_aux.7oQqiKKA/) · [首组 18:12](trace_new_new_new_after_router.QItqCAwU/) · [保留版本两卡 trace](product_trace_candidate.rrBhzyfM/)

双卡首轮候选在 M=48 的逐轮慢 rank 样本为 4.795–8.466 ms；M=24 也出现了 3.428–10.298 ms 的大幅波动。基线与 18:12 的两份正式 hipprof 在进程退出后记录到 HCU[2] 显存 33%；其跨度仅用于参考。首组低层 trace 以及保留版本正式 trace 在启动与释放时均为空闲。正式计时保留全部样本，收益以两轮墙钟分别报告，不把重叠区间、核时间或 160L 收益加到 40L 上。[基线正式 trace](product_trace_base.zJBVcYSj/) · [18:12 正式 trace](product_trace_checkpoint.jRxR6sCZ/) · [反序复测期间的卡状态](product.ZG7W7UMZ/device_samples.log)

M=48 改成 dispatch 时序并对两次投影用 vendor，在两卡消融中为 4.619997 ms，比 after_router 的 4.803359 ms 更快；单卡为 3.999517 ms，比 after_router 的 3.970877 ms 更慢。本轮保留原有 after_router 调度语义及同时改善两种拓扑的投影策略。独占 M=48 SharedExpert 为基线 2.236157、18:12 版本 2.138879、本轮 2.141272 ms。
