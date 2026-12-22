**累计收益未达到 2.2–3.2 ms 门槛。** 已从上次导出的三个补丁恢复，补完双卡 IPC、单卡 L1 和五档 M 的 Cold-L2 HIP Graph 对照。17:45 的退出码 143 和原始记录已保留。

M=24、40 层的无 profiler 墙钟如下。双卡按每轮较慢 rank 取中位数。

| 测量窗口 | phase2-base | 补丁 | 净省 |
|---|---:|---:|---:|
| 单卡完整代理链路 | 3.5445 ms | 3.1114 ms | **0.4331 ms** |
| 双卡完整代理链路 | 3.7968 ms | 3.4085 ms | **0.3883 ms** |
| 双卡独立 DeepEP IPC | 1.8650 ms | 1.8166 ms | **0.0483 ms** |

单卡 trace 中，Router 从 **1.0662 降至 0.5398 ms**，Shared 总窗增加 **0.0165 ms**。Combine 与 Shared 的实际重叠达到 **0.9205 ms**。融合候选通过数值对齐，但慢于基线，未收入补丁。**M=48 双卡链路回退 0.1187 ms**；八卡 Wave 4 原图的累计收益仍待实测。

五档 M 的单卡 GateUp、Down 最大误差均为 **0 ULP**，量化 INT8、FP32 scale 和 Router 输出逐位一致。双卡路由与 Combine 对拍通过，正式 Graph replay 分配计数增量为 0。三个补丁均已重新导出并通过 `git apply --check`，adapter 严格 L0 与基线有同一项历史 FAIL，新增 **0**。首次补跑的退出码 134 和历史 TRA-121 脚本的导入失败均已保留在报告中。HCU[1,2] 已释放。

[中文总结、补丁及原始日志](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-135/SUMMARY.md)