**M=48 双卡回退已消除，改动已保留到 TRA-135 的默认工作区。** 回退主要出现在原生 GateUp 与 DeepEP `dispatch_send` 并发时。本轮只在 `after_router` 的 M=48 共享分支优先使用 vendor GEMM；plan 未命中时回退原生内核，独占运行继续使用已验收的原生 tile。

M=48、40L、Cold-L2 正常 vLLM 入口墙钟如下，单位为 ms。双卡按每轮较慢 rank 取中位数。

| 对照 | phase2-base | 18:12 补丁 | 本轮保留版本 | 较 18:12 净省 |
|---|---:|---:|---:|---:|
| 单卡 | 4.7544 | 4.5485 | **3.9285** | **0.6200** |
| 双卡首轮 | 5.2522 | 5.7098 | **5.1011** | **0.6086** |
| 双卡反序复测 | 5.2181 | 5.2488 | **4.7821** | **0.4667** |

双卡首轮波动较大，两轮均快于各自基线。五档 M 的逐层数值和整图输出均对齐，正式 Graph replay 分配增量为 0。三个增量补丁均通过 `git apply --check` 和逐文件比对，adapter 严格 L0 较基线新增 0 FAIL。18:12 原始数据、报告和补丁均已保留。

**M=24 累计 2.2–3.2 ms 门禁仍未达到。** 单卡较基线净省 **0.4539 ms**；双卡首轮慢 **0.6133 ms**，反序复测快 **0.3439 ms**。本轮未运行 nmz10 八卡验收，TRA-135 在 nmz30 已无残留计算进程。

[中文总结与原始日志](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-135/after_1812/SUMMARY.md) · [三个完整增量补丁](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-135/after_1812/patches_product/)