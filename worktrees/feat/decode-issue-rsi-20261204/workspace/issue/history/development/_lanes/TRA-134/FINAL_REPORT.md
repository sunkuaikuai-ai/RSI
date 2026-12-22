17:44 导出的三仓补丁已核对，均与当前 `git diff phase2-base` 逐字节一致，且通过干净基线上的 `git apply --check`。已保留上轮退出码 143 的记录和原始日志，补完 HIP 分配追踪，并写入[中文验收报告](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-134/SUMMARY.md)。

**最终候选在 M=24 的显式 Cold-L2 口径下节省 0.7493 ms，降幅 12.3%。距累计目标下限 2.0 ms 仍差 1.2507 ms。**

| M=24，nmz30 HCU[0] | phase2-base | 最终候选 | 节省 |
|---|---:|---:|---:|
| FlashMLA，40 层 | 3.1242 ms | 2.9355 ms | 0.1886 ms |
| FP4 Indexer + Top-512，8 层 | 2.9765 ms | 2.4158 ms | 0.5606 ms |
| 两轨中位数之和 | 6.1006 ms | 5.3514 ms | 0.7493 ms |

五档并发的 FlashMLA 输出、LSE 和有效 FP4 logits 均与基线 **0 ULP** 对齐，有序 Top-512 索引差异为 **0**。基线与最终候选各测了 20 个非默认流捕获或重放窗口，预留图内存池后，HIP 设备分配 API 回调全部为 **0**，`hipMalloc` 阳性对照生效。[最终分配追踪](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-134/resume-1745.x6b7Hb/hip_alloc.log)

相关 GPU 单测 297 通过、4 跳过，CPU 单测 27 通过，FlashMLA 独立参考通过全部五档并发。`l0_gate.py --strict` 保留基线已有的 1 项命名失败，新增失败为 0。独立重建后，目标 Graph 调用的原生核指令逐字节一致。另有 18 个非目标 FP4 通用核的指令字节不同，重建版 FP4 专项单测 280 通过、4 跳过。