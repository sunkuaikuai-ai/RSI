# TRA-135 Phase-2 离线验收

**累计收益门禁未通过。** nmz30、M=24、40 层、显式 Cold-L2 的完整代理链路，单卡墙钟 **3.544477 → 3.111362 ms，净省 0.433115 ms（12.22%）**。含真实跨卡 IPC 的双卡链路按每轮较慢 rank 取中位数，**3.796797 → 3.408477 ms，净省 0.388320 ms**。单卡 160L 净省 1.813416 ms，测量窗口是 40L 的四倍。八卡 Wave 4 对照尚无补丁侧实测，原图的 2.2–3.2 ms 收益不能签收。

## 计时口径与恢复点

- 2026-12-10 17:45:53 +0800 的退出码 143 记录保存在 lane 的 `codex.log`。此前的报告保存在 [SUMMARY_at_1745.md](experiments/SUMMARY_at_1745.md)。本轮从当时的三个补丁恢复，重新导出的文件内容相同。
- 原始数据来自归档的 `m1_wave4_aux/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796773501758959126.pt.trace.json.gz`。在第一个含 40 次 Router stage1 的目标图（correlation 3706）中，Router 核和为 1.025040 ms，Shared GateUp / clamp-quant / Down 分别为 1.065719 / 0.375000 / 0.614360 ms。四个 LL 核合计 3.211678 ms，与这三个 Shared 核的时间交集为 0。工单的 10.06 ms 是原图链路参考值。[归档核对脚本](wave4_reference.py) · [核对结果](wave4_reference.log)
- 离线图使用 BW1100 gfx938（64 CU、8 MiB L2），hidden=5120、384 个专家、Top-6、capacity=64。真实 Router 投影、三段 SharedExpert 和真实 LL dispatch/combine 都参与计时。路由索引和权重预生成，routed experts 输出为合成数据。每层合流后保存相加结果。双卡曲线包含跨 rank 通信。原图另含 routed FFN、TopK 以及其他 scaled_mm 调用。
- 所有 HIP Graph 都显式在非默认流上捕获。每个 replay 计时前在计时流读改写 96 MiB；HIP event 从清缓存完成后开始计时。Shared 与 Router 权重轮转 40 组，独立 IPC 轮转 40 组专家输出。单卡和双卡链路预热 5 次、计时 15 次。独立 IPC 预热 5 次、计时 11 次。双流微测预热 4 次、计时 11 次。表中“净省”为基线减候选，墙钟已经包含重叠。
- 17:52 的首次候选输出五档结果后，在 NCCL 打印 `Destroy complete` 后报宿主堆错误 `corrupted double-linked list`，退出码 134。根因未定位，该次样本已从正式统计排除。正式墙钟和 hipprof 采集各自在独立进程运行，并检查进程退出状态。另两轮 M=24 独立进程复测的墙钟净省分别为 0.423200、0.449605 ms。[失败日志](resume_1750_accepted_chain.log) · [复测日志](stability.dfdsry0a/) · [正式退出码](recovery.B30vnXQD/status.log)

## 测量结果

双流微测两侧都运行逐层 fork/join 的 Router + SharedExpert，单独观察 kernel 变化。链路表中基线用 `aux`，候选用 `after_router`，再执行 dispatch、combine 与逐层加和。双卡末三列先对每一轮取两个 rank 耗时较大值，再取中位数。

