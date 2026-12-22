# TRA-81 离线候选

候选在 eager PCP8/DCP1 全 prefill 中本地重建 SWA 的 rank-major 位置和 DSpark compressor 的 rank-major ring keys。五组八 rank CPU 对拍逐字节一致。保留 TRA-80 的本地 RSI 安装、见证、撤销和指纹回查通过。实际设备元数据及耗时待线上验收。 [RSI manifest](candidate.json) · [离线回执](offline-check.json)

## 源码和执行路径

- 基线绑定 Plugin `947c66a38e6e539961da3640e49b04ba48da2dae`、Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`。目标 Core 的归档版本为 `0.33.0+dtk2610.torch2130.2611101131.g7364da`。本地可读 Core 对象 `c440c089fe9621c5b03e1618cf86a13e95de8bf1` 提供未被 TRA-80 修改的两份 builder。保留 Core `ac16089b56c7b870d45c377adedb673c2342ae77` 的提交对象可从 TRA-80 留存的本地 Core worktree 读取。`pcp_manager.py` 的 blob `4834dcf37d8ab15ad3aba71d0bab22da6dd8a2d4` 与原候选和正式运行 manifest 的保留源码一致，两份 builder 的 blob 在 `c440c089fe` 与 `ac16089` 相同。所有四份文件有 base、candidate 全量 SHA-256、Git blob 和 RSI 目标行号。两仓补丁在隔离目录通过正向应用、字节回查和反向检查。 [TRA-80 保留记录](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json) · [冻结脚本](freeze_candidate.py) · [Core 补丁](TRA-81-vllm.patch) · [Adapter 补丁](TRA-81-adapter-das.patch)
- 执行入口是 Core V2 `PCPManager.partition_batch` 和 `prepare_attn`。本地复用真实 `segments_by_rank`、设备全局位置、已有 rank-major gather 索引与写入掩码。DCP1 全 prefill 中每个真实行只有一个 owner，因此掩码对应 rank-major 真实行。SWA 用这些输入还原原 gather 的布局，将 padding 位置清零，同一步的两个完整 SWA builder 复用该输出。`cache_slot_mapping` 和父 builder 的本地 slot 输入保持原语义。 [PCP 源码](vllm.v1.worker.gpu.pcp_manager.candidate.py) · [SWA 源码](vllm.models.deepseek_v41.sparse_mla.candidate.py)
- Plugin 的 `hcu_vllm_das.pcp_dspark` 是 Adapter facade。真正的 ring owner 为 `hcu_adapter.kernels.pcp_dspark`。候选用实际 rank 布局列出每段的全局结束行、长度和请求序号。复用每个 Worker 都收到的逻辑 block IDs、请求映射和有效块数，只取 ring block 列与每段末尾 `capacity` 行。真实位置取自设备游标，保留 padding `-1`、null block、rank 顺序和 chunk 顺序。随后继续走原稳定排序、重复 key writer 选择、窗口裁切、前驱查询以及实际 compressor 数据传输。LayerSplit 改变物理 cache 放置，scheduler RPC 仍广播同份逻辑 block IDs。实机验收需逐 rank 验证该不变量。 [Core compressor](vllm.models.deepseek_v41.compressor.candidate.py) · [Adapter ring 源码](hcu_adapter.kernels.pcp_dspark.candidate.py)
- 快路径仅在 eager、PCP8/DCP1、无已调度 draft 的全 prefill 布局产生。上下文附在本步新建的 block-table 视图，并校验位置对象与完整 local batch 一致。缩短的 bounded replay 重新切出 positions，保留它的 SWA gather。Graph、dummy、混合 decode/verify、其他拓扑及无本步上下文的调用走原 collective。线上变更应在请求排空后对八卡作同一事务，先用保留原 gather 的影子对拍确认所有 rank 的准入和输出。 [离线回执](offline-check.json)

## 离线复演

- 冻结源码的真实 PCP partition、slot 铺排和 builder Python 方法运行在 CPU Torch `2.12.1+cpu` 上。4K 八请求、64K 58,880 命中继续 prefill、长短不均及旋转 chunks、空 rank 与 null/stale block、CPU 和设备游标偏差，共五组各八个 rank。逐 rank 验证原始和本地的 `cache_positions`、ring key 序列、`gather_tokens`、`ring_write_slots`、`prev_row_indices` 及 metadata 其余原输出。测试以 CPU 实现模拟 Triton ring slot kernel、block table gather 和 RCCL。 [复现脚本](run_offline.sh) · [对拍源码](check_candidate.py) · [离线回执](offline-check.json)
- 回退覆盖三组 trimmed SWA 复演，以及混合 verify、普通混批、piecewise graph、PCP4、PCP1、PCP8+DCP2 和纯 decode。每组在原路径基线和安装后对拍，检查 collective 调用次序和输出 digest。 [离线回执](offline-check.json)
- 本地 `RoleEndpoint` 首先安装归档的 TRA-80 PCP 模块，再对四份候选整文件 `prepare`、`validate`、`commit`、`proof`、`undo`。预绑定方法进入新代码。SWA witness 命中 40 次，ring witness 命中 80 次，其中 40 次来自直接比对 ring key 向量的断言。撤销 TRA-81 恢复全部指纹和 stock replay，TRA-80 的 `restore_sampled_hidden_states` code object 保持原身份。随后撤销本地 TRA-80，`at_base` 通过。RSI 回执来自一个本地 participant，八 rank 来自 CPU 模拟。 [离线回执](offline-check.json)

## 归档 trace 与通信模型

在指定 rank0 trace 的 `execute_context_6(32768)_generation_0(0)` 将 Python frame、NCCL 注解、HIP launch correlation 和设备 kernel 对齐。`sparse_mla.py(78): build` 为 Seq 2821，CPU collective 100.045 µs，GPU 4,999.674 µs，输入 4,096 个 `int64`。`pcp_dspark.py(63): _link_pcp_chunks` 为 Seq 2825，CPU collective 85.133 µs，GPU 10,445.749 µs，输入 2,048 个 `int64`。对应原始 collective event ID 为 53766 和 55991，按帧与时长定位；未独立解析外部 `slice[1008042]` 编号。 [八 rank 解析](trace-audit.json) · [解析脚本](audit_trace.py)

这两次每 rank 提交 **48 KiB → 0**，逻辑 gather 输出 **384 KiB → 0**。同一 step 的第二份完整 SWA builder（Seq 2822）复用同一份本地结果时合计为每 rank **80 KiB → 0**，逻辑输出 **640 KiB → 0**。另外两笔 768 元素 SWA gather 属于裁剪尺寸，保留原路径。Ring 需要本步最多 48 KiB 异步 H2D 描述符和本地索引运算，SWA 需一次本地索引与 padding 掩码。两次目标 NCCL 的八卡最早到最晚启动差约为 5.435 ms 和 10.421 ms，各自最短 kernel 为 40.479 µs 和 33.279 µs。主要长尾与跨 rank 抵达差关联，15.445 ms 是 rank0 两段 kernel 时间之和，不能预报端到端净收益。 [八 rank 解析](trace-audit.json)

## 在线验收

用运行副本绑定当前保留事务。冻结 manifest 的 `txn-a6cf8a0d` 来自原 TRA-80 的落盘回执。排空后核对 Core、Plugin、Adapter 和四模块在八卡上实际执行的基线代码，特别是 PCP 的累计 TRA-80 源码。独立影子 overlay 对拍固定 4K 零命中与 64K 58,880 命中两负载的 `cache_positions`、完整 ring key、写槽和前驱索引，使用原 gather 输出并在结束后撤销。nmz30 八卡 trace 中，正式候选去掉的三笔 gather 在最后一个 rank 入场后的总区间为 0.110–0.124 ms/step，当前证据无法支持 ≥10 ms 性能准入。 [影子接口](shadow/README.md) · [影子离线回执](shadow/offline-check.json) · [八卡计时](trace-summary.json) · [队列与门槛](../../../codex-next-queue.md)
