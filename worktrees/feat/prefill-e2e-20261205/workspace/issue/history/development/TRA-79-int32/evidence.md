# TRA-79-int32 离线候选

候选在 EngineCore 发往八个 Worker 的 `execute_model` 广播中，将内容相等的长 `prompt_token_ids` 和 `prefill_token_ids` 压成一份有符号 int32。未打补丁的 Worker 解包后仍得到两个独立的 Python `list[int]`。CPU RPC 回放及本地 RSI 安装、见证、撤销和重新安装通过。 [冻结 manifest](candidate.json) · [离线回执](offline-check.json)

## 源码和执行路径

- 归档 TRA-80 基线为 Core `ac16089b56c7b870d45c377adedb673c2342ae77`、Plugin `947c66a38e6e539961da3640e49b04ba48da2dae`、Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`，Core wheel 为 `0.33.0+dtk2610.torch2130.2611101131.g7364da`。TRA-80 未改乘载 RPC 的 executor 文件。完整基线源取自本地 Core `c440c089fe9621c5b03e1618cf86a13e95de8bf1`，`MultiprocExecutor.execute_model:406` 编译出的 RSI code hash 与归档 nmz30 Core 指纹相同。源码全量 SHA-256、Git blob、目标行号和补丁摘要见冻结文件。 [TRA-80 保留绑定](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json) · [归档指纹](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/service-identity.json) · [冻结脚本](freeze_candidate.py)
- V2 `Scheduler.schedule` 在入批或 resume 后提交 `NewRequestData.from_request(..., req._all_token_ids)`，因此通常带有内容相同、对象不同的 prompt 和 prefill 列表。之后 `_make_cached_request_data` 在 V2/PP1 无 `new_token_ids` 和 `all_token_ids` 全量历史，即使处在同一个长 prompt 的后续 chunk。Prefix cache hit 只改变 `num_computed_tokens` 和本步行数。首次入批仍带全量 token。输出包含生成后缀或流式更新使两序列不同的重建路径继续传原数据。 [Scheduler 源码](fixture.v1.core.sched.scheduler.py#L1642) · [Cached 路径](fixture.v1.core.sched.scheduler.py#L1924) · [SchedulerOutput 源码](fixture.v1.core.sched.output.py#L41)
- 实际发送端是 Core 原生 `MultiprocExecutor.execute_model`，沿 `collective_rpc → MessageQueue.enqueue` 用 pickle protocol 5 对 `(method, args, kwargs, output_rank)` 只编码一次。Worker 经 `MessageQueue.dequeue → WorkerProc._execute_worker_rpc → Adapter Worker.execute_model →` Core V2 的 `add_requests`。插件 executor 在目标归档实例未加载。候选仅修改 Core 发送端，复制 wire 用的外层对象和需要打包的行。两个 sender reducer 共享一个 `array('i')`，由 pickle memo 保存一次。在接收端通过 Python 标准库的 array 重建函数及内置 `list` 各生成一个列表。既有 RPC method、kwargs、输出 rank、请求字段和 list ABI 沿用原值，无自定义类名跨进程传输。 [Core 候选](vllm.v1.executor.multiproc_executor.candidate.py) · [MQ 源码](fixture.distributed.device_communicators.shm_broadcast.py#L912) · [V2 接收](fixture.v1.worker.gpu.model_runner.py#L1215)
- 仅准入 V2、同步、eager、CT W4A8、DSpark、PCP8/DP1/TP1/PP1/DCP1、无 KV/EC connector 中至少 4,096 个 token 的纯文本行。要求两份列表等值且不同对象。已有 pickle memo 复用的同对象字段、短 prompt、混合 token/embed、MM、pooling、不同 prefill 内容及 int32 越界都走原路径。无跨步缓存或 Worker 状态；撤销时已发送的 bytes 仍可由原 Worker 解包，重新安装重放产生同样 wire bytes。 [候选补丁](TRA-79-int32-vllm.patch) · [离线回执](offline-check.json)

## 离线复演

- 使用真实 `SchedulerOutput`、`NewRequestData`、cached-request 构造、MQ enqueue/dequeue、Worker RPC dispatcher 和 V2 `add_requests` 的 Python 代码。共享内存 ring、ZMQ overflow 和 Worker 请求状态以 CPU fixture 模拟。八个 Worker 均收到相同完整对象，只有 output rank 回复。覆盖同批多请求、新入批与 cached chunk 续跑、64K 的 58,880 命中与 6,656 调度行、4K 门槛、空批、短 prompt 同批混合、int32 两端边界、越界、resumed 的生成后缀、同对象字段、MM/embed 及配置回退。 [测试脚本](check_candidate.py) · [原始数据](offline-check.json)
- 本地 Core `RoleEndpoint` 全文件安装、校验、提交并通过 `_int32_prompt_wire_pair` witness。八个本地 Worker role 对 Core-only 事务 abstain，仍按原协议报告 `committed` 和 `undone`。撤销后预绑定方法的 code object、Core 模块指纹和原始 wire 回放恢复。撤销前产生的候选 bytes 在撤销后仍可解包。第二次安装产出逐字节相同的 wire，见证及撤销再次通过。 [本地 RSI 回执](offline-check.json)

## CPU 微基准

CPython `3.12.13`，固定 seed 42，单进程，使用真实调度对象和 `execute_model` MQ tuple，pickle protocol 5。每组 10 次预热和 90 次计时。总耗时逐轮计算发送准备、编码和一次 stock list ABI 解包之和，再取中位数。SHM/ZMQ 测试验证协议，表内时间只统计 Python 处理。八 Worker 解包并行，单 Worker 解包时间不能乘八当作一步延迟。 [全量结果](offline-check.json)

| 同批请求 × token | 原 wire bytes | 候选 wire bytes | 原总耗时 | 候选总耗时 | 候选预打包后 pickle 编码 | 候选 Worker 解包 |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 4,096 | 263,108 | 133,213 | 2.410 ms | 1.511 ms | 0.056 ms | 0.683 ms |
| 1 × 65,536 | 523,729 | 263,475 | 5.063 ms | 2.829 ms | 0.046 ms | 1.299 ms |
| 4 × 65,536 | 2,091,214 | 1,050,278 | 20.528 ms | 15.085 ms | 0.293 ms | 8.609 ms |
| 8 × 65,536 | 4,182,563 | 2,099,347 | 41.860 ms | 23.883 ms | 0.543 ms | 11.055 ms |

单个 64K 请求的 int32 原始向量为 262,144 字节，实测完整 wire 缩减约 49.7%。4 × 64K 的原总成本复现约 20.5 ms。完整候选路径包含 int32 打包和两份标准 list 的重建，未复现 3–4 µs 的完整 RPC 编解包。收益取决于同一步新入批的 64K 请求数，普通 cached step 没有这份全量数据。当前证据无法把归档的 16.26 ms 步间空泡完全归因到本路径。 [全量结果](offline-check.json)

## 在线验收

使用 `candidate.json` 的运行副本绑定当时的保留事务。确认目标 Core 加载的是原生 `MultiprocExecutor.execute_model`，源码哈希和 code fingerprint 一致。使用固定两组 64/64 A/B 和既有 HumanEval 门槛。`proof_per_workload` 已请求保存两种负载的原始 `prove`。现有 runner 的逐负载汇总只处理 Worker witness，另用 `check_workload_witness.py` 读取同一批原始 JSON，验证 4K 和 64K 的 Core packing witness 增量均大于零，作为保留前的见证门槛。全部验证可用原协议撤销到该轮真实基线。 [验收器](../../rps-tools/run.py) · [离线回执解析](check_workload_witness.py) · [队列](../../../codex-next-queue.md)
