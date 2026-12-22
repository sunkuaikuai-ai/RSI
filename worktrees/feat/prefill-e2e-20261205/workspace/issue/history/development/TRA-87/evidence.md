# TRA-87 · PCP8 + EP8 Prefill 双微批 overlap 架构审计

**当前基线需要独立冷启动原型。** 通用 vLLM 和 SGLang 有 DBO/TBO，但当前 DP1/PCP8/EP8、DSpark、Engram、SWA replay 与 FP4 Indexer 有分别的初始化和执行约束。仅改 flag 或替换入口函数无法建立两份执行状态和一致的 collective 顺序。本项完成离线设计与显存预算，无 hot-patch。[基线源码绑定](source-binding.json)

## 已有实现和当前阻塞

| 位置 | 已有实现及限制 |
| --- | --- |
| 本地 Core `c440c089` | `ParallelConfig.enable_dbo` 与 `ubatch_size` 负责配置，MRV2 的 `UBatchRunner` 在初始化期建两份 metadata buffers 与 ForwardContext，借助 compute/comm streams、线程和事件交替执行。`maybe_build_ubatch_runner()` 对 **DP≤1** 直接返回 `None`。`_get_dbo_unsupported_features` 排除 PCP/DCP>1、speculative decoding 等。在 DeepSeek V4.1 上，Engram 校验单独拒绝 ubatching。当前 service 的 PCP8 + EP8 使用 DP1，EP world size 不能替代 DP 握手。|
| `vllm-hcu` `947c66a` | 老 runner 有 `UBatchWrapper` 分支，worker 可初始化两个 workspace 槽位。当前 DSV4.1 PCP 入口依赖 MRV2。LayerSplit 的 `prefill_pages_scope` 是 `ContextVar`，包含可变 receive 状态与 replay 关联。`WindowBalancedPCPManager` 与 replay model state 依赖整步的 rank token 计划及单份 replay batch。旧分支不能直接承载这些状态。|
| `adapter-das` `6a1648f` | `pcp_fork.validate_config` 显式拦 DBO，原因是 metadata/collective ordering。DSV4.1 FP4 Indexer 的 feature validate 独立拦 DBO/EPLB。HT dispatch/combine 本身可以拆阶段，当前模型同时使用固定容量、sender INT8、static expert map。Core 通用 `DeepEPHTPrepareAndFinalize` 用两个 handle slot，ROCm DBO 路径仍显式同步，避免下一微批提前复用 Buffer-owned workspace。|
| `data/reference/codebase` | SGLang `8e8000a6` 提供 `--enable-two-batch-overlap`、DP/forward batch preparer 与 stage executor。SGLang-DAS `10bfb0c2` 提供按 subbatch 选择独立内层 DeepEP dispatcher 和 residual stream 的方案，并在 DeepSeek V4.1 与 HIP DeepSeek-V4 prefill CP 的 config hook 显式排除 TBO。参考 `vllm` `2cf0a691` 可查通用 microbatch 路径，`vllm-community-main` 源文件可读但 Git worktree 元数据失效，未取到提交。DeepEP `5926bb02` 提供 layout、dispatch、combine 和 events，模型级的 metadata/replay 归属仍由上层解决。|

[Core 校验](../../../../../../../../vllm/vllm/config/vllm.py#L3222) · [MRV2 runner](../../../../../../../../vllm/vllm/v1/worker/gpu/ubatch_utils.py#L545) · [Adapter PCP gate](../../../../../adapter-das/hcu_adapter/kernels/pcp_fork.py#L308) · [FP4 gate](../../../../../adapter-das/hcu_adapter/features/dsv41/fp4_indexer.py#L152) · [SGLang-DAS TBO](../../../../../../../../data/reference/codebase/sglang-das/python/sglang/srt/batch_overlap/two_batch_overlap.py#L1162) · [SGLang-DAS V4.1 gate](../../../../../../../../data/reference/codebase/sglang-das/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L319)

## 达到可比验收的最小改动面

1. **切分位置**。在全局 scheduler 输出完成 admission 后、PCP partition 之前，按完整 request 或互不依赖的 request chunk 切成 A/B。8 ranks 以同一全局计划、request 顺序和约定的空微批规则执行。同一个 request 不同时进入两个微批，避免同轮 prefix/KV 写读竞争。先限定 eager、全 Prefill、两组有足够 token，混合 decode、复杂 replay、外部 KV load 与空分组走原入口。两边分别 materialize PCP restore/gather 索引、write mask、序列位置、SWA ring keys、Indexer metadata 与 slot mapping。改动面涉及 MRV2 dispatch、`PCPManager` 和 LayerSplit planner。
2. **状态归属**。两个微批各自持有 ForwardContext、`PrefillPages` receive validity、replay state、Indexer TopK/candidate bank、模型 scratch 和 stream events。当前通用 `forward_context` 借助 host handoff 在两个线程间切换全局引用。插件的 ContextVar 需在每个 runner 内显式进入相应 scope。共享 KV 存储和只读权重可以复用，跨微批必须验证同物理页的读写不重叠，且状态能恢复到原始全局 batch 的 request/token 顺序。保持 `TRA-80` 对采样与 dSpark 的顺序语义，等两份 forward 都完成后按原映射合并，再处理 sampling/draft。
3. **通信调度**。第一阶段只配对 A 的计算与 B 的 DeepEP dispatch/combine，固定每个 EP communicator 在八 rank 上的 stage/ubatch 顺序。给 handle、receive buffers、临时量化数据和完成事件明确 owner，在 vendor buffer 仍会复用时保留等待。第二阶段再考虑 PCP NCCL 与另一微批计算互相覆盖。PCP 与 EP 复用同一组设备和互联，不能从两个 stream 就推导出收益，还要检查链路和 CU 争用。后续把 SWA replay、Engram、dSpark 与 prefix hit 逐项接回，并分别证明顺序和数值。

## 显存预算与收益判定

- 按原配置 `max_num_batched_tokens=32768`、PCP8，平均单 rank 为 4096 行。在 `H=5120` 的 DSV4.1 fixture 口径下，一份 4096×H BF16 激活约 40 MiB/rank，均匀两分时额外在飞半批激活约 20 MiB，每有一份中间激活就按该数再计。显存按最坏 rank 和允许的最大微批估算，另计残差、多路 MHC、临时量化 scales 和位置张量。参数权重和互不冲突的持久 KV 页可共用。
- 以归档 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32` 为口径，仅增加一个 32 MiB logits 预算。`fp4_workspace.workspace_bytes` 还按 score 相关 temporaries、TopK、packed KV 和 query rows 计算峰值，32 MiB 无法覆盖其全部占用。第二份 workspace 需要在 KV allocator 确定容量前 profile，含按 `(ubatch,lane)` 分配的动态和持久资源。
- 归档 intranode HT 配置 `VLLM_DEEPEP_BUFFER_SIZE_MB=2048`，Core HT manager 以此创建 NVL buffer。若隔离两个 vendor buffer，单个额外完整 NVL buffer 即约 **2 GiB/rank**，另计 receive/expand、GEMM2、combine 和碎片。共享单 buffer 加事件的方案可以先测这 2 GiB 能否省下，但 synchronize 或串行 workspace 所让出的性能也须计入。归档 dSpark 的独立 HT receive buffer 为 289605504 B/rank（约 276.19 MiB），量级用于核对容量，不能当作第二微批的实际 HT 增量。[归档启动配置](../../../../ifb/p/test_prof_p/20261205_082152_fMa4FR/serve_p.sh#L29) · [归档 dSpark 日志](../../../../ifb/p/test_prof_p/20261205_082152_fMa4FR/vllm_server.log#L294) · [HT 配额](../../../../../../../../vllm/vllm/distributed/device_communicators/all2all.py#L255) · [ROCm 共享 workspace 等待](../../../../../../../../vllm/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py#L89)
- 41.7 ms overlap 与预估 100–120 ms 属于题设线索。现有审计未按八 rank 聚合这个总量。是否双批有利取决于新增 split/padding、原有单批 kernel 效率、两批通信与可隐藏的关键路径。原型需分别记录单批、双批串行、双批 overlap 的八 rank 时间线、显存水位和 RPS，并保留请求级准确率及 KV 写读对拍。若只能保留一次 HT 同步，先衡量已隔离 handle 后能否隐藏通信，再决定是否值得配置第二池。

RSI 在已经具备完整双微批运行结构且按双槽预热的冷启动原型上，可用于切换局部 stage 顺序或 policy。当前实例的初始化时 workspace/communicator、跨 rank 新 collective 计划、可变状态和预热生命周期都需要同时改变，因此本票停在架构审计。
