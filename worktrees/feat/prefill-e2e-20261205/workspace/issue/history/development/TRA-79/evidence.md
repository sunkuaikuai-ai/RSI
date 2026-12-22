# TRA-79 · DSpark 同步 draft-token RPC 去重预研

台账按任务书的 TRA-79 范围登记。工单正文和 TRA-78 至 TRA-87 的在线查重由发起方核对。该方向与 O 的专家计数、AA 的融合通信、AB 的专家 gather 以及 X 的 compressed KV 反量化无重叠。 [任务书](../../../codex-rps-goal.md) · [历史台账](../../decisions.tsv)

## 目标调用

nmz16 固定 V2 Model Runner、eager、同步调度、DSpark5、PCP8/EP8。解析启动后和慢态两份 64K 五步 Prof 的 16 个 gzip trace，以 V2 Model Runner 文件和函数名计数。两份归档的八卡均各有 5 次 `execute_model`、5 次 `sample_tokens`、5 次 `take_draft_token_ids`。`EngineCore.post_step` 在同步推测解码且有模型执行时发 draft RPC。Executor 广播给八个 worker，只有输出 rank 发送回复。每省一次 RPC 就少一次广播和一次单 rank 回复。五步窗口没有量化整批的收益，4K 尚无 kernel 或 CPU trace。 [启动配置](../../../../ifb/p/test_prof_p/20261205_190727_ghtbRr/serve_p.sh#L105) · [两份八卡 trace](../../../../ifb/p/test_prof_p/20261205_190727_ghtbRr/torch_profiler) · [Core 调用](../../../../../../../../vllm/vllm/v1/engine/core.py#L699) · [Executor 调用](../../../../../../../../vllm/vllm/v1/executor/multiproc_executor.py#L437)

## 空 draft 的调用契约

优先验证省掉已知为空的 draft RPC。V2 调度器对未结束的 prefill chunk，以及本步肯定达到 `max_tokens` 的请求，判断本步新 draft 无后续消费者。固定 4K 和 64K 正式批每条只生成 1 token，因此这两类覆盖实验的预期请求形状。实际准入以当步 `SchedulerOutput.skip_drafts`、V2/同步/DSpark 与 DP1/PP1 路径为准，保留异步、结构化输出、connector 或其他 runner 的原处理。现行 `sample_tokens` 还承担采样、PCP 恢复和请求状态推进，继续照常运行。 [调度判定](../../../../../../../../vllm/vllm/v1/core/sched/scheduler.py#L502) · [V2 执行状态](../../../../../../../../vllm/vllm/v1/worker/gpu/model_runner.py#L2118) · [V2 消费](../../../../../../../../vllm/vllm/v1/worker/gpu/model_runner.py#L2149)

V2 的 `DraftTokensHandler.get_draft_tokens()` 对无 draft 候选的请求可返回每请求空列表。用本地 AST 提取当前 Core 的 handler 与 scheduler 原方法复演四组用例，确认空列表会清掉 prefill 请求的旧 `spec_token_ids`，也会对 live 非 prefill 请求调用校验后替换旧值。只有准确复用同一 scheduler 更新逻辑才可省略 IPC。保留 `post_step` 已有路径也让 PP 与多层 MTP 继续走原流程。 [空 draft 返回](../../../../../../../../vllm/vllm/v1/worker/gpu/spec_decode/utils.py#L82) · [调度器更新](../../../../../../../../vllm/vllm/v1/core/sched/scheduler.py#L2862) · [Plugin 保留的 Core 入口](../../../../../vllm-hcu/vllm_hcu/patch/platform/framework_opt/patch_engine_core.py#L139)

## 已冻结的候选和回执

最终补丁把单次回复放在现有采样 RPC 上。Adapter 的 `Worker.sample_tokens` 调用原采样后，核对 V2 `AsyncOutput` 和 `DraftTokensHandler` 的当步状态。只有 `K=0`、没有待同步的 draft 数据、handler 与输出共享同一个请求 ID 列表时才标记。Worker 准入限定到固定的 eager、同步、DSpark、PCP8、DP1/PP1、W4A8 无 connector 路径。标记沿现有 MQ 的 pickle 序列化传输。Plugin 的 `HcuMultiprocExecutor.collective_rpc` 只在收到单答复 rank 的有效标记后保留一份请求 ID。紧接的 `take_draft_token_ids` 在本地生成相同顺序的 `DraftTokenIds(req_ids, [[], …])`。中间若有任意其他 RPC，旧标记即失效。`EngineCore.post_step` 继续调用原 scheduler 更新逻辑，包括清除历史草稿。 [Plugin 补丁](TRA-79-plugin.patch) · [Adapter 补丁](TRA-79-adapter.patch) · [冻结计划](candidate.json)

本地 RSI 在加载双仓原始模块和现存绑定方法后，按 `core` 和 `worker` 分别安装补丁。CPU fixture 模拟八个 Worker 和单输出 rank，通过 pickle 传递采样回复。空 draft 路径少一次广播，原请求顺序、采样 token、空 draft 内容及 scheduler 状态均相同。六个回退测试覆盖非零 K、请求列表不一致、待同步 draft、间隔执行新 RPC、非阻塞 RPC 和带 grammar 的采样。Executor 已失败时仍按原逻辑报错。撤销后原代码对象和两侧指纹恢复，原 RPC 序列复现。 [本地测试](check_candidate.py) · [原始回执](local-rsi.json)

验收脚本按角色收集原始状态及指纹。通过门槛需要八卡 `_mark_empty_drafts` 和 Core `_empty_draft_reply` 计数相等且为正，并继续执行双负载、原始 RSI 和 HumanEval 门槛。模拟验收覆盖八卡与 Core 一致、Core 计数不等和缺一 rank 三种情况。后两种均在精度前拒绝，并核对两侧撤销。CPU 复演采用 mock Worker、MQ 和 `AsyncOutput`。目标运行栈上的命中、RPS 和精度待实测。 [验收入口](../../rps-tools/run.py) · [模拟验收回执](harness-check.json) · [固定验收门槛](../../../codex-rps-goal.md)

冻结计划的 `accepted_txns` 指向原 nmz16 实例中的 AB。原实例已退出，重新验收前需要获得授权，核对新实例实际加载的累计版本、RSI 身份和事务状态，再绑定计划。 [服务退出回查](../../recovery-nmz16-20261205_190332-8n4HOiUE/post-exit-readback.log)

## nmz16 替换实例的真实 Core 入口

新实例的运行态 fingerprint 显示实际入口为 `vllm.v1.executor.multiproc_executor.MultiprocExecutor.collective_rpc`。从容器内安装源码重新生成 RSI 输入。底层广播、回复、容错与聚合保留原逻辑，只有已核实空草稿的同步调用使用同一候选机制。Python 3.12 隔离 fixture 编译完整原模块并比对 `68663ede5925f79f`，CPU 对拍和两侧撤销通过。计划使用新实例空事务清单，因为 AB 已随源码加载。`phase2_deadline_s=20` 仅应用于此轮安装和撤销。 [实例身份](../../recovery-nmz16-20261205_210655_E8jK7e/result.md) · [新计划](core-v033/candidate.json) · [Core RSI 差异](core-v033/core-rsi.patch) · [本地回执](core-v033/local-rsi.json)
