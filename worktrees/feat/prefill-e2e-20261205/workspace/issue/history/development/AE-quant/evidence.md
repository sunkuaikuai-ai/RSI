# DSpark draft context INT8 量化复用

台账候选 `AE-quant`。本地查重将它指向 TRA-86 的 DSpark 重复量化细项，工单正文和归属待 Linear 核对。TRA-78 修改 BF16 `main_proj` 的权重布局，TRA-79 修改 Core 与 Worker 的空 draft RPC，本候选只变更后续 context 投影的激活量化。 [工单映射](../../letter-to-tra.tsv#L43) · [历史台账](../../decisions.tsv)

Plugin `adapter_extension/src/hcu_vllm_das/models/dsv41_dspark.py:104` 的 `HcuDSparkDeepseekV41ForCausalLM.precompute_and_store_context_kv` 对同一个 BF16 `[M,5120]` 输入分别执行三个 CT INT8 投影。候选复用已安装的 `ops.scaled_int8_quant` 和 `hcu_adapter.rms_int8_scope`，在一次调用内按 tensor identity 分享 INT8 payload 和 FP32 per-row scale。三次 GEMM、KV norm、slot mapping 和 KV 写入照常执行。候选检查每层的原生 Triton 动态对称 CT INT8 契约、dtype、布局和 hooks，已存在的匹配 scope、capture、失配或预量化 OOM 使用原路径。回执 `_draft_context_quant_used` 计一次实际共享。 [冻结补丁](AE.patch) · [RSI 计划](candidate.json)

替换实例 64K 启动 Prof 的 rank 0 捕获 1 个 6,656 行调用和 4 个 32,768 行调用，每次有三次量化和三次 GEMM。原量化累计 **10.015 ms**，消去每次后两次的归档时长共 **6.674 ms**。32K 一步可消去约 **1.584–1.586 ms** 的孤立 kernel 时长。32K INT8 operand 约 **160.125 MiB**，新路径将同一份 operand 持有至整个调用结束。该归档没有证明关键路径收益、显存峰值变化或 4K 的实际命中。 [归档测量](trace-audit.json)

本地 RSI 重放验证 `3→1`、模拟 KV 插入参数与值一致、unsupported/OOM 回退、外层 scope 保留、异常清理和撤销指纹。`git apply --check --whitespace=error-all` 在 `8f64168` 上通过。两组固定负载均须 64/64 且 RPS 上涨，八卡必须真实命中，再跑完整 164 题 HumanEval（关闭 thinking，`max_tokens=16000`，至少 157 题正确）。单次 A/B 为任务书验收读数。 [本地 RSI 回执](local-rsi.json) · [对拍脚本](check_candidate.py) · [任务书](../../../codex-rps-goal.md)

## 正式 A/B

两组各 64/64，八卡各 25 次实际共享，原始 `prove ok=true`。4K +0.42%，64K −18.25%。后者未过门槛，`txn-eafe9895` 已完整撤销。64K 正式批附近的 256 MiB 分配失败告警为 A 24、B 104。需用 allocator 生命周期证据才能将告警归因给共享 operand。 [正式结果](../../rps-nmz16-TRA86-context-quant-20261205_224123-0TjME71S/result.json) · [时序](../../rps-nmz16-TRA86-context-quant-20261205_224123-0TjME71S/request-timing-audit.json) · [撤销](../../rps-nmz16-TRA86-context-quant-20261205_224123-0TjME71S/undo-workers.json)
