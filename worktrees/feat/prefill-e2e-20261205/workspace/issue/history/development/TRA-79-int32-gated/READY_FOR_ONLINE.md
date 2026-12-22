# TRA-79-int32-gated 主验收交接

CPU 门控、八 Worker 原协议回放和本地 RSI 安装、撤销、重装已通过。冻结包只编辑 Core 的 `vllm.v1.executor.multiproc_executor:MultiprocExecutor.execute_model:406`。4K 无打包，符合原有准入条件的 64K 新请求使用原实测版的 int32 预打包。 [冻结 manifest](candidate.json) · [补丁](TRA-79-int32-gated-vllm.patch) · [离线回执](offline-check.json)

1. 用运行副本核对 Core 安装版本 `0.33.0+dtk2610.torch2130.2611101131.g7364da`、模块源 SHA-256、`execute_model:406` 基线指纹 `fd3c0b78ac2f3586`，以及 Plugin `947c66a`、Adapter `6a1648f`。冻结清单的 `accepted_txns` 是空占位，按本轮实例核实后填入运行副本。安装后保留 Core committed 和八 Worker abstain 回执。 [冻结 manifest](candidate.json)
2. 按主验收轨固定负载做 A/B/A2，64 请求、并发 16、每请求输出 1 token、无 profiler。4K 为 4,096 输入 token、无前缀命中，64K 为 65,536 输入 token、命中 58,880 前缀 token。分别保存 B 的两个正式批紧邻 `prove` 前后快照，把 64K 的前缀预热放在计数窗口外。 [历史固定负载和回执](../../rps-nmz30-TRA-79-int32-formal-20261206_154046-RR24v8db/B/) · [分批采集入口](../../rps-tools/proof_client.py)
3. 用 `python3.12 check_gated_witness.py <运行目录>` 验收 `_int32_prompt_wire_pair` 正式批增量，4K 必须为 `0`，64K 必须为 `64`。通用 `rps-tools/run.py compare` 的分批判据要求两批都大于零，直接使用会拒绝本候选的正确 4K 结果。主验收轨需在正式运行编排中采用上述逐批判据，并保留全局 RSI proof 和原始批回执。 [离线回执中的 0/64 计数](offline-check.json) · [通用判据](../../rps-tools/run.py#L458)
4. 对比本轮 B 与 A/A2，核对 4K 退化和 64K 增益。满足主验收轨门槛后跑 HumanEval 164 并按流程决定保留。撤销时核对 Core 原指纹、八 Worker abstain 状态、保留事务和服务身份。 [历史 A/B/A2](../../rps-nmz30-TRA-79-int32-formal-20261206_154046-RR24v8db/result.json) · [本地撤销回执](offline-check.json)

`+1.52%` 来自未门控版本。门控包的在线增益及 4K RPS 由本轮 A/B/A2 确认。 [离线与历史数据](evidence.md)
