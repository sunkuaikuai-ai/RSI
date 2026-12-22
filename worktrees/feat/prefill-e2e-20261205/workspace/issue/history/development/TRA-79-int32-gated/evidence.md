# TRA-79-int32-gated 离线验证

冻结源码与实测 `TRA-79-int32` 只差 `len(prompt) < 4096` → `len(prompt) < 8192`。这个条件在列表值比较、建 `array('i')`、构造 reducer 和复制行之前执行。纯短批把原 `SchedulerOutput` 对象直接交给原 RPC，其 `pickle` 字节与基线一致。Core 热更增加的调用仍包含准入检查和长度判断，CPU 验证支持零打包、零复制以及原始序列化路径。 [冻结补丁](TRA-79-int32-gated-vllm.patch) · [原候选](../TRA-79-int32/candidate.json)

- 门控取原始 `prompt_token_ids` 长度，4,096 和 8,191 token 各有 0 次 `array` 和 `copy`。8,192 token 命中一次。混合批 `[4096, 8192, 8191, 65536]` 仅打包第二、第四行，另外两行保留原对象。64K 首块即使只调度 1,024 token 仍命中。 [CPU 用例](offline-check.json)
- 64K 冷首块与 58,880 token prefix hit 均命中。后者分配 6,656 个当步 token，仍按完整 65,536 token 判定。已调度请求的 cached continuation 走原路径，八个模拟 Worker 保留完整请求 token 与 prefix computed 状态。原准入对等值独立 list、模型配置及 int32 可表达范围的要求继续适用。别名、生成后缀、混合模态、embedding 和越界用例对拍通过。 [CPU 用例和 Worker 回放](offline-check.json)
- 使用 checkout 的 `SchedulerOutput`、MQ 和 Worker 路径回放，覆盖共享内存、mock ZMQ overflow、单答复 rank 和 Worker 的 Python list ABI。单条 64K prefix-hit RPC pickle 从 `523,737` 降至 `263,483` 字节。模拟每负载 64 条新请求，4K/64K 的打包 witness 增量为 `0/64`。 [原始 mock proof 与回放](offline-check.json)
- Core `RoleEndpoint` 完成 prepare、validate、commit、undo 和重装，八 Worker 端点均 abstain。撤销后原函数指纹、原始 RPC 字节及 `at_base` 恢复，在途已打包 bytes 可用原 ABI 解码，重装发送的长请求字节一致。CPU 验证使用与历史 Core 指纹匹配的 Python 3.12。 [离线 RSI 回执](offline-check.json)

历史未门控版 64K A1/B/A2 为 `6.227672 / 6.322350 / 6.227218 RPS`，B 比 A1/A2 均值 `+1.52%`。4K 为 `11.854995 / 11.883077 / 12.010208 RPS`，B 比均值 `−0.42%`。原版两个正式批均打包 64 次。门控版的 64K 线上收益、4K RPS 和 HumanEval 由主验收轨复测。 [历史结果](../../rps-nmz30-TRA-79-int32-formal-20261206_154046-RR24v8db/result.json) · [历史 witness](../../rps-nmz30-TRA-79-int32-formal-20261206_154046-RR24v8db/core-workload-witness.json)

在本目录执行 `CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3.12 check_candidate.py` 可重跑 CPU 验证。`freeze_candidate.py` 从归档源码和 Git 对象生成冻结包，并执行 `git apply --check --whitespace=error-all`。 [CPU 验证脚本](check_candidate.py) · [冻结脚本](freeze_candidate.py)
