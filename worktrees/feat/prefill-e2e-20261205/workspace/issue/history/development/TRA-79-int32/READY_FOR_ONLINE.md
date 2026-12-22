# TRA-79-int32 已通过离线准入

`codex-prefill-next` 可接手 Core-only RSI 冻结包。八 Worker 原协议回放、边界回退、在途 bytes 与撤销兼容、重新安装均已离线验证。 [冻结 manifest](candidate.json) · [离线结果](offline-check.json) · [执行路径和微基准](evidence.md)

- 绑定当前实例的保留事务和原生 Core `MultiprocExecutor.execute_model:406` 指纹。冻结包记录的是 TRA-80 归档事务 `txn-a6cf8a0d`，后续保留事务以验收现场为准。 [保留记录](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json)
- 按队列执行固定双负载 A/B 和 HumanEval 164。保留前检查两负载原始 `prove` 的 Core packing witness 增量。 [逐负载 witness 校验](check_workload_witness.py)
- 单个 64K prompt 的完整 wire 从 523,729 缩至 263,475 字节，CPU 打包、编码和单 Worker 解包中位数从 5.063 ms 降至 2.829 ms。线上 16.26 ms 空泡的可消除份额待核实。 [微基准](evidence.md#cpu-微基准)
