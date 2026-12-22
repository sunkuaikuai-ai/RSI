### TRA-88-B online verification on nmz10:1659

Result **accepted**.

- A 4K 64/64, 0 failed, 11.518138 RPS, P95 TTFT 1619.795 ms.
- A 64K 64/64, 0 failed, 5.926715 RPS, P95 TTFT 2997.661 ms.
- B 4K 64/64, 0 failed, 11.690474 RPS, P95 TTFT 1574.719 ms.
- B 64K 64/64, 0 failed, 5.950603 RPS, P95 TTFT 2975.777 ms.
- A2 4K 64/64, 0 failed, 11.609708 RPS, P95 TTFT 1576.666 ms.
- A2 64K 64/64, 0 failed, 5.906824 RPS, P95 TTFT 3002.261 ms.
- 4K B vs mean(A, A2) RPS +1.094%, P95 TTFT improvement +1.471%.
- 64K B vs mean(A, A2) RPS +0.572%, P95 TTFT improvement +0.806%.
- Eight-rank execution witness `{"0":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":480},"1":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500},"2":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500},"3":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500},"4":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500},"5":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500},"6":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500},"7":{"hcu_adapter.kernels.mla_sparse_prefill_dtk:_rsi_zero_copy_executed":500}}`.
- Recorded OOM events 0, VMFault/XID events 0. Waived 256 MiB warnings by stage `{"A-audit.json":160,"A2-audit.json":160,"A-warmup-audit.json":160,"B2-warmup-audit.json":160,"A2-warmup-audit.json":160,"B-audit.json":160,"B-warmup-audit.json":160}`.
- HumanEval 158/164.
- Local commits `vllm-hcu@fc4090e969ac8688a17616f6e64d31c0b38936ba`, `adapter-das@7297d0c82bbd0915e65f3ff891ae0663207ccf03`.
- Retained RSI transaction `txn-b7048c1d`.

Evidence `issue/history/regression-nmz10-fix3-20261207_093246-759Tnzw8/TRA-88-B/result.json`
