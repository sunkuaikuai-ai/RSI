### TRA-84 online verification on nmz10:1659

Result **accepted**.

- A 4K 64/64, 0 failed, 11.588776 RPS, P95 TTFT 1570.328 ms.
- A 64K 64/64, 0 failed, 5.950202 RPS, P95 TTFT 2998.255 ms.
- B 4K 64/64, 0 failed, 11.319684 RPS, P95 TTFT 1617.153 ms.
- B 64K 64/64, 0 failed, 6.079463 RPS, P95 TTFT 2906.775 ms.
- A2 4K 64/64, 0 failed, 10.867031 RPS, P95 TTFT 1699.947 ms.
- A2 64K 64/64, 0 failed, 5.952414 RPS, P95 TTFT 2982.166 ms.
- 4K B vs mean(A, A2) RPS +0.817%, P95 TTFT improvement +1.100%. A/A2 RPS spread 6.228%.
- 64K B vs mean(A, A2) RPS +2.153%, P95 TTFT improvement +2.790%. A/A2 RPS spread 0.037%.
- Eight-rank execution witness `{"0":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"1":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"2":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"3":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"4":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"5":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"6":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72},"7":{"hcu_vllm_das.v41_pcp_layer_split:_rsi_split_n_executed":72}}`.
- Recorded OOM events 0, VMFault/XID events 0. Waived 256 MiB warnings by stage `{"A-audit.json":111,"A2-audit.json":139,"A-warmup-audit.json":73,"B2-warmup-audit.json":132,"A2-warmup-audit.json":139,"B-audit.json":133,"B-warmup-audit.json":132}`.
- HumanEval 158/164.
- Local commits `vllm-hcu@655ae2ce0c2f33902ea57928f1655c5c274c5467`.
- Retained RSI transaction `txn-896e14c7`.

Evidence `issue/history/regression-nmz10-fix3-20261207_093246-759Tnzw8/TRA-84/result.json`
