### TRA-88-C online verification on nmz10:1659

Result **accepted**.

- A 4K 64/64, 0 failed, 10.998123 RPS, P95 TTFT 1712.422 ms.
- A 64K 64/64, 0 failed, 6.069588 RPS, P95 TTFT 2917.610 ms.
- B 4K 64/64, 0 failed, 12.147047 RPS, P95 TTFT 1522.928 ms.
- B 64K 64/64, 0 failed, 6.640684 RPS, P95 TTFT 2867.320 ms.
- A2 4K 64/64, 0 failed, 11.966141 RPS, P95 TTFT 1548.861 ms.
- A2 64K 64/64, 0 failed, 6.550692 RPS, P95 TTFT 2894.722 ms.
- 4K B vs mean(A, A2) RPS +5.791%, P95 TTFT improvement +6.606%. A/A2 RPS spread 8.802%.
- 64K B vs mean(A, A2) RPS +5.238%, P95 TTFT improvement +1.337%. A/A2 RPS spread 7.926%.
- 4K B vs restarted stock A2 RPS +1.512%.
- 64K B vs restarted stock A2 RPS +1.374%.
- Eight-rank execution witness `{"7":200,"5":200,"2":200,"6":200,"4":200,"1":200,"3":200,"0":200}`.
- Recorded OOM events 0, VMFault/XID events 0. Waived 256 MiB warnings by stage `{"A/round-gpu-observation.json":139}`.
- HumanEval 158/164.
- Local commits `lightop@064ef606953e8f23215a819c9b59f340771bd2da`.

Evidence `issue/history/regression-nmz10-fix3-20261207_093246-759Tnzw8/TRA-88-C/result.json`
