## TRA-115 nmz10 PCP8 verification

The 64K RPS and P95 TTFT gates passed. The isolated 64K batch hit the padding branch on ranks 0–3 only (260/120/40/40/0/0/0/0). Both RSI trials were undone and all eight worker fingerprints matched A. HumanEval was gated off by the missing rank hits.

| Workload | A RPS | B RPS | RPS change | A P95 TTFT | B P95 TTFT | TTFT gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 12.5354 | 12.5226 | -0.10% | 1489.8 ms | 1488.2 ms | +0.11% |
| 64K | 6.7933 | 6.9671 | +2.56% | 2846.9 ms | 2734.8 ms | +3.94% |

Each formal batch completed 64/64 requests with zero failures.

64K witness hits by rank

- Rank 0: _rsi_small_q_padded=260, _rsi_worker_startup_flags=260
- Rank 1: _rsi_small_q_padded=120, _rsi_worker_startup_flags=120
- Rank 2: _rsi_small_q_padded=40, _rsi_worker_startup_flags=40
- Rank 3: _rsi_small_q_padded=40, _rsi_worker_startup_flags=40
- Rank 4: _rsi_small_q_padded=0, _rsi_worker_startup_flags=0
- Rank 5: _rsi_small_q_padded=0, _rsi_worker_startup_flags=0
- Rank 6: _rsi_small_q_padded=0, _rsi_worker_startup_flags=0
- Rank 7: _rsi_small_q_padded=0, _rsi_worker_startup_flags=0

Evidence `regression-nmz10-tra115-118-20261208_180608-YyTY8SGl/TRA-115-witness.json`.
