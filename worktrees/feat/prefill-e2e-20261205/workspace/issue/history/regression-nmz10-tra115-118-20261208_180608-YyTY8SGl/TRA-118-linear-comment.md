## TRA-118 nmz10 PCP8 verification

The isolated 64K workload recorded 534 asynchronous broadcast enqueues and waits per rank. Three formal pairs had 64K RPS down 1.11% and P95 TTFT up 0.41%, so both 64K performance gates failed. All formal batches finished 64/64 without a request failure or new GPU fault. RSI was undone and the eight worker fingerprints matched the TRA-117-enabled A group. HumanEval was gated off by performance.

| Workload | A RPS | B RPS | RPS change | A P95 TTFT | B P95 TTFT | TTFT gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 12.5660 | 12.5069 | -0.47% | 1516.5 ms | 1507.6 ms | +0.58% |
| 64K | 6.8211 | 6.7451 | -1.11% | 2789.3 ms | 2800.7 ms | -0.41% |

Each formal batch completed 64/64 requests with zero failures.

64K witness hits by rank

- Rank 0 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 1 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 2 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 3 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 4 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 5 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 6 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534
- Rank 7 recorded _rsi_async_bcast_enqueued=534, _rsi_async_bcast_waited=534

Evidence `regression-nmz10-tra115-118-20261208_180608-YyTY8SGl/TRA-118-performance.json`.
