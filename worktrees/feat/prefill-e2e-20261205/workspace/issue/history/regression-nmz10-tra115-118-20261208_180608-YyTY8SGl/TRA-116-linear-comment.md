## TRA-116 nmz10 PCP8 verification

The 48, 32, and 24 SM sweep completed with eight-rank W4A8 overlap and configuration witnesses. 48 SM led the sweep. Three formal A/B pairs with 48 SM showed a 0.27% decrease in 64K RPS, so the positive-throughput gate failed. The 64K P95 TTFT improved 0.68%. RSI was undone and all eight worker fingerprints matched A. HumanEval was gated off by throughput.

| Workload | A RPS | B RPS | RPS change | A P95 TTFT | B P95 TTFT | TTFT gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 12.5253 | 12.5251 | -0.00% | 1503.0 ms | 1514.4 ms | -0.76% |
| 64K | 6.7918 | 6.7733 | -0.27% | 2783.4 ms | 2764.6 ms | +0.68% |

Each formal batch completed 64/64 requests with zero failures.

64K witness hits by rank

- Rank 0 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 1 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 2 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 3 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 4 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 5 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 6 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320
- Rank 7 recorded _rsi_dispatch_overlap_executed=640, _rsi_pcp8_sm_config_selected=320

Evidence `regression-nmz10-tra115-118-20261208_180608-YyTY8SGl/TRA-116-performance.json`.
