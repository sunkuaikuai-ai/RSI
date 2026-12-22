# TRA-88-A

STATUS: DROPPED_AFTER_CONTIG_COST

The standalone candidate used the existing LightOp QKV-A RMSNorm/INT8 op and materialized the packed KV split with `kv.contiguous()`. Every input reached the installed `torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert` on nmz16 GPU 0 inside `vllm_033_1126_laibao`. The fixture used the serving head dimensions (64 heads, Q rank 1280, KV dimension 512) and the 584-byte FP8 SWA record. The stock side used the wheel's actual Q/KV split and RMSNorm. The projected timings include both INT8 GEMMs, KV materialization and the fused insert. The preparation timings use a fixed Q to exclude the two GEMMs.

| Workload | T | Contiguous KV / insert | Preparation and insert stock → fixed | With projections stock → fixed | Speedup with projections |
| --- | ---: | --- | ---: | ---: | ---: |
| 4K | 512 | PASS | 1.006 → 1.002 ms | 1.285 → 1.285 ms | 1.000× |
| 4K | 832 | PASS | 1.627 → 1.618 ms | 2.111 → 2.108 ms | 1.001× |
| 4K | 4096 | PASS | 6.983 → 6.931 ms | 9.137 → 9.094 ms | 1.005× |
| 64K | 4096 | PASS | 6.950 → 6.910 ms | 9.102 → 9.034 ms | 1.008× |
| 64K | 6656 | PASS | 10.873 → 10.819 ms | 14.359 → 14.275 ms | 1.006× |

INT8 codes differed by at most one and scales matched exactly. The maximum relative Q RMSE after projection and RoPE was 8.68e-5. One cache byte differed in the T=6656 fixture. The 1.25× threshold was missed on all five shapes. [GPU log](nmz16.log)

The test expects the standalone A experiment on `PYTHONPATH`. It can be reconstructed from the archived combined patches by selecting the `v41_pcp_layer_split.py`, `dsv41_int8_linear.py` and `rms_int8_scope.py` hunks and changing the candidate return to `return qr, None, kv.contiguous()`. [Test](test_tra88_a.py)
