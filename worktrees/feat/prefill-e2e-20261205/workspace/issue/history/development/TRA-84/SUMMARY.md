# TRA-84 | Default Split-N compressor KV/score projection

STATUS: FROZEN_GPU_VERIFIED

The nmz10 retry reached hipBLASLt and logged vendor HIP OOM at `hipblaslt.cpp:202`. The updated patch defaults to two 512-column `torch.mm` calls and concatenates their FP32 outputs. Split-N requires CR2 width 1024, M ≥ 832, a non-capturing stream and allocator headroom for both halves, the concatenated output and a 16 MiB margin. Smaller shapes and insufficient headroom use stock `torch.mm`. The optional vendor backend requires explicit `VLLM_HCU_COMPRESSOR_GEMM_MODE=hipblaslt`. [nmz10 result](../../regression-nmz10-batch2-online-20261207_021329-R66XC07d/TRA-84/result.json)

The installer rewrites the exact closure in the deployed `DeepseekV4Attention._run_parallel_input_projections` descriptor. On nmz16 the dedented source SHA-256 matched the nmz10 proof for both the base and the ROCm delegating wrapper. The closure matched once in the base and zero times in the wrapper. The second install preserved the identity of the installed base method, and the wrapper's identity was preserved. [Binding proof](../../regression-nmz10-batch2-online-20261207_021329-R66XC07d/TRA-84-binding-preflight/source-target-proof.json)

Tests ran on nmz16 GPU 0 inside `vllm_033_1126_laibao` with the serving `ROCBLAS_TENSILE_LIBPATH` and `expandable_segments:False,max_split_size_mb:256`.

| Shape [M, K, N] | Default dispatch | Stock → default | Speedup |
| --- | --- | ---: | ---: |
| [512, 5120, 1024] | stock | 0.91352 → 0.91353 ms | 1.000× |
| [832, 5120, 1024] | split_n | 1.64520 → 0.41146 ms | 4.00× |
| [4096, 5120, 1024] | split_n | 6.02005 → 0.41459 ms | 14.52× |
| [4096, 5120, 512] | stock | 0.17793 → 0.17799 ms | 1.000× |

- The 64K CR2 kernel saves 16.82 ms across three calls. The bitwise exact fixture matched stock and FP64. On random BF16 inputs the maximum absolute error was 9.54e-6 versus stock and 7.46e-6 versus FP64 across all four shapes.
- Allocator stress held 91.21 GiB reserved with 34 MiB raw GPU memory free and 211 MiB estimated headroom. The default used Split-N with zero allocation retries, zero OOM and zero direct hipBLASLt handles. The insufficient-headroom guard also routed to stock.

The patch passed `git apply --check` against `vllm-hcu@683bbfe` and after applying TRA-88-B. [Patch](vllm-hcu.patch) · [Test](test_tra84.py) · [GPU log](nmz16-split-n.log)
