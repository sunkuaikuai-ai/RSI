# HY4 W4A8 block-parallel HiSparse resolver qualification

## Change and component evidence

The former resolver ordered model-sized LRU/eviction/output metadata on one GPU
thread. With four requests, six speculative queries, TopK2048 and14336 hot rows,
its warmed Graph replay took39.22ms on gfx936. Long resolver kernels were missing
from the Kineto Graph trace; apparent gaps before gather were not GPU-idle proof.

The replacement uses block-uniform software scans, preserving exact stable
ordering, first-reference copy masks, last-LRU-occurrence cached duplicates,
registered-host validation, existing capacities and the four public schemas.
There is no Core/Plugin patch, new backend or new environment variable.

Recorded component results on gfx936/DTK26.10:

| Gate | Result |
|---|---|
| Original provider, extended native tests | 41 passed |
| Staged parallel resolver native/changed-input Graph tests | 43 passed |
| Adjacent host/DMA/DFly native regressions | 74 passed |
| Canonical installed provider, complete native lane | 117 passed, zero skips |
| CPU threaded body/registered-span/reference tests | 8 passed, zero skips |
| L0 from the current checkout | GREEN, zero warnings |
| Installed four-request/six-query Graph event median | 0.609439ms |
| Four model-sized Graph geometries, relative event speedup | 57.35x–66.85x |

The event benchmark checks exact all-hit outputs before timing. Separate native
tests cover misses, descriptors, duplicate IDs, holes, changing Graph inputs and
the near64KiB LDS/global-scratch boundary. Component event ratios are not
whole-model throughput ratios. Other architectures are not hardware-qualified
by this gfx936 run; the algorithm has no subgroup-width assumption.

## Installed stack identity

- Adapter main base: `30a136b5d2f50d09fbe2d5393c8f27ebb2ee234f`.
- Original native blob: `0deb7bcf9eb238f14ccf8c2d7ea9b24bec9ec6dd`.
- Candidate native source SHA256:
  `e1eafd123e714b48d7fa91795255d78f33bd6293234cae6c85c3307c7fe9bc98`.
- Canonical installed native library SHA256:
  `0943ebf59be293a4c28daf716fc2aed437e9c557509684c2b5e438602b62d3ca`.
- Paired Adapter/sgl-kernel stamp:
  `0.0.1+dtk2610.torch2130.261207.resolverparallelr1`.
- Core source: `4816a469e07f82780b192764e2680eb15e0d3ec7` (OpenDAS !101).
- Plugin source: `77f4d49a6184ea8b7ccd625967ffa92bac328880` (#606).

Both wheels were built by `packaging/build.sh` for gfx936 and installed into an
isolated environment with the same Core and Plugin. RECORD and source-origin
checks passed. The Adapter base differs from the previous tested aefe94b5 source
only in two skill documents, not runtime source. No installed Core source was
edited for this candidate.

## Model benchmark protocol

Model: `/data/models/Hy4-flash-Channel-INT4-w4a8`, TP4, FP8 DS MLA, DFly5,
FULL_AND_PIECEWISE, AITER MoE and AITER Custom AllReduce. The same four gfx936
cards4–7 and the same frozen benchmark client are used sequentially.

Long workload:65536 input/1024 output tokens/C4; four128-output requests for
warmup, then eight timed requests. Short workload:4096/1024/C64;64 warmup requests with128 output
tokens, then64 timed requests. Both use seed17, temperature0, ignore-EOS,
infinite request rate and no benchmark readiness request. No profiler or leaf
probe runs during timing. Prometheus and native snapshots are outside timing.

GPU-only uses12GiB GPU KV. HiSparse uses5GiB GPU KV plus an8GiB shared host pool.
This compares a memory-saving deployment against a resident deployment; it is
not an isolated same-capacity kernel-overhead measurement. Report scheduling,
DFly and preemptions with throughput. Native miss bytes are logical row payload,
not PCIe wire traffic; exact deltas require a stable native counter window.

The first long pair completed8/8 requests per configuration, with zero failures
or preemptions:

| Configuration | Output tokens/s | Mean TPOT ms | P95 TPOT ms | DFly accepted/drafted |
|---|---:|---:|---:|---:|
| GPU-only12GiB | 38.6227 | 57.1405 | 85.4293 | 6356/9220 (68.94%) |
| HiSparse5GiB + shared host8GiB | 60.5608 | 41.3043 | 62.7378 | 6407/8980 (71.35%) |
| HiSparse repeat, same service after full HumanEval | 58.4951 | 45.7352 | 66.7352 | 6370/9185 (69.35%) |
| GPU-only reverse-order repeat | 39.2059 | 57.6973 | 74.7398 | 6550/8285 (79.06%) |

Each HiSparse rank had3,116,952–3,116,972 host misses, or2,044,720,512–2,044,733,632
logical H2D bytes. Calls83→668 remained inside one native counter window with no
pending copy. Thus this is actual-swap evidence, not a resident-only HiSparse
measurement. This first pair shows56.80% higher throughput and27.71% lower mean
TPOT than the resident comparator. The HiSparse repeat also completed8/8, zero
preemptions, with2,165,429,760–2,165,621,312 logical H2D bytes per rank in one
counter window (calls2658→3208, no pending copy). The resident replication completed8/8 with zero preemptions. Its paired
comparison confirms49.20% higher HiSparse throughput and20.73% lower mean TPOT.
These long results do not establish the4K/1K latency target.

## Capacity-pressure counterexample:4K/1K/C64

| Deployment | Output tokens/s | Mean TPOT ms | P95 TPOT ms | P95 TTFT s | DFly acceptance | Timed preemptions |
|---|---:|---:|---:|---:|---:|---:|
| GPU-only12GiB | 477.53 | 75.80 | 105.78 | 75.00 | 70.76% | 0 |
| HiSparse5GiB + shared host8GiB | 303.21 | 62.47 | 120.40 | 185.01 | 71.92% | 113 |

Both64/64 succeeded. The small-budget HiSparse deployment is36.50% slower in
output throughput and FAILS the general<=5% target. Cached metrics show nearly
full KV usage, waiting requests and repeated preemptions; the two deployments
have different GPU budgets. This is not a code-before/after regression verdict.
Each HiSparse rank has2,309,983,296 logical H2D bytes in a stable counter window
(calls212→1296). Thus it is not a no-swap shortcut. A capacity-matched comparison
is still needed; the positive C4 result does not certify this workload.

## Requested64K/1K concurrency2 and32

Same four cards, installed source and parameters; each case has four warmup
requests with128 output tokens. C2 measures four requests and C32 measures32.
Raw token counts confirm65536 input/1024 output for every request, with no
truncation, errors or ignored failed cases. These are single warmed samples,
not confidence intervals or a certification of all workloads.

| Client concurrency | Deployment | Output tokens/s | Mean TTFT s | P95 TTFT s | Mean TPOT ms | P95 TPOT ms | DFly acceptance | Preemptions |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | GPU12GiB | 36.57 | 31.00 | 42.68 | 23.79 | 30.67 | 87.98% | 0 |
| 2 | HiSparse5GiB + host8GiB | 48.13 | 16.12 | 21.64 | 23.08 | 34.40 | 61.57% | 0 |
| 32 | GPU12GiB | 43.36 | 373.96 | 695.00 | 277.36 | 453.32 | 73.54% | 0 |
| 32 | HiSparse5GiB + host8GiB | 67.91 | 230.83 | 438.81 | 80.01 | 106.37 | 81.84% | 0 |

C2: HiSparse throughput change +31.63%; mean TPOT reduction +2.97%; P95 TPOT change +12.18%.

C32: HiSparse throughput change +56.62%; mean TPOT reduction +71.15%; P95 TPOT change -76.53%.

Client concurrency32 is not32 simultaneous decode requests. The cached server
metrics show admission/queueing; configured max-context capacity estimates are
12.09x GPU-only and4.79x HiSparse. Peak overlap of responses after their first
token is 18 GPU-only and7 HiSparse; those intervals also include pauses
and are not instantaneous GPU batch sizes. Cache capacity and prefill scheduling
must be separated before attributing latency to the resolver.

Acceptance ratios are retained rather than treated as proof of accuracy. These
performance inputs are random tokens with ignore-EOS forced output; the fixed
HumanEval protocol below is the task-quality gate. This matrix does not establish
valid-task64K accuracy or true32-way simultaneous decode behavior.

For these long cases, use the benchmark client below with `--max-concurrency 2`
and `--num-prompts 4`, or `--max-concurrency 32` and `--num-prompts 32` in the
measurement command. Both retain four128-output warmup requests. Low-rate cached
Prometheus sampling every10s records running/waiting counts during this added
matrix; no collective RPC, profiler or build occurs during timing.

## Full HumanEval accuracy

EvalScope1.15.0 native run_task, all164 HumanEval tasks, concurrency64, seed0,
temperature0, top_p1, n1, max_tokens8192, thinking budget4096 and high reasoning
effort. The same official adapter, backend, dataset and hardened CPU-only scorer
were retained; timeout4s, repeat1, no result-cache reuse. Only URL and start time
changed in the frozen protocol.

Candidate: **163/164 (99.39%)**, zero API errors. HumanEval/145 failed execution;
this was also a recurring baseline failure. The earlier same-protocol baseline
repeats were160/164,162/164 and161/164. This run is within the requested three
percentage points and does not demonstrate an accuracy loss. It is not an
accuracy-improvement attribution to the integer metadata rewrite. DFly accepted
90819/229590 draft tokens (39.557%); preemptions0.

Dataset SHA256:
`bbebe7b0cfc4809761460977c19c9cda8cc86519a17160466c1ea54c1999b3f8`.
Original full-protocol SHA256:
`f19272d5e1b082cb1165f1adff3696c695209d5ce79b0f12ce678341bc57ce71`.
These HumanEval prompts do not qualify64K swapped-cache attention numerics;
exact native payload/metadata and changed-input Graph tests are separate gates.
No fresh full164 Eager model was run.

## Serve command

This reproduces the fixed-budget diagnostic model/Graph/DFly/HiSparse
geometry; it is not a recommendation that5GiB+8GiB sustains64 long requests. Laboratory-only
worker RPC instrumentation and cache-directory isolation are omitted. The
reproduction command does not need `VLLM_SERVER_DEV_MODE=1`, host/capability
activation variables, an explicit V2/spawn environment variable, or a JSON file.
The two all-reduce settings retain the benchmark's AITER route.

```sh
export HIP_VISIBLE_DEVICES=4,5,6,7
export HCU_AITER_AR=1
export AITER_AR_MAX_SIZE_MB=8
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=2048

vllm serve /data/models/Hy4-flash-Channel-INT4-w4a8 \
  --host 127.0.0.1 --port 49842 --served-model-name hy4-flash-w4a8-av \
  --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 67584 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 --max-num-scheduled-tokens 8192 \
  --gpu-memory-utilization 0.85 --block-size 64 --scheduler-reserve-full-isl \
  --kv-cache-dtype fp8_ds_mla --generation-config vllm \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --attention-backend FLASHMLA_SPARSE --no-enable-prefix-caching \
  --reasoning-parser hy_v4 --moe-backend aiter \
  --additional-config '{"hyv4_flash_engram_cpu_offload":true}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","inductor_compile_config":{"benchmark_combo_kernel":false},"cudagraph_capture_sizes":[1,2,4,6,8,12,16,24,32,48,64,96,144,192,256,320,384]}' \
  --speculative-config '{"method":"dfly","num_speculative_tokens":5,"enforce_eager":false,"kv_cache_dtype":"fp8_ds_mla"}' \
  --kv-cache-memory-bytes 5368709120 \
  --attention-config '{"hisparse_config":{"eager_host_mirror":true}}' \
  --kv-transfer-config '{"kv_connector":"HCUHiSparseConnector","kv_connector_module_path":"hcu_vllm_das.models.hy_v4_flash.hisparse_planner_compat","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":8}}'
```

For the resident comparator, remove the last two HiSparse arguments and use
`--kv-cache-memory-bytes 12884901888`; retain the other model settings.
`eager_host_mirror` controls host publication, not model Eager execution.
Prefix caching is off and images/video are disabled to freeze this text-only
cohort. This run does not qualify multimodal or prefix-hit performance.

## Benchmark client

Use the same installed client for both servers. It does not need GPU ownership.
Long-workload warmup and measurement:

```sh
vllm bench serve --backend openai --base-url http://127.0.0.1:49842 \
  --endpoint /v1/completions --model /data/models/Hy4-flash-Channel-INT4-w4a8 \
  --served-model-name hy4-flash-w4a8-av --dataset-name random \
  --random-input-len 65536 --random-output-len 128 --num-prompts 4 \
  --max-concurrency 4 --request-rate inf --ignore-eos --temperature 0 \
  --seed 17 --disable-tqdm --ready-check-timeout-sec 0

vllm bench serve --backend openai --base-url http://127.0.0.1:49842 \
  --endpoint /v1/completions --model /data/models/Hy4-flash-Channel-INT4-w4a8 \
  --served-model-name hy4-flash-w4a8-av --dataset-name random \
  --random-input-len 65536 --random-output-len 1024 --num-prompts 8 \
  --max-concurrency 4 --request-rate inf --ignore-eos --temperature 0 \
  --seed 17 --disable-tqdm --ready-check-timeout-sec 0 \
  --metric-percentiles 50,95,99 --save-result --save-detailed \
  --result-dir ./hy4-long-results --result-filename result.json
```

For the short workload, use4096 input tokens,64 requests and concurrency64 in
both commands; retain128 warmup output tokens and1024 measured output tokens.
Output tokens/s is the throughput metric. Input-plus-output throughput does not
count toward the1200 output-token/s goal.

## Reproduce component gates

Run GPU tests only on an authorized free device, not beside a timed model run.
Use an immutable source checkout and the installed paired provider:

```sh
HCU_ADAPTER_HOST=none VLLM_PLUGINS=none PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PYTHONPATH="$PWD:$PWD/tests/kernels/hisparse" \
  python -m pytest -q tests/kernels/hisparse --hisparse-device 0

HCU_ADAPTER_HOST=none VLLM_PLUGINS=none \
  python tests/bench/bench_hisparse_residency.py --output candidate.json \
    --reference original-same-device.json --min-speedup 4

HCU_ADAPTER_HOST=none PYTHONPATH="$PWD" python ci/l0_gate.py
```

The L0 command must resolve the current checkout before interpreter startup.
An older Adapter loaded by installed sitecustomize can otherwise make the
generator inspect a different catalog and falsely report a stale tier matrix.
