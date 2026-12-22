# G · Reuse Core SWA prefill chunk plans across PCP layers

[G.patch](G.patch) changes only `hcu_vllm_das.v41_pcp_layer_split`. The detached worktree is based on vLLM-HCU `8334fd0ca66dcc6946d31086bc07717a169bbba5`. The Reader check uses Core `5afd48292984d91cf35057e231e4986bd792a284`. The workspace Adapter is `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`. [candidate.json](candidate.json) points to exact RSI source snapshots and expects the restored base with zero committed candidate transactions.

## Lifetime and call path

The runner creates `PrefillPages` inside real, eligible `execute_model` calls. Its context manager resets the active object on exit, including on exceptions. Core's GPU attention builder assigns the same metadata object to the layers in an attention group. The saved cache layout groups all 40 target-model SWA layers together. Core separately builds SWA metadata for trimmed replay, including the cut-layer view. The planner tensors and scalar limits are fixed for each of these metadata views during the step.

G keys the raw plan on the original SWA metadata identity, exact `compress_ratio`, `prefill_chunk_size`, and `has_compressed`. It retains the original metadata while its identity is a key. Only the owned prefill call receives a shallow copy. The first call for each key runs Core, and reuse returns a fresh list of the original chunk tuples. The prepared path calls its existing wrapper, trims the raw plan against its current CPU offsets, and runs the same gather. The stock path consumes the raw plan. The existing dummy workspace reservation, Aiter path, MXFP8 output path, zero-local-token path, and readers outside the owned call site retain their source of metadata and planning. Batches without `PrefillPages` take the baseline path.

## Saved profiler reachability

The five-step 64K high-hit diagnostic has **200, 160, 120, 120, 100, 100, 100, 100** Core plan calls on ranks 0–7. Every call was inside the owned `_forward_prefill` and a scheduler step that entered `_add_swa_pages`, which runs after `PrefillPages` construction. Of these calls, 38 on rank 0 and 18 on each peer ran inside the prepared plan wrapper. Rank 0 accumulated **28.9 ms** inclusive CPU time across the five steps. The trace does not record plan keys or supply candidate hit counts. [Trace extraction](trace_plans.py) · [Per-rank evidence](trace-plans.json)

## Local verification

- RSI Box `8436ba2a7a5c5181abf3893ce32a09995bac9ac9` staged the mixin method and both helpers with zero findings. It applied to the already-loaded baseline class. Undo restored the original method code object and removed the added bindings.
- Both stock and prepared paths went from **42 to 6** Core calculations and produced **36** hit witnesses each. The check used the pinned Core reader and workspace shape code, the existing prepared reader, real PyTorch CPU tensors, and stub GPU kernels. It matched the call order, workspace and kernel argument shapes, and 1,988 BF16 mock output elements per path. It also covered CR0/1/2, changing chunk size, CR1 with each `has_compressed` setting, distinct full and replay metadata, a new scope with changed CPU lengths, an independent Core reader, Aiter bypass, and dummy warmup workspace and zero output.
- A single-threaded CPU microbenchmark stopped at the Core plan consumer and included the LayerSplit entry, shallow copy, and fresh scope for each simulated 40-layer step. Median times were **2.157 → 0.371 ms** for eight local 4K requests, **3.484 → 0.473 ms** for sixteen local 64K requests, and **0.978 → 0.285 ms** for one local request. These are synthetic CPU plan timings. [Verification script](verify.py) · [Raw samples and witness counts](cpu-evidence.json)

## RSI witness

The target in the manifest is `hcu_vllm_das.v41_pcp_layer_split:_reuse_prefill_chunk_plan`. Its local line-qualified key ends in `:45`. The helper runs only when a plan key is already present. The first calls with six distinct keys produced zero hit witnesses. The manifest can be consumed by the existing worker-module RSI plan builder. Positive counts in the actual 4K and 64K workload on ranks 0–7, end-to-end RPS, and model output parity await the endpoint run.
