# TRA-80 and TRA-79-int32-gated startup ports

STATUS: READY_FOR_8GPU

The patch applies to `vllm-hcu@683bbfea3cd135b3a6c37337522a99426f605a12` and changes two Python files in its DAS extension. It needs the stock vLLM 0.33 source layout audited below. The Core files are read at process startup and the compatible methods are installed in memory through the existing HCU PCP extension. EngineCore loads the runtime extension before creating the executor, and worker startup loads it before constructing the model runner.

| Port | Startup control | Behavior |
| --- | --- | --- |
| TRA-80 | `VLLM_HCU_DSV41_RANK_LOCAL_DSPARK_PROJ=1` (default) | Reuses the existing DSpark projector from `947c66a`. Eligible PCP8 batches gather the canonical logits rows, use compact indices only for sampling, and gather the rank-local BF16 context projection for the draft. Postprocessing and the draft retain the original global batch. The original PCP restoration handles ineligible batches. |
| TRA-79-int32-gated | `VLLM_HCU_DSV41_UVA_BATCH_TOKEN_WRITE=1` (default) | Packs equal, distinct prompt/prefill lists into a shared signed int32 RPC payload when the full prompt has at least 8,192 tokens and the original request and configuration guards pass. A stock receiver reconstructs two Python lists. The base extension's separate `VLLM_HCU_PREFILL_UVA_TOKEN_IDS` flag still controls typed Worker staging. |

Set either new variable to `0` before process startup to skip that port. The installer checks native signatures and source, verifies the sampling decorators, and publishes the TRA-80 method pair only after both are ready. A missing or incompatible target produces a warning for its own port. Repeated installation preserves the installed descriptors.

## Offline verification

- The frozen Core patch IDs match `ac16089b56c7b870d45c377adedb673c2342ae77` and `dfab1733a314f5d6856d2b00ac63b44c0985a58d`. The archived TRA-80 HCU projector patch matches `947c66a`, which is already in the requested HCU base.
- **12/12 tests passed** on Python 3.11 with Torch 2.12.1+cpu and NumPy 2.4.6. Tests replay exact archived Core method bodies with CPU fixtures for process and device boundaries. They cover all four flag combinations, double startup install, incompatible signatures/bodies, foreign attributes and decorators, and RPC option forwarding.
- Four eligible shapes ran through stock and patched sampling on all eight simulated ranks. The suite checked sampled BF16 rows, the original global batch, draft context BF16 rows, positions and slots. Eligible steps used two gathers in place of four. Twelve ineligible cases matched stock.
- The 4,096- and 8,191-token inputs kept the original RPC object and identical pickle bytes, with zero array construction and copies. The 8,192-token boundary and qualified 64K prompts used int32 packing. The suite exercised stock Worker list reconstruction, shared-memory and overflow RPC, and mixed short/long token writes through the existing typed staging path with a CPU write-kernel substitute.
- The frozen patch passed forward `git apply --check --whitespace=error-all` and an apply round trip at detached `683bbfe`. Read-only `git -C <main>/vllm-hcu apply --check --whitespace=error-all` also passed at `655ae2ce0c2f33902ea57928f1655c5c274c5467`. The live branch advanced from `fc4090e` to `655ae2c` during the task with a separate TRA-84 commit. The port files and startup call were absent from the main checkout.
- GPU, RCCL, device UVA, throughput and HumanEval were outside this offline verification. The short-path checks establish unchanged RPC data and serialization, while 4K RPS remains a live measurement.

## Reproduce

Use a checkout containing [vllm-hcu.patch](vllm-hcu.patch) and a Python environment with CPU Torch and NumPy. The test reads the stock fixtures and local Core Git objects from the adjacent development artifacts.

```bash
python3.11 -B test_port_tra80_79.py --checkout /path/to/patched/vllm-hcu
```

Patch SHA-256

```text
de8dfe1aea38429a5002748cf951ce813880293ff58862bf98b2ae325ae30148
```
