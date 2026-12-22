# TRA-73 / V · Fuse selector writes on R misses

V is frozen on detached Plugin `91863429787136bf305dadc451d88b1fd040be86`. The service acceptance baseline is the `ae9f97e0e40bfeb7abc396e7251279845790b976` startup with R transaction `txn-77791cc0` committed. The only changed live function is `hcu_vllm_das.dsv41.prefill_workspace:_combine_selectors:127`, at RSI base hash `12c4aaca24735cda`. The patch adds one producer and one Triton kernel to that module. [Patch](V.patch) · [RSI plan](rsi-plan.json) · [Acceptance input](candidate.json) · [Freeze manifest](freeze.json)

## Producer and admission

R's cache lookup still returns immediately on a hit. On a miss, V writes all 640 int32 columns and one int32 length per row in one launch. It preserves invalid compressed IDs as `-1`, request-local offsets, and the bounded replay lower bound `max(pos - 127, 0, seq_len - gather_len)`. Values outside each row's logical selector extent are `-1`. R's key, budget, publication, invalidation, and insertion remain in its existing sequence. [Producer diff](V.patch)

V inherits R's gfx938, BF16, native Core reader, Adapter bridge, and capture gates. On misses it additionally checks the existing eager LayerSplit PCP8 state and the fixed 512 TopK plus 128 SWA geometry at compression ratio 1 or 2. Empty, unsupported, or noncontiguous inputs use the exact Core producer. The standalone Core `out=` ABI stays in Core. Stock and prepared readers both keep their existing closure bindings, KV gathering, and consumer calls. The prepared reader keeps its chunk trimming and `_attention` dispatch. [Patch](V.patch) · [Installed Core and FlashMLA source receipt](../R/installed-provider.json)

The published `99f01a8` is the historical full-width implementation in a different revision. Its source file is absent from `9186342`. The history and pinned Adapter searches found no second full-width writer on this path. The earlier prototype records the historical bounded replay mismatch and its corrected CPU parity. R's accepted proof records 450 `_combine_selectors` calls and 375 reuse hits on each of eight ranks, leaving **75 producer misses per rank**, or 600 across the eight ranks, in that receipt window. The earlier pre-R fill counts include work R already removed. [R proof](../../rps-R-20261205_091850-xrtwp076/prove.json) · [TRA-73 prototype](../../swa-fill-fusion-check.json)

## Local verification

`bash local-python.sh verify.py` loads the archived R transaction sources and compares them with the two exact Plugin commits. It applies R to the startup sources, materializes the stock and prepared cached readers, then applies V with RSI `LocalParticipant`. Prepare, validate, commit, witness, and undo passed. Both cached readers retained the same R function objects. Undo restored R's code fingerprint and both reader routes, including R's zero-launch hit behavior. R remained committed in the rehearsal. [Script](verify.py) · [Receipts](local-rsi.json)

Triton 3.9.0's CPU interpreter executed the Core and V producer bodies. The check poisoned V's destination buffers before launch and compared all selector columns and lengths. Stock, prepared bounded replay, a fresh publication after a raw TopK write, Adapter decline, PCP4, mixed decode, a strided TopK input, and R budget exhaustion compared exactly. Two direct fixtures covered 280 more rows, including worker strides, internal empty requests, fully occupied TopK, zero gather and negative warmup positions. The test executed the Adapter bridge and archived FlashMLA Python wrapper with CPU stand-ins for GPU gather, device checks and native attention. Fourteen V launch hooks fired, including twelve through the readers and two direct kernel calls. [Parity and launch counts](local-rsi.json)

## Compilation and acceptance

The operator compiled the frozen kernel with GPUs hidden using installed Triton 3.7.0. The receipt contains 16 gfx938 HSACO builds across compression ratios 1 and 2 and eight metadata alignment combinations. Both source hashes match the detached worktree and RSI plan byte for byte. The host Triton 3.9.0 compiler rejected gfx938 in `ConvertWarpPipeline`. [Target compile receipt](installed-compile-gfx938.json) · [Host compiler log](host-compile-gfx938.log) · [Compile script](compile_v.py)

```bash
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  python3.12 issue/history/development/V/compile_v.py
```

Use the fixed serial task-book acceptance with R as A. Use `hcu_vllm_das.dsv41.prefill_workspace:_combine_topk_swa_full_width` as V's per-rank launch witness. Assess only producer misses in R's selector path. A failed V run must restore R's transaction and module fingerprint. Target GPU execution, 4K and 64K RPS, and V's HumanEval are pending. [Task book](../../../codex-rps-goal.md) · [Acceptance input](candidate.json)
