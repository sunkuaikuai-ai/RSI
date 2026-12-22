# TRA-84 Split-N Worker shadow

Build with `python3.11 build.py --output "$run_dir"`. The output contains `candidate.json`, the exact retained Core base, and the Worker payload. Pass `summarize.summarize` to `shadow_trial(directory, summarize)`. The runner creates `workload.phase` beside `candidate.json` and owns install, diagnostics, fault observation, and undo. Each run consumes one claim in its run directory.

The probe samples rank 0, layer 2, once during the formal `64k` phase. It requires eager PCP8 CR2 and contiguous same-device BF16 `X[4096,5120]` and `W[1024,5120]`. On the original stream it times stock and then two FP32-output `torch.mm` calls plus `torch.cat`. The extra live tensor payload peaks at 32 MiB. The probe gates on 64 MiB of free device memory and uses no custom JIT. One stream event synchronization and two host copies happen after timing. Every return uses the stock output.

The receipt includes device event timings, count of unequal elements, max and mean absolute error, and RMS error across all 4,194,304 elements. The summary requires a valid sample and `3 × (stock_ms − split_ms) ≥ 10` ms. The factor of three extrapolates one measured local replacement to three calls. The runner separately enforces zero device faults. The diagnostic does not measure whole-step savings or qualify the new output for use.

The nmz30 run reached the exact sampling point and exited through the memory guard with `free_bytes_before=0`. See the [handoff](../handoff.md) for the result and restoration receipts.
