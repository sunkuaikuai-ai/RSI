# TRA-82 AA isolated EP8 qualification

The offline preparation is complete. The parity driver is staged for later use on a dedicated, single-node EP8 group after TRA-80 clears the queue. The exact target wheel is absent from the development host, and the local `5926bb0` DeepEP tree exposes the older three-operand fused ABI. The local checks replay the archived wrapper and exercise fixture routing, fingerprint rejection, all-peer admission and BF16 mismatch reporting. [Offline checks](offline-check.log) · [Frozen AA manifest](frozen-aa.sha256) · [AA qualification](../AA/ab-qualification.md)

## Target and gaps

- DeepEP `1.1.1+dtk2610.torch2130.2611211621.g70d2b2` on CPython 3.12 and Torch 2.13.0 ROCm. `buffer.py` SHA-256 is `7aba0a04d7fe4960b6a952c5a8db880cbbb369ad9d6297e571bffe856fa57124`. The native extension SHA-256 is `693f08640ee9c09c4e80bebe7849f753ea1ac0f4fa41638388d14b2acef7608a`. The archive establishes the five fused optional operands and their positional order, the six-element handle unpack, the `previous_event.event` forwarding and the intranode branch. Both output destinations, combine gradient weights and bias are `None` in the fixture. [Installed ABI](../AA/installed-abi.log) · [Wheel receipt](../O/installed-wheel-check.json)
- Recovered DeepEP source `70d2b2301fe2832745870bfd180dc30112652bdf`. Its `buffer.py` matches the archived and installed SHA-256 byte for byte. The fused native host calculates `floor(nvl_bytes / (ranks × slot_bytes))`, with `slot_bytes = hidden × itemsize` when top-k gradients are absent. The fixture therefore allows at most **26,214** original sender rows per rank with a 2 GiB buffer, eight ranks, 5,120 columns and BF16. Each rank checks its `send_head.shape[0]`, and the all-rank admission checks the routing of live `src_idx` entries before fused entry. The exact source also checks contiguous INT32 inverse, INT64 local IDs and FP32 weights. [Source commit](TRA-82-native-source-JUTlI8Ah/exact-commit.txt) · [Host capacity check](TRA-82-native-source-JUTlI8Ah/slot-host-excerpt.log) · [Device slot addressing](TRA-82-native-source-JUTlI8Ah/slot-device-excerpt.log) · [nmz30 installed hashes](nmz30-provider-readback.log)
- Native parity still has to establish invalid-slot masking before touching poisoned payloads, BF16 rounding before the rank sum, FP32 contraction and rank accumulation order, cached notify/barrier order and `send_head`/slot reuse across stock and fused calls. Native producer wait, explicit event forwarding, return-event completion and safe reuse also need runtime evidence. A passing isolated run supplies per-rank output/geometry evidence under these cases. Capture the exact native kernel and event sequence separately, and verify scheduler occupancy and uniform production admission on the real 4K/64K main-model path before proposing a service candidate. [Historical scope and boundaries](../AA/ab-qualification.md)

## Offline reproduction

From `workspace`.

```bash
tra=issue/history/development/TRA-82
sha256sum -c "$tra/frozen-aa.sha256"
python3.11 -B "$tra/admit_aa.py" --archive
python3.11 -B "$tra/check_offline.py"
```

`--installed` independently fingerprints the resolved provider with filesystem and distribution metadata reads. It exits 1 for a missing package, another version, a shadowed import path or either mismatched hash. The isolated driver also checks the loaded pybind signature and file provenance before constructing its own buffer. [Admission probe](admit_aa.py)

## Isolated invocation for the next authorized run

Use the archived target image and driver libraries with eight dedicated `gfx938` 64-CU devices. Use Core wheel `vllm 0.33.0+dtk2610.torch2130.2611101131.g7364da`, Plugin `947c66a38e6e539961da3640e49b04ba48da2dae` and Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`. TRA-80's Plugin commit leaves the AB gather and fixed INT8 scatter code byte-identical. The driver defaults to the verified sender limit of 26,214 for this geometry. Set `AA_SEGMENT_ALIGNMENT` to the active fixed sender INT8 alignment in that stack. The retained plugin selects 128 only for the qualifying `.g5a7dc6` DeepGEMM weight geometry with default mode 1006, and uses 256 otherwise. Run from `workspace` in the isolated container.

```bash
set -euo pipefail
tra=issue/history/development/TRA-82
: "${AA_SEGMENT_ALIGNMENT:?Set the active fixed sender INT8 alignment (128 or 256)}"
run_dir=$(mktemp -d "$PWD/$tra/TRA-82-ep8.XXXXXXXX")
python3.12 -I -B "$tra/admit_aa.py" --installed | tee "$run_dir/provider.json"
export PYTHONPATH="$PWD/../vllm-hcu/adapter_extension/src:$PWD/../adapter-das${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEP_EP_NORMAL_MNVL=0 ROCSHMEM_IPC_MNVL=0
export TRITON_CACHE_DIR="$run_dir/triton"
timeout --kill-after=30s 30m python3.12 -B -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --log-dir="$run_dir/ranks" --redirects=3 "$tra/isolated_ep8.py" \
  --alignment "$AA_SEGMENT_ALIGNMENT" \
  2>&1 | tee "$run_dir/launcher.log"
```

The driver uses real fixed INT8 DeepEP dispatch, the retained owned scatter, deterministic synthetic GEMM2 rows placed by the fresh inverse, AB's actual gather kernel, and the exact archived fused call. It takes fresh handles for all four arms on one private buffer. For each mode and shape it compares every BF16 byte against the first stock run, including a second stock call after fused and a forced stock vote from rank 7. A distinct Gloo group agrees on each invocation before combine. Mismatches identify the original token, column and both BF16 words. Launcher success and eight `synthetic_provider_parity_pass` receipts are required for this fixture. [Parity driver](isolated_ep8.py)

| Fixture | Fixed receive capacity | Largest original sender | Live receive rows across ranks 0–6 | Rank 7 |
| --- | ---: | ---: | ---: | ---: |
| Small shape | 4,096 | 512 | 1,959–2,010 | 0 |
| Large shape | 32,768 | 4,352 | 18,427–18,459 | 0 |

Both shapes contain wholly unrouted tokens, uneven peer routes, six local routes, holes and poisoned invalid slots. The directed column distinguishes early BF16 rounding, FMA and route/rank order. Three modes cover synchronous completion, async on a non-default caller stream and async with an explicit event from a separate producer stream. Receiver waits, copies, in-place producer workspace overwrite and allocator churn are enqueued before the terminal read. The shape classes are synthetic and their receipts do not establish production workload hit rates, the scheduler gate or service timing.
