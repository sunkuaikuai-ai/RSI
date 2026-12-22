# TRA-111 · DeepEP low-latency combine overlap on EP8

The patch targets `ci-release` at `b3e225db8ced55d897638d2510575554b5531068`, the source revision for `deep_ep 1.1.1+dtk2610.torch2130.2612041658.gb3e225` in the 1204 container. It changes the native legacy dispatch and SBO combine implementation. The existing Python API carries the required tensors, so the vLLM-HCU checkout needs no wiring for this fix.

## Int/Long exception

The first failing call in the supplied EP8 legacy IPC probe is **dispatch**, before `low_latency_combine` can consume a handle. With `enable_combine_overlap=True`, `csrc/deep_ep.cu:1948–1959` at the base allocates `packed_recv_src_info` as INT64. The legacy launch at `csrc/deep_ep.cu:2100` unconditionally calls `packed_recv_src_info.data_ptr<int>()`. PyTorch expects INT32 for that pointer and throws on each rank when it sees INT64. The reference probe calls dispatch at `probe_ll_sbo_48e.py:39` and only passes the overlap inputs to combine at line 56. Both historical nmz10 receipts show the plain run passing and the SBO run failing on eight ranks. Their excerpts omit the full Python stack. The dispatch allocation and typed access identify the failing expression statically.

At the base, `packed_recv_count` is allocated as INT32 at `csrc/deep_ep.cu:1962`, and the reference probe creates its signal as INT32 at `probe_ll_sbo_48e.py:51`. SBO combine expects INT64 source info at `csrc/deep_ep.cu:2188,2349` and decodes the peer rank and source token from the high and low 32 bits at `csrc/kernels/internode_ll.cu:1437–1438`.

The patch selects the correctly typed dispatch output at `csrc/deep_ep.cu:2100–2102`. The dispatch receive kernel writes `pack2<int, int64_t>(src_idx, src_rank)` to the SBO handle at `csrc/kernels/internode_ll.cu:650–658`. Plain legacy dispatch continues to write one INT32 token index per slot. The dispatch wire header and Python handle schema stay compatible.

## Expert and CTA bounds

| Base location | Finding | Patched behavior |
| --- | --- | --- |
| `csrc/kernels/internode_ll.cu:1314,1373–1378,1388` | The send CTA allocates a 40-entry LDS prefix sum and builds and reads it through `num_local_experts - 1`. At 48 experts, entries 40 through 47 are out of bounds. | A 64-entry LDS array and a matching launcher assertion bound the scan at patched lines 1326 and 1604. Every expert gets at least one task, including a finish notification for empty experts. Each CTA visits one residue class of the total tile count, so a three-CTA send still covers all expert tiles. |
| `csrc/kernels/internode_ll.cu:1506,1532,1601–1607` | Receive already has a grid and wait groups sized by the global expert count. Floor division in its warp allocation can leave too few threads to write the full hidden dimension. For example, 512 experts on 112 CUs yield five groups of three wave64 warps and write only 7680 of 8192 channels. | Patched lines 1518 and 1616–1624 keep a wait group for each global expert and launch enough threads for every hidden `int4`. Extra reduction waves skip the expert wait. |
| `csrc/kernels/internode_ll.cu:1610–1613` | The workspace holds a clean flag followed by a finish counter per local expert. The base assertion only checks one integer. | Patched line 1630 checks the full slice. |
| `csrc/deep_ep.cu:2165–2168` | The signal length check assumes `block_m=64`, while the send kernel indexes the signal by the supplied `block_m`. | Patched lines 2153–2164 check both INT32 inputs, device, contiguity and length. The signal stride is `ceil(world_size * max_tokens / block_m)`. |

The 64-expert limit is a deliberate bound on the SBO send kernel's LDS array. Larger local expert counts fail at launch. EP8 uses the legacy path and its existing per-expert buffer and flag indexing.

## Wave 2 build and probe on nmz10

After Wave 1 releases nmz10, enter `vllm_033_1204_test_laibao` and run the following from the isolated DeepEP checkout. The paths assume the workspace is mounted at the same location in the container. The lane already holds the source changes. For a separate clean `b3e225d` checkout, apply `DeepEP.patch` once before building.

```bash
set -eo pipefail
TRA111_DEV=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development
TRA111_OUTPUT="$TRA111_DEV/TRA-111"
cd "$TRA111_DEV/_lanes/TRA-111/DeepEP"
test "$(git rev-parse --short=7 HEAD)" = b3e225d
git apply --reverse --check "$TRA111_OUTPUT/DeepEP.patch"
source /opt/dtk/env.sh
export DEEPEP_GPU_TARGET="$(rocminfo | awk '$1 == "Name:" && $2 ~ /^gfx[0-9a-z]+$/ && !seen[$2]++ {print $2}')"
test -n "$DEEPEP_GPU_TARGET"
bash build.sh rocshmem 2>&1 | tee "$TRA111_OUTPUT/wave2-build.log"
test -s "deep_ep/deep_ep_cpp$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import deep_ep; from deep_ep import deep_ep_cpp; print(deep_ep.__file__, deep_ep_cpp.__file__)'

timeout -k 30s 600s torchrun --standalone --nproc-per-node=8 \
  "$TRA111_OUTPUT/test_tra111_48e.py" 2>&1 | tee "$TRA111_OUTPUT/wave2-48e-int8.log"
```

`build.sh rocshmem` uses the pinned rocSHMEM revision `70439301c4ed6d9fa51e23b27dbb495594668ce7` and writes the extension under `deep_ep/`. It initializes the pinned submodule if needed. The checkout-first `PYTHONPATH` loads the new extension for the probe without replacing the installed wheel. Check the printed extension path before reading the probe result.

- The default run keeps the reference geometry of 384 global experts, 42 tokens/rank, capacity 256, hidden 5120, INT8 dispatch, block size 64 and three send CTAs. It runs plain then SBO for five steps each. Expect eight rank-level PASS lines per mode, exit zero and no DeepEP receive timeout or device fault.
- Repeat with `--mode sbo --local-experts 40` and `--mode sbo --local-experts 64 --hidden 8192`. The first exercises the old LDS boundary. The second exercises the new boundary and checks every output channel. Repeat the 48-expert SBO case with `--quant-type 0 --block-m 32` to cover BF16 dispatch and signal stride derived from the tile size. Save the logs and exit statuses separately.
- The probe verifies every expert's receive count, every source rank's token IDs and the packed rank in SBO handles. Expert 0 is empty, all other experts receive tokens, and the last expert gets 126 tokens on each rank. The combine output starts as NaN and must match an independent weighted BF16 reference exactly. Signals are prefilled for valid tiles to isolate native dispatch and combine from the GEMM producer.

## Wave 1 verification

`git apply --check` passed against pristine files extracted from `b3e225d`. The applied files match the lane edits byte for byte. `git apply --reverse --check`, `git diff --check` and Python `py_compile` also passed. A static arithmetic check covered send-tile assignment for 40, 48 and 64 experts and receive expert/channel coverage across the supported hidden widths.

HIP compilation, eight-rank execution and GPU memory-safety evidence are pending Wave 2.
