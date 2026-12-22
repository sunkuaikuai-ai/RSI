# TRA-169 (v3) · 2-Stage Split-K `fast_topk512` 宽上下文修复（离线开发交付）

- 关联：Orca Item #43 / Linear `TRA-169` / 基线 `feat/dsv41-agentx-delivery-20261213`（`adapter-das@b066c0064952ff2cb181da8b5154ad60eb1a38f5`、`vllm-hcu@0f5b844bd82e8701312a5f7b42b96d094ef88a9c`）
- 本阶段严格在 `/tmp/tra169_dev/` 隔离制作并独立落盘至 `_lanes/TRA-169_v3/`（未触碰正在测试的 `_lanes/TRA-169/`、交付主仓、160/183 在线容器、GPU 或压测锁）。

## 1. v2 (`tra169_online_02/run01`) 性能倒退根因与 C++ 源码核对

160 节点 `tra169_online_02/run01` 确认 v2 数值 100% 逐位通过（108/108 grid + 250/250 对抗边界），但在 `rows < 85` 或 `width > 98304` 时相对 `mbtopk` 明显倒退：`(64, 131072)` `0.82x`、`(32, 262144)` `0.69x`、`(16, 524288)` `0.27x`（`2.078ms vs 0.570ms`）、`(2, 524288)` `0.12x`（`1.640ms vs 0.195ms`）。

核对 `kernels/lightop/csrc/kernels/topk/fuse_topk_transform.cu` 与 `adaptive_topk.h` 确认：
1. **`k=1024` 无法进入 `fast_topk512`**：`fuse_topk_transform.cu:3449,1375-1389` 仅对 `K == 512`（且 `use_fast_topk512()` 默认启用、`cu == nullptr`、`score.size(1) > 4096`）分发至 `launch_fast_topk512_impl`（`fast_topk512_proposal_kernel` / `compact` / `finalize`），其余 `k=1024` 掉回单 CTA/行串行扫描的 `adaptive_topk_kernel<1024>`。
2. **CU 占用率崩塌**：`adaptive_topk_kernel<1024>` 仅启动 `rows` 个 CTA；`rows=16` 时在 64 CU 上仅占 25%，`rows=2` 时仅占 3.1%。
3. **`topk_transform_ragged_v2` 原生能力**：`topk_transform_ragged_v2` 直接调用 `launch_adaptive_topk<512>`（不经过 `SGL_USE_LIGHTOP_TOPK_BACKAND` 门控），且 `fast_topk512_finalize_kernel`（`adaptive_topk.h:1409`）与 `sorted_topk_tail`（`adaptive_topk.h:76`）均原生支持 `out_offsets` 全局列偏移累加与 `fast_key`（`+0.0 > -0.0`）排序。

## 2. v3 架构：混合路由 + 2-Stage Split-K `fast_topk512`（零 C++ 重编、零新增常驻显存）

### 2.1 分发条件（`select_wide_prefill_topk`）
- **`rows < 2`**：退回原生 `rocPRIM`（不触发 10-kernel `mbtopk`）。
- **`rows >= 85 and width <= 98304`**：保留已实测提速 `1.25x-1.42x` 的 1-Stage 路径（`select_topk_candidates(..., 1024)` + `_unsorted_indices`）。
- **`rows < 85 or width > 98304`**：进入 **2-Stage Split-K `fast_topk512`**（覆盖 `(64, 131072)`、`(32, 262144)`、`(16, 524288)`、`(2, 524288)` 等全量宽块；若 `subrows * chunk_w >= 2**31` 等极端情况则返回 fallback 到 1-Stage）。

### 2.2 Stage 1：`_split_live_scores` + 满 CU `topk_transform_ragged_v2(..., k=512)`
- **`_split_topk_plan`（`indexer_topk_lightop.py:153-166`）**：选择 `4096` 对齐且满足 `8192 <= chunk_w <= 32768` 的分块宽度和拆分数 `S = cdiv(width, chunk_w)`：
  - `(64, 131072)` -> `S=4, chunk_w=32768`（`256` 子行）
  - `(32, 262144)` -> `S=8, chunk_w=32768`（`256` 子行）
  - `(16, 524288)` -> `S=16, chunk_w=32768`（`256` 子行）
  - `(2, 524288)` -> `S=16, chunk_w=32768`（`32` 子行，`compact` 内含 `8x` split = `256` CTA）
- **`_split_live_scores`（`indexer_topk_lightop.py:109-133`）**：单核向量化将 `[0, scan_end)` 写入连续 `(rows * S, chunk_w)` `split_scores`（`16384B` 对齐，全行 `NaN` 统一规范化为 `+qNaN (0x7fc00000)` 使 `fast_key` 严格置于 `+inf` 之上并保留 `+0.0 > -0.0`），同时写出 `split_lengths`（精确钳制到 `[0, chunk_w]`，含数值负长度钳制 `0`）与 `split_offsets = s * chunk_w`。
- **`topk_transform_ragged_v2(..., out_offsets=split_offsets, out_indices=indices)`**：直接命中 `k=512` `fast_topk512_proposal/compact/finalize`（3 个轻量 HIP kernel），直接产出带全局列号的 `(rows, S, 512)` 候选并立即释放 `split_scores`。

### 2.3 Stage 2：`_merge_split_topk` 单核归并 + 100% 逐位安全回退
- **单 Triton CTA 归并（`indexer_prefill_wide_topk_triton.py:79-165`）**：逐块加载 `cand_global[row, s, 0..511]` 对应的原始 `logits`，在 1024 线程寄存器内执行 `S` 次 `tl.sort(descending=True)` 归并出全局 top-512，同时仅靠 3 个标量追踪全分块界安全条件：
  1. `zero_cutoff = (cutoff == 0x80000000) | (cutoff == 0x7fffffff)` → 精确全行扫描（兼容 `mbtopk` `+0.0 > -0.0` 界）；
  2. `(cutoff < 0x80000000) & (any_full_zero_min != 0)` → 防止任一满块在边界截断 `±0.0` 时走精确全行扫描；
  3. `(any_full != 0) & (max_full_min == cutoff) & (cutoff != 0)`（因为全局 512th 阈值恒满足 `cutoff >= chunk_min_key`，存在满块在 `cutoff` 截断并列等价于满块最小键值最大值等于 `cutoff`）→ 从 `[0, end)` 按列号升序补全 `key == cutoff` 并列项；
  4. 归并后的严格胜出项由 `grouped = tl.sort(group)` 按原列号升序排列，再经 `values.sort(dim=1, descending=True, stable=True)` + `finish_topk` 输出，保证 `signed_zero_below_cutoff`（`-0.0` 与 `+0.0` 按列号升序）及全部 ties / NaN / `-inf` / `starts > 0` / 短行与 `mbtopk` 逐位等价。
- **Kernel Launch 数量与小 batch 说明**：
  - Split-K 热路径共 1 (`_split_live_scores`) + 3 (`fast_topk512`: `proposal/compact/finalize`) + 1 (`_merge_split_topk`) + `gather/sort/finish_topk`（其中 `1..16` 次标量级 `tl.sort` 在单核内完成）。对于 `(2, 524288)`，v2 单 CTA `adaptive_topk<1024>` 耗 `1.640 ms`（`0.12x`），v3 拆分为 32 子行 + 16 轮块内归并后可消解串行扫表瓶颈；若实机上 `rows <= 4` 因多次轻量 kernel launch 固定开销仍略逊或接近 PyTorch `mbtopk (0.195 ms)`，可结合 `tra169_online_03` `gpu_parity_result.json` 评估（而生产 P 端宽 prefill chunk 集中于 `rows = 16..127`）。

### 2.4 显存预算（零常驻新增）
- **常驻显存**：**`0` 字节新增**。
- **瞬态峰值**：`logits (<= 32 MiB) + split_scores (<= 32 MiB) + fast_topk512 cand_keys/cand_ids (rows*S*3072*8 <= 6 MiB) = <= 70 MiB < 80 MiB`（严格落在 `fp4_workspace.py:76-77` 已预算的 `prefill_elements * 10` 内，且 `split_scores` 在 Stage 2 启动前即释放）。

## 3. 改动文件清单（相对 `adapter-das@b066c006` / `vllm-hcu@0f5b844b`）
- `adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py`：`_split_live_scores` (L109-133)、`_validate_candidates_inputs` (L136-150)、`_split_topk_plan` (L153-166)、`select_split_topk_candidates` (L169-198)、`select_topk_candidates` (L201-236)、`_topk_live_scores` (L44)。
- `adapter-das/hcu_adapter/kernels/indexer_prefill_wide_topk_triton.py`：`_unsorted_indices` (L12-76)、`_merge_split_topk` (L79-165)、`select_wide_prefill_topk` (L168-204)。
- `adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py`：`local_topk` (L322-328)。
- `vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py`：`execute` (L568, L583-593)。
- 测试与清单：`adapter-das/tests/kernels/test_dsv41_pc_prefill.py` (L72-176)、`adapter-das/tests/test_wide_prefill_topk_cpu.py` (L1-458)、`adapter-das/tests/manifests/cpu_contracts.json`、`vllm-hcu/tests/vllm033/test_tra169_wide_prefill_topk.py` (L1-60)。

## 4. 离线验证结果（bw47 最终编辑后实测）
- `python3.12 -m py_compile`（`verify_gpu_parity.py` 及 7 个 `.py` 文件）：`EXIT 0`
- `python3.12 /tmp/tra169_dev/adapter-das/ci/l0_gate.py --strict`：`l0 gate: scanned 873 py / 56 sh / 1085 text files` → **`GREEN (0 warn)`**
- `adapter-das` CPU 单测（`tests.test_indexpool_top511_gfx936_admission` + `tests.test_wide_prefill_topk_cpu`）：**`Ran 7 tests in 0.288s -> OK`**（7 passed, 0 failed, 0 skipped）
- `vllm-hcu` CPU 单测（`tests/vllm033/test_tra169_wide_prefill_topk.py`）：**`Ran 2 tests in 0.008s -> OK`**（2 passed, 0 failed, 0 skipped）
- `git apply --check TRA-169.patch`（clean `b066c006` / `0f5b844b` 归档校验）：**`EXIT 0`**（`8 files changed, 852 insertions(+), 31 deletions(-)`）

## 5. 在线侧 GPU 对拍与微基准命令（`_lanes/TRA-169_v3/`）
```bash
python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169_v3/verify_gpu_parity.py \
  --lane-dir /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169_v3 \
  --json-out /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169_v3/gpu_parity_result.json
```
