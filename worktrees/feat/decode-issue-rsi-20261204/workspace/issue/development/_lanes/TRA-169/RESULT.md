# TRA-169 (v2) · P 端宽上下文 Indexer `mbtopk` 回退修复（离线开发交付）

- 关联：Orca Item #43 / Linear `TRA-169` / 基线 `TRA-164`（`feat/dsv41-agentx-delivery-20261213`：`adapter-das@b066c0064952ff2cb181da8b5154ad60eb1a38f5`、`vllm-hcu@0f5b844bd82e8701312a5f7b42b96d094ef88a9c`）
- 本阶段严格在 `/tmp/tra169_dev/` 隔离开发，**未修改**交付主仓，**未触碰** `160/183` 在线容器、GPU 或压测锁；GPU 真机数值对拍请在容器内执行 `verify_gpu_parity.py`。

## 1. 根因分析与 v2 修正依据（`TRA-164` + `tra169_online_01`）

### 1.1 原生回退根因
`TRA-164/indexer_breakdown.json`（56 rank-step）显示每卡每步中位执行 `132` 次选择、`1320` 个 `mbtopk` 内核，累计耗时中位 `79.324 ms`（均值 `79.177 ms`，rank0 step1 `95.582 ms` / rank6 step6 `98.929 ms`），高于 `fp4_mqa` 中位 `57.286 ms`。调用链 3 层断点为：
1. `adapter-das/hcu_adapter/kernels/indexer_prefill_wide_topk_triton.py` 原 `rows < 128` 门槛拒绝 `MAX_LOGITS_MB=32`（`8,388,608` float32）下 `width > 65536` 分块（`98304->85`、`131072->64`、`262144->32`、`524288->16`）及小 batch/尾块；
2. `vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py` `bank is None` 分支原限定 `pages is not None and pages.has_cached_prefix`，使 chunked-prefill 续跑与无前缀批跳过宽核并回落 `_select(..., bounded=False)`；
3. `adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py` `local_topk` 对 `valid_lengths=None` 且 `width > 32768` 未调用 `select_wide_prefill_topk`，直接退回 10-kernel `mbtopk`。

### 1.2 针对 160 真机验证（`verification/tra169_online_01`）的 v2 修正
1. **恢复 `_unsorted_indices` 中的 `grouped = tl.sort(group)`**：当 `cutoff < -0.0`（`signed_zero_below_cutoff`，如 `-0.25`）且行内 `-0.0` 列号在 `+0.0` 前时，`mbtopk` 最终排序对数值零按列号升序排列；恢复 `grouped = tl.sort(group)` 将所有 strict 胜出列按原列号升序排列，再配合 `values.sort(dim=1, descending=True, stable=True)`，与 `mbtopk`（`rows >= 2`）严格逐位一致。
2. **`select_wide_prefill_topk` 门控改为 `rows < 2`（放行 `rows >= 2`）**：ROCm 上 `rows == 1` 的 `torch.topk` 走 `rocPRIM`（不触发 10-kernel `mbtopk`，且 `rocPRIM` 边界处视 `+0.0 == -0.0`），而宽 prefill 分块全部为 `rows = 16..127 >= 2`。因此放行 `rows >= 2` 即可 100% 消除 `mbtopk`，同时 `rows == 1` 回落原生 `rocPRIM` 保持逐位对齐。
3. **零同步负长度与负 view 语义对齐**：`lengths.is_neg()` 仅检查负共轭 view 元数据（`ends.neg()` 返回 `False`），不在热路径增加 GPU->CPU 同步；数值负长度在 `select_wide_prefill_topk` 内通过 `lengths.clamp(0, width)` 及在 `_topk_live_scores` / `_unsorted_indices` 内通过 `tl.maximum(0, ...)` 安全钳制到 `0`（返回 `True` 且输出全 `-1`）。

## 2. 改动清单与行号

### A. `adapter-das`（相对 `b066c006`）
1. **`hcu_adapter/kernels/indexer_prefill_wide_topk_triton.py`（L12-104）**
   - `_unsorted_indices`（L12-76）：原样保留 L28-38 `grouped = tl.sort(group)` 块；L16 `end = tl.maximum(0, tl.load(lengths + row))`。
   - `select_wide_prefill_topk(logits, starts, lengths, out, *, bounded=True)`（L79-104）：
     - L83：`rows < 2`（接纳所有 `rows >= 2`）；
     - L86-87：保留零同步 `lengths.device != logits.device`、`not lengths.is_contiguous()`、`lengths.is_neg()` 校验；
     - L91-92：`scan_lengths = lengths.clamp(0, width)`（`bounded=True`）或 `torch.full((rows,), width, ...)`（`bounded=False`），并将原始 `(starts, lengths)` 透传 `finish_topk`；
     - L99：`values.sort(dim=1, descending=True, stable=True)`。
2. **`hcu_adapter/kernels/indexer_topk_lightop.py`（L44, L135-136, L147）**
   - `_topk_live_scores` L44：`length = tl.maximum(0, tl.minimum(tl.load(Ends + row), WIDTH))`。
   - `select_topk_candidates` L135-136：`if rows * pitch >= 2**31: return None`；L147：`sms = max(1, torch.cuda.get_device_properties(logits.device).multi_processor_count)`。
3. **`hcu_adapter/features/dsv41/v41_fp8_indexer.py`（L322-328）**
   - `local_topk`：在 `select_topk` 返回 `None` 且 `valid_lengths is None and k == 512 and 32768 < width < 2**31` 时调用 `select_wide_prefill_topk(logits, starts, ends, wide, bounded=False)`，随后回落 `logits.topk`（`rows == 1` 走 `rocPRIM`）。
4. **测试与门禁注册**
   - `tests/kernels/test_dsv41_pc_prefill.py`（L72-148）：`test_wide_prefill_top512_small_row_chunks_match_mbtopk` 覆盖 `rows in (2, 7, 8, 16, 32, 64, 85, 127)` × `width` 40960–524288 × `bounded in (True, False)`（含 `signed_zero_below_cutoff`、`zero_cutoff`、`NaN`、`starts > 0`）；新增 `test_wide_prefill_top512_contracts_and_negative_length_clamp` 校验 `rows=0/1`、`width=32768`、非连续输入、`neg_view` 拒收及 `ends.neg()` 零同步钳制全 `-1`。
   - `tests/test_wide_prefill_topk_cpu.py`（L1-277，已在 `tests/manifests/cpu_contracts.json` `"cpu"` 注册）：5 个纯 CPU 合同与 IEEE-754 位级模型测试（同步模拟 `grouped = tl.sort(group)`、`rows < 2`、负长度钳制及 `MAX_LOGITS_MB=32` 预算）。

### B. `vllm-hcu`（相对 `0f5b844b`）
1. **`adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py`（L568, L583-593）**
   - L568：`starts = _zero_starts(lengths.shape[0], lengths.device)`（复用已预热缓存，消除每次 `FillFunctor<int>`）。
   - L583-593：`bank is None` 分支移除 `pages is not None and pages.has_cached_prefix` 门控；所有 `logits.shape[1] > 32768` 优先走 `select_wide_prefill_topk`，失败回落 `_select(..., bounded=wide)`。
2. **`tests/vllm033/test_tra169_wide_prefill_topk.py`（L1-60）**
   - 2 个 CPU 单测验证 `execute` 中 `bank is None` 无 `has_cached_prefix` 门控及各宽度/pages 路由逻辑。

## 3. 零常驻显存与数值安全性
- **零常驻显存**：无任何新增常驻池或模块级张量；`_ZERO_STARTS_CACHE` 在 profiling L498-499 已以 `4096` int32（`16 KiB`）预分配。`MAX_LOGITS_MB=32` 下 `logits + scores <= 64 MiB`，处于 `fp4_workspace.py` L76-77 `prefill_elements * 10`（`80 MiB`）瞬态峰预算内。
- **Grid 安全**：`_topk_live_scores` grid `(rows, min(cdiv(pitch, 4096), cdiv(sms, rows)))` 在 `rows >= 1, sms >= 1` 下恒 `>= 1`；`program_id(1) == 0` 恒写入 `Offsets[row] = 0`。

## 4. 离线验证结果（bw47 最终编辑后实测）
- `python3.12 -m py_compile`（`verify_gpu_parity.py` 与 7 个仓库 `.py` 文件）：`EXIT 0`
- `python3.12 /tmp/tra169_dev/adapter-das/ci/l0_gate.py --strict`：`l0 gate: scanned 873 py / 56 sh / 1085 text files` → **`GREEN (0 warn)`**
- `adapter-das` CPU 单测（`tests.test_indexpool_top511_gfx936_admission` + `tests.test_wide_prefill_topk_cpu`）：**`Ran 7 tests in 0.087s -> OK`**（0 failed, 0 skipped）
- `vllm-hcu` CPU 单测（`tests/vllm033/test_tra169_wide_prefill_topk.py`）：**`Ran 2 tests in 0.007s -> OK`**（0 failed, 0 skipped）
- `git apply --check TRA-169.patch`（对双仓 clean HEAD `b066c006`/`0f5b844b` 校验）：`EXIT 0`（`8 files changed, 443 insertions(+), 13 deletions(-)`）

## 5. 产物清单与 160 容器 GPU 对拍命令
- 目录：`/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169/`
- 文件：修改后完整 `.py`/`.json`（`adapter-das/...`、`vllm-hcu/...`）、`TRA-169.patch`、`adapter-das.patch`、`vllm-hcu.patch`、`verify_gpu_parity.py`、`rsipod_targets.json`、`RESULT.md`、`ready.sha256`
- 刷新注意：`v41_indexer_activation.check_health()` 会锁定 `_digest_paths()`（含 `fp4_indexer_lightop.py`、`v41_fp8_indexer.py`、`indexer_topk_lightop.py`）与 `resolver_owner()`，容器内 `rsipod` 刷入后需重启 P 进程激活。

```bash
python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169/verify_gpu_parity.py \
  --lane-dir /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169 \
  --json-out /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169/gpu_parity_result.json
```
