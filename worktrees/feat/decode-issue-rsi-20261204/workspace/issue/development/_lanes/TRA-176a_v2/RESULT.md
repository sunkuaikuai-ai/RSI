# TRA-176a_v2: OOM-Safe 1536 MiB Cap + CUDA Free-Bytes Headroom Guard

## 1. 根因实证 (`ax64_tra171_w3_p02_bs64_1800s/strict_audit.json`)
- `tra171_w3_p02` 在正式 1800s BS64 跑测中窗口 SLO 达标（3/16 窗超阈、最长连续 2 窗、`W10=11.69s`、`W11=13.42s`、`5554` 完成、0 错误），但 P 侧出现 **14 条** + `warm02` **1 条** `HIPCachingAllocator` OOM 重试告警（D 与 `prime02` 均为 `0`）。
- 15 条告警精确定位：
  - **13 条**为 `1.60–2.09 GiB` 连续块分配（对应 `TRA-176a` 层 `20..39` `compress_ratio=1` 场景，当时 `TRA-176a` 默认上限 `4 * _BUDGET = 3072 MiB`，且把全部 `cached_free` 计入余量，而驱动实际连续 `free` 仅 `0–906 MiB`）。
  - **2 条**为 `34 MiB` kernel 小块分配，紧随 `2.04 GiB` 分配耗尽 `free=0` 之后出现。
  - **0 条**发生在 `< 1.60 GiB` 的 `ratio=2` 缓存复用或 `free >= 1024 MiB` 时段。

## 2. `TRA-176a_v2` 改动（仅修改 `prefill_workspace.py` `_gather:51`）
- `base_sha256`: `81f94112ec513fa915b4424a1f199e90388decc2be450858e15ee584bb95bba4`
- `new_sha256`: `f1a8e312058b4a81ae1e5cc5224cfc74b0cf044ce0e5fa7c3ec0082e4c12d627`
- 具体保护：
  1. 默认上限从 `4 * _BUDGET` (`3072 MiB`) 下调至 **`2 * _BUDGET` (`1536 MiB`)**，并对 `HCU_DSV41_PREFILL_KV_BUDGET_MB` 解析加 `try/except (TypeError, ValueError)` 安全回退；直接拦截全部 `1.60–2.09 GiB` 易碎片化分配。
  2. CUDA 显存守卫分级：
     - `size <= 768 MiB`（`_BUDGET`）：保持原判 `size <= free_bytes + cached_free - _BUDGET`。
     - `size > 768 MiB`（`1.05–1.50 GiB` `ratio=2` 压缩行缓存）：同时要求 **`free_bytes >= 1024 MiB`** 且 **`size <= free_bytes + cached_free - 1536 MiB`**（`2 * _BUDGET`），彻底屏蔽碎片化状态下的 HIP 分配重试告警。

## 3. 离线验证结果
- `tools/check_production_boundary.py`: `production boundary clean: 457 Python files`
- CPU 容器 `pytest`（6 个文件：`test_tra176a_prefill_workspace.py`、`test_tra176a_undo_lifecycle.py`、`test_dsa_prefill_pages.py`、`test_dsv41_worker.py`、`test_hy4_prefill_workspace.py`、`test_swa_cache_layer_split.py`）: **267 passed, 0 failed, 0 skipped**。
  - 验证默认 `1536 MiB` 仍复用 `1.09 GiB`（`ratio=2`）且零分配拦截 `1.65 GiB`；
  - 验证 `free=900 MiB < 1024 MiB` 即使 `cached_free=4096 MiB` 也拒绝 `1.09 GiB`；
  - 验证 `rsibox.swap` (`outside_changes=False`, `resolved=[['_gather', 51]]`, pre-cached `_native_reader()` 生效与 clean `undo`)。
- Delivery 工作树保持 100% clean。
