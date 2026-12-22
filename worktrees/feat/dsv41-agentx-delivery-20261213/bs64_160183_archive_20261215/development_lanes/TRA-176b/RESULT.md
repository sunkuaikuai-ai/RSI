# TRA-176b · LayerSplit 向量化 Triton Page Copy 热更阶段报告

- **Ticket**: `TRA-176` (`3cbc9a26-5831-47f7-9029-b34e52ffb8fe`)
- **Lane**: `TRA-176b`
- **基线提交**: `vllm-hcu@0f5b844bd82e8701312a5f7b42b96d094ef88a9c`, `adapter-das@b066c0064952ff2cb181da8b5154ad60eb1a38f5`
- **常驻显存增量**: `0 B`（无新增持久 buffer）
- **是否需要重启进程**: `false`（`dsa_cache_layer_split.py` 不在 `v41_indexer_activation._digest_paths()` 内；`_broadcast_pages` 仅在 eager 模式执行，`rsibox.swap` 原地热更即时生效）

---

## 一、`TRA-164` 8 卡 Profile 实测复盘

分析 `/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-164/parsed/*.kernels.jsonl.gz`（8 个 PCP rank × 8 步）：

1. **`region.index_copy_(0, selected_ids, wire)`（`dsa_cache_layer_split.py:571`）**：
   - PyTorch 对 `uint8` 张量回退到逐字节 `index_elementwise_kernel<128, 4, index_copy_kernel_impl<OpaqueType<1>>>`。
   - **8 个 rank 全部命中**（因每个 rank 均持有 5 个周期性 SWA 层，且作为接收端接收其余 7 个 rank 的 35 个 SWA 层及远端 KV 源）：
     - rank 0–2：Steps 0–6 为 `3.853–6.602 ms/step`（32–49 次），Step 7 为 `11.993–12.049 ms`（44 次）。
     - rank 3：Steps 0–6 为 `2.477–4.176 ms/step`（27–44 次），Step 7 为 `7.603 ms`（36 次）。
     - rank 4–7：Steps 0–6 为 `4.630–7.953 ms/step`（35–52 次），Step 7 为 `14.496–14.549 ms`（50–51 次）。
2. **`torch.index_select(region, 0, selected_ids, out=wire)`（`dsa_cache_layer_split.py:568`）**：
   - 命中 `indexSelectSmallIndex<unsigned char, ...>`，每步仅 2–5 次、耗时 `0.024–0.083 ms/step`（`< 1.0 ms/step`）。
3. **Witness 对称性设计（避免 `rsipod` `witness_uneven`）**：
   - 各 rank 持有的 KV 源数量不同（rank 0–3 额外各持 1 个 KV 源，rank 4–7 为 0 个），若仅在接收分支调用新 kernel，不同 rank 每步调用次数差异大于 1，会触发 `rsibox.coordinator.witness_uneven`。
   - 采用单一统一核函数 `_copy_pages_u64_kernel(src_ptr, dst_ptr, ids_ptr, num_rows, cols_i64, src_row_stride_i64, dst_row_stride_i64, src_indexed, dst_indexed, BLOCK_COLS: tl.constexpr)`（`src_indexed`/`dst_indexed` 为运行时整数而非 `constexpr`），在 owner gather 与 peer scatter 两条分支均调用同一 kernel，既保证 8 卡调用次数 **100% 相等（`max - min == 0`）**，又同时消除 `index_copy_` 与 `index_select`。

---

## 二、生产改动详情

- **唯一修改的生产文件**：`vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py`
  - `base_sha256`: `2a3196ddaf8325a57073d8ef74ff538d4e914f6e001843df7aec1ebb25fc144e`
  - `new_sha256`: `34b7acc7926e1cab473be32f90bf078bc25dce538a75c7196cda53c274de5554`
- **核与路由摘要**：
  - 顶部新增 `import triton` 与 `import triton.language as tl`。
  - 仅修改 `_broadcast_pages`（base line `547` -> new line `549`），仅新增 `@triton.jit def _copy_pages_u64_kernel`（line `631`）；无额外辅助函数、lambda、推导式或生成器表达式。
  - `_copy_pages_u64_kernel` 全程采用 `tl.int64` 行/列偏移与指针算术（适配真实独立池 `pool_offsets` 最高 `11.8 GiB` > `2 GiB`），`BLOCK_COLS=512, num_warps=4, num_stages=1`，在 gfx938 编译为 11 VGPR / 0 spill 的合并 `global_load_dwordx2` / `global_store_dwordx2`。
  - `_broadcast_pages` 守卫条件：`rows > 0`, `width > 0`, `width % 8 == 0`, `byte_stride % 8 == 0`, `region/wire/selected_ids` 同为 CUDA 张量且同设备、`selected_ids.is_contiguous()`、`selected_ids.dtype in (torch.int32, torch.int64)`、`region/wire` 的 `storage_offset() % 8 == 0` 且 `data_ptr() % 8 == 0`；不满足时安全回落 `torch.index_select` / `region.index_copy_`。

---

## 三、离线验证与门禁结果

| 检查项 | 环境 | 实测结果 |
|---|---|---|
| `py_compile` | Python 3.12 | 通过（`dsa_cache_layer_split.py`, `test_tra176b_scatter_pages_cpu.py`, `verify_gpu_parity.py`） |
| Triton 3.7.0 `gfx938` 离线编译 | CPU Docker | `*i64` 与 `*i32` `ids_ptr` 均编译出完整 `hsaco`，TTIR 确认 `i64` 偏移运算 |
| `test_tra176b_scatter_pages_cpu.py` | CPU Docker | **19 passed**（4 真实宽度 × 2 index dtype、column 分片、7 类对齐/stride/dtype 守卫回落、gfx938 编译、AST 与 `rsibox` 生命周期） |
| LayerSplit 7 文件 CPU 全量回归 | CPU Docker | **425 passed, 0 failed**（`test_tra176b_scatter_pages_cpu`, `test_swa_cache_layer_split`, `test_dsa_cache_layout`, `test_dsa_prefill_pages`, `test_fp4_layer_split`, `test_dsa_cache_pools`, `test_mooncake_layer_split`） |
| `rsibox.swap` 完整证明与回滚 | CPU Docker (`rsibox bd7ac16`) | `analyze`: `outside_changes=False, new_error=None, new_fields=[], removed=[]`；`stage_and_apply`: `ok=True, changes=10, findings=[]`；8 卡 witness 3 键全 `> 0` 且 `witness_uneven=[]`；`undo_to`: `ok=True, undone=10` |
| `check_production_boundary.py` | Python 3.12 | `production boundary clean: 457 Python files` |
| `check_patch_test_coverage.py` | Python 3.12 | `invalid_contracts=0`（唯一 pre-existing `untested=1` 为无关的 `patch_hy_v4_flash_config_registry`） |
| `adapter-das/ci/l0_gate.py --strict` | Python 3.12 | `GREEN (0 warn)`（`872 py / 56 sh / 1084 text files`） |
| `git apply --check` | 干净 Delivery 副本 | 正向应用且逐字节 `diff -u` 一致 |

---

## 四、待 GPU 实卡执行脚本

- `verify_gpu_parity.py` 已随 lane 落盘，覆盖 4 种真实页宽 `(19008, 2304, 37440, 4608)`、跨列分片 (`column != 0`)、`int32/int64` IDs、非 8B 对齐回落、`> 2 GiB` 池偏移、Profiler 核审计（0 `index_copy` / 0 `indexSelect`）、Scatter/Gather 基准对比及 `persistent_delta_bytes == 0`。
