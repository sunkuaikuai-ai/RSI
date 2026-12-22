# TRA-174_v3: 在 `_int8_o_proj` 中将 `grouped_projection_quantized` 调度顺序提前

## 1. 改动摘要

仅调整 `vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py` 中 `_int8_o_proj`（L92-L109）的优先级，使 `grouped_projection_quantized`（`TRA-174_v2` 的 Scheme-A `M >= 2048` 融合量化路径及 Decode `M <= 48` Split-K）优先于 `try_grouped_projection` 执行。

- 原逻辑在 `pages.complete_prompts and pages.has_cached_prefix` 为真时先调用 `try_grouped_projection` 并直接返回，导致缓存前缀完全命中的 `M >= 2048` 32K Prefill 步静默跳过 `TRA-174_v2`。
- 调整后：`M >= 2048`（或 `1 <= M <= 48`）命中 `grouped_projection_quantized` 并经 `torch.ops.vllm.int8_scaled_mm_func` 直接返回；当其返回 `None`（例如 `48 < M < 2048`）或因 hooks/状态不满足 `_can_bypass_wo_b` 时，完整回退到 `try_grouped_projection` 及 `grouped_projection` + `_wo_b_after_wo_a`。

## 2. 文件与校验摘要

- 生产文件：`vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py`
  - `base_sha256`: `3a5ead8391dfa10a0ea85c9a936474912e289e990bf010057beaf523f335a2d4`
  - `new_sha256`: `9a863c78d49177c1747978c45c394a571d2c1080b25ac9a15d53a000fd9aabcd`
- 新增单测：`vllm-hcu/tests/vllm033/test_tra174_cached_prefix_routing.py`
- 补丁：`vllm-hcu.patch`（干净副本 `git apply --check` 及逐字节一致校验通过）

## 3. 离线验证结论

- `tools/check_production_boundary.py`：`production boundary clean: 457 Python files`
- `py_compile`：通过
- CPU 容器 `pytest`（`test_dsv41_packaged_int8_routing.py`、`test_wo_a_routing_contract.py`、`test_tra174_cached_prefix_routing.py`）：**51 passed, 0 failed, 0 skipped**（日志 `logs/cpu_verify.log`）
