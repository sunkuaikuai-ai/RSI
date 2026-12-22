# TRA-174 v2: Razor-Clean `grouped_projection_quantized` Scheme-A 热更新方案

## 1. 迭代背景（由 `tra174_online_01/run03` 实测数据与 `hotctl.py` 规则驱动）
- 在 160 `run03` 中，`M >= 2048` 时 Scheme-A 融合量化比 `baseline + dynQ` 显著更快（`M=4096` 40 层实测减免 `-22.35 ms`，对应 20 个 pre-cut 层约 `-11.2 ms/step`），而 `M <= 1024`（包含 20 个 post-cut replay 小批次层 `M <= 256`）仍以现有 baseline `_grouped_int8` 更优。
- 同时 `hotctl.py:82` 要求所有修改/新增代码对象在 `hotfull.py`（`chunk 1 M=4096` 冷 prompt）跨全 8 rank 均出现 `witness count > 0`（禁止出现未被该单模路径触发的死函数/备选分支/匿名表达式）。
- 而线上 `vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py:99-106`（`_int8_o_proj`）在冷 prefill（`pages.has_cached_prefix == False`）已直接调用 `kernel.grouped_projection_quantized(x, self.wo_a.weight, self.wo_a.weight_scale)` 并把 `(z_q, z_s)` 直接送入 `torch.ops.vllm.int8_scaled_mm_func`，无需修改 `vllm-hcu`。

## 2. 极简变更清单（严格 4 个代码对象）
仅修改 `adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py`（基于 `b066c0064952ff2cb181da8b5154ad60eb1a38f5`）：
- `base_sha256`: `5b4e1e6cda7c21add6419cc5e557c508b0aee36864a983ffa3c1d3fab7ca42c2`
- `new_sha256`: `bf4e02ac6a536d83c20e48e3aa5b224d357e311fb42a89282aff0c89350cc0fa`
- **100% 字节级未改部分**: `try_grouped_projection`、`grouped_projection`、`_quantizer`、`supports_grouped_projection`、`_decode_wo_a_eligible` 以及全部 Decode Split-K / sk1 核及 Decode 分支（`M <= 48`）。
- **新增 3 个代码对象**:
  1. `_quant_group_major_int8` (`@triton.jit`, L235): 单 pass 将 `[M, 8, 4096]` BF16 量化写成连续 `[8, M, 4096]` int8 + `[8, M]` fp32。
  2. `_interleave_quant_8_groups_int8` (`@triton.jit`, L259): 单 pass 交织 8 组 `[M, 1024]` 输出并融合跨 8192 列动态 INT8 量化，直接输出 `(z_q [M, 8192] int8, z_s [M, 1] fp32)`。
  3. `_prefill_scheme_a_quantized(x, weight, scale)` (L304): 严格校验合同（`is_cuda`, `ndim == 3`, `shape[0] > 0`, `shape[1:] == (8, 4096)`, `bfloat16`, `contiguous`, `weight (8192, 4096) int8 contiguous`, `scale ((8192, 1) | (8192,)) fp32 contiguous`, 同设备 + `_supported_device`），懒加载 `hcu_adapter.kernels.int8_scaled_mm_cpp.try_scaled_mm`，运行 `_quant_group_major_int8` -> 8 次 `try_scaled_mm`（任意组返回 `None` 时安全返回 `None` 回退 baseline）-> `_interleave_quant_8_groups_int8`。
- **修改 1 个代码对象**:
  4. `grouped_projection_quantized(x, weight, scale)` (L234 -> L356):
     - 先走原 `_decode_wo_a_eligible(x, weight, scale)` Decode Split-K 分支（100% 不变）；
     - 否则读取 `min_rows = int(os.environ.get("HCU_DSV41_WOA_PREFILL_MIN_ROWS") or "2048")`，当 `x.ndim == 3 and x.shape[0] >= min_rows` 时调用 `_prefill_scheme_a_quantized(x, weight, scale)`，否则返回 `None`（由调用方 `_int8_o_proj:108` 回落 baseline `grouped_projection`）。
- 无任何额外 helper、lambda、生成式或推导式，确保 `hotfull.py` 单次 `M=4096` 运行即可覆盖全部 4 个代码对象与 2 个 `@launch` 挂载点。

## 3. 离线验证与门禁结果（`bw47`）
- **交付主仓洁净度**: `/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/dsv41-agentx-delivery-20261213` 下 `adapter-das` 与 `vllm-hcu` `git status -s` 均为空。
- **`py_compile` + `git apply --check TRA-174_v2.patch`**: 均通过。
- **`ci/l0_gate.py --strict`**: `scanned 873 py / 56 sh / 1085 text files` → **`GREEN (0 warn)`**。
- **`tests/test_tra174_grouped_int8_prefill_cpu.py`**（已注册进 `tests/manifests/cpu_contracts.json`）:
  - Python 3.11: **7/7 OK**
  - Python 3.8: **7/7 OK**
- **`rsibox.core.livelab.kernel.swap`**:
  - `analyze()`: `outside_changes=false`、`new_error=null`、`removed=[]`、`resolved=[["grouped_projection_quantized", 234]]`、`added=[["_quant_group_major_int8", 235], ["_interleave_quant_8_groups_int8", 259], ["_prefill_scheme_a_quantized", 304]]`。
  - `stage_and_apply()`: `ok=true`、`validate_ok=true`、`apply={"ok": true, "findings": [], "changes": 10}`；执行一次 `M=4096` 后全部 6 个 witness 计数（含 2 个 `@launch` 钩子）均从 `0` 变为 `1`；`journal.undo_to(mark)` 撤销 `ok=true, undone=16`。

## 4. 160 验证脚本执行命令
```bash
python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-174_v2/verify_gpu_parity.py \
  --json-out /tmp/tra174_v2_gpu_report.json
```
