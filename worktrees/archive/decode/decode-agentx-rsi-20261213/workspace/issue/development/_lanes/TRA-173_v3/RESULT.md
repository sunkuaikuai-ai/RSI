# TRA-173 v3 离线开发、热更自检与交付说明

## 1. v2 拒绝根因与 v3 修复方案
- **160 实证根因**：160 P 镜像未加载 `vllm_hcu`（`vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention` 0/8 ranks 加载），`probe.log` 实证 8/8 ranks 实际运行路径为：
  `hcu_vllm_das.v41_pcp_layer_split` (`LayerSplitAttentionMixin._run_parallel_input_projections:71`) -> `vllm.models.deepseek_v41.amd.rocm` (`DeepseekV41ROCMAiterMLAAttention._run_parallel_input_projections:669`) -> `vllm.models.deepseek_v41.attention` (`DeepseekV4Attention._run_parallel_input_projections:981`) -> `torch.mm(..., out_dtype=torch.float32)`，在 3 个全局层上触发 `MT128x64x16_ISA000`。
- **v3 双模块修复**：
  1. `adapter-das/hcu_adapter/kernels/compressor_gemm_triton.py`：逐字节复用已在 160 `run03` 实卡通过的版本（`0 < M <= 256` Decode Split-K 核保持不动，`256 < M <= 32768` 走单阶段 `_bf16_fp32_prefill_kernel`）。
  2. `vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py`：仅修改 `LayerSplitAttentionMixin._run_parallel_input_projections`（line 71），未触碰 `patch_deepseek_v4_attention.py`。当 `self.compressor is not None` 且 `self.aux_stream_list is None` 时通过 `optional_adapter_module('hcu_adapter.kernels.compressor_gemm_triton')` 放行 `mod.supported(inp, weight)` 并直接执行 `_fused_wqa_wkv_gemm(inp)` + `mod.bf16_to_fp32_mm(inp, weight)` + `indexer.weights_proj(inp)[0]`；其余条件完整回退 `super()._run_parallel_input_projections(inp)`，并保留 `replay` 路径 `inp` 零填充与末尾 `[:rows]` 显式切片返回。彻底移除原 line 85 生成器表达式，函数内零嵌套 `def`/`lambda`/推导式，确保 `rsibox.swap` 不注册多余内部 witness key。

## 2. 模块 SHA256 与热更元数据
| 仓库 | 模块 | 基线 SHA256 | 候选 SHA256 | `targets` | 新增 | `requires_process_restart` |
|---|---|---|---|---|---|---|
| `adapter-das` (`b066c006`) | `hcu_adapter.kernels.compressor_gemm_triton` | `8bee1b1987afb6ab653c1e04b027e7fc05b66eb2e0339af62835d3b29d0b8d60` | `eacf70b37e1d33ddcb47faa64266be52fb97552c5a75c6622b2d108eea4e61cc` | `[["supported", 70], ["bf16_to_fp32_mm", 88]]` | `[["_bf16_fp32_prefill_kernel", 61]]` | `false` |
| `vllm-hcu` (`0f5b844b`) | `hcu_vllm_das.v41_pcp_layer_split` | `0f7b6127ca213a1aa93ef59a862b03ed856ed570dee9876af45f2bd00a1cc40b` | `fc3cba201968868bba9323acf5f4f93f144dd6ffe9793cf19eefc71c0cc05a70` | `[["LayerSplitAttentionMixin._run_parallel_input_projections", 71]]` | `[]` | `false` |

## 3. 离线验证与门禁结果（bw47）
- `py_compile`（含 `verify_gpu_parity.py` 及 6 个 Python 文件）：退出码 `0`。
- `adapter-das` CPU 单测（`tests/test_tra173_compressor_prefill_cpu.py`）：`Ran 6 tests -> OK`。
- `vllm-hcu` 新建 CPU 单测（`tests/vllm033/test_tra173_v3_layer_split_compressor_cpu.py`）：`Ran 5 tests -> OK`（覆盖 AST 零嵌套闭包与零顶层导入、NT `1024/512` 走 Triton、`replay` `slice_rows=True` 补齐 512 再切片回 300、`aux_stream_list`/`compressor=None`/`weight=None`/`Optional=None`/`supported=False` 回退，以及类方法 `__code__` 热更无需子类重绑即时生效）。
- 既有 5 组 `pytest` 用例说明：`tests/vllm033/{test_dsv41_pcp_attention.py,test_swa_cache_layer_split.py,test_layer_split_migration.py,test_pcp_dspark.py,test_dsa_cache_pools.py}` 依赖 `torch` + `pytest` + Core `vllm` 轮子（bw47 节点无 `torch`/`pytest`，已静态核对零接口冲突，待容器侧 `VLLM_TEST_PYTHON` 执行）。
- `adapter-das` 门禁：`tools.cpu_contracts check` -> `172 cpu / 130 gpu`；`ci/l0_gate.py --strict` -> `scanned 874 py / 56 sh / 1086 text files`、`GREEN (0 warn)`；交付主仓 `dsv41-agentx-delivery-20261213/adapter-das` 同跑 `GREEN (0 warn)`。
- `vllm-hcu` 工具：`tools/check_production_boundary.py` -> `production boundary clean: 457 Python files`。
- `rsibox.swap` 实测：`analyze` 两模块均 `outside_changes=False, new_error=None`；`stage_and_apply` 均 `ok=True`（`adapter-das` `changes=7`, `vllm-hcu` `changes=3`）；4 个 witness keys 仅包含顶层与目标函数（零 `<genexpr>`/`<lambda>`/`<listcomp>`）；热更后 `M=4096, N=1024/512` 与 `slice_rows=True (300->512->300)` 立即进入 `_bf16_fp32_prefill_kernel`，`undo_to(m0)` `ok=True, undone=10` 后完全回退 `super()` 且清除 `_bf16_fp32_prefill_kernel`。
- `git apply --check`：`adapter-das.patch`、`vllm-hcu.patch` 与 `TRA-173_v3.patch` 在干净基线检出上全部通过。

## 4. 在线待验证命令（160 容器）
```bash
python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173_v3/verify_gpu_parity.py \
  --json-out /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173_v3/gpu_parity_report.json
```
