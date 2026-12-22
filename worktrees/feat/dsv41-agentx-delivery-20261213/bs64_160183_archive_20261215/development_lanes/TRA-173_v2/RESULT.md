# TRA-173 v2 离线开发、热更自检与交付说明

## 1. v1 `zero_witness` 实证根因与 v2 修复
- **根因**：160 P 侧 `DeepSeek-V4.1` PCP Prefill 实例化的是 `Fp4LayerSplitPcpAttention(LayerSplitAttentionMixin, Fp4PcpAttention)`（继承 `HcuV41PcpAttention -> DeepseekV41ROCMAiterMLAAttention -> DeepseekV4Attention`），并未继承 `Fp4Attention`，因此 `fp4_indexer.py:242` 的 `_compressor_kv_score_mm` 在线跑测期间 0 次触发。实际调用链是 `patch_deepseek_v4_attention.py:511-561` 中已绑定到 `DeepseekV4Attention._run_parallel_input_projections` 的 `hcu_run_parallel_input_projections`，内部两次调用模块级 `_compressor_mm(hidden_states, linear)`（主 compressor `[1024, 5120]` 与 indexer compressor `[512, 5120]`）。由于 NT 权重不满足 `bind_compressor_nt_weights` 的 `weight.shape[0] == input_size_per_partition`，原 `_compressor_mm` 直接落入 `torch.mm(hidden_states, rhs, out_dtype=torch.float32)`，在 3 个全局层上命中 `MT128x64x16_ISA000`（单次 ~6.02 ms、总计 ~18.06 ms/step）。
- **v2 改动**：
  1. `adapter-das/hcu_adapter/kernels/compressor_gemm_triton.py`：保持 `tra173_online_01/run03` 实卡验证通过版完全不变（`0 < M <= 256` Decode Split-K 核一字未改；`256 < M <= 32768` 走单阶段 `_bf16_fp32_prefill_kernel`，`M=4096, N=1024` 实测 `0.2883ms vs 6.0212ms = 20.88x`、`persistent_delta=0B`）。
  2. `vllm-hcu/vllm_hcu/patch/worker/core_fix/patch_deepseek_v4_attention.py`：仅修改 `_compressor_mm`（base line `137`），无新增辅助函数/lambda/生成器表达式；保留 `nt is not None -> hcu_linear_bf16_fp32`，当 `not nn_layout` 时按 `patch_fused_topk_bias_router.py:155` 惯例懒加载 `hcu_adapter.kernels.compressor_gemm_triton`（`try/except ImportError` 兜底），在 `mod.supported(hidden_states, weight)` 为真时路由到 `mod.bf16_to_fp32_mm`，其余回落 `torch.mm`。

## 2. 模块 SHA256 与热更目标
| 仓库 | 模块 | 基线 SHA256 | 候选 SHA256 | `targets` | 新增 | `requires_process_restart` |
|---|---|---|---|---|---|---|
| `adapter-das` (`b066c006`) | `hcu_adapter.kernels.compressor_gemm_triton` | `8bee1b1987afb6ab653c1e04b027e7fc05b66eb2e0339af62835d3b29d0b8d60` | `eacf70b37e1d33ddcb47faa64266be52fb97552c5a75c6622b2d108eea4e61cc` | `[["supported", 70], ["bf16_to_fp32_mm", 88]]` | `[["_bf16_fp32_prefill_kernel", 61]]` | `false` |
| `vllm-hcu` (`0f5b844b`) | `vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention` | `7488f12999ecacc32b400b674410f9ca59be366740aad2b919e16cc926671ffe` | `1c1c8520a55257981e7b02368da78693b918186d0ea44ce874eb375903a08eb7` | `[["_compressor_mm", 137]]` | `[]` | `false` |

- **无需重启说明**：`apply_to_module` 已将 `hcu_run_parallel_input_projections` 绑定至 `DeepseekV4Attention._run_parallel_input_projections`，该方法每次执行均通过 `LOAD_GLOBAL _compressor_mm` 读取 `patch_deepseek_v4_attention` 模块全局绑定。`rsibox.swap` 原地替换 `_compressor_mm.__code__` 后，已绑定的 `_run_parallel_input_projections` 立即切换到新路由（且 `undo_to` 后立即还原 `torch.mm`）；两模块均不在 `v41_indexer_activation._digest_paths()` 内。

## 3. 离线验证与单测
- `py_compile`（含 `verify_gpu_parity.py`、`compressor_gemm_triton.py`、`patch_deepseek_v4_attention.py`、`test_tra173_compressor_prefill_cpu.py`、`test_tra173_compressor_prefill_gpu.py`、`test_tra173_compressor_attention_cpu.py`）：退出码 `0`。
- `adapter-das` CPU 单测（`tests/test_tra173_compressor_prefill_cpu.py`）：`6 tests OK`。
- `vllm-hcu` CPU 单测（`tests/vllm033/test_tra173_compressor_attention_cpu.py`）：`6 tests OK`（覆盖 NT `1024/512` 路由 Triton、NN `[5120, 1024]` 回落 `torch.mm`、`nt` buffer 走 `hcu_linear_bf16_fp32`、`ImportError`/`supported()==False` 回落、双 compressor 并行投影以及预绑定方法热更即时生效与 AST 无嵌套闭包校验）。
- `adapter-das` 门禁：`tools.cpu_contracts check` -> `172 cpu / 130 gpu`；`ci/l0_gate.py --strict` -> `GREEN (0 warn)`（`874 py / 56 sh / 1086 text`）。
- `vllm-hcu` 工具：`tools/check_production_boundary.py` -> `production boundary clean: 457 Python files`；`tools/check_patch_test_coverage.py` -> `invalid_contracts=0`（唯一 pre-existing `untested=1` 为与本次无关的 `patch_hy_v4_flash_config_registry`，`patch_deepseek_v4_attention` 覆盖正常）。
- `rsibox.swap` 实测（bw47 隔离模拟已绑定 `DeepseekV4Attention._run_parallel_input_projections` + `apply_to_module`）：`analyze` 两模块均 `outside_changes=False, new_error=None`；`stage_and_apply` 均 `ok=True`（`adapter-das` `changes=7`，`vllm-hcu` `changes=3`）；预绑定调用 `(4096, 5120)` 立即触发两次 `_bf16_fp32_prefill_kernel`（`1024`/`512`）且 0 次 `torch.mm`；`j.undo_to(m0)` `ok=True, undone=10`，回滚后立即恢复 `torch.mm` 并清除 `_bf16_fp32_prefill_kernel`。
- `git apply --check`：`adapter-das.patch`、`vllm-hcu.patch` 与 `TRA-173_v2.patch` 在干净基线检出上全部通过。

## 4. `verify_gpu_parity.py` Allocator 口径修复
- 修复了 v1 `run02` 在 `M=257/1024/2048` 因 PyTorch Caching Allocator 1 MiB slab 对齐导致的 `workspace_leaked <= 0` 误判：改用 `requested_bytes.all.current` 与 `allocation.all.current` 增量、`got.untyped_storage().nbytes() == out_bytes` 以及释放 `got, abs_diff` 后校验 `persistent_delta_bytes == 0`，并新增 `patch_deepseek_v4_attention._compressor_mm` 在 GPU 上对 NT `[1024, 5120]` / `[512, 5120]` 与 NN `[5120, 1024]` 的对拍及 profiler 校验。
