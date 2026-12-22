# TRA-173 离线开发与门禁结果

## 1. 根因与方案
- **根因**：`vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer.py:242-247` (`_compressor_kv_score_mm`) 优先调用 `hcu_adapter.kernels.compressor_gemm_triton`，但 `supported(x, weight)` 仅放行 `0 < M <= 256`，导致 Prefill `M=4096`（3 个全局层）回落 `torch.mm(..., out_dtype=torch.float32)`，在 gfx938 上命中 `Cijk_Alik_Bljk_BSS_BH_MT128x64x16_..._ISA000` 软件模拟核（单次 6.02 ms、每步 18.37 ms）。
- **方案**：
  - 保持 Decode 路径（`0 < M <= 256`）Split-K Triton 双阶段核（`_bf16_fp32_splitk_kernel` + `_splitk_reduce_fp32_kernel`）与行为 100% 不变。
  - 将 `supported(x, weight)` 行数上界放宽至 `0 < x.shape[0] <= 32768`，严格保留 `_batch_invariant_enabled()`、`is_grad_enabled()`、`is_autocast_enabled('cuda')`、`ndim=2`、`bfloat16`、`is_cuda`、同设备、`contiguous`、`K=5120`、`N in (512, 1024)`、`gfx938` 全部护栏。
  - 对 `256 < M <= 32768` 新增单阶段 Triton MFMA 内核 `_bf16_fp32_prefill_kernel`（`BM=128, BN=128, BK=64, GROUP_SIZE_M=8, num_warps=8, num_stages=2, matrix_instr_nonkdim=16`），采用 `tl.int64` 偏移计算与 `m_mask = offs_m < M` 读写掩码、1D block swizzle 提升 L2 复用，无 Split-K 中间缓冲、零新增常驻显存。

## 2. 开发基线与产物清单
- **隔离开发基线**：`adapter-das@b066c0064952ff2cb181da8b5154ad60eb1a38f5`、`vllm-hcu@0f5b844bd82e8701312a5f7b42b96d094ef88a9c`（开发目录 `/tmp/tra173_dev/`，交付主仓零改动）。
- **改动文件（`adapter-das`）**：
  - `hcu_adapter/kernels/compressor_gemm_triton.py`
  - `tests/test_tra173_compressor_prefill_cpu.py`
  - `tests/kernels/test_tra173_compressor_prefill_gpu.py`
  - `tests/manifests/cpu_contracts.json`
- **Lane 交付路径**：
  - NFS 挂载路径（160/183 容器）：`/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173/`
  - bw47 物理路径：`/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173/`

## 3. 离线门禁与热更自检结果（bw47）
- `py_compile`（`compressor_gemm_triton.py`, `test_tra173_compressor_prefill_cpu.py`, `test_tra173_compressor_prefill_gpu.py`, `verify_gpu_parity.py`）：退出码 `0`。
- CPU 合同单测（`/public2/home/laibao/.local/bin/python3.12 -m unittest -v tests/test_tra173_compressor_prefill_cpu.py`）：`Ran 6 tests in 0.237s -> OK`。
- 合同清单校验（`python3.12 -m tools.cpu_contracts check`）：`cpu contracts: 172 cpu / 130 gpu test files classified`。
- L0 严格门禁（`python3.12 ci/l0_gate.py --strict`）：`l0 gate: scanned 874 py / 56 sh / 1086 text files` -> `l0 gate: GREEN (0 warn)`。
- 补丁检查（在干净 `b066c0064952ff2cb181da8b5154ad60eb1a38f5` 检出执行 `git apply --check TRA-173.patch` 及 `apply` 后重跑 `l0_gate.py --strict` 与 `unittest`）：全部通过。
- `rsibox` (`core/livelab/kernel/swap.py`) 单文件热更评估：
  - `swap.analyze`：`changed_targets=[['supported', 70], ['bf16_to_fp32_mm', 88]]`, `added=[('_bf16_fp32_prefill_kernel', 61, True, None)]`, `removed=[]`, `outside_changes=False`, `new_error=None`。
  - `swap.stage_and_apply`：`ok=True`, `blocking=[]`, `findings=[]`, `apply={'ok': True, 'findings': [], 'changes': 10}`。
  - `v41_indexer_activation._digest_paths()` 不包含 `compressor_gemm_triton.py`，且 `fp4_indexer.py:242-247` 每次调用通过 `optional_adapter_module('hcu_adapter.kernels.compressor_gemm_triton')` 动态解析模块；故 `rsipod_targets.json` 标记 `requires_process_restart: false`（无需重启 P Worker）。

## 4. 待在线侧执行（160 容器）
```bash
python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173/verify_gpu_parity.py \
  --json-out /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173/gpu_parity_report.json
```
- 校验 `M in (1, 30, 128, 256, 257, 511, 1024, 2048, 4096, 8192, 16384, 32768)` × `N in (512, 1024)` 数值对齐、确认 `0` `MT128x64x16_..._ISA000` 核，以及 `M=4096` 实卡耗时、加速比和 `persistent_delta_bytes == 0`。
