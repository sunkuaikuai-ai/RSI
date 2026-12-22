# TRA-174: Prefill WO-A Grouped INT8 优化与 WO-A→WO-B 量化融合开发报告

## 1. 背景与定位结论
- **工单**: `TRA-174`（AgentX BS64 / Prefill `M=4096` 优化冲刺，关联 Orca Item #43）
- **开发方式**: `bw47` 隔离开发（基于 `adapter-das@b066c0064952ff2cb181da8b5154ad60eb1a38f5`、`vllm-hcu@0f5b844bd82e8701312a5f7b42b96d094ef88a9c` 在 `/tmp/tra174_dev/` 克隆开发，未修改交付主仓，未触碰 160/183 在线容器、GPU 或 `/data2/laibao/agentx-bs64.lock`）。
- **瓶颈根因（`dsv41_grouped_int8_triton.py` 现行 `try_grouped_projection`）**:
  1. 前置量化调用 LightOp 通用核 `_per_token_quant_int8`（非 constexpr `N`、全路径 mask、`num_warps=8`，且在 `rows >= 2048` 时写入带 64B pad 的 `[rows*8, 4160]` 布局以避免 `[M, 8, 4096]` 的 32 KiB M-stride 冲突）。
  2. 分组 GEMM `_grouped_int8` 使用 `int32` 指针计算、三维 grid `(cdiv(rows, 128), cdiv(1024, bn), 8)`（无 L2 swizzle，同一 `pid_n` 遍历全部 `M` 块导致重复加载 `codes` / L2 抖动）、循环内每拍执行 `live_k` / `m < rows` 掩码、`rows > 128` 固定 `BN=256, BK=64`（每线程 64 个 int32 累加寄存器、高寄存器/占用率压力，实测仅 ~257 TOPS）。
- **Decode 路径零改动保障**: `grouped_projection`、`grouped_projection_quantized` 与 5 个 Decode `@triton.jit` 核（`_fast_in_quant_int8`、`_grouped_int8_decode_sk1`、`_grouped_int8_splitk_s1`、`_grouped_int8_splitk_s2_bf16`、`_grouped_int8_splitk_s2_quant`）AST 与源码零改动。

## 2. 现有 INT8 / `scaled_mm` 原语与 ABI 确认
1. **复用选中 provider**: `hcu_adapter.kernels.int8_scaled_mm_cpp.try_scaled_mm(a, w, sa, sw, *, tune=False, capture_group=0)`（即 WO-B 在 `M > 48` 实际走的高速零 workspace hipBLASLt `COMPUTE_32I` + `SCALE_OUTER_VEC_32F` + `I8BS` 内核路径）。
   - 真实 ABI：`a` `[M, K]` int8 contiguous、`w` `[N, K]` int8 contiguous、`sa` fp32 contiguous（`numel == M`）、`sw` fp32 contiguous（`numel == N`），返回 `[M, N]` `bfloat16`（不支持时返回 `None`）。
   - 对应按组切片 `(M, 4096) @ (1024, 4096)^T`：若输入先写成 `[8, M, 4096]` int8 + `[8, M]` fp32，则第 `g` 组视图 `codes[g]` (`(M, 4096)` contiguous)、`weight[g*1024:(g+1)*1024]` (`(1024, 4096)` contiguous)、`scales[g]` (`(M,)` contiguous)、`scale[g*1024:(g+1)*1024]` (`(1024, 1)` contiguous) 可零拷贝直接传给 `try_scaled_mm`。
2. **未复用备选核原因**:
   - `lightop.gemm_ops.hipblaslt_w8a8_channelwise_gemm` 每调用执行 heuristic 搜索且缺少按组/batch scale 步长抽象；
   - `lightop.gemmopt.gemm_w8a8_smooth` 依赖 `LIGHTOP_ASM_DIR` 且 `gfx938_gemm.csv` 未见 `(4096, 1024, 4096)` 现成 asm 配置；
   - `torch._scaled_mm` 在 ROCm 上主面向 FP8。

## 3. 多方案实现（单文件修改 `dsv41_grouped_int8_triton.py`）
通过环境变量 `HCU_DSV41_WOA_PREFILL_IMPL`（默认 `scheme_b`，支持 `scheme_b` / `scheme_a` / `auto` / `baseline`）在运行时同场切换与回退，均无新增常驻显存：

- **共享 Group-Major 单 Pass 量化核 `_quant_group_major_int8`**:
  - 单 pass 顺序读取 `x [M, 8, 4096]`（`WIDTH: tl.constexpr = 4096` 无掩码，`num_warps=4, num_stages=1`），使用与 `_per_token_quant_int8` 逐位一致公式（`absmax = max(max(|x|), 1e-10)`、`scale = absmax / 127.0`、`libdevice.nearbyint(x * (127.0 / absmax)).to(tl.int8)`、`int64` 偏移计算）直接写出连续 `[8, M, 4096]` int8 + `[8, M]` fp32。
  - 相邻 token 跨度为 `4096B`，彻底消除 `[M, 8, 4096]` 32 KiB M-stride 冲突，省去 4160 padding 与 `_per_token_quant_int8` 通用核开销。
- **方案 A（`_try_grouped_projection_scheme_a`）**:
  - `_quant_group_major_int8` → 8 组循环调 `int8_scaled_mm_cpp.try_scaled_mm`（命中 `Cijk_...I8BS` 系列）→ `_interleave_8_groups_bf16` Triton 核单 pass 交织写出 `[M, 8, 1024]` bf16（`verify_gpu_parity.py` 同时同场对比 `torch.stack(..., dim=1)` 与 `tune=True`）。
  - 任一组 `try_scaled_mm` 返回 `None` 时自动复用已量化 `(codes, scales)` 零重算回退方案 B。
- **方案 B（`_try_grouped_projection_scheme_b`）**:
  - `_quant_group_major_int8` → `_grouped_int8_prefill`：采用 `tl.int64` 指针、2D `(pid_mn, group)` 网格 + `GROUP_SIZE_M` L2 swizzle、编译期 `EVEN_M: tl.constexpr = (rows % BM == 0)` 消除整除批次的循环内外 mask、`tl.dot(..., out_dtype=tl.int32)`、`matrix_instr_nonkdim=16`。
  - 默认安全静态配置：`rows == 128` 取 `(128, 128, 128, group_m=1, num_warps=8, num_stages=1)`；`rows > 128` 取 `(128, 128, 64, group_m=4, num_warps=8, num_stages=2)`（32 KiB LDS，规避 `128x128x128x2` 64 KiB 边界 `OutOfResources` 风险；`verify_gpu_parity.py` 已内置多 tile/stages 安全 sweep 自动选优）。
- **加分项：Prefill WO-A → WO-B 量化融合接口（`try_grouped_projection_quantized`）**:
  - 在保持 `vllm-hcu` `v41_int8_projections.py` 零改动前提下同文件新增 `try_grouped_projection_quantized(x, weight, scale, *, impl=None)`，返回 `(q [M, 8192] int8, s [M, 1] fp32)`（对齐 `per_token_dynamic_quant_int8` exact zero-row `scale=0, inv=0` 与 `nearbyint`）。
  - 在 `impl="scheme_a"` 时通过 `_interleave_quant_8_groups_int8` 使用 8 向量树形 `row_absmax` 归约直接完成交织 + 动态量化，省掉中间 `[M, 8, 1024]` BF16 往返（`M=4096` 单层 128 MB、40 层 5.12 GB 读写）及 40 次单独量化核启动；在 `impl="scheme_b"` 时提供 `_quant_bf16_8192_int8` 融合接口供 160 同场实测对比。待 160 实测验证净收益后，可按需用轻量 follow-up 切入 `v41_int8_projections.py:96` 并决定默认实现切换。

## 4. `rsibox.swap` 热更新兼容性
- 本交付**仅修改单文件** `adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py`（其余仅测试与清单）。
- 未新增模块级变量/常量，未触发 `v41_indexer_activation.py:_digest_paths()`。
- 在 `bw47` 对 `rsibox.core.livelab.kernel.swap.analyze` 与 `stage_and_apply` 进行全流程实测：
  - `analyze()`: `outside_changes=false`, `new_error=null`, `removed=[]`, `targets=[["try_grouped_projection", 186]] -> status="ok"`, 识别 15 个新增 `@triton.jit`/辅助函数与 `import os`。
  - `stage_and_apply()`: `ok=true`, `validate_ok=true`, `apply={"ok": true, "findings": [], "changes": 34}`，`try_grouped_projection` 引用原地热更新成功。

## 5. `bw47` 本地门禁与单测结果
- `python3.11 -m py_compile`: `dsv41_grouped_int8_triton.py`、`test_tra174_grouped_int8_prefill_cpu.py`、`verify_gpu_parity.py` 均通过。
- `python3.11 ci/l0_gate.py --strict`: `scanned 873 py / 56 sh / 1085 text files` → **`GREEN (0 warn)`**。
- `tests/test_tra174_grouped_int8_prefill_cpu.py`（已注册进 `tests/manifests/cpu_contracts.json`）:
  - Python 3.11 (`python3.11 -m unittest ... -v`): **7/7 OK**
  - Python 3.8 (`python3 -m unittest ... -v`): **7/7 OK**

## 6. 160 真机 GPU 对拍与同场选型命令（待调度执行）
`bw47` 无目标 GPU（且本地未挂载 `/nfs/laibao`）；制品已同步落盘至 `160` 的 `/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-174/` 并通过 `sha256sum -c ready.sha256` 全量 OK。

在 160 容器内可按如下命令一键执行 strict parity、Decode 非回归、profiler kernel 审计、零新增常驻显存校验以及 Baseline vs 方案 A vs 方案 B vs Bonus 量化融合同场测速：
```bash
python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-174/verify_gpu_parity.py \
  --json-out /tmp/tra174_gpu_report.json
```
