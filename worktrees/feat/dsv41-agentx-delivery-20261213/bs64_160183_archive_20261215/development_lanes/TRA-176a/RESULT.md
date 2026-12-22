# TRA-176a: `dsv41/prefill_workspace.py` Step-7 `_dequantize_and_gather_k_one_pass_kernel` KV Gather Reuse Fix

## 1. 根因实证（`tra164_w11_prof_p01` Trace + 源码追踪）
1. **Profiler 与调度对比**：
   - 对比 `/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/verification/tra164_w11_prof_p01/profiles/dp0_pp0_tp0_dcp0_ep0_rank0.1797162378116440793.pt.trace.json.gz` 与 `prefill.log` (`AX159 step=301`, `kv_source_layer_ids=[2, 8, 14, 20]`, 层 `2..19` `compress_ratio=2`, 层 `20..39` `compress_ratio=1`)：
   - **Steps 0..6** 正常命中 workspace 复用：rank0 每步共 **44** 次 gather（`2.958–7.248 ms/step` = 40 次 SWA gather + 仅 **4** 次 compressed gather 对应 4 个 KV source）。
   - **Step 7**（`execute_32731_context_3`, `sq32731 sk627994`, 3 个请求中最大 prompt `329,788`）rank0 爆发 **78** 次 gather、累计 **125.334 ms**：
     - 层 `2..19`（`compress_ratio=2`）：**18** 次 compressed gather `grid=[6, 8192, 1]`，每次 `~2.222 ms`（约 `40.0 ms`）。
     - 层 `20..39`（`compress_ratio=1`）：**20** 次 compressed gather `grid=[5, 8192, 1]`，每次 `~4.224 ms`（约 `84.5 ms`）。
     - 其余 40 次为 SWA gather（`[6, 128, 1]` 与 `[5, 128, 1]`，共约 `0.85 ms`）。
     - Ranks `1..4` 共 `78` 次 gather（`90.1–90.6 ms`），Ranks `5..7`（层 `20..39` 无 replay rows）共 `38` 次 gather（`40.3–40.6 ms`）。
2. **Trace CPU Launch 证据**：
   - Step 7 `gather[2]`（第 2 层）与 `gather[4]`（第 3 层）内核 launch 前均存在 `prefill_workspace.py:123,126` `.tolist()` 产生的 `aten::resolve_conj` / `aten::slice` 以及 `rocm.py:1317` `aten::max` / `aten::_local_scalar_dense`，表明 `try_prepared_prefill` 已正常进入 `_gather`，但**缺失 `prefill_workspace.py:68` 的 `aten::empty_like`**；而 Step 0 `gather[2]` 在 `_local_scalar_dense` 后紧跟 `aten::empty_like`（`-89.3 us`），且第 3 层跳过 compressed gather。
3. **字节上限精确计算**：
   - `out.shape` 为 `(chunk_size, chunk_M, 576)` BF16（`2 B`）：
     - 层 `2..19`（`compress_ratio=2`, `chunk_size=6`）：`~1.05–1.16 GiB > _BUDGET (768 MiB)`。
     - 层 `20..39`（`compress_ratio=1`, `chunk_size=5`）：`~1.57–1.77 GiB > _BUDGET (768 MiB)`。
   - 两段均在 `prefill_workspace.py:66` (`if size <= _BUDGET - source.used:`) 被 768 MiB 静态上限直接拒绝，导致 34 次本可复用的 compressed gather 全数重算（预计节省 Step 7 约 `114–120 ms`，对应 8 步均值约 `-14.2` 至 `-14.6 ms/step`）。

## 2. 改动说明（`requires_process_restart: false`, `0 B` 常驻 VRAM）
仅修改 `vllm-hcu/adapter_extension/src/hcu_vllm_das/dsv41/prefill_workspace.py` 中的单一函数 `_gather`（L51）：
- **SHA-256**：
  - `base_sha256`: `81f94112ec513fa915b4424a1f199e90388decc2be450858e15ee584bb95bba4`
  - `new_sha256`: `7b8bd6589de01c31df8786bec04ac7c62b80ea5913c648f91a16515a93adb2db`
- **动态预算 + 显存安全**：
  - 保留模块级常量 `_BUDGET = 768 * 1024**2` 与 `_scope` 不变，**零新增函数/lambda/推导式**。
  - 在 `_gather` 内部读取 `HCU_DSV41_PREFILL_KV_BUDGET_MB`（默认 `4 * _BUDGET = 3072 MiB`，支持设 `'0'` 关闭复用）。
  - 当 `out.is_cuda` 为真时，查询 `torch.cuda.mem_get_info(out.device)` 与 `torch.cuda.memory_reserved - torch.cuda.memory_allocated`，要求 `size <= free_bytes + cached_free - _BUDGET`（预留 768 MiB 安全余量，同时保留 `except torch.OutOfMemoryError: buf = None` 回退），避免 `P=0.90` OOM。
  - 跨 KV source 切换时 `pages.prepared_kv_source = _Source(...)` 立即释放前一 source 全部缓存张量，步末退出 `prefill_pages_scope` 全数归零（`0 B` 常驻增量）。
- **`rsibox.swap` 热更新与 `witness_uneven` 契约**：
  - `@cache def _native_reader()` 返回的 `FunctionType` 绑定 `dequantize_and_gather_k_cache=_gather`，原地替换 `_gather.__code__` 后无需清理 `@cache` 或重启进程即可立即生效。
  - 仅 `_gather` 一个 witness key (`hcu_vllm_das.dsv41.prefill_workspace:_gather:51`)。在 `hotctl prove` 阶段应使用 **2-turn 均衡 prefix-hit**（`suffix >= 10924` 且 `suffix % 16 == 0`）或 **2..8 并发均衡请求**，使 `WindowBalancedPCPManager` 在全部 8 个 PCP rank 上对层 `2..39` 均等调用 `_gather`（`hi == lo`）。单请求冷 `hotsmoke.py` 会跳过 `try_prepared_prefill`（0 hits），而单请求 `hotfull.py` 第 2 chunk (`len=1, complete_prompts=False`) 仅在 rank 0 执行层 `20..39`（Core PCPManager 行为），不满足跨 8 rank 等频触发。

## 3. 离线验证结果
| 检查项 | 范围 / 环境 | 结果 |
|---|---|---|
| `rsibox.swap.analyze` | Delivery `0f5b844` vs 候选 | `outside_changes=False`, `new_error=None`, `new_fields=[]`, `removed=[]`, `added=[]`, `resolved=[['_gather', 51]]` |
| `py_compile` | 候选文件 + 新增单测 + `verify_gpu_parity.py` | 全部通过 |
| `check_production_boundary.py` | `457 Python files` | `production boundary clean` |
| `adapter-das/ci/l0_gate.py --strict` | `872 py / 56 sh / 1084 text files` | `GREEN (0 warn)` |
| `git apply --check` & apply | 独立干净副本 `0f5b844` | 通过，SHA-256 一致（Delivery 工作树保持 clean） |
| CPU Docker `pytest`（6 文件含新增 7 项单测与 `LocalParticipant` swap 生命周期） | `vllm:0.33.0-dtk2610-py3.12` CPU 容器 + `rsibox` | **267 passed, 0 failed, 0 skipped**（实证预缓存 `_native_reader()` 热替换生效、witness `> 0` 与干净 `undo`） |

## 4. 目录文件清单
- `manifest.json`
- `rsipod_targets.json`
- `vllm-hcu.patch`
- `verify_gpu_parity.py`
- `RESULT.md`
- `ready.sha256`
- `logs/cpu_verify.log`
- `vllm-hcu/adapter_extension/src/hcu_vllm_das/dsv41/prefill_workspace.py`
- `vllm-hcu/tests/vllm033/test_tra176a_prefill_workspace.py`
- `vllm-hcu/tests/vllm033/test_tra176a_undo_lifecycle.py`
