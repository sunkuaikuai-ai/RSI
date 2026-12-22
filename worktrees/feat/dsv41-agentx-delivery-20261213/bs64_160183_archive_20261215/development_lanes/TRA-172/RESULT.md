# TRA-172: Delivery 7 PR 6.3 Astra Code Review P1 / P2 缺陷修复与离线验证报告

- **基线 Delivery worktree**: `/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/dsv41-agentx-delivery-20261213`（全程未修改）
  - `vllm-hcu`: `0f5b844bd82e8701312a5f7b42b96d094ef88a9c`
  - `adapter-das`: `b066c0064952ff2cb181da8b5154ad60eb1a38f5`
  - `kernels/deepgemm`: `c1d743d44f6aa3617668d5be9539c9025365645f`
- **隔离开发工作区**: `/tmp/tra172_dev/{vllm-hcu,adapter-das,kernels/deepgemm}`（分支 `tra172`）
- **交付产物**: `vllm-hcu.patch`、`adapter-das.patch`、`deepgemm.patch`、`rsipod_targets.json`、`ready.sha256`、`RESULT.md` 及对应 Python 原文/测试文件

---

## 一、部署分层与 `rsipod` 160 P 热更建议

| 文件相对路径 | 对应 Finding | 影响范围 | 是否立即 `rsipod` 热更 160 P | 重启要求 / 备注 |
| --- | --- | --- | --- | --- |
| `vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_scheduler.py` | `TRA-158 F-001/F-002` | **160 P**（直接影响 BS64 慢请求排队与取消清理） | **是（立即热更）** | 需重启 P worker 生效；`AX_TRA155_SPF` 关闭时 100% 透传原生 FCFS |
| `vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py` | `TRA-137+TRA-160 F-001` | **160 P**（LayerSplit 非 owner 复制 SWA metadata 排除） | **是（立即热更）** | 需重启 P worker 生效 |
| `vllm-hcu/adapter_extension/src/hcu_vllm_das/pcp_q_rope.py` | `TRA-160 F-002` | **160 P**（可选 Q RoPE Triton 探针安全降级） | **是（立即热更）** | 需重启 P worker 生效 |
| `adapter-das/hcu_adapter/kernels/pcp_fork.py` | `TRA-137+TRA-160 F-001` | **160 P**（Adapter 侧 active metadata 身份校验防绕过） | **是（立即热更）** | 需重启 P worker 生效；与旧版 Plugin 亦跨仓兼容 |
| `vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_hints.py` | `TRA-149 F-002` | **D 侧**（CT W4A8 masked MoE small-batch hint 选表） | 仅影响 D 侧 | 可热推 D 侧或随冷出包更新；带 `device` 签名探测保跨仓兼容 |
| `adapter-das/hcu_adapter/kernels/mhc_mega.py` | `TRA-140 F-001/F-002` | **D 侧 / 通用运行时**（CUDA Graph capture 设备绑定与线程安全 cache） | 视部署随 D/冷出包或热更 | 注意 `mhc_mega.py` 参与 SHA-256 源码摘要，更新后必须重启对应进程 |
| `kernels/deepgemm/deepgemm/utils.py` | `TRA-149 F-001` | **`deepgemm` wheel / D 侧**（`rocminfo` CU 探测防误判同构） | **否（需冷出包 / 重装 wheel）** | 属 `deepgemm` 独立安装包 |

---

## 二、逐条 Review Finding 修复与验证核查

### 1. `TRA-158`（`06_TRA-158_20261214_014518.md`）

- **`F-001` (P1 确认缺陷) — `vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_scheduler.py`**:
  - **问题**: `_protect_oldest` / `_spf_plan` 仅校验 `allowance = min(available, budget) // 2`，未约束 Core 剩余并发请求名额（`max_num_active_reqs - len(running) - num_waiting_for_streaming_input`）；当 `max_num_seqs` 较小时或超短请求每条 token 很小时，前置短请求可占满请求槽位，且被保护请求若仍未准入（例如 KV blocks 暂时不足）时缺少连续未准入保底升级。
  - **修复**:
    1. 在 `IndependentScheduler.schedule` 计算 `req_slots = max(0, max_active - in_flight)` 并传入 `_plan_spf`（保留 `_spf_plan` 原 3 元组接口向后兼容）；`_plan_spf` 的 `if running:` 预留循环同时受 `admitted >= req_slots` 约束，避免在无可用槽位时过度压缩 active prefill 的 `cap`。
    2. `_protect_oldest` 增加 `slot_limit = max(0, req_slots - 1)` 约束（`req_slots == 1` 时直接 `position = 0`），并在未触发 `cap` 时返回 `protected_id`。
    3. 新增 `IndependentScheduler._spf_aged_misses`（配合 `_record_spf_outcome` 与 `_update_after_schedule`）追踪超龄被保护请求连续未准入次数：`misses >= 1` 时 `_protect_oldest` 强制排头准入（`position = 0`）；`misses >= 2` 时 `_plan_spf` 仅保留 `[protected_req]` 阻断后续短请求插队与抢占释放块，直到准入或结束。
    4. `_spf` 为 `False` 时（`AX_TRA155_SPF != "1"` 或非 layer-split Mooncake producer），`add_request`、`schedule`、`finish_requests` 与 `_update_after_schedule` 100% 透传原生 `Scheduler` FCFS 路径，零额外开销。
  - **验证**: `vllm-hcu/tests/vllm033/test_fair.py` 新增 `test_slot_cap_stops_short_saturation_at_max_num_seqs_one`、`test_slot_cap_reserves_admission_slot_under_small_short_traffic`、`test_consecutive_non_admission_promotes_to_head_and_blocks_overtaking`、`test_off_switch_matches_native_fcfs_strictly` 全通过。

- **`F-002` (P2 确认缺陷) — `vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_scheduler.py`**:
  - **修复**:
    1. 覆写 `IndependentScheduler.finish_requests(self, request_ids, finished_status)`：支持 `None`、`str` 与一次性可迭代对象（如生成器），仅在 `RequestStatus.is_finished(finished_status)` 时清理 `_spf_arrivals` 与 `_spf_aged_misses`。
    2. `add_request` 在早期返回分支前先清理可能复用的旧 `request_id` 的 `_spf_arrivals` / `_spf_aged_misses` 记录（未命中前缀查表条件时不会残留过期时间戳）。
    3. 新增 `_prune_spf_arrivals()`：在 `len(_spf_arrivals) > 4096` 时，先淘汰已不在 `waiting` 且不在 `self.requests` 或已 `is_finished()` 的僵尸键，再执行 FIFO 兜底弹出，避免老 wait 请求被僵尸键挤出。
  - **验证**: `vllm-hcu/tests/vllm033/test_spf.py` 新增 `test_finish_requests_cleans_waiting_arrivals_and_misses_all_forms`、`test_arrival_cap_prunes_stale_entries_before_active_waiting`、`test_reused_request_id_without_prefix_lookup_clears_stale_arrival` 全通过。

- **`F-003` (评估 — Prefix Hit 估算过期)**:
  - **评估结论**: 在 Core `Scheduler` 内，每条新请求的真实 KV 块分配与 `max_num_batched_tokens` 预算仍在 `super().schedule()` 中实时强校验，hit 过期不会造成越界分配、KV 覆盖或精度异常；仅可能影响 `waiting` 队列排序的 miss 估算准确度。而在 512K 上下文 / 高并发入队下（最多 8192 个 block hash），若每次 `schedule()` 对全 `waiting` 重扫 `find_longest_cache_hit` 会直接抬高调度热路径 CPU 开销并破坏 `scheduler.schedule()` 毫秒级预算，因此本轮保持 `add_request` 一次采样，并在 `_protect_oldest` 的连续未准入升级护栏下确保即便出现短期估算偏差也不会导致无限饥饿。

---

### 2. `TRA-137` + `TRA-160`（`01_TRA-137` & `07_TRA-160`）

- **`F-001` (P1 确认缺陷) — `vllm-hcu:v41_pcp_layer_split.py` & `adapter-das:pcp_fork.py`**:
  - **问题**: 非 owner rank（或未满足 `can_fill_swa` 的分支）调用 `owner_swa_write_metadata(attn_metadata, prefix)` 生成浅拷贝 `metadata` 后再调用 `super()._fused_qnorm_rope_kv_insert(...)`，使 `metadata is not replay.forward_context.attn_metadata` 失效，绕过 `_pcp_short_extends_are_prefill` 排除条件，误入 TRA-137 tile 环与 TRA-160 `short_extend`。
  - **修复**:
    1. `vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py`: 新增线程/上下文隔离 `_short_extend_blocked` `ContextVar`，在走 `owner_swa_write_metadata` 分支包裹 `super()._fused_qnorm_rope_kv_insert`；同时在 `_pcp_short_extends_are_prefill` 中校验 `is_forward_context_available()` 下当前 `get_forward_context().attn_metadata`（若非 `None`，拒绝 replay batch 且要求 `attn_metadata is current`）。
    2. `adapter-das/hcu_adapter/kernels/pcp_fork.py`: 新增 `_matches_active_attn_metadata(attn_metadata)` 校验 `_forward_context().attn_metadata` 身份一致（无活跃 ForwardContext 时放行独立单测），同时门控 `swa.num_decode_tokens` 入口与 `short_extend` 调用点；即使 `adapter-das` 单独搭配旧版 `vllm-hcu` Plugin 也能阻断拷贝 metadata 绕过。
  - **验证**: `vllm-hcu/tests/vllm033/test_pcp_q_rope.py::test_layer_split_non_owner_copied_swa_metadata_excludes_short_extend`（5 组参数：`owner_prefill`、`non_owner_prefill`、`non_owner_bare`、`owner_replay`、`owner_mirrored_replay`）与 `adapter-das/tests/adapter/test_vllm_pcp_kv_allgather.py::test_fused_qnorm_rope_kv_insert_rejects_copied_non_owner_metadata` 全通过。

- **`TRA-160 F-002` (P2 确认缺陷) — `vllm-hcu:pcp_q_rope.py`**:
  - **修复**: 新增 `_probe_device`、`torch.cuda.device(resolved)` 绑定、`torch.cuda.is_current_stream_capturing()` 期间拒绝缓存直接返回 `False`、在 `@lru_cache` 内捕获可恢复探针/JIT 异常 (`TritonError`, `RuntimeError`, `AttributeError`, `ImportError`, `NotImplementedError`, `OSError`, `TypeError`, `ValueError`) 记录一次性 warning 并安全降级为 `False`（不绑 `.short_extend`），同时显式重抛致命设备异常（`torch.OutOfMemoryError`、`torch.cuda.OutOfMemoryError`、`torch.AcceleratorError` 及 OOM/device assert 类 `RuntimeError`）。
  - **验证**: `vllm-hcu/tests/vllm033/test_pcp_short_extend.py` 新增 `test_pcp_q_rope_initialize_degrades_on_recoverable_probe_error` 与 `test_pcp_q_rope_initialize_skips_capture_without_poisoning_and_propagates_oom` 通过。

- **`TRA-160 F-003` (P2 确认缺陷) — `vllm-hcu/tests/vllm033/test_pcp_short_extend.py`**:
  - **修复**: 通过 `inspect.getsource(cls._fused_qnorm_rope_kv_insert)` 探测 Adapter 是否具备 `short_extend` 能力，在 Plugin 先于 Adapter 合入的跨仓组合下允许预期退回原生 256 tile fallback 路径而非误判失败，并在 `adapter-das/tests/adapter/test_vllm_pcp_kv_allgather.py` 补全 Adapter 自身分发契约测试。

---

### 3. `TRA-140`（`04_TRA-140`）

- **`F-001` (P1 确认缺陷) & `F-002` (P2 确认缺陷) — `adapter-das/hcu_adapter/kernels/mhc_mega.py`**:
  - **修复**:
    1. `F-001`: `_y_scratch` 先进入 `with torch.cuda.device(residual.device):` 再查询 `torch.cuda.is_current_stream_capturing()`，避免 `current_device != residual.device` 时查错流捕获状态。
    2. `F-002`: `MhcMegaRuntime.__init__` 初始化 `self._eager_lock = threading.Lock()`；`_eager_y_scratch` 保留无锁快路径读取，仅在未命中或扩容时在 `_eager_lock` 内二次检查 `buffer is None or buffer.shape[0] < tokens` 后分配与写回，保证同键容量线程安全且单调不减。
  - **验证**: `adapter-das/tests/adapter/test_mhc_mega_contract.py` 新增 `test_y_scratch_queries_capture_state_on_residual_device` 与 `test_eager_y_scratch_resize_is_thread_safe_and_monotonic` 全通过。

---

### 4. `TRA-149`（`05_TRA-149`）

- **`F-001` (P2 确认缺陷) — `kernels/deepgemm/deepgemm/utils.py`**:
  - **修复**: `get_CUs()` 在 `subprocess.run(["rocminfo"], ...)` 抛出 `OSError`/`SubprocessError` 或 `result.returncode != 0` 时返回 `None`；遍历 `gfx\w+` GPU Agent 时若任一 Agent 缺失 `Compute Unit:` 或值 `<= 0`，立即返回 `None`，严禁跳过缺字段 Agent 而误判为同构集群。
  - **验证**: 新增独立纯 CPU 单测 `kernels/deepgemm/tests/test_cu_probe.py`（5/5 通过）。

- **`F-002` (P2 确认缺陷) — `vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_hints.py`**:
  - **修复**: 核查 `ct_w4a8_runtime.py:406-412` 已通过 `weights[0].device` 判定 `_small_batch_hint`；实际遗漏在 `ct_w4a8_hints.masked_gemm` 调用 `select_w4a8_hipc_masked_config(hint, width, reduction, experts)` 时未传入 `device=inputs[0].device`（导致 `deepgemm` 回查 `current_device()`）。改为透传 `device=inputs[0].device`，并用极轻量的单次签名检查 `_selector_accepts_device` 保证搭配旧版 `deepgemm` 时零报错兼容。
  - **验证**: `vllm-hcu/tests/vllm033/test_hy4_ll_experts.py::test_masked_gemm_forwards_input_device_over_current_device` 通过。

---

### 5. `TRA-157`（`03_TRA-157`）

- **`F-001` (P2 确认缺陷) — `vllm-hcu/tests/vllm033/test_wait_slots.py`**:
  - **修复**: 补齐真实 `OwnerWorker.__init__` + `_mooncake_sender_listener` 任务数矩阵单测（覆盖 `workers=10/100`、`hcu_sender_wait_slots=None/1/20/160/512`、producer 与 consumer 隔离及不污染调用方 `vllm_config`），并新增超时/异常退出收敛测试 `test_wait_slot_error_and_cancellation_lifecycle`。
  - **验证**: `test_wait_slots.py` 全用例在 CPU Docker 容器中通过。

- **`F-002` (P1 待验 — sender 协程池与 `send_kv_to_decode` 并发边界分析)**:
  - **边界结论（不复制 Core `send_kv_to_decode`，保留当前安全实现）**:
    1. 核对 Core `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`（L1251-1335, L1519-1563）：`self._sender_executor = ThreadPoolExecutor(max_workers=self.num_sender_workers)` 仍严格限制并发 RDMA 传输线程为 `num_sender_workers`（默认 `10`），`OwnerWorker` 提高 `self.num_sender_tasks = max(20, 160)` **不会放大 RDMA 线程数**，也不会破坏 `KV=160` 下消除头阻塞的收益。
    2. 当 `>20`（至多 `160`）个已就绪请求同时到达时，它们与未就绪等待请求共用 `num_sender_tasks=160` 协程池：未就绪请求在 `await event.wait()` 挂起，仅已就绪请求进入 `loop.run_in_executor(self._sender_executor, ...)` 的执行队列等待 10 个工作线程，协程队列本身内存占用极小；真正将“等待就绪槽位（160）”与“在飞 `send_kv_to_decode`（20）”拆分需修改或整段复制 Core 200+ 行 `_sender_worker`/`send_kv_to_decode` 逻辑，跨仓升级风险高于收益，故本轮保持边界清晰说明而不做 Core 逻辑分叉。

---

## 三、离线验证汇总（均在最终修改完成后执行）

1. **L0 严格门禁**（宿主机 `/public2/home/laibao/.local/bin/python3.12`）:
   - 命令: `PYTHONDONTWRITEBYTECODE=1 /public2/home/laibao/.local/bin/python3.12 /tmp/tra172_dev/adapter-das/ci/l0_gate.py --strict`
   - 结果: `l0 gate: scanned 872 py / 56 sh / 1084 text files` -> **`l0 gate: GREEN (0 warn)`**
2. **DeepGEMM 独立 CPU 单测**（宿主机 & Docker）:
   - 命令: `PYTHONDONTWRITEBYTECODE=1 /public2/home/laibao/.local/bin/python3.12 /tmp/tra172_dev/kernels/deepgemm/tests/test_cu_probe.py -v`
   - 结果: **`Ran 5 tests in 0.050s — OK`**
3. **无 GPU 干净 Docker CPU Pytest 套件**（`10.16.1.152:5000/hcu/base_env/vllm:0.33.0-ubuntu22.04-dtk2610-py3.12-20261203-2241`，无 `--device`，`CUDA_VISIBLE_DEVICES=""`）:
   - 覆盖: `test_fair.py`, `test_spf.py`, `test_wait_slots.py`, `test_hy4_ll_experts.py`, `test_clamped_int8_admission.py`, `test_mooncake_layer_split.py`, `test_mhc_mega_contract.py`, `test_vllm_pcp_kv_allgather.py`, `test_cu_probe.py`
   - 结果: **`214 passed`**（0 failed）
4. **ROCm Arch Mock 注入下 PCP / SWA / DSA Docker CPU Pytest 套件**（仅模拟无 GPU 容器缺失的 `vllm.platforms.rocm._GCN_ARCH` 为 `gfx938`）:
   - 覆盖: `test_pcp_rope_defaults.py`, `test_pcp_q_rope.py`, `test_pcp_short_extend.py`, `test_swa_cache_layer_split.py`, `test_dsa_cache_pools.py`, `test_dsa_cache_layout.py`, `test_dsa_prefill_pages.py`
   - 结果: **`361 passed`**（0 failed）
5. **Patch 格式与纯净基线试打验证**:
   - `git diff --check` 在 `vllm-hcu`、`adapter-das`、`kernels/deepgemm` 均返回 `0`（无尾随空格 / CRLF）。
   - 对三仓 Base HEAD `git archive` 解压后执行 `patch -p1 --dry-run` 全部干净通过（`vllm-hcu.patch` 10 files，`adapter-das.patch` 4 files，`deepgemm.patch` 2 files）。
