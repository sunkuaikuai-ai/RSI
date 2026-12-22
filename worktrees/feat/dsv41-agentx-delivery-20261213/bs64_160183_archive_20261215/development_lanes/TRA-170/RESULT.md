# TRA-170 · 160 P 端步初 Rank 0..3 Host 抖动与同步空转治理报告（v2）

日期：2026-12-14（节点时间）  
关联基线：`vllm-hcu@0f5b844` + `adapter-das@b066c00`（线上 `tra168-wheel-p-01` 运行源码 SHA-256 与交付仓完全一致；本次开发全程未修改交付主仓，未操作线上容器，未触碰 `/data2/laibao/agentx-bs64.lock`）。

---

## 一、实测根因定位（Trace 剖析 + 160 只读拓扑核验 + v1 Undo 复盘）

1. **Rank 0..3 步初 `45–100 ms` Host GIL 饥饿 + `written.synchronize()` 主线程阻塞（核心根因）**
   - `TRA-164` Step 294（index 0）Rank 2 步空隙达 `138.27 ms`（`comm=41.27 ms`），拖累 Rank 4 空隙仅 `20.56 ms` 但 `comm=157.67 ms`；Step 297（index 3）Rank 2 空隙 `110.52 ms`（`comm=38.62 ms`），Rank 4 `comm=130.43 ms`。无完成请求的 Steps 2、6、7，Python GIL 离散 `5.08/10.2/15.2 ms` 停顿降为 `0.00 ms`。
   - **主线程阻塞**：`OwnerWorker.start_load_kv`（`mooncake_layer_split.py`）在步初对 producer GPU 写完成事件执行 `written.synchronize()`，Trace 实测 `hipEventSynchronize` 阻塞 `1.04–3.87 ms`。
   - **非对称 `OwnerWorker` GIL 饥饿**：PCP8 Layer-Split 下 4 个 Full-Context KV source pools（layers 2, 8, 14, 20）由 `Rank 0..3` 独占持有；长请求完成触发 KV 传输时，`OwnerWorker._build_transfer_params` 对每个 block 重复线性扫描 `_cache_page_count(r.layer_name)`（1x 300K 请求消耗 `19.455 ms`）且因 `block_len != kv_block_len` 关闭 coalescing 进入 `core` 纯 Python 逐 block 循环（CPU 实测 `24.25 ms`），在 `sys.getswitchinterval() = 5.0 ms` 节拍下持续饥饿 GIL，在后续 3 次 `ncclDevKernel_Generic_4` 拖出 `91–117 ms` 跨卡空等。

2. **Engram 同步串行 Lookup 与 v1 Undo 状态残留复盘**
   - 基线 `v41_engram.py` `_prefetch_stream = _prefetch_done = None`，使 Layer 1/14 `_engram_lookup_kernel`（R2 Step 2 GPU trace `0.878 ms + 0.864 ms = 1.742 ms`）在 Layer 0 前主 stream 上同步执行，`counts` 校验触发两次小同步。
   - **v1 Undo 失败原因（`tra170_online_01/undo01.log`）**：v1 在 `_prefetch_lookup` 中向 `self._prefetch_stream`、`self._prefetch_done`、`self._tra170_prefetch_done` 写入了实例属性；`rsipod undo` 仅恢复方法代码而不回滚活体实例属性，导致回退到基线后 `layer._prefetch_done` 仍非 `None`，基线 `embed()` 继续走异步等待，触发 `AssertionError: undo did not restore Engram runtime state`。
   - **v2 修正要点**：严禁向 `self` 写入任何 `_prefetch_stream` / `_prefetch_done` / `_tra170_prefetch_done` 属性；改为在模块级函数默认对象中维护设备预取 stream 字典 `_engram_prefetch_streams` 与 `weakref.WeakKeyDictionary` `_engram_prefetch_events`（避开顶层赋值触发 `rsibox.swap` `outside_changes=True`），在 `undo` 清理新增函数后**零实例与零模块残留**。

3. **~120–198 次/步 DtoD Memcpy 来源核验（保持 `adapter-das` 洁净）**
   - `30 x 134,217,728 B`（`3,840 MiB`、`4.57 ms` GPU，8 卡对称）：来自 `adapter-das/hcu_adapter/kernels/mla_sparse_prefill_dtk.py:39` `output.copy_(result)`，受底层 `flash_mla_cuda.sparse_prefill_fwd` 无 `out=` 参数与非原地契约限制无法零显存增量消除；其余 `~120–130` 次小拷贝（`0.64 ms`）与 `2–3` 次 `33.5 MiB` `q.clone()`（`0.09–0.13 ms`）占比极低。

4. **160 主机 NUMA 跨节点漂移与 OMP 线程争抢（冷启层）**
   - `bw1100-5` 双路 Xeon 8558（`NUMA 0`: `0-47,96-143` -> `card1,3,4,5`；`NUMA 1`: `48-95,144-191` -> `card6..9`）；现行 8 Worker（PID `2856060, 2856065..2856071`）`taskset` 均 `0-191`、`OMP_NUM_THREADS=24`（`202–206` 线程/进程），存在跨 NUMA 运行（R1/R3 在 NUMA1、R5/R6 在 NUMA0）及 `2.56–7.70 GB/worker` 远端分配。

---

## 二、两层治理方案（`P = 0.90` 零常驻显存增量）

### Layer 1：可热更新 Python 优化（`vllm-hcu`，支持 `rsipod` 零重启 commit/undo）

1. **`vllm-hcu/adapter_extension/src/hcu_vllm_das/mooncake_layer_split.py`**（sha256 `1b287c5d71b947bafbef01789a9b2f72d5db16de13628cfc66b73849a17e6f25`）
   - 新增 `OwnerWorker._start_load_kv_async_fence` + `_record_send_reqs_ordered`（`asyncio.Lock` 保 FIFO，在 `sender_loop` 轮询 `written.query()` 替代主线程 `written.synchronize()`）。
   - `OwnerWorker._cache_page_count` 懒缓存 `(id(tensors), len(tensors)) -> {layer: num_blocks}`。
   - 新增 `_as_int64_block_array` + `_build_owner_transfer_params_sync`，以 NumPy int64 向量化 coalesced/strided RDMA 描述符并经 `_sender_executor` 释放 GIL。单 300K 请求实测 **`24.25 ms -> 1.50 ms`（`16.2x`）**，长请求回收步预计压减 **`45–100 ms/step`**。

2. **`vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_engram.py`**（sha256 `19d9960e8de7bebccc86035732fc2f1e123a3dee039610b07bd88d078ffac215`）
   - 合并 `counts` 同步为单次 `counts.tolist()`；`_init_staging` 完全保持基线不变。
   - 新增 `_engram_prefetch_streams`（设备 stream 池）、`_engram_prefetch_events`（`weakref.WeakKeyDictionary` 存 `self -> (stream, done)`）、`_pop_prefetch_event`、`_engram_prefetch_stream` 及 `HcuV41PcpEngram._prefetch_lookup`。
   - **零实例属性写入**：`prepare_embeddings` 入口 `_pop_prefetch_event(self)` 清理旧条目；`_prefetch_lookup` 若 `weakref.ref(self)` 抛出 `TypeError` 则安全退回 `native.Engram.prepare_embeddings(self, gathered)` 同步路径，否则在共享预取 stream 上执行 `wait_stream -> record_stream -> lookup(..., background=True) -> done.record(stream)` 并登记 `(stream, done)`；`embed` 入口 `pop` 并于 `self._ready_rows(...)` 前执行 `current.wait_event(done)`。`layer._prefetch_stream` 与 `layer._prefetch_done` 全程维持 `None`，`rsipod undo` 后行为与实例状态 100% 恢复基线。预计额外隐藏 **`~1.7 ms`** GPU lookup 延迟，零额外常驻显存。

### Layer 2：容器冷启配置（`coldstart/wheel_p_coldstart.patch`）
- 针对 `/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/verification/tra168_wheel_pd_01/bin/wheel_p.sh`：
  - 设置 `OMP_NUM_THREADS="${AX_OMP_THREADS:-1}"`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`。
  - 启用 `--numa-bind --numa-bind-nodes 0 0 0 0 1 1 1 1 --numa-bind-cpus 4-13,100-109 14-23,110-119 24-35,120-131 36-47,132-143 48-59,144-155 60-71,156-167 72-83,168-179 84-95,180-191`（受 `AX_NUMA_BIND=1` 控制，预计压减跨 NUMA/调度抖动 **`5–15 ms/step`**）。
  - 回退方式：`AX_NUMA_BIND=0 AX_OMP_THREADS=24` 或还原原 `wheel_p.sh`。

---

## 三、v2 离线验证结果（全部在最终代码上实测通过）

| 检查项 | 环境 / 范围 | 实测结果 | 日志 / 产物 |
|---|---|---|---|
| 160 原生 `undo170.py` 全生命周期等价测试 (`both`, `v41_engram`, `mooncake_layer_split`) | CPU Docker + `rsibox` `LocalParticipant("worker")`（`prepare -> validate -> commit -> candidate -> undo -> at_base -> after`） | **3/3 全通过（`ALL_3_UNDO170_PASSED`）**：`findings=[]`、`candidate background`、`stream_is_none True event_is_none True`、`after sync`、`after extra event False cuda_initialized False` | `logs/undo170_verify.log` |
| `TRA-170` 新增单测 + 生命周期单测 (`test_tra170_hotfix.py` + `test_tra170_undo_lifecycle.py`) | CPU Docker + `rsibox` `LocalParticipant` | **11 passed in 14.97s**；300K 描述符构建 `old=24.25ms -> new=1.50ms (speedup=16.2x)`；覆盖 coalesced/strided/error 一致性、async fence + FIFO、slots 非弱引用退回与 GC 清理、`rsibox.swap.analyze` 校验 | `logs/hotfix_verify.log` |
| Engram PCP CPU 源码回放 (`replay_v41_pcp_engram.py`) | CPU Docker (`VLLM_HCU_DSV41_ENGRAM_HOST=1`, `VLLM_HCU_DSV41_PCP_ATTENTION=1`) | **4/4 passed**（`cuda_initialized: false`） | `logs/hotfix_verify.log` |
| 15 个 vLLM-HCU / Adapter CPU 回归文件 | CPU Docker + `sitecustomize.py` + `rsibox` | **374 passed, 1 skipped, 15 warnings, 3 subtests passed in 154.39s**；唯一 skip 为 `test_engram_host_mapping.py:34`（需空闲 HCU）；0 失败（既有基线差异 `test_dsv41_pcp_attention.py`/`replay_v41_pcp_attention.py` 未纳入） | `logs/regression_pytest.log` |
| `py_compile` + `adapter-das/ci/l0_gate.py --strict` | Python 3.12 | 4 个改动与新增 `.py` 字节码编译通过；`l0 gate: GREEN (0 warn)`（`872 py / 56 sh / 1084 text files`） | `logs/l0_gate.log` |
| 补丁纯净性与冷启 CLI 校验 | 独立副本 `git apply` + `AsyncEngineArgs` | `FRESH_PATCH_APPLY_OK`、`git apply --check -R` 通过、`CLI_PARSE_OK: True [0, 0, 0, 0, 1, 1, 1, 1] [...]` | `logs/coldstart_cli_check.log` |

---

## 四、目录产物清单

- 热更源码与补丁：
  - `vllm-hcu/adapter_extension/src/hcu_vllm_das/mooncake_layer_split.py`（sha256 `1b287c5d71b947bafbef01789a9b2f72d5db16de13628cfc66b73849a17e6f25`）
  - `vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_engram.py`（sha256 `19d9960e8de7bebccc86035732fc2f1e123a3dee039610b07bd88d078ffac215`）
  - `vllm-hcu/tests/vllm033/{test_tra170_hotfix.py,test_tra170_undo_lifecycle.py}`
  - `vllm-hcu.patch`、`rsipod_targets.json`
- 冷启配置：
  - `coldstart/{wheel_p_coldstart.patch,wheel_p.sh}`
- 剖析、测试与校验：
  - `analysis/{analyze_traces.py,dissect_steps_and_dtod.py,trace_steps.txt,dissect_out.txt}`
  - `tests/{test_tra170_hotfix.py,test_tra170_undo_lifecycle.py,cpu_test_site.py}`
  - `logs/{undo170_verify.log,hotfix_verify.log,regression_pytest.log,l0_gate.log,coldstart_cli_check.log}`
  - `ready.sha256`
