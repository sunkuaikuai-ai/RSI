# TRA-170_v3 · 160 P 端步初 Rank 0..3 Host 抖动与同步空转治理报告（v3）

日期：2026-12-14（节点时间）  
关联基线：`vllm-hcu@0f5b844bd82e8701312a5f7b42b96d094ef88a9c` + `adapter-das@b066c0064952ff2cb181da8b5154ad60eb1a38f5`  
（交付主仓全程洁净，未触碰 160/183 在线容器、GPU/HIP 或 `/data2/laibao/agentx-bs64.lock`；独立落盘于 `_lanes/TRA-170_v3/`，保留 `_lanes/TRA-170/` 原样。）

---

## 一、v3 修复聚焦（`hotctl.py prove` `<genexpr>` Witness 修复）

1. **160 实测阻塞点（`tra171_hot_01/tra170_w11_v3_01/prove.json`）**
   - `v41_engram.py`（v2）8 卡全过（所有 7 项 witness key 均命中 `1050–3150` 次，314/314 `live04` clean）。
   - `mooncake_layer_split.py` 其余 7 个 symbol 在 8 卡全部 `>= 1`（`1..18`），唯独因 `_cache_page_count` 缓存未命中兜底处保留了 `next(t for t in tensors if name in t.layers)`（对应基线第 619 行），导致 `rsibox.swap` 为其注入了：
     `hcu_vllm_das.mooncake_layer_split:OwnerWorker._cache_page_count.<locals>.<genexpr>:619 = 0`
     （缓存命中后永不执行该兜底 `<genexpr>`），触发 `hotctl.py prove` 断言失败并干净回滚。

2. **v3 根治改动（`vllm-hcu/adapter_extension/src/hcu_vllm_das/mooncake_layer_split.py`）**
   - SHA-256：`3810c75464220b7e2de04d9cdb79eb214d96c6cec5d3d0f05d301ce3b5a69ae1` -> `56cd03dbc4136d9daa21851a3ff0942d970bea939e3818c72db06b04e0c4e02b`
   - 重写 `OwnerWorker._cache_page_count(self, name)`：将字典推导式 `{layer: ...}` 与 `next(t for ...)` 全部替换为普通 `for` 循环，并使用 `counts.get(name)` + `for t in tensors: if name in t.layers: ...` + `raise StopIteration` 保持 100% 语义/异常一致。
   - **审计结果**：`mooncake_layer_split.py`（3 modified + 4 added = 7 项）与 `v41_engram.py`（2 modified + 5 added = 7 项，SHA-256 `19d9960e8de7bebccc86035732fc2f1e123a3dee039610b07bd88d078ffac215`）在 `rsibox.swap.analyze` 的 `targets` 与 `added` 中**彻底零 `<genexpr>` / `<dictcomp>` / `<listcomp>` / `lambda`**（共 14 项独立 witness key）。

---

## 二、两层方案摘要（零常驻显存增量）

- **Layer 1（`rsipod` 热更新，零重启）**：
  - `mooncake_layer_split.py`：主线程 `written.synchronize()` 改为 `sender_loop` 异步轮询 `written.query()`（`asyncio.Lock` 保 FIFO）、`OwnerWorker._cache_page_count` 无推导式 O(1) 缓存、`_build_owner_transfer_params_sync` NumPy int64 向量化 + `_sender_executor` 释放 GIL（300K 请求实测 `24.20 ms -> 1.50 ms, 16.1x`）。
  - `v41_engram.py`：零实例属性写入（`WeakKeyDictionary` + 设备共享 stream 辅助函数），`prepare_embeddings` 调度共享后台 stream（`background=True`），`embed` 入口 `pop` 并 `wait_event(done)`；`layer._prefetch_stream` 与 `layer._prefetch_done` 全程保持 `None`。
- **Layer 2（冷启配置）**：`coldstart/wheel_p_coldstart.patch`（`OMP_NUM_THREADS=${AX_OMP_THREADS:-1}`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 及原生 `--numa-bind` 8 卡按 NUMA0/NUMA1 分核，支持 `AX_NUMA_BIND=0 AX_OMP_THREADS=24` 回退）。

---

## 三、v3 离线验证结果（全部在最终字节上运行通过）

| 检查项 | 环境 / 范围 | 实测结果 | 日志 / 产物 |
|---|---|---|---|
| `rsibox.swap.analyze` 目标与嵌套代码对象审计 | `0f5b844` vs v3 候选两模块 | 两模块均 `error: None`, `outside_changes: False`, `new_error: None`, `new_fields: []`, `removed: []`；全部 `targets` `ok`；14 个 key 零 `<genexpr>`/`<dictcomp>` | `manifest.json`, `rsipod_targets.json` |
| 160 `undo170.py` + `stage_and_apply` 全 14 键 Witness 证明 | CPU Docker + `rsibox` `LocalParticipant("worker")`（`both`, `v41_engram`, `mooncake_layer_split` + witness） | **3/3 `undo170` 全过**（`stream_is_none True event_is_none True`, `after extra event False cuda_initialized False`）；**`WITNESS_CHECK: True 14 []`**（14/14 key 全部 `> 0`，`UNDO_AT_BASE_CLEAN`） | `logs/undo170_verify.log` |
| `TRA-170` 单测 + 生命周期/Witness 单测 (`test_tra170_hotfix.py` + `test_tra170_undo_lifecycle.py`) | CPU Docker + `rsibox` | **13 passed in 16.49s**；300K bench `old=24.20ms -> new=1.50ms (speedup=16.1x)`；含 `_cache_page_count` 缓存/兜底/`StopIteration` 单测与 14 键 witness 单测 | `logs/hotfix_verify.log` |
| Engram PCP CPU 源码回放 (`replay_v41_pcp_engram.py`) | CPU Docker | **4/4 passed**（`cuda_initialized: false`） | `logs/hotfix_verify.log` |
| 15 文件 CPU 全量回归套件 | CPU Docker + `sitecustomize.py` + `rsibox` | **376 passed, 1 skipped, 15 warnings, 3 subtests passed in 156.31s**（唯一 skip：`test_engram_host_mapping.py:34`）；0 失败 | `logs/regression_pytest.log` |
| `py_compile` + `adapter-das/ci/l0_gate.py --strict` | Python 3.12 | 字节码编译全通过；`l0 gate: GREEN (0 warn)`（`872 py / 56 sh / 1084 text files`） | `logs/l0_gate.log` |
| 干净副本补丁与冷启 CLI 校验 | 独立副本 `git apply` + `AsyncEngineArgs` | `vllm-hcu.patch` 正向 apply 通过；`CLI_PARSE_OK: True [0, 0, 0, 0, 1, 1, 1, 1] [...]` | `logs/coldstart_cli_check.log` |

---

## 四、目录产物清单（`ready.sha256` 全量校验通过）

- 清单与报告：`manifest.json`、`rsipod_targets.json`、`RESULT.md`、`vllm-hcu.patch`、`ready.sha256`
- 源码与测试：`vllm-hcu/adapter_extension/src/hcu_vllm_das/{mooncake_layer_split.py,v41_engram.py}`、`vllm-hcu/tests/vllm033/{test_tra170_hotfix.py,test_tra170_undo_lifecycle.py}`
- 冷启配置：`coldstart/{wheel_p_coldstart.patch,wheel_p.sh}`
- 剖析与日志：`analysis/{analyze_traces.py,dissect_steps_and_dtod.py,trace_steps.txt,dissect_out.txt}`、`tests/{test_tra170_hotfix.py,test_tra170_undo_lifecycle.py,cpu_test_site.py}`、`logs/{undo170_verify.log,hotfix_verify.log,regression_pytest.log,l0_gate.log,coldstart_cli_check.log}`
