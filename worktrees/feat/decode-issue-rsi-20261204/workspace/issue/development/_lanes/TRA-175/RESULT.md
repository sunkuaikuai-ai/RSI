# TRA-175 · 调大 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (`32 -> ${AX_MAX_LOGITS_MB:-128}`)

仅配置/重启补丁 + 离线代码/显存审计 + GPU 对拍与扫参脚本；未修改 Delivery 工作树，未触碰 160/183 在跑容器与 `/data2/laibao/agentx-bs64.lock`。

## 1. 端到端链路与 Shape/显存审计结论

### 1.1 `fp4_workspace.py:workspace_bytes(...)` 对 `P=0.90` 启动期 KV 容量的精确影响

在 `fp4_indexer_lightop.py:481-505` 中，当 `kv_cache is None`（即 `profile_run` 期间）会调用 `workspace_bytes(...)` 并一次性分配释放 `temporary = torch.empty((size,), dtype=torch.uint8)`。

用 Delivery `fp4_workspace.py`（`4b77b846`）对 **实际 160 P 配置**（`PCP=8, DCP=1`，`pcp_shard_decode_requests=True` -> `decode_rows = 32*6 = 192`，`bounded_prefill_rows` 使 `total_seq_lens = 3*1024**2 = 3,145,728`，`query_rows=4096`，`topk_tokens=512`，`num_query_heads=32`，`decode_group_rows=6`）与 **1536 未分片对照**（`decode_rows=1536, total_seq_lens=628*1024 = 643,072`）实算结果如下：

| `MAX_LOGITS_MB` | `prefill_chunk_rows(..., live=0)` | 实网 P Ratio-1 (`524288/p64, dr=192, tsl=3M`) | 较 32 MiB 增量 | 实网 P Ratio-2 (`262144/p32, fused+persist`) | 对照 (`dr=1536, tsl=628K`) | 较 32 MiB 增量 |
|---:|---:|---:|---:|---:|---:|---:|
| `32` | `256` | `341,835,776 B` (`326.00 MiB`) | `+0` | `339,738,624 B` (`324.00 MiB`) | `166,920,192 B` (`159.19 MiB`) | `+0` |
| `64` | `512` | `440,401,920 B` (`420.00 MiB`) | `+98,566,144 B` (`+94.00 MiB`) | `438,304,768 B` (`418.00 MiB`) | `250,806,272 B` (`239.19 MiB`) | `+83,886,080 B` (`+80.00 MiB`) |
| `128` | `1024` | `637,534,208 B` (`608.00 MiB`) | `+295,698,432 B` (`+282.00 MiB`) | `635,437,056 B` (`606.00 MiB`) | `447,332,352 B` (`426.61 MiB`) | `+280,412,160 B` (`+267.42 MiB`) |
| `256` | `2048` | `1,031,798,784 B` (`984.00 MiB`) | `+689,963,008 B` (`+658.00 MiB`) | `1,029,701,632 B` (`982.00 MiB`) | `841,596,928 B` (`802.61 MiB`) | `+674,676,736 B` (`+643.42 MiB`) |
| `512` | `4096` | `1,820,327,936 B` (`1736.00 MiB`) | `+1,478,492,160 B` (`+1410.00 MiB`) | `1,818,230,784 B` (`1734.00 MiB`) | `1,630,126,080 B` (`1554.61 MiB`) | `+1,463,205,888 B` (`+1395.42 MiB`) |

说明：
- 在实网 `dr=192` 下，`prefill` 分支主导，斜率为 `2.9375 MiB / MiB_budget`（`2.5x` logits+scores 缓冲 + `8 * 57,344 B = 0.4375 MiB` 行级候选缓冲）。在 `dr=1536, tsl=628K` 下，`32/64 MiB` 由 `decode` 主导，`>= 128 MiB` 起由 `prefill` 主导。
- 核对 160 P `tra168` / `tra169` 启动日志（`P=0.90`, `95.98 GiB`, `Desired=86.39 GiB`）：
  - 瓶颈卡 `PCP4`：`consumed=65.32 GiB`、`peak_activation=10.97 GiB`，扣 `150 MiB` 冗余得 `9.94 GiB`（`10,676,663,092 B`），再被 `dsv41_forward_pool.py` 预留 `1.25 GiB` 运行时工作区，最终 `Current kv cache memory in use is 8.84 GiB`（`9,491,772,404 B`）。
  - `dsa_cache_layout.py` 实际分配 `13.00x`（`6,815,744` tokens = `13` 条 `524K` bundle）占用 `total_bytes = 9,095,630,848 B`（`8.471 GiB`），在瓶颈卡 `PCP4` 上距离丢掉第 13 条 bundle 仅余 **`396,141,556 B`（`377.79 MiB`）** 裕量。
  - 若 `temporary` 增量直接叠加到 `profile_run` 峰值：`128 MiB`（`+282.00 MiB`）仍余 `~95.79 MiB > 0`，**最坏情况也保住 `13.00x`**；而 `256 MiB`（`+658.00 MiB`）在最坏情况下会跌至 `~8.20 GiB < 8.471 GiB`，**存在 `13.00x -> 12.00x` 掉并发风险**。若 `10.97 GiB` 峰值本就来自 MegaMoE 而非 Indexer，则两者都不影响 KV 容量。综合安全性与 4× chunk 缩减收益，`wheel_p_max_logits.patch` 采用 **`${AX_MAX_LOGITS_MB:-128}`** 为默认，并支持直接传 `AX_MAX_LOGITS_MB=256` 灰度对比。

### 1.2 Secondary Cap、Kernel 边界与 `TRA-169_v3` 路由核对

1. **Secondary caps**：
   - `fp4_workspace.py:_PREFILL_CHUNK_WIDTH_FLOOR = 32768` 将每批最大行块封顶在 `8 * MAX_LOGITS_MB`（`1024 @ 128 MiB`、`2048 @ 256 MiB`），短宽度仍安全走原路径。
   - `v41_indexer.py:158` 在 `95.98 GiB < 128 GiB` 卡上设 `fp4_widen_short_prefill = False`。
   - `v41_indexer_activation.py:_digest_paths()` 仅校验磁盘源码哈希；调高环境变量不改写任何源码文件，与交付激活校验及 `TRA-169_v3` RSIPod 挂载完全兼容。
2. **Kernel `int32` / grid 安全与 `(rows ~ 148..696, width ~ 65K..524K)` 分析**：
   - `fp8_fp4_mqa_logits.cu` (`H=32`) 要求 `t <= 262,143`、`l <= 33,554,431`；调大 `MAX_LOGITS_MB` 后单次 `rows <= 2048..4096`，同时增大 `q_tiles = cdiv(t, 32)`、减小 `q_splits`，显著减少重复读取与解码 FP4 K 次数。
   - `TRA-169_v3` `select_wide_prefill_topk`：
     - `width <= 98304` 且 `rows >= 85`（如 `width=65536, rows=148..1024`）走 **1-Stage**（`select_topk_candidates(k=1024)` + `_unsorted_indices[(rows,)]`），`rows * pitch <= 1024 * 65536 = 67.1M << 2^31`。
     - `width > 98304`（`131072, 222690, 262144, 524288`）始终走 **Split-K**（`splits=4..16`, `chunk_w=32768`）：`subrows = rows * splits` 在 `128 MiB` 下稳定在 `~1024`、在 `256 MiB` 下稳定在 `~2048`，`subrows * chunk_w <= ~67M << 2^31`，`_split_live_scores[(subrows, grid_tiles)]` 与 `_merge_split_topk[(rows,)]`（`64..512` CTAs）对 64-CU gfx938 的占用率显著高于 `32 MiB` 时的 `16..64` CTAs。
   - 此外，在 `32 -> 128 MiB` 实测窗口下，`select_split_topk_candidates` 分配的 `scores` 与 `logits` 共存峰值约 `260 MiB`（`256 MiB` 下约 `520 MiB`），在 `tra168` 观测到的运行期剩余显存区间（`4.54–6.56 GiB`）内可控，但建议在 `verify_tra175_max_logits.py` 中实测 `width=65536` 下 `1_stage` 与 `alt_split_k` 的真实延迟差。

## 2. 本目录产物清单

- `wheel_p_max_logits.patch`：最小重启补丁，将 `tra168_wheel_pd_01/bin/wheel_p.sh` 与 `tra169_online_03/bin/wheel_p.sh` 第 23 行由 `=32` 改为 `="${AX_MAX_LOGITS_MB:-128}"`。已在 `/tmp/` 副本上通过 `git apply --check` 与 `patch -p1 --dry-run`。
- `verify_tra175_max_logits.py`：160 容器独立 GPU 对拍与扫参脚本，基于 `/tmp/test-pkgs` + `TRA-169_v3` 覆写模块，调用真实 `lightop.gemmopt.fp8_fp4_mqa_logits` + 分块循环 + `select_wide_prefill_topk`/`select_topk`，在 `M_q=4096` × 宽度 `(65536, 131072, 222690, 262144, 524288)` × `MAX_LOGITS_MB in (32, 64, 128, 256)` 上验证 Top512 精确一致性、统计 `fp4_mqa` / `topk` / 8 层 `ms/step` 估计、`max_memory_allocated()` 峰值增量及 `persistent_delta_bytes == 0`（`memory_allocated` 与 `requested_bytes.all.current` 双重断言），并包含 `rows=(148, 300, 696)` 诊断扫参及 `fp4_indexer_lightop.execute` 集成校验。
- `test_tra175_max_logits_cpu.py`：CPU 单元测试（5 项测试：分块行数、`workspace_bytes` 精确 KV 预算对照与 `13.00x` 裕量校核、分块等价性、`int32` 上界、补丁与脚本语法契约）。
- `manifest.json`、`ready.sha256`、`RESULT.md`。

## 3. 离线校验记录（bw47）

- `python3.12 -m py_compile verify_tra175_max_logits.py test_tra175_max_logits_cpu.py`：PASS（exit 0）
- `python3.12 -m unittest discover -s ... -p test_tra175_max_logits_cpu.py -v`：**5/5 OK**
- `git apply --check` + `patch -p1 --dry-run`（对照 `tra168` 与 `tra169` 两版 `wheel_p.sh`）：PASS
- Delivery 工作树 (`vllm-hcu` `0f5b844b`, `adapter-das` `b066c006`)：`git status -s` clean

## 4. `Home` 上机运行命令（160 容器 GPU 实测与服务切换）

```bash
# 1. 在不干扰在跑 P 时使用镜像+wheels 独立容器执行 GPU 对拍与扫参（参考 tra169_online_03）
stage=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-175
tra169=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-169_v3
wd=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/verification/tra168_wheel_pd_01
out=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/verification/tra175_sweep_01
mkdir -p "$out"

docker run --rm --init --pull=never --name tra175-sweep \
  --network none --cap-drop=ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  --group-add video --group-add render \
  --cpus=8 --memory=32g --shm-size=1g --pids-limit=1024 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$wd/wheels:/wheels:ro" \
  -v "$tra169:/tra169:ro" \
  -v "$stage:/lane:ro" \
  -v "$out:/out" \
  -w /tmp -e TZ=Asia/Shanghai -e HIP_VISIBLE_DEVICES=0 -e GPU_ARCHS=gfx938 \
  -e PYTHONNOUSERSITE=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 -e HCU_ADAPTER_HOST=none \
  "$(cat "$wd/image.ref")" timeout -k 30s 1050s bash -ec '
python3 -m pip install --disable-pip-version-check --no-index --no-deps --no-compile --target=/tmp/test-pkgs /wheels/*.whl
export PYTHONPATH=/tmp/test-pkgs
python3 -B -u /lane/verify_tra175_max_logits.py \
  --tra169-dir /tra169 \
  --memory-fraction 0.045 \
  --json-out /out/tra175_sweep_result.json
'
```
