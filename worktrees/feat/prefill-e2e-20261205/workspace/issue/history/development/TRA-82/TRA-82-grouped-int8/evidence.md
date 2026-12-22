# TRA-82 · `_grouped_int8` 离线判定

**串行跳过，暂无符合 ≥10 ms 门槛的可逆 RSI 候选。** nmz30 归档里每卡每步的 40 次 `_grouped_int8` 全部归属该 checkpoint 的 INT8 WO-A。首步走 prepared，四个满步走 generic。满 32K 步为 **24.778–25.550 ms** 的设备事件时长之和。相邻的 WO-A 量化即使整个消除，单步也最多省 **8.235 ms** 的设备时间。 [逐调用回执](trace-audit.json)

## 40 次归因

归档 `20261206_134918_9FHgbQ` 为同一 nmz30 服务的 PCP8/EP8、64K 诊断，15 completed、0 failed、16 canceled、33 skipped。启动模型为 `/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`，日志单独记录了主模型绑定 40 层以及 draft 绑定 3 层。八个 trace 的五个 step 均为纯 context，generation=0。八卡合计 1,600 次，每次通过 HIP launch correlation 落在 `_int8_o_proj` 下对应的 provider Python span 内，前接同设备流的 `_per_token_quant_int8`，后接 Core `_wo_b_after_wo_a`。所有 `_grouped_int8` 事件均完成配对。八卡合计 320 次 `try_grouped_projection`（首步），1,280 次 `grouped_projection`（四个满步）。两者投影 kernel 和量化设备符号一致，HIP launch 所在的 Python provider span 可区分。 [启动日志](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/vllm_server.log#L168) · [诊断结果](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/prof/bench_result.json) · [逐调用回执](trace-audit.json)

| 单卡单步及分支 | 每种 WO-A 行数及次数 | `_grouped_int8` 八卡范围 | WO-A 量化八卡范围 |
| --- | --- | ---: | ---: |
| 首步 6,656 全局 token，prepared | 832 ×20，128 ×20 | 6.041–6.138 ms | 1.766–1.780 ms |
| 满步一，generic | 4,096 ×20，640 ×20 | 24.778–25.230 ms | 8.004–8.025 ms |
| 满步二，generic | 4,096 ×20，768 ×20 | 24.827–25.360 ms | 8.187–8.234 ms |
| 满步三，generic | 4,096 ×20，768 ×20 | 25.068–25.550 ms | 8.185–8.235 ms |
| 满步四，generic | 4,096 ×20，768 ×20 | 25.040–25.499 ms | 8.185–8.235 ms |

行数由一 CTA 对应一个 token/group 的量化 grid 除以 8 得出，逐调用再用 GEMM grid 核对。4096 行用 `(32,4,8)`，128 行用 `(1,8,8)`，其余为 `(ceil(M/128),4,8)`。Plugin `947c66a` 的 `_int8_o_proj` 将逆 RoPE 后的 BF16 输入 reshape 为 `[M,8,4096]`，两个 provider 均读取 checkpoint 顺序的 INT8 权重 `[8192,4096]` 和 FP32 channel scale `[8192,1]`。Generic 经 LightOp 公共量化入口写 pitch 4096 的 codes，prepared 直接调用 Triton 量化，行数 ≥2048 时 pitch 4160。两路均写出 INT8 codes 与独立 row scale，shared Triton `tl.dot` 做 INT32 累加，依次乘两套 FP32 scale，直接写 BF16 `[M,8,1024]`。`flatten(1)` 为连续输出的视图，供 WO-B 消费。该符号归属 Adapter `6a1648f` 的 attention WO-A。MoE 的 DeepGEMM contiguous GEMM 使用另一入口和设备符号。 [Plugin 调用](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py#L23) · [Adapter 源码](../../../../../../adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py#L13) · [MoE 路径证据](../TRA-82-swiglu/evidence.md)

归档先于保留的 TRA-80 热更。Plugin WO-A 绑定源码在归档基线 `8f64168` 与当前 `947c66a` 相同，Adapter `6a1648f` 为保留版本，Core 的 WO-B 源码在归档对应 `c440c089fe` 与保留 `ac16089` 相同。TRA-80 的变更落在 model runner、PCP manager 和 DSpark，AA 变更落在 MoE。AA 结束回执显示八卡仅留 `txn-a6cf8a0d`。这里的行数和时长均来自早先归档。 [源码核对](source-audit.txt) · [TRA-80 保留绑定](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json) · [AA 结束回执](../../../rps-nmz30-TRA-82-AA-formal-20261206_150103-Mq4q4Y9Z/end/status.json)

## 查重与 10 ms 界限

- **U 已测同一条 prepared 路径。** `df14fff` 已准入带缓存前缀的 complete page plan。U 把谓词放宽到有页计划的冷批和续块，仍调同一个 `try_grouped_projection`，复用原 Triton quantizer 和高行数 4160 pitch。历史正式轮八卡各命中新增分支 960 次，4K 11.458886→10.550550 RPS（−7.93%），64K 5.694098→5.717865（+0.42%），随后撤销。当前归档首步 40/40 已命中 prepared，放宽谓词在首步可回收 **0 ms**。满步 40/40 为 generic，把它们改走 prepared 的同机制正是历史 U，正式结果没有支撑重新提出。`d663614`、`cff7be9` 及合并 `088df50` 已覆盖此投影的 tile 选择历史。 [U 补丁](../../U/U.patch) · [U 正式结果](../../../rps-U-20261205_091258-6_lppikg/result.json) · [U 撤销](../../../rps-U-20261205_091258-6_lppikg/undo-workers.json)
- **小行数和包装层不足以过门槛。** 满步 20 次 640/768 行 GEMM 合计 4.629–4.959 ms，20 次 4096 行合计 20.127–20.757 ms。WO-A provider 到 WO-B 前无关联 `Memcpy DtoD`；连续 `flatten` 无物化。将 10 ms 全压到大形状意味着其平均单次从约 1.006–1.038 ms 降到约 **0.506–0.538 ms**，降幅 **48.2%–49.7%**。4096 行的现有 128×256×64 路径每次负责 137.44G 个 INT8 MAC，逻辑输入 codes 128 MiB、权重 32 MiB、BF16 输出 64 MiB。归档没有硬件计数器，无法量化代码重排可减少多少访存，也无法把 tile 消费次数视为 HBM 读量。 [逐调用回执](trace-audit.json) · [实际 tile 与地址式](../../../../../../adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py#L13)
- **量化、替代 ABI 与融合。** 相邻量化的上限 8.235 ms 已按整段零成本计算。现有 grouped kernel 在一个 epilogue 内做双 scale 和 BF16 写出，WO-B API 直接消费连续 BF16。跨 WO-A/WO-B 消除该张量需要能够读分片并保持中间 BF16 舍入的消费接口，当前 `_wo_b_after_wo_a` 只接成品张量。另一 `grouped_int8_wo_a_triton` 模块在该 adapter build 启动时报缺。已有显式 opt-in 的 packaged HIP 路径采用独立量化契约，另外物化 INT32 accumulator 再 scale，大形状每次新增 128 MiB accumulator，现有归档未提供同契约的产出对拍或约半耗时的证据。融合量化到当前 GEMM 的四个 N tile 会重复同一输入行的 absmax 与编码，去掉这段工作需要新的生产者或跨 tile 共享方案。 [启动告警](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/vllm_server.log#L168) · [packaged provider](../../../../../../adapter-das/hcu_adapter/kernels/dsv41_int8_cpp.py#L95) · [Core 消费 ABI 源码核对](source-audit.txt)

以上上限均为已归因设备事件的理想可移除时长。没有证据支持 ≥10 ms 的可交付数据流改动，故本项交付离线证据，未冻结补丁或启动 live。只读取本地源码与归档。

从 `workspace` 复跑归因。

```bash
python3.11 -B issue/history/development/TRA-82/TRA-82-grouped-int8/audit_trace.py \
  ifb/p/test_prof_p/20261206_134918_9FHgbQ/torch_profiler
```
