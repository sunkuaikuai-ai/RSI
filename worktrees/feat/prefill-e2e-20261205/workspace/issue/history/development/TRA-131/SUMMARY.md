STATUS: DROP

# TRA-131 单卡离线结果

nmz30 GPU 6 上已编译隔离 HIP 扩展，实际执行了 12 组 257 行算子对拍，全部逐位一致。北京时间 2026-12-10 12:28:31 启动完整测试前，宿主机报告外部 PID 887722、887720 在 HCU Index 6 分别占用 3726、4661 MiB。启动器在 docker exec 前退出，退出码 1。完整形状、生产绑定、含 GEMM 的消费链及性能尚未验收。此次未启动八卡服务。[编译日志](build.log) · [数值日志](probe.log) · [宿主机阻塞日志](numeric_bench.log)

## 满步归因

原始 rank0 trace 为 `20261208_205917_WVzNWl/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796734982666369694.pt.trace.json.gz`。服务实际为 `DeepseekV41ForCausalLM`，TP1、PCP8、EP8，6 个请求的 32768-token 满步主要本地形状为 4096 行。该步使用 DeepGEMM + DeepEP HT。MegaMoE 是后续组合栈。部署入口为 `HcuV41PcpForCausalLM`，其 AMD decoder 调用 `attn_norm` 和 `ffn_norm`。`hy_v4_flash` 的 `input_layernorm`、`post_attention_layernorm` 属于另一个模型类。[原始 trace](../../../../ifb/p/test_prof_p/20261208_205917_WVzNWl/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796734982666369694.pt.trace.json.gz) · [启动配置](../../../../ifb/p/test_prof_p/20261208_205917_WVzNWl/vllm_server.log)

下表以第一个 6 请求满步为准，GPU annotation external ID 为 50351。按同一步 CPU launch 栈细分 512 线程量化，得到下列计数。相邻 kernel 和时间窗口本身不足以证明张量复用。[时间线与调用栈归因](trace.log) · [对应 trace 的逐 launch 栈](../TRA-126/build/20261208_205917_WVzNWl.tsv.gz)

| 操作 | 次数 | 基线 GPU 累计 ms | 实现覆盖 |
|---|---:|---:|---|
| shared 激活及 down 输入量化 | 40 + 40 | 4.2155 + 2.4940 | A |
| RMSNorm | 82 | 4.6106 | B 只绑定存在合格消费者的 norm |
| fused_wqa_wkv 输入量化 | 41 | 2.767477 | B 的 attention 路径，含 1 次 write_kv |
| WO-B 输入量化 | 40 | 4.012278 | 输入来自 WO-A，与这两处 RMSNorm 无直接数据依赖 |
| shared gate-up 输入量化 | 40 | 2.701556 | B 的 FFN 路径，须命中同张量、同流；与 TRA-123 gate 复用互斥 |
| Engram 的 512 线程量化 | 2 | 0.250558 | 保留原路径 |

任务给出的 6.779755 ms 正好对应 41 次 fused_wqa_wkv 加 40 次 WO-B。真实可尝试配对的另一批 40 次来自 shared gate-up。81× 和 40× 仅为脚本中单次差值的折算因子。实际命中数、关键路径与整步收益仍需验证。

## 融合与回退

- **A，Shared Expert。** LightOp 新增单次 Triton 启动，每行读取 gate/up，在寄存器中 clamp，先把 SiLU 结果舍入 BF16，再把乘积舍入 BF16，行归约后写 INT8 codes 和 FP32 scale。候选使用独立的 2D 入口，避免复用旧 fused SwiGLU 核的固定 scale 下限。分开处理公开 token quant 的 `1e-10` 下限、原生 CT 的无下限契约，以及 trace 中 smooth=1 的 LightOp bridge。激活返回绑定到指定 down 实例的操作数，沿原 `RowParallelLinear.forward` 进入已完成 post-load 的动态对称 channel INT8 GEMM。gate-up 仍通过原 linear 调用。
- **B，Dense / Attention。** 扩展 adapter 已有 HIP 内核，复用 Core 的向量宽度、每线程累加次序和 hipCUB 归约。一次读取输入，同时写出 normed BF16、INT8 codes 和每行 scale。保留 BF16 供 Router、Indexer 及其他消费者使用。decoder 的 `forward` 和 `write_kv` 建立局部作用域，按 BF16 对象、目标 linear 和创建流匹配；作用域退出恢复上一层绑定。算子支持 K=2048、4096、5120，模型绑定使用实际 K=5120。带 residual 的调用走原 fused-add 路径，保留原地更新与返回值。
- **开关。** `HCU_DSV41_PREFILL_SHARED_ACT_INT8`、`HCU_DSV41_PREFILL_RMS_INT8` 各自默认 1，设 0 后回退相应的新路径。生产绑定限于 gfx938、eager PCP、TP1、本地 M>256、BF16 连续输入及已确认的 CT 消费者。短批次、捕获、非目标量化方式和不匹配的输入使用既有路径。
- **TRA-123。** 内外作用域嵌套时，TRA-123 可继续向 gate-up 发布原有二元组，A 的操作数只流入 down。开启 `HCU_DSV41_MEGA_SHARED_INT8=1` 时，B 跳过 FFN norm → gate，避免重复产出。aux 上的 down 在当前流运行；B 的定向缓存拒绝跨流消费。双补丁通过联合 apply 检查，嵌套、aux 与真实 GEMM 的联合运行仍待验证。本 lane 未编辑 `dsv41_w4a8_megamoe.py`。[TRA-123 前置接口](../TRA-123-offline/SUMMARY.md) · [补丁检查](apply-check.log)

## 单卡证据与待验收项

采用同一 nmz30 容器 `vllm_033_1126_laibao`、`HIP_VISIBLE_DEVICES=6`、gfx938 BW1100、PyTorch 2.13.0。A 的基准激活直接调用 `_C.silu_and_mul_with_clamp`，B 的基准直接调用原生 RMSNorm。每个形状对照三个量化器：Core CT、LightOp 原生 smooth=1 / round_after_smooth=False，以及公开 LightOp token quant。探针含全零行、微小值、BF16 最大有限值、正负值及 clamp 附近值。扩展编译于本交付的 torch_ext，编译日志含 HIP 编译器警告，链接成功。[隔离扩展编译](build.log) · [对拍明细](probe.log)

| 实测形状 M×K | 契约数 | INT8 exact match | 浮点比较对象 | 最大 ULP / 绝对 / 相对误差 |
|---|---:|---:|---|---|
| A，257×2304，输入宽 4608 | 3 | 100% | scale | 0 / 0 / 0 |
| B，257×2048 | 3 | 100% | BF16 norm 输出、scale | 0 / 0 / 0 |
| B，257×4096 | 3 | 100% | BF16 norm 输出、scale | 0 / 0 / 0 |
| B，257×5120 | 3 | 100% | BF16 norm 输出、scale | 0 / 0 / 0 |

| 本卡行数 | 基线 / 融合 median GPU ms | 折算节省 ms |
|---:|---|---|
| 4096 | 未运行，GPU 6 占用 | 未测 |
| 16384 | 未运行，同一阻塞 | 未测 |
| 32768 | 未运行，同一阻塞 | 未测 |
| 65536 | 未运行，同一阻塞 | 未测 |

当前缺少零行数、非对齐列与地址、residual、嵌套作用域、实际 post-load 消费和上述四个大批次的执行结果。现有 257 行数据只验证两个生产者的数值。8 卡叠加前需先取得单卡逐形状数据，再检查实际 gate 与 down 的量化调用数、aux 流时序，以及 BF16 旁路和请求输出。

## 冻结文件与复现

三个源码补丁分别基于 LightOp `a190be7a`、adapter-das `c9f2d194`、vllm-hcu `f201e578`。三个指定目标仓分别通过只读 `git apply --check`。在 vllm-hcu 上联合检查 TRA-123 和本补丁也通过。[lightop.patch](lightop.patch) · [adapter-das.patch](adapter-das.patch) · [vllm-hcu.patch](vllm-hcu.patch) · [命令、SHA-256 与结果](apply-check.log)

在本交付目录运行。启动器在每次进入容器前检查宿主机 KFD，发现 GPU 6 占用立即退出。默认脚本对四档 M 各预热 5 次、交错采样 25 次，分别打印算子段和含真实 CT GEMM 的中位数。probe 子集复现已测维度和三个量化契约。[启动器](run_single_gpu.sh) · [单卡测试脚本](test_tra131.py)

```bash
./run_single_gpu.sh --probe
./run_single_gpu.sh
```
