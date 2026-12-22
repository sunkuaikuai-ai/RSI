# TRA-82 两类 INT8 量化的离线判定

**串行结论为离线关闭，候选未冻结。** nmz30 `20261206_134918_9FHgbQ` 八卡各四个满 32K 步，两个目标符号合计 **291 次／22.490–23.636 ms 每卡每步**。最大独立输入路径为 WO-A 量化的 **8.004–8.235 ms**。现有源码和归档没有支持 ≥10 ms 净收益、且适用于保留 nmz30 RSI 的最小改动。 [逐卡逐步汇总](step-summary.json) · [逐发 correlation 与 host 栈](trace-audit.json)

## 归档口径与基线

- 64K 诊断请求批捕获首步 6,656 token 和其后四个 32,768 token 步，15 completed、0 failed、16 canceled、33 skipped。满步按每卡 host `execute_context_*` 注解的出现顺序编号。相同注解名称可重复。关联键是 GPU kernel 和 HIP launch 的同一 correlation ID 及完全相同的 kernel 名，随后在 launch 所在线程回溯 Python API 及上游调用区间。32 个满步共 9,312 次全部一一关联；每步两类 kernel 都在该 rank 的同一设备流上，所选事件的设备区间互不重叠。表内为这些事件的设备时长之和。跨流依赖和端到端节省未被测量。Profiler 的 `record_shapes=False`，矩阵宽度依据源码模型契约，行数参考 grid。 [Prof 日志](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/prof.log) · [启动配置](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/vllm_server.log#L13) · [解析脚本](audit_trace.py)
- Prof 取自该实例安装保留事务前。保存的八卡回执确认当前指定保留基线 `txn-a6cf8a0d`，Plugin `947c66a`、Adapter `6a1648f`、Core `ac16089b`（安装 wheel `g7364da`）。离线核对归档起点至保留提交的 diff，Plugin 只增加 DSpark context projector，Core 只改 `GPUModelRunner.sample_tokens`、`pcp_manager.py`，Adapter 基线同为 `6a1648f`。表内量化属于 `execute_model`，变化涉及的 DSpark `sample_tokens` 单独列出。这份归档对保留提交提供代码路径归因，耗时实测点仍是原 Prof。 [基线与事务回执](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json) · [八卡 post-commit](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/post-commit-readback.log) · [事务模块清单](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/candidate.json)

## 两类 kernel 的输入与用途

| 设备符号及提供方 | 调用点与输入 | 次／卡／满步 | ms／卡／满步 |
| --- | --- | ---: | ---: |
| `_per_token_quant_int8`，LightOp Triton | `grouped_projection` → LightOp 公共 wrapper → `_lmslim_native` Triton。逆 RoPE 后的 BF16 attention 输出 `[M,8,4096]`，按 token/group 独立生成 INT8 和 FP32 scale，供 WO-A grouped GEMM 消费 | 40 | 8.004–8.235 |
| `_per_token_quant_int8`，vLLM Triton | `_dispatch_fixed` → `_quantize_ht_rows` → `vllm…int8_utils.per_token_quant_int8`。routed MoE 的 BF16 FFN 输入 `[M,5120]`，写固定 HT DeepEP sender 的 INT8/FP32 二元组。接收方重用这份 payload | 40 | 2.118–2.190 |
| `per_token_dynamic_quant_int8_kernel`，LightOp 原生 | `fused_wqa_wkv`。attention 输入 BF16 hidden rows，供合并的 WQA/WKV 线性层生成 query latent 与 KV | 40 | 2.582–2.663 |
| 同上 | replay 边界 `write_kv → forward_kv → fused_wqa_wkv`。全量 BF16 hidden rows，给 replay 边界写 KV cache，只消费投影的 KV 分支 | 1 | 0.105–0.107 |
| 同上 | 主路 `wq_b`。norm 后 BF16 query latent `qr`，宽 1,280，供 MLA query 投影 | 40 | 0.935–0.955 |
| 同上 | indexer `wq_b`。indexer 从同一 attention 准备路径接收 `qr`，生成 indexer Q，随后再走 indexer 的 RoPE 和 FP4 打包 | 8 | 0.158–0.165 |
| 同上 | `wo_b`。WO-A GEMM 产生的 BF16 `[M,8,1024]` 展平为 `[M,8192]`，每 token 一份 INT8 和 FP32 scale，供 WO-B 投影 | 40 | 3.898–4.005 |
| 同上 | shared expert `gate_up_proj`。shared FFN 的 BF16 输入 hidden rows，供 gate/up 合并投影 | 40 | 2.620–2.766 |
| 同上 | shared expert `down_proj`。`act_fn(gate_up)` 产生的 BF16 激活行，供 shared FFN 回投 hidden size | 40 | 1.498–2.366 |
| 同上 | Engram `wkv`。按 hash 查得的 embedding 展平行，供 Engram key/value 投影 | 2 | 0.248–0.251 |
| **两个 Triton 来源合计** | | **80** | **10.122–10.423** |
| **LightOp 原生合计** | | **211** | **12.327–13.213** |

- 两个 Triton 来源均关联 `hipModuleLaunchKernel`。满步 WO-A 全部进入 `grouped_projection`，该符号的 grid.x 为 32,768 或 replay 的 5,120／6,144，各自对应 4,096 或 640／768 个本地 token。首个 6,656-token 步才命中 `try_grouped_projection` 的直接 LightOp JIT 路径。DeepEP sender grid.x 为 4,096 或 640／768，先量化再派发。相同符号名称不足以认定同一 provider 或张量。 [WO-A 调用](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py#L23) · [WO-A 量化与消费](../../../../../../adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py#L55) · [HT sender](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py#L174)
- 211 次原生调用均匹配 `hipLaunchKernel → pybind11 per_token_dynamic_quant_int8`，调用栈经 Adapter `scaled_int8_quant` bridge 和 CT `TritonInt8ScaledMMLinearKernel.apply_weights`。bridge 调用的是 `lightop.op.per_token_dynamic_quant_int8`，传全 1 FP32 smooth scale、`round_after_smooth=False` 和 `limit=-1.0`，输出 INT8 与 FP32 `[M,1]`。设备符号的 `at::native` 命名仍对应 LightOp 的 pybind 导出。nmz30 安装版本为 `g7a03fa`；本地 LightOp native 参考为 `f2f979ba`，归档缺少已安装量化二进制哈希和精确 native 源码。 [bridge 导出绑定](../../../../../../adapter-das/hcu_adapter/bridges/vllm_input_quant_int8_lightop.py#L171) · [调用参数](../../../../../../adapter-das/hcu_adapter/bridges/vllm_input_quant_int8_lightop.py#L370) · [nmz30 provider 版本](../TRA-82-swiglu/nmz30-provider-metadata.log)
- 上表每个 WO-A 量化 launch 只计一次。历史队列的 `203 / 20.19 ms` 留作历史口径。`_grouped_int8` GEMM、AITER 路径以及 routed 专家的 DeepGEMM operand／weight scale、scatter 和 SwiGLU scale 各自独立，均未加进此表。HT sender 生成的 FP32 token scale 在派发后作为 DeepGEMM 的输入，消费时也不再计一次量化。 [队列原始口径](../../../../codex-rps-goal.md#L52) · [WO-A 已归档归因](../TRA-82-grouped-int8/evidence.md) · [DeepGEMM 输入和消费](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L388)
- 每卡还有 20 次 LightOp 原生 launch 位于 `sample_tokens`，在全部五个 `execute_context` 注解之外。其中 5 次是 LM head 对 compact hidden rows 的输入量化，合计 0.033–0.035 ms。另 15 次来自已失败的 AE-quant 所针对的 DSpark context 投影，旧 Prof 合计 9.995–10.006 ms，覆盖五步并包含仍必需的第一次量化；历史测出的复用上界约 1.58 ms／满步。两者均未计入 291 次或候选收益。 [逐调用归档](trace-audit.json) · [AE-quant 历史结果](../../AE-quant/evidence.md)

## ≥10 ms 门槛的实测阻塞

1. **直接共享至多有 2.927 ms 的归档上界。** 主路和 indexer 可从相同 `qr` 追踪到两个消费者，删除 indexer 量化最多 0.165 ms；现有 WQ-B 预量化接线还要求 PCP1 并拒绝 eager，nmz30 为 PCP8 eager。MoE sender 与 shared gate/up 在无 routed transform、padding 或 router 输入修改时可能看到同源 hidden rows；归档缺少 tensor identity。即便假定同源且能完全消除二者中较贵的一发，每步连同 indexer 也只有 2.780–2.927 ms 的设备时长可移除。跨 provider 直接复用还需证明 scale 与 codes 兼容。Core Triton 使用 `max(absmax,1e-10)` 与 HIP `round`；本地 LightOp 原生参考在此调用模式用实际 `row_max`、zero guard 和 nearest-even。全零行的 scale 已构成参考契约差异，半整数舍入也可能不同。 [WQ-B 接线条件](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/int8_wq_b.py#L113) · [LightOp 参考算术](../../../../../../../../../data/reference/codebase/lightop/csrc/per_token_dynamic_quant_int8.cu#L98)
2. **WO-A 与 WO-B 的 11.907–12.240 ms 对应两份不同输入。** WO-A 的 scale 对 4,096 列 token/group 的 attention 值作归约；WO-B 对 WO-A 完成缩放并写回 BF16 后的 8,192 列结果作归约。二者之间有分组 GEMM，当前 `_grouped_int8` 的 grid 按 group 和输出列 tile 分开，独立 CTA 直接写 BF16，源码没有产生跨全部 8 组输出的 WO-B scale 或已量化 operand 的出口。改 Triton 两个来源要节省 10 ms，则须回收两者当前总时长的 95.9–98.8%，还要完成 WO-A 和 HT sender 各自不同的量化和消费契约；归档没有相符的融合入口或减少这部分工作量的证据。 [grouped GEMM 输出和 tile](../../../../../../adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py#L13)
3. **更换共享 LightOp 原生量化器需要 75.7–81.1% 的设备时长下降。** 该估计以 211 次原生调用的总时长为分母。保留 bridge 已直接写入调用方分配的 codes/scale。归档中每次输入量化只发一次目标原生 kernel。bridge 可以接入已加载的同契约 Python callable，已安装的设备实现由 pybind 扩展提供。当前归档和源码中未找到已验证的替代实现，能够对这些输入维度、布局和 replay 保持精度并实现所需下降。已有 `jit_target` 回执记录了新增既有 JIT 参数会被拒。 [bridge 写入契约](../../../../../../adapter-das/hcu_adapter/bridges/vllm_input_quant_int8_lightop.py#L348) · [RSI 的 JIT 参数变更边界](../../../../../../../../../data/frameworks/rsibox/docs/kernels-and-graphs.md#L133) · [当前项目的离线 RSI 回执](../../W/evidence.md)

## 复核

从 `workspace` 运行。首条输出保存了原归档 SHA-256、设备时长、HIP API 名称、correlation、grid/block、stream、launch 相对位置及关联 host 栈。第二条复核每卡五步及步外调用的完整性、四个满步的调用点和同流区间。

```bash
scope=issue/history/development/TRA-82/TRA-82-quant-int8
python3.11 -B "$scope/audit_trace.py" ifb/p/test_prof_p/20261206_134918_9FHgbQ/torch_profiler > "$scope/trace-audit.json"
python3.11 -B "$scope/summarize.py" "$scope/trace-audit.json" > "$scope/step-summary.json"
```
