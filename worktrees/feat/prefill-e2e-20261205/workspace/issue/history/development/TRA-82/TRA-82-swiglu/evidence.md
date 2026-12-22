# TRA-82 · `swiglu_clamp_quant` 离线判定

**暂缓。** nmz30 归档复现每个满 32K 步、每卡 **25.729–27.145 ms / 40 次**，命中已有的 LightOp 设备计数路径。现有证据不足以支持可用 nmz30 RSI 交付、且每步可重复节省 ≥10 ms 的改动。本目录交付归因与源码核对。 [逐卡逐步数据](trace-audit.json) · [源码回执](source-audit.json)

## 归档实际路径

| 64K 诊断归档 | 首步 6,656 token，八卡范围 | 四个满 32K 步，八卡范围 | Rank 0 的四个满步 |
| --- | ---: | ---: | --- |
| nmz16 AB `20261205_210655_E8jK7e` | 10.828–11.555 ms | 25.789–27.253 ms | 26.815 / 27.073 / 27.253 / 27.036 ms |
| nmz30 `20261206_134918_9FHgbQ` | 10.750–11.512 ms | 25.729–27.145 ms | 26.827 / 26.938 / 27.031 / 27.145 ms |

两份归档均为五步 64K 诊断，15 completed、0 failed、16 canceled、33 skipped。16 个 rank trace 共 3,200 次原生激活。全部按 HIP launch correlation 连到 `HcuCTContiguousExperts.apply` 内的 LightOp Python wrapper，并在同一 `apply` 内匹配 `fixed INT8 scatter → GEMM1 → native clamp → GEMM2`。GEMM1、clamp、GEMM2 每组共用一个设备流。每卡每步还有 40 次 `_aligned_expert_row_count` host 调用，原生 kernel 均为 `swiglu_clamp_quant_kernel<BFloat16,8,512,false,false,false,true>`、grid.x=4096，分段及 row-ID Triton 内核零命中。数值口径为单卡单步设备事件时长之和。队列的 27.1 ms 与复现量级一致。 [nmz16 Prof](../../../../../ifb/p/test_prof_p/20261205_210655_E8jK7e/prof.log) · [nmz30 Prof](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/prof.log) · [解析脚本](audit_trace.py)

## `947c66a` 分支与剩余工作

- nmz30 安装元数据确认 DeepGEMM `2.1.0+dtk2610.torch2130.2611252006.g5a7dc6` 和 LightOp `0.6.0+dtk2610.torch2130.2611251602.g7a03fa`。已安装 DeepGEMM contiguous Python wrapper 的 SHA-256 与 `5a7dc6` 源码及 W 保存的副本一致。LightOp 回执包含已安装 wrapper 的 SHA-256，本地只有 `f2f979ba` 参考源，`g7a03fa` 的 native 源码和二进制哈希尚缺。 [nmz30 安装元数据](nmz30-provider-metadata.log) · [源码回执](source-audit.json)
- nmz30 启动记录为 PCP8/EP8、52 本地 / 416 物理专家。保留 Plugin `947c66a38e6e539961da3640e49b04ba48da2dae` 与归档 AB `8f64168` 的 runtime、segment activation、admission、Triton activation、prepare、fixed scatter 源码逐字节一致。运行时对齐默认 256。128 行分支要求 DeepGEMM 版本 `.g5a7dc6`、104 本地专家、W1/W2 宽度 4608/5120、默认 MODE1006。分段激活还要求 clamp=10 和 native 对拍成功，执行时要求 `FixedHTInt8ExpertTokens`。分段对拍取样五种计数，仅比较 live 行的 INT8 和 FP32 scale。 [nmz30 启动](../../../../../ifb/p/test_prof_p/20261206_134918_9FHgbQ/vllm_server.log#L130) · [runtime 构造](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L339) · [分段对拍](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_segment_activation.py#L39)
- 通用 contiguous row-ID Triton admission 要求 16 本地专家、clamp=10、精确 scale 形状、LightOp callable 身份和 gfx938/64 CU，另有按 launch geometry 的原生字节对拍。52 专家在静态谓词处即被拒，masked 的独立 qualifier 属于 LL。固定 HT 的下一分支检查正 clamp 和 wrapper 显式支持 `num_local_tokens_tensor`，把 `sum(round_up(expert_count,256))` 传给 LightOp，并复用 INT8 `qout`。 [admission](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/clamped_int8_admission.py#L97) · [count 与 apply](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L286)
- Plugin 传入的设备上限排除了 workspace 空尾，仍包含各专家独立取整产生的段内 padding。每个计算行的逻辑张量为 4,608 个 BF16 输入、2,304 个 INT8 输出和一个 FP32 scale，合计 11,524 B。满步和首步的 launch 次数、grid.x 一样，耗时约 26–27 ms 和 11 ms。归档没有设备标量值、实际专家计数或硬件计数器，无法量出段内 padding 的耗时，也无法分摊算术与内存成本。grid.x=4096 和七参数 native 符号来自实际 trace。较旧参考的六参数实现不足以确定 `g7a03fa` 的 grid-stride、跳过行为或第七模板参数语义。 [调用和数据流](../../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L393) · [实际 trace](trace-audit.json)

## 候选边界

- **直接启用 E52 分段或 row-ID** 会留下 GEMM2 仍物理读取的部分 padding。归档 DeepGEMM `g5a7dc6` 的 MODE1006 使用 128 行 tile，按有效前缀选 16/32/64/128 行 bucket。部分 tile 中 INT8 A 和 FP32 scale 都会被读取，例如 65 个 live 行会多读取 63 行。现有分段实现只写 live 行，scale 用 `new_empty`。W 已有初始化尾行的离线原型。其冷模块 fingerprint 和 JIT 签名修改曾被 RSI 拒绝，目标 LightOp 字节对拍及 GEMM2 消费结果仍无证据。同一 E52/256 的历史 L4 row-ID 实测，40 次激活 41.502→10.380 ms，32K Worker_PC 1005.888→1009.024 ms，候选撤回。 [W 归档](../../W/evidence.md) · [MODE1006 scale 读和 bucket](../../W/provider/mode1006.inc.cuh#L279)
- **重复已有小项**。K 的四个计数归约设备内核在旧归档共约 6 ms / 200 次，每 40 次约 1.2 ms。D/C30 的 E52 对齐 256→128 已有回退证据。AE-quant 属于 DSpark context 投影输入的复用，归档可省约 1.58 ms / 32K 步，正式 64K A/B 下降后撤销。 [K](../../K/evidence.md) · [D](../../D/evidence.md) · [AE-quant](../../AE-quant/evidence.md)
- **原生融合边界**。当前 contiguous HIPC ABI 由 GEMM1 写 BF16 `[aligned,4608]`，LightOp 生成 INT8 `[aligned,2304]` 与 FP32 `[aligned,1]`，GEMM2 以该二元组和同一 `indices` 消费。消除整个激活物化需要提供保持上述数值顺序、缩放及 padding 契约的 GEMM epilogue 或 GEMM2 输入 ABI。`g5a7dc6` 当前 contiguous 入口只接 A/B operand、输出、`m_indices` 和 mode。Python RSI 可以接入已有接口。归档未显示这条融合入口，替换本机原生算子也超出本次范围。 [确切 DeepGEMM 源码](../../W/provider/m_group_gemm_nt_contiguous.py#L54)

冻结 AA formal 的 GEMM1→activation→GEMM2 源码与保留基线相同，AA 的 runtime 改动从 GEMM2 后开始。AA 已回滚，本项只有离线证据，无待 rebase 的补丁。 [AA 冻结 diff](../TRA-82-rsi-AA/generated/formal/candidate.patch) · [源码回执](source-audit.json)

在 `workspace` 复跑归档解析。

```bash
python3.11 -B issue/history/development/TRA-82/TRA-82-swiglu/audit_trace.py \
  ifb/p/test_prof_p/20261205_210655_E8jK7e/torch_profiler \
  ifb/p/test_prof_p/20261206_134918_9FHgbQ/torch_profiler
```
