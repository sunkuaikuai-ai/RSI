# TRA-105 Decode 融合算子离线交付

**状态：READY_FOR_GPU_VERIFY。** 仅修改两个 lane worktree。已导出 [vllm-hcu.patch](vllm-hcu.patch)、[adapter-das.patch](adapter-das.patch) 和 [test_tra105.py](test_tra105.py)。三个候选默认关闭。单卡精度、显存、延迟、模型 FULL Graph 和实际 RSIPod 事务待上卡验收。

| 源码 | 本轮核对的提交 |
| --- | --- |
| vllm-hcu lane 和对应主工作树 | `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5` |
| adapter-das lane 和对应主工作树 | `a625e68f65b3170516321d0a6d7059124a37c7a8` |
| 只读 LightOp | `c43e7fc76f18a756079a44505bd21cf950075860` |
| 只读 RSIPod | `bd7ac16d481190080b712659d080427b2d3476f0` |

任务给定的 `dp2 execute_context_0(0)_generation_7(42)` 中，SwiGLU 两项合计 1.781 ms，RoPE 两项合计 0.938 ms，RMSNorm 项为 0.344 ms。3.063 ms 是归档 Trace 的核函数时长合计。启动配置为 `CompilationMode.NONE` 和 `FULL_AND_PIECEWISE`，本交付的 20 个 FULL Decode 桶为 `6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144, 168, 192, 216, 240, 252`。 [基线范围](prompt.md) · [启动脚本](../../../../ifb/d/serve_d.sh#L71) · [归档服务配置](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L230)

## SwiGLU + Clamp + INT8 Quant

- **Masked Decode 接入。** `HcuCTMaskedExperts.apply` 中，满足现有 LightOp provider 准入的 gfx938/64 CU 路径可选 LightOp `fuse_silu_mul_clamp_quant_ep`，覆盖目标 384 experts/topk6 和 draft 128 experts/topk3。输入为连续 BF16 `[E,T,4608]` 和 GPU INT32 `[E]` counts，输出为 INT8 `[E,T,2304]` 与 FP32 `[E,T,1]`。上游 SWA 元数据判定纯 Decode，门槛用路由输入行数 `M`。候选用 `min(T, 1 + M × topk // E)` 作为 activation launch hint，DP8 下 M42 对应目标 6、draft 8，原默认向 16 对齐。两个 GEMM 继续使用自己的原调度 hint，LightOp kernel 按 device counts 跨 grid 步进读取所有有效行。超门槛、缺少纯 Decode 元数据或 provider 未通过准入时，走原 Triton／LightOp 分派。 [运行入口](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L433) · [provider 准入](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/clamped_int8_admission.py#L108) · [原 DP8 hint](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_hints.py#L5) · [归档 DP2 masked 命中](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L797)
- **Grouped 和 shared 采用现有路径。** Contiguous experts 的 Triton 路径按逐行 `indices >= 0` 处理任意 padding 孔洞。LightOp 的 2D clamp API 接受整个矩阵或一个 device 有效前缀计数，无法表达通用的逐行 expert mask。Fixed HT 已经有独立的 aligned prefix／segment 路径。Shared INT8 的 TP1、clamp10、2304→5120 已在 `shared_expert_int8._forward` 调用 2D LightOp，归档日志记录了 eager 和 capture 命中。单卡脚本保留 grouped 全矩阵与 live-row 对照，以及 shared 已融合与原生分步对照。 [Contiguous 分派](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L369) · [Shared 执行](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/shared_expert_int8.py#L72) · [归档 Shared capture](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L834)
- **查到的 LightOp 边界。** 只读树中 `fuse_silu_mul_clamp_quant` 的通用入口分派到 `swiglu_clamp_quant_kernel`。EP 的 `swiglu_compact_rows` 有 gfx936、expert 数、容量及 hint 约束。该树未找到名为 `swiglu_clamp_quant_2d_wave_kernel` 的实现或导出，镜像 wheel 导出待验。OAI masked 接口带 alpha/beta，普通 OAI kernel 在整个乘积后才落 BF16，并给无效行写零和 scale=1。DSV4.1 clamp 路径有 SiLU 和乘积两个 BF16 舍入点，并按有效行写结果，因此未接 OAI 接口。LightOp 可核对 `python/lightop/fuse_silu_mul_quant.py:98,182`、`csrc/kernels/gated_activation/fuse_silu_mul_clamp_quant.cu:205,482,673,749`、`csrc/kernels/gated_activation/swiglu_oai_int8_quant.cu:19,605`。 [两处 BF16 舍入](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/clamped_int8_triton.py#L14)

## RoPE 和 InvRoPE

- **Q RoPE 接回现有 Core fused。** 原 `_split_qkv` 用 `_q_rope_native_512` 生成 BF16 `[M,64,512]`，再调用 `fused_deepseek_v4_kv_rope_insert` 写 584B 的 FP8 DS-MLA KV 记录。对符合 SWA 判定的纯 Decode，候选让 `try_attention_split` 将工作交回调用方已有的 fused Q RoPE/KV insert，覆盖 FP4 target 和已绑定的 DSpark draft。Core op 在 `qualify_qkv_split` 中已经作为 Q 与全部 KV bytes 的原有对照。单卡另验两种 page size、负 slots 和带 pitch 的 cache bytes。 [split 与基线对拍](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/qkv_split.py#L106) · [门控](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/qkv_split.py#L182) · [target 调用方](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer.py#L262)
- **InvRoPE 在 DTK BF16 的原 Core fallback 处接入 HIP。** DP2 归档的 tiled mask/copy+InvRoPE preflight 在随机角度 `M42/H128` 出现 1 个字节的差异，已有融合因此拒绝入场。新分派在已有融合未接管、普通 mask/copy 已写入连续 BF16 `[M,64|128,512]` 时，试用 vllm-hcu 既有 `hcu_vllm_das.deepseek_v4_inv_rope` 原地旋转后 64 列。成功返回 `rows`，让上层识别已旋转。预热按 worker、device、heads 和 Core 函数身份缓存结果，以现有 Core cancellation witness 选择 FMA 模式，再复核归档随机样本、空行、负零、M6/42/252 以及两种 position dtype。依赖或精度检查未通过时返回原有 `0`，由调用方执行 Core 的 `_inverse_rope_gptj_kernel`。原有 fused writeback 有优先权，MXFP8 使用原有 epilogue。 [归档 DP2 refusal](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L742) · [HIP 准入](../_lanes/TRA-105/adapter-das/hcu_adapter/kernels/mla_decode_rope_triton.py#L166) · [DTK 返回协议](../_lanes/TRA-105/adapter-das/hcu_adapter/kernels/mla_sparse_decode_dtk.py#L184) · [已有 HIP provider](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/inverse_rope_hcu.py#L87)
- **LightOp 的两个 RoPE 接口不满足直接替换合同。** `rope_per_token_quant` 要求 complex64 频率表并输出按组 INT8/FP8，Q 和 BF16 InvRoPE 当前消费 BF16。INT8 使用 half-away-from-zero。 `inverse_rope_copy_bf16_64` 需要 complex64 频率、固定 H64、分配新输出，并以独立规则处理 signed zero。DTK 还要求所给 output alias 和 H128 支持。相关源码为 `python/lightop/quant/transforms.py:56` 及 `csrc/kernels/rotary_positional_embedding.cu:285,335`。 [当前 BF16 writeback 约束](../_lanes/TRA-105/adapter-das/hcu_adapter/kernels/mla_decode_rope_triton.py#L249)

## RMSNorm + Dynamic Per-Token INT8 Quant

- **保留 `exact_rms_int8_kernel<640>`。** 它位于 `PairedAttentionRMSNorm.forward → _fused → scope.publish`，用输入 BF16 `[M,5120]`、独立权重 `[5120]` 生成 BF16 normalized、INT8 codes、FP32 scales，保持原输入且让投影以 normalized tensor identity 手递手量化结果。小桶走 640 threads，scale 为 BF16 normalized absmax/127，零行 scale 为 0。 [调用与接力](../_lanes/TRA-105/vllm-hcu/adapter_extension/src/hcu_vllm_das/rms_int8.py#L38) · [640 线程实现](../_lanes/TRA-105/adapter-das/hcu_adapter/kernels/rms_int8_cpp.py#L72) · [消费合同](../_lanes/TRA-105/adapter-das/hcu_adapter/rms_int8_scope.py#L41)
- `mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang` 针对投影后的 packed Q/KV，原地归一化 Q 和 KV、仅量化 Q。它与投影前 5120-wide norm 位于不同阶段。单段 SGLang API 的 `update_input=False, norm_output=y` 能承接非原地输出，但 scale 有 `1e-10` absmax floor，5120 列走 1024-thread 算术，规约顺序与 exact kernel 不同。旧单段 INT8 wrapper 的回写型合同需要 `update_input=True`，要保留原输入就需额外拷贝及数值验证。单卡脚本用单段 SGLang 做隔离 A/B，明确输出零行 scale 和 BF16/INT8/FP32 误差。RMS 本轮无新服务开关。LightOp 源码为 `python/lightop/rmsnorm.py:211,234,286` 及 `csrc/kernels/rmsnorm/rms_norm_dynamic_per_token_quant.cu:838,920,1310,1329,1407`。

## 开关和 RSIPod 入口

| 环境变量 | 生效条件 | 已加载补丁的 worker 策略函数 |
| --- | --- | --- |
| `HCU_DSV41_TRA105_MOE_MAX_M` | 纯 Decode 且 `6 <= M <= max_m`，已有 masked provider 准入 | `hcu_vllm_das.moe.ct_w4a8_runtime.decode_lightop_max_m` |
| `HCU_DSV41_TRA105_QKV_MAX_M` | SWA 纯 Decode 且 `6 <= M <= max_m` | `hcu_vllm_das.qkv_split.decode_native_qkv_max_m` |
| `HCU_DSV41_TRA105_INV_ROPE_MAX_M` | DTK BF16 mask/copy 后 `6 <= M <= max_m`，已有 HIP provider 对拍通过 | `hcu_adapter.kernels.mla_decode_rope_triton.decode_hip_inverse_max_m` |

三个变量缺省、`0` 或非法整数时走原分派，最大生效值为 252。使用 252 可覆盖整张桶位表，实际生产门槛由 A/B 测量决定。所有分派依据 host shape 和 metadata，设备 counts、positions 与 slots 保留在 GPU。InvRoPE 只在 eager/预热准备与比对 provider，冷 capture 继续执行原路径。已有扩展的第一次加载可能触发其原有 JIT 构建，需有可用 wheel 源码、工具链或构建缓存。开启 InvRoPE 后核对各 rank 的候选命中和原分派回退，已有 fused writeback 命中的 rank 无需走 HIP 尾部候选。

RSIPod 用 worker Python body-swap 和 `"rebuild": ["recapture"], "recapture": {"modes": ["FULL"]}`。每个 module spec 使用 `on=["worker"]`，`base_hash` 取当前 live 源码，`source` 为完整修改后模块。已安装补丁时按上表替换相应策略函数体以返回目标门槛。未安装补丁的 Base 可在同一事务使用下表的原函数与新 helper，并把需要启用的策略函数设为期望门槛。这样保留 Q/KV admission 涉及的磁盘源码身份。执行事务前后核对 DP 各 rank 的 FULL 桶 receipt、实际 kernel 命中和精度。旧 graph replay 使用既有录制内容。RSIPod undo 可恢复旧 Python body 和图。 [DP 事务协议](../../../../../rsibox/repos/vllm/livelab/adapter/dp.py#L61) · [V2 FULL 重捕获](../../../../../rsibox/repos/vllm/livelab/adapter/recapture.py#L212)

| 模块 | 离线 RSIPod analyze 解析的原符号 |
| --- | --- |
| `hcu_vllm_das.moe.ct_w4a8_runtime` | `HcuCTMaskedExperts.apply:400` 与新增 helpers |
| `hcu_vllm_das.qkv_split` | `try_attention_split:175` 与新增策略函数 |
| `hcu_adapter.kernels.mla_decode_rope_triton` | 新增三个函数 |
| `hcu_adapter.kernels.mla_sparse_decode_dtk` | `try_decode:99` |

## 单卡验收与离线证据

在 nmz16 的目标镜像内，用能导入应用补丁后两套 Python 包的环境运行。容器需提供同版 vLLM Core、LightOp 和 HIP，脚本只接受可见的一张 gfx938 设备。

```bash
HIP_VISIBLE_DEVICES=0 python3 test_tra105.py --output tra105-nmz16.json
HIP_VISIBLE_DEVICES=0 python3 test_tra105.py --all-buckets --output tra105-nmz16-all-buckets.json
```

- 默认覆盖 M6/12/24/42/96/252，`--all-buckets` 覆盖 20 个桶。Masked 测试用两种 DP8 expert 形状、默认 2048 专家容量、原 DP8 hint 和候选 hint。捕获后原地址更新 counts，其中包含超过 hint 的热专家、空专家和满容量热专家。 `--capacity 1024` 可对照另一种工作区；`--base-hint` 可指定从目标 Trace 核对出的原 activation hint。
- **Masked、Q、InvRoPE** 要求 eager A/B、replay A/B 和各自 eager/replay 的字节一致。Grouped 对照也检查一致性。Shared 的分步和 RMS 的 SGLang 属于 ABI/舍入对照，跨路径误差记录在 JSON，各自仍要求 eager/replay 一致。Q fixture 包含两种 KV page、cache guard bytes 与负 slots，计时包含对称 cache 初始化；InvRoPE 计时包含两臂相同的 mask/copy。
- 脚本交错采样 eager 和图回放，输出 CUDA Event 样本和中位数、`max_abs/max_rel`、以及 PyTorch allocator 的 allocated/reserved 峰值，reserved 达到 3,000,000,000 字节则退出失败。最重 fixture 单份 BF16 gateup 约 0.91 GB，两臂 INT8 output 合计约 0.45 GB。用例串行并释放各自图，实际峰值待 nmz16 确认。全桶模式仅在本算子两种测试布局均字节一致、峰值达标且候选 graph 中位数更低时延长建议前缀，推荐值仍需端到端验证。
- 本地完成了 `python3 -m py_compile`、两处 `git diff --check`、两份主仓 `git apply --check` 和两份 lane reverse apply check。CPU fixture 检查了 20 桶门控、混合 batch、非法/越界门槛及冷 capture 回退。RSIPod 静态分析识别上表符号，三处原函数均返回 ok，四模块均无函数外变更。两处主工作树为 clean。此次全程离线，未连接 GPU 节点或启动服务。
