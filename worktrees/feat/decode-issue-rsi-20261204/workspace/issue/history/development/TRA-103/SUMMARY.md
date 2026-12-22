# TRA-103 · DeepSeek-V4.1-Flash Decode

STATUS: READY_FOR_GPU_VERIFY

该状态适用于已接入的 V4.1 Top-K 与 BF16 Mega Gate。Masked W4A8 ASM 的服务接入状态为 **BLOCKED_OR_DROPPED**，保留单卡隔离测试。设备精度、性能、Graph replay 和 RSIPod 事务均待验证。

## 基线与调用链

| 核对对象 | 版本或结果 |
|---|---|
| lane 与主工作树 vllm-hcu | `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5` |
| lane 与主工作树 adapter-das | `a625e68f65b3170516321d0a6d7059124a37c7a8` |
| 只读源码参考 | Core `c440c089fe9621c5b03e1618cf86a13e95de8bf1`，LightOp `c43e7fc76f18a756079a44505bd21cf950075860`，DeepGEMM `1c322c871d146394530588f257d11764dc771c80` |
| dp2 Trace `execute_context_0(0)_generation_7(42)` | CPU annotation **65.612210 ms**。窗口内 GPU kernel 时长求和为 40 × Router **0.934839 ms**，40 × Gate **0.861720 ms**，80 × HIPC Masked W4A8 **12.612071 ms**。Router + Gate 合计 **1.796559 ms**。 |

基线为 TP1、PCP1、DP8/EP8、`deep_gemm`、`deepep_low_latency`、dSpark5。捕获集合有 20 个桶，范围 6 到 252。历史服务日志记录 Graph 策略为 `FULL_AND_PIECEWISE`，本次接入针对 FULL Decode 桶。任务给出的满专家约 20.7 ms 是估计值，窗口内 kernel 时间和用于定位耗时。[serve_d.sh](../../../../ifb/d/serve_d.sh#L70) · [bench_d.sh](../../../../ifb/d/bench_d.sh#L156) · [dp2 Trace](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/torch_profiler/dp2_pp0_tp0_dcp0_ep2_rank0.1796575684797523204.pt.trace.json.gz) · [历史服务日志](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/vllm_server.log#L230)

- **Router + Gate**。vllm-hcu PCP1 decoder 调用 `bind_router`，匹配的 gfx938/BF16 小批次通过 adapter-das 的 `router_stagger_triton.project` 生成 FP32 `[M,384]`，其余形状委派原 GateLinear。Core 调用链是 `DeepseekV4MoE.forward → MoERunner._forward_impl → gate → _apply_quant_method → router.select_experts → FusedTopKBiasRouter._compute_routing → fused_topk_bias → topk_hash_softplus_sqrt`。adapter-das 的 `moe_gate_lightop.bf16_mega_gate` 由 DeepInfer vendor facade 调用，内部是 Torch 投影加 score-only Gate，当前 vLLM runner 不经过此入口。[v41_pcp.py](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/models/v41_pcp.py#L412) · [Router Stagger 绑定](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/router_stagger.py#L32) · [adapter-das 投影](../_lanes/TRA-103/adapter-das/hcu_adapter/kernels/router_stagger_triton.py#L39) · [Core runner](../../../../../../../../vllm/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L869) · [Core Gate](../../../../../../../../vllm/vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py#L426) · [DeepInfer facade](../_lanes/TRA-103/adapter-das/hcu_adapter/kernels/moe_gate_lightop.py#L11)
- **Masked W4A8**。`HcuDSV41CTW4A8Config → HcuCTW4A8MoEMethod.process_weights_after_loading/apply → FusedMoEKernel → HcuCTLLPrepareAndFinalize → HcuCTMaskedExperts.apply`。DeepEP LL 用 INT8 wire，接收端把设备 INT32 `counts[E_local]` 与 activation/scales 交给 masked expert。两次 HIPC GEMM 是 W13 `N=4608,K=5120` 和 W2 `N=5120,K=2304`，中间沿用现有 clamp + quant，DeepEP combine 消费路由权重。[CT quant method](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/ct_w4a8_method.py#L60) · [DeepEP LL prepare](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py#L194) · [Masked experts](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L400)

## 接口与接入判定

| LightOp 入口 | 格式和语义 | 判定 |
|---|---|---|
| `bf16_mega_gate_hcu` | 连续 BF16 `x[M,5120]`、`W[384,5120]` 与 FP32 bias `[384]`，返回 `(int64 IDs, fp32 weights)`，各为 `[M,6]`。默认 `logits_dtype=None` 保留 FP32 累加，BOOL mask 的 true 表示有效行，传入 `~is_padding`。BF16-logits 扩展的 INT64 静态单副本 map 缺少 EPLB 的副本选择和计数。 | 已接入 FP32-logits 模式。 |
| `moe_fused_gate_sqrtsoftplus_v41_hcu` | 连续 FP32 logits `[M,384]`、bias `[384]`，返回 `(fp32 weights, int32 IDs)`。继续使用原 GateLinear/Router Stagger，按 Core 的 bitmap 在设备上写 padding `-1/0`。 | 已接入。 |
| `…_v41_hcu_fused` 和 `…_v41_hcu_deepep` | 同上 logits/bias，额外接受同设备、连续、单元素 INT32 或 INT64 的有效前缀计数。384 专家时输出 INT64 IDs，padding ID 分别是 0 和 -1，padding weights 都是 0。Core 当前提供行级 bitmap，单个前缀计数无法表达一般 bitmap。 | 单卡直接验证。 |
| `m_grouped_w4a8_gemm_nt_masked` | INT8 `A[E,T,K]`、FP32 `A_scale[E,T,1]`、FP32 `B_scale[E,N,1]`、INT32 设备 `masked_m[E]`，原地输出 BF16 `D[E,T,N]`。权重要求连续 INT32 `B[E,K/32,4N]` 的 K32/N64 Marlin 顺序。HIPC 的 INT8 `[E,K/64,N/32,4,32,8]` 有自己的 nibble 与 lane 重排，dtype/shape view 无法转换。 | 服务接入阻塞。 |

两个 Gate 都用 `sqrt(softplus(logits)) + correction_bias` 排名，从无 bias 的分数形成权重，并使用 Core router 上的 `renormalize` 和有效 scale。若 Core 在合并后缩放，传给 router 的 scale 为 1。保留 `select_experts`、capture callback 和 ID 后处理，候选向 LL 输出请求的 int32/int64。hash、VL、共享专家并入 Top-K、EPLB、非 Decode LL 路径和桶外输入走原路径。Core 使用快速 `logf(1+expf(x))`，LightOp 使用 `log1pf`。活跃行 NaN 的排序策略不同，Mega 和 stagger 的 FP32 累加顺序也不同。真实 checkpoint 上的 expert ID 与权重仍需验收。[Mega Gate API](../../../../../../prefill-e2e-20261205/lightop/python/lightop/moe/mega_gate.py#L6) · [V4.1 Gate API](../../../../../../prefill-e2e-20261205/lightop/python/lightop/moe_fused_gate.py#L72) · [V4.1 native](../../../../../../prefill-e2e-20261205/lightop/csrc/kernels/moe_gate/moe_fused_gate_sqrtsoftplus.cu#L113) · [Core native Gate](../../../../../../../../vllm/csrc/moe/topk_softplus_sqrt_kernels.cu#L495)

### Masked W4A8 服务阻塞

两种 GEMM 都消费本地 expert 的 INT8 activation、token/channel scales 和 device counts。算子签名不含 expert bias、router scale 或 EPLB map。Top-6 权重留在 DeepEP combine，路由和 expert placement 在分发前完成。[CT expert 调用](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py#L400) · [DeepEP LL dispatch](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py#L218)

- CT loader 原地改写 checkpoint 字节并绑定 HIPC N32 view，channel scale 存于带 guard 的 FP32 `[E,N,1]` 并除以 16。LightOp ASM 参考用例把 nibble 左对齐到 INT8 高四位，单卡脚本使用相同的 scale 域并对照独立 signed INT4 参考。EP8 下额外常驻 40 层的 ASM pack 约需 **31.64 GiB/rank**。原地覆盖现有 HIPC storage 会改变仍可 replay 的图所读取的权重。两种方式均无法作为当前加载实例的一键热切换。[CT pack/scale](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/ct_w4a8_weights.py#L23) · [LightOp pack 参考](../../../../../../prefill-e2e-20261205/lightop/test/deepgemm/w4a8_moe_groupgemm_marlin_quant.py#L68) · [LightOp scale 参考](../../../../../../prefill-e2e-20261205/lightop/test/deepgemm/w4a8_moe_groupgemm_mask_marlin_correctness.py#L22)
- ASM 只有 `MODE=1000` 和 `BLOCKM=256`，并用 `min(T, expected_m * 1.3)` 决定 M 网格。源码无法证明沿用 DeepGEMM 的平均负载 hint 时仍覆盖热点专家。本机静态复现了同一 `std::min(int,double)` 表达式的标准 C++ 编译错误，预装 wheel 的实际实现待实测。首次 HIP 模块加载要在 capture 前发生。该版本 `HIP_CALL` 出错时会 `exit(0)`，测试必须同时看到最后的通过标记。单卡脚本用容量或 `min(T,8*M)` 作为上界并在 replay 间原址更新 device counts。[GEMM Python](../../../../../../prefill-e2e-20261205/lightop/python/lightop/gemmopt.py#L641) · [ASM 网格](../../../../../../prefill-e2e-20261205/lightop/csrc/asm/asm_m_grouped_marlin_w4a8_gemm_nt_masked.cu#L65) · [ASM loader 与错误处理](../../../../../../prefill-e2e-20261205/lightop/csrc/include/aiter_hip_common.h#L7)

## 开关、Graph 和 RSIPod

| `HCU_DSV41_DECODE_LIGHTOP_GATE` | 行为 |
|---|---|
| 未设置或 `0` | 默认保留原路径。 |
| `1` 或 `v41` | 原投影加 LightOp V4.1 Top-K。 |
| `mega` | 合格层使用 LightOp BF16 投影加 Top-K。 |
| `armed` | 运行原路径，同时预装 Python 实例绑定和可用的 LightOp 入口，供 RSIPod 切换。 |

候选要求 `VLLM_HCU_USE_CUSTOM_OPS=1`、gfx936/gfx938、CT W4A8、LL、TP/PCP/DCP=1、无 DBO 和 `CompilationMode.NONE`。Masked W4A8 无服务开关。候选的热路径依据固定桶、类型与配置分支，padding 走设备 tensor。FULL replay 更新同地址上的 mask，输出与内部 scratch 由 PyTorch 图池管理。补丁没有引入 `.item()`、D2H 或 CPU 等待设备操作。Mega 要求在同一 capture stream 预热，冷 capture 流委派原路径。共享 native counters 的图按单 worker 顺序 replay。[LightOp counters](../../../../../../prefill-e2e-20261205/lightop/csrc/kernels/moe_gate/bf16_mega_gate_hcu.cu#L321) · [Core V2 capture](../../../../../../../../vllm/vllm/v1/worker/gpu/cudagraph_utils.py#L416)

RSIPod 在已安装补丁并以 `armed` 启动的 worker 上替换 `hcu_vllm_das.moe.decode_lightop_gate._live_mode` 的函数体，使其返回 `"v41"` 或 `"mega"`。计划使用对应 live source 的 `base_hash`、`targets: [["_live_mode", 35]]`、`on: ["worker"]` 和 `rebuild: ["recapture"]`，通过单前端 DP 控制器同步重建各 rank 的相关图。回退用事务 undo 恢复原函数和旧图。已捕获图的 replay 不执行 Python，只改环境变量或函数体不会替换旧图。尚未装载补丁的基线实例需要先完成补丁部署。本回合核对了通用 DP worker recapture 源码，尚未发起事务。[RSIPod DP 计划](../../../../../rsibox/repos/vllm/livelab/adapter/dp.py#L61) · [全 DP rank recapture](../../../../../rsibox/repos/vllm/livelab/adapter/dp.py#L141)

## 文件与验证

| 文件 | 内容 |
|---|---|
| [v41_pcp.py](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/models/v41_pcp.py#L414) | 在现有 PCP1 decoder seam 接入路由候选。 |
| [decode_lightop_gate.py](../_lanes/TRA-103/vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/decode_lightop_gate.py#L35) | 第 35 行是 RSIPod 切换点，第 118 行交接 Mega 投影，第 179 行处理部署与 ABI 准入。 |
| [vllm-hcu.patch](vllm-hcu.patch) | 已在主 vllm-hcu 上通过 `git apply --check`，在 lane 通过 `git apply --reverse --check`。adapter-das 保持只读。 |
| [test_tra103.py](test_tra103.py) | 单卡校验 20 个路由桶、native/LightOp 命中和精度、padding holes、ties、非归一化、冷流、函数体切换与 Graph replay。W13/W2 对拍 HIPC、LightOp ASM 和抽样 INT4 参考，覆盖 skew、零负载和 255/256/257 边界，同时报告 eager/graph 微基准。 |

本机通过 `python3 -m py_compile` 和 `git diff --check`。两棵主工作树保持干净。单卡脚本、实际 DP8 capture/replay、RSIPod 和模型端到端均待后续验证。

在已安装补丁并加载预装 HCU wheel 的 nmz10 容器里指定一张验收卡。每次通过会打印 `TRA-103 component checks passed`。

```bash
HIP_VISIBLE_DEVICES=0 python3 -u test_tra103.py --part router
HIP_VISIBLE_DEVICES=0 python3 -u test_tra103.py --part gemm
```
