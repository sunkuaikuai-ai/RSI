# [Bug][Prefill] 修复 gfx936 上 TileLang mHC 生成不兼容 BF16 转换指令导致的编译失败

## 1. 需求背景｜Motivation

BW1000 的 P 端改用 `deep_gemm` 后，8 卡均完成模型加载。首次预跑执行普通 AITER mHC 时，TileLang 生成的内核无法为 gfx936 编译，服务在接收请求前退出。即使后续引入 Mega mHC，普通路径仍需处理首层及部分边界输入。

## 2. 当前表现与证据｜Current Behavior

- 18:04:32 起，各 rank 记录模型加载占用 50.33 GiB。随后 PCP0 从 `mhc_aiter.py::_staged_pre` 进入 `pre_big_fuse_tilelang`，调用 `aicc --offload-arch=gfx936` 失败。
- 编译器原文为 `error: '__builtin_hcu_cvt_pk_bf16_f32' needs target feature gfx938-insts|gfx92a-insts`。
- 容器内最小编译对照中，packed builtin 在 gfx936 失败，逐元素 `__float2bfloat16` 可以编译。TileLang 生成 2、4、8 路 FP32 → BF16 向量转换时直接输出该 builtin。逐元素方案的舍入和排列仍需对拍。

在容器中显式选用原有默认路径，保留其余参数，并检查是否发生新编译。

```bash
VLLM_HCU_USE_AITER_TILELANG_MHC=1 bash /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/services/p/serve_p.sh
```

将开关设为 `0` 可对照旧版 AITER 路径。18:23 这轮日志已进入 WQ_B，日志仅记录了该环境变量名，未记录其值。绕过编译不能证明旧实现数值正确。

## 3. 基线与环境｜Baseline & Environment

- 2026-12-18，`m09r2n17`，8 × BW1000 64 GiB（gfx936，80 CU），容器 `vllm_033_1218_skk`。hycu 6.4.2-V2.1.0，DTK 26.10。
- 权重为 `/data/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`，静态 EPLB 使用 `/public/home/sunkk/P_static64.vllm.json`。
- P 端 TP1 / DP1 / PCP8 / EP8，R64，eager，DSpark 5，`max_num_seqs=256`，`max_num_batched_tokens=32768`，`gpu_memory_utilization=0.90`。
- 容器实装 `vllm 0.33.0+dtk2610.torch2130.2612071457.g3e7a4f`，`hcu-vllm-das-plugin 0.33.0+hcu.2612162043.gf67691`，`hcu-adapter 0.0.1+dtk2610.torch2130.2612162036.g1acfc2`。
- `aiter 0.1.9+dtk2610.torch2130.2612162045.ge0c891`，`tilelang 0.1.15+dtk2610.torch2130.2612091130.g75c22f`，aicc / Clang 22.0.0。主模型后端为 `deep_gemm`，mHC 的 hc_mult=4，hidden=5120。

## 4. 目标与约束｜Goal & Constraints

让 TileLang 按实际编译目标选择可用的 BF16 转换，保留支持 packed 指令架构上的现有行为。优先核查 HCU 代码生成分支，保证逐元素最近偶数舍入及分量顺序。使用真实 gfx936 编译目标，保留默认 mHC 路径。独立记录后续 WQ_B 显存问题。

## 5. 验收标准｜Acceptance Criteria

- 复现步骤：以相同 AITER 用例和编译目标，对基线及候选分别使用空的独立 JIT 缓存，保存生成源码、编译命令与诊断。
- 期望结果：gfx936 冷编译通过，`pre_big_fuse_tilelang` 实际执行，并通过本次启动的 mHC 失败点。
- 回归用例：覆盖 2、4、8 路转换和 mHC 的 64、65、4096 行，另在 gfx938 编译同一用例。
- [ ] 对有限输入逐分量核对 BF16 位模式，覆盖正负值、正负零和舍入中点。mHC 各输出与参考实现对拍，附容差与实测误差。
- [ ] 提交补丁或候选包标识、两种架构的编译结果、数值结果和 8 卡预跑日志。区分冷编译通过、算子正确、服务就绪三项结论。

## 6. 参考资料｜References

- 来源为 BW1000 P 端部署排查对话，提出者问「这个编译报错应该如何解决呢，给我思路」。
- `/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/run/p/prefill_20261218_180014_syQwkZ.log` 第 435–443、476–481、549–552、578–588 行。后续对照见同目录 `prefill_20261218_182328_DKBzlw.log` 第 28、576–579 行。
- 容器 `site-packages` 下查 `hcu_adapter/infra/hcu_env.py:245–246`、`hcu_adapter/kernels/mhc_aiter.py:210,333`、`aiter/ops/tilelang/mhc/pre_big_fuse_kernel.py:225`、`tilelang/src/hcu/codegen/codegen_hcu.cc:2874–2895`。
- TRA-89 记录 nmz10 的 mHC 算子耗时。本单验收 gfx936 的 AITER / TileLang 编译和数值兼容性，Mega mHC 接入另列。
- `type=Bug · stage=prefill · module=TileLang · problem_key=prefill.mhc.gfx936_bf16_codegen`
