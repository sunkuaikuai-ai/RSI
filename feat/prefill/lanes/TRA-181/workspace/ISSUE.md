# [Feature][Prefill] 支持 BW1000 在 HCU Adapter 中按条件启用 DeepGEMM Mega mHC

## 1. 需求背景｜Motivation

BW1000（gfx936）上，DeepSeek V4.1 Flash 的 P 端默认进入普通 mHC。需要明确 DeepGEMM 接口、适配层选择和服务实际执行各自的支持范围，并为满足条件的 Prefill 输入提供可验证、可关闭的 Mega mHC 路径。`--moe-backend` 控制 MoE 专家计算，mHC 由单独的适配逻辑选择。

## 2. 当前表现与证据｜Current Behavior

- 当前 `hcu_adapter/bridges/vllm_mhc.py` 的 `_default_mega_provider()` 仅为 gfx938 探测 Mega。显式指定 `HCU_VLLM_MHC_MEGA=1` 时，`install()` 仍检查 AITER 模式和 gfx938，条件不符会报 `mHC mega seam requires aiter mode on gfx938`。这是代码检查结果。
- 下方命令在该容器中实测输出 `MhcMegaProvider False`。Python 签名和原生符号检查通过，适配层在 AITER 模式下默认未选择 Mega。
- 此前在该节点单卡直接调用实装的 `deepgemm.mega_mhc_prepare_fn` 与 `deepgemm.mega_mhc(..., fn_packed=...)`，使用 shifted 输入、hc_mult=4、hidden=5120、BF16 输出。对照独立 Torch 参考，65 行与 4096 行的最大 `calc_diff` 分别为 `7.823e-11`、`4.259e-10`。两组均通过，未覆盖 vLLM 的层间调用及整机精度。

可在容器内独立检查接口与默认选择，命令不加载模型。

```bash
HCU_VLLM_MHC_IMPL=aiter python3 -B - <<'PY'
from hcu_adapter.bridges.vllm_mhc import selected_mega
from hcu_adapter.kernels.mhc_mega import load_provider
print(type(load_provider()).__name__, selected_mega())
PY
```

## 3. 基线与环境｜Baseline & Environment

- 2026-12-18，`m09r2n17`，8 × BW1000 64 GiB（gfx936，80 CU），容器 `vllm_033_1218_skk`。hycu 6.4.2-V2.1.0，DTK 26.10。
- 权重为 `/data/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`，静态 EPLB 使用 `/public/home/sunkk/P_static64.vllm.json`。
- P 端 TP1 / DP1 / PCP8 / EP8，R64，eager，DSpark 5，`max_num_seqs=256`，`max_num_batched_tokens=32768`，`gpu_memory_utilization=0.90`。
- 容器实装 `vllm 0.33.0+dtk2610.torch2130.2612071457.g3e7a4f`，`hcu-vllm-das-plugin 0.33.0+hcu.2612162043.gf67691`，`hcu-adapter 0.0.1+dtk2610.torch2130.2612162036.g1acfc2`。
- `deepgemm 2.1.0+dtk2610.torch2130.2612161609.gef0832`。服务以 `deep_gemm` 为主模型 MoE 后端。模型配置中 hc_mult=4、hidden_size=5120、hc_sinkhorn_iters=20。
- 单卡接口对拍与八卡接入验证分开记录。32K 预跑受 WQ_B OOM 阻塞时，可先用已确认能跑通的较小负载验证调用路径，注明覆盖范围。

## 4. 目标与约束｜Goal & Constraints

先为具备兼容接口的 gfx936 提供显式启用能力。统一自动探测与显式开关的架构判断，保留输入、ABI、模式及关闭开关检查。仅对满足 `MhcMegaRuntime.supported` 的调用启用 Mega，首层缺少前序混合结果时保留普通路径。默认是否开启依据八卡正确性、显存和性能数据决定。

## 5. 验收标准｜Acceptance Criteria

- 使用场景：在 gfx936 上以 AITER 模式验证默认、显式启用和显式关闭三种配置，覆盖 1、64、65、4096 行，首层、连续层、带与不带 Norm。
- 功能验收：兼容输入显式启用后，八卡 Trace 或计数器能证明实际执行 `hcu_adapter_mhc_mega_seam` 和 DeepGEMM 内核。关闭后命中数为 0。小行数按是否满足边界路径条件核对。
- [ ] 对照 `mega_mhc_reference.py` 及 `delayed_seam_reference`，复测模型的 20 次 Sinkhorn 配置。BF16 路径各逻辑输出 `calc_diff < 5e-5`，无非有限值。验证普通回退和 gfx938 现有行为。
- [ ] 覆盖接口缺失、ABI 不匹配及不支持的输入。自动模式安全回退，显式请求无法满足时给出可定位的诊断。
- [ ] 复测变长输入下 `_y_scratch` 的存活量和峰值，核对 TRA-140 的复用方案。同负载记录开关前后单步耗时及显存，提交候选版本、对拍结果、八卡证据和回退说明。

## 6. 参考资料｜References

- 来源为 BW1000 P 端部署排查对话，提出者问「是deepgemm的问题吗？这个接口可能没有支持这个架构？」。
- 基线服务日志 `/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/run/p/prefill_20261218_180014_syQwkZ.log` 第 476–481 行仅证明普通 mHC 路径。单卡数值来自本次排查记录，未留独立原始日志。
- `/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/opt-aiopt1086-1202/worktrees_rsi/base/adapter-das/hcu_adapter/bridges/vllm_mhc.py` 第 104–109、128–138、482–539、624–625 行与容器文件一致。运行时另查容器 `hcu_adapter/kernels/mhc_mega.py:53,140,157`。
- 复用 `worktrees_rsi/base/kernels/deepgemm/op_test/mega_mhc_reference.py`、`test_mega_mhc.py` 和 `adapter-das/tests/adapter/test_vllm_mhc_bridge.py`。共享实现见 `kernels/deepgemm/csrc/arch/gfx936_gfx938_shared/mega_mhc.cuh`。
- TRA-89 提供 nmz10 的性能基线。TRA-140 在 12 月 13 日 04:41、04:51 记录了按形状缓存的风险和 eager 复用候选。本单补充 gfx936 接入及回归证据。
- `type=Feature · stage=prefill · module=mHC · problem_key=prefill.mhc.gfx936_mega_dispatch`
