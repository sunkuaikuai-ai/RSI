# [Bug][Prefill] 修复 BW1000 上 W4A8 MegaMoE 初始化短序列缓冲区时的 OOM

## 1. 需求背景｜Motivation

将 DeepSeek V4.1 Flash 双节点 P/D 配置迁到 BW1000 时，P 端读完 48 个权重分片，在初始化 MegaMoE 工作区时退出。切换主模型到 `deep_gemm` 后能加载权重，这一对照绕过了原分配路径，MegaMoE 仍需在原配置下修复和验收。

## 2. 当前表现与证据｜Current Behavior

- 17:42:36，PCP7 在 `_process_weights → _layer_buffer → W4A8HangFix.alternate → allocate_hip_local_buffer` 报 `hipMalloc(...) failed: out of memory`。此时还没进入 `profile_run` 和 KV Cache 分配。
- 主缓冲区容量为 4608，单份 IPC 和 Local 分别为 359.17、6001.15 MiB。按两份计算约 12.42 GiB/卡，未计短序列缓冲区。这是按日志字节数计算的容量，整卡峰值需实测。
- 短序列容量为 256，单份 IPC 和 Local 分别为 20.32、629.92 MiB。失败点是备用缓冲区的 Local 分配。`W4A8_HANG_FIX=1` 要求双缓冲，直接关掉会改变防挂起策略。
- 已装版本的 `uses_bounded_workspace` 还依赖 `_supported_device`。后者要求 gfx938 且 64 CU，当前 gfx936 未进入该分支。需要验证适合 64 GiB 的容量上限和分块方式。

在空闲的八卡容器内复现。当前脚本末尾透传参数，启动日志中主模型的 `moe_backend` 应为 `deep_gemm_mega_moe`，DSpark 仍为 `deep_gemm`。

```bash
bash /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/services/p/serve_p.sh --moe-backend deep_gemm_mega_moe
```

## 3. 基线与环境｜Baseline & Environment

- 2026-12-18，`m09r2n17`，8 × BW1000 64 GiB（gfx936，80 CU），容器 `vllm_033_1218_skk`。hycu 6.4.2-V2.1.0，DTK 26.10。
- 权重为 `/data/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`，静态 EPLB 使用 `/public/home/sunkk/P_static64.vllm.json`。
- P 端 TP1 / DP1 / PCP8 / EP8，R64，eager，DSpark 5，`max_num_seqs=256`，`max_num_batched_tokens=32768`，`gpu_memory_utilization=0.90`。
- 容器实装 `vllm 0.33.0+dtk2610.torch2130.2612071457.g3e7a4f`，`hcu-vllm-das-plugin 0.33.0+hcu.2612162043.gf67691`，`hcu-adapter 0.0.1+dtk2610.torch2130.2612162036.g1acfc2`。
- `deepgemm 2.1.0+dtk2610.torch2130.2612161609.gef0832`。448 个物理专家，top-k 6，hidden 5120，intermediate 2304。

## 4. 目标与约束｜Goal & Constraints

保留 32K 调度上限、静态专家布局及防挂起机制，降低权重后处理峰值。先按 rank 测主、短两组缓冲区的实际分配和释放，再评估缩小容量、分块或复用。分块后各 rank 的集合通信顺序、空 rank 参与规则和专家路由应保持一致。换后端或缩小批次只作对照。

## 5. 验收标准｜Acceptance Criteria

- 复现步骤：按第 2 节冷启动，核对主模型后端、4608 和 256 两档分配，以及失败栈。候选只替换相关实现。
- 期望结果：8 个 rank 全部完成权重后处理，进入 `profile_run`，无该处 OOM、挂起或静默切换后端。
- 回归用例：覆盖 255、256、257 行、主缓冲区上限及跨分块输入，增加各 rank 负载不均和空 rank 用例。
- [ ] 提交同配置修复前后的分配清单、驱动空闲显存和峰值，列出冷启动成功次数与总次数。
- [ ] 对拍分块和未分块结果，核对专家路由及输出，附采用的数值容差和逐项结果。单列后续服务是否就绪及下一处失败点。

## 6. 参考资料｜References

- 来源为 BW1000 P 端部署排查对话，提出者问「上次mega_moe的显存报错是解决了吗」。
- 原始记录见 `/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/services/p/prefill.log` 第 27、373–374、377–410、441–462 行。
- 容器 `site-packages` 下查 `hcu_vllm_das/moe/dsv41_w4a8_megamoe.py:246–265,354–355`、`hcu_adapter/kernels/fp4_staging_triton.py:80–83` 和 `deepgemm/mega/_w4a8_hang_fix.py:58`。
- TRA-123 有 nmz10 八卡启用记录，TRA-129 聚焦核内优化。本单新增 BW1000 在加载阶段的容量约束。复用 `worktrees_rsi/base/vllm-hcu/tests/vllm033/test_dsv41_w4a8_megamoe_cpu.py`。
- `type=Bug · stage=prefill · module=MegaMoE · problem_key=prefill.megamoe.gfx936_short_buffer_oom`
