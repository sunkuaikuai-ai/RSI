# Adapter 内补齐 vLLM L1.5 / L2

本次在 HYGON-AI/adapter-das 单独提一个 MR。目标是让 vLLM 与 SGLang 都有上游单测与真实模型两层验证；不修改 vLLM Core 或 Plugin 产品代码。

## 实现方式

采用 Adapter 自有 vLLM manifest 和执行入口，复用现有工作流、HCU runner、日志产物和通知机制。现有 SGLang 工具硬编码了 `test/registered`、版本文件及服务协议，因此不直接套用；也不在此次改动中重构全部 SGLang 工具。

## L1.5 上游门禁

- 对齐当前 v0.33.0，记录上游 tag 对应 commit、被选测试文件指纹和精确 nodeid。
- 首批选择不依赖模型权重的激活、归一化、RoPE、KV cache 等上游用例；量化与 MoE 只纳入本轮完成真实验证的代表项。
- 执行原始上游测试，Adapter 负责环境和结果采集；不修改上游测试去制造通过。
- 测试树提供 tests 和 fixtures，运行时加载 CI 安装的 DTK vLLM；记录版本、路径和来源，禁止静默测到上游源码版 vLLM。
- 每个文件独立解释器，保留 pytest 原始日志、JUnit 和逐用例 JSON。收集错误、未执行、超时、空选择、非预期 skip 及失败均不能报 PASS；平台排除项需在 manifest 说明原因。
- 接入 vLLM PR 标签和 nightly。只有已验证的集合进入 blocking，候选集合单列 observe，不计入通过数。

## L2 端到端模型

- 使用 `vllm serve`，通过 OpenAI HTTP 接口验证；首批复用现有 SGLang L2 的本地模型目录及三个默认模型：Qwen2.5-0.5B-Instruct、Qwen3-32B、Qwen3-30B-A3B。
- 保留 G1 启动、G2 生成、G3 精度锚点、G4 长上下文四项结果。锚点只代表 smoke 正确性，不声称替代 HumanEval 或 GPQA。
- 记录实际启动 argv、GPU 数量、模型路径、Graph 配置、逐项结果和服务日志。模型和服务缺失、HTTP 错误、空输出或截断导致未完成判定均失败。
- 由 runner 显式分配设备；只清理本次启动的进程组，禁用按进程名全局清理。
- L2 先接 nightly 和手动触发，延续现有 SGLang L2 不挂常规 MR 的策略。Qwen4、GLM 等大模型后续作为显式配方扩展，不自动占用业务机器。

## 验证与交付

- 为 manifest 校验、选择漂移、结果聚合、异常/skip 判定和 HTTP 服务生命周期补充 CPU 回归测试，并同步 CPU 清单。
- 运行 L0、脚本语法与工作流契约测试；有可用 CI 资源时执行上游代表集合及真实小模型 smoke。
- 文档写明手动命令、资源需求和通过语义。远程 MR 中区分已执行证据与待硬件验证项，不将 observe 或占位步骤列为通过。
- 本次先提供一份可 review 的独立 MR，不自动合并。
