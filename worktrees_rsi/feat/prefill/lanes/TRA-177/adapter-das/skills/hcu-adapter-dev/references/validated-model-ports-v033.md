# vLLM 0.33 模型迁移案例：先复用，再补最小差量

这些案例用于决定迁移位置和验证方法，不是当前任意安装组合的验收凭据。
先固定旧分支、目标 Core、Adapter、Plugin、DTK/native build 和 checkpoint 的实际身份，
再按子功能核对官方实现；模型类、接口名或后端参数相同不表示语义、布局和执行内核相同。
历史运行使用 HCU Core 6d95a597，而非原始官方 4ba787ec；不得把两者混称官方已覆盖。

## 案例与证据边界

| 模型 | 可复用的决策 | 历史观察及限制 |
| --- | --- | --- |
| MiniMax-M3 | Core 模型/Attention 数学/缓存管理；Adapter 接口与启动参数桥；Plugin 分页 FlashAttention 兼容 | Triton MoE 路径服务通过，HumanEval 163/164；不证明 AITER MoE、性能、多模态或 MTP |
| MiniMax-M2.5 Channel INT8 | 目标 HCU Core 的公开 INT8 接口与已有 HcuAiterInt8Experts | 服务通过，HumanEval 156/164；PR583 无新增生产实现，身份未完整绑定，不是可复现验收 |
| GLM-5.3 Channel FP8 | Core 模型、CT 加载、TP、top-k/metadata；目标及 MTP 的局部 HCU provider | 服务/Graph 及 HumanEval 155/164 属于历史组合；后续分派/reload 修复未重新完成整模型验收 |

上述分数不证明 028 等价、性能收益、长上下文、工具调用正确性或正常退出。
M2.5/GLM 历史日志仍有 worker grace timeout/SIGTERM 与 nanobind 诊断。
后补的清单不能倒推绑定历史运行；重新验证须保留新的来源、权重/native 身份、
完整启动命令、原始日志与逐题评分，分别记录起服务、数值、变输入 Graph、HumanEval 和生命周期。

## Adapter：接口与执行条件兼容

### MiniMax-M3

来源：[Adapter PR289](https://github.com/HYGON-AI/adapter-das/pull/289)；
配套 [Plugin PR591](https://github.com/HYGON-AI/vllm-plugin-das/pull/591)。

1. 先核对实际 vendor ABI。仅当 AITER 根模块缺少 reshape_and_cache 时，
   延迟转发到真实 aiter.ops.cache.reshape_and_cache，保留已有 vendor 导出；
   不改 vendor 源码，也不以同名 stub 冒充能力。
2. 在已核对的 Core 稀疏 decode kernel 启动处设置 num_stages=1，保留计算主体、
   函数对象/已有别名及其他模型路径。单阶段参数针对本案例，不作为全部 Triton kernel 默认。
3. 准入绑定已验证版本、架构和源码契约；漂移应拒绝并给出原因。AST 指纹使用规范化、
   排序 JSON；兼容跨 Python 的空 type_params 字段时，保留非空泛型及其他语义字段。
   保留快关、注册表及编译缓存中的 provider 身份。
4. 与 Plugin 的 BF16 128-token KV 页支持成对验证。不能用 cache writer 导入成功
   代替分页 Attention 的数值、Graph 和模型检查。

### GLM-5.3 Channel FP8

来源：[Adapter PR275](https://github.com/HYGON-AI/adapter-das/pull/275)；
配套 [Plugin PR581](https://github.com/HYGON-AI/vllm-plugin-das/pull/581)。

沿真实消费者追踪 DSA indexer：CustomOp 注册不能覆盖直接 free-function 调用。
在最窄消费者命名空间接入 HCU provider，保留 Core body、top-k、metadata 和 capture 装饰器；
原生 prefill 有边界，paged decode/MTP 复用官方 Triton。不要全局替换 DeepGEMM alias，
也不要伪造平台能力或厂商包名。分别检查消费者已有别名、prefill、decode、ragged MTP
和多进程安装；重复的接入日志按进程去重，不删除错误诊断。

MiniMax-M2.5 INT8 的 [Plugin PR583](https://github.com/HYGON-AI/vllm-plugin-das/pull/583)
复用了已有实现，没有对应 Adapter 生产代码差量；不要为凑齐双仓 PR 新增桥接。

## 复用这些方法时的测试接线

新增 installer 时，同步维护共享 CPU runtime-owner 隔离桩及安装次序断言；
否则 CPU 启动契约可能误执行真实版本/native 检查。隔离宿主入口，保留被测生产调用链。
新增测试在 tests/manifests/cpu_contracts.json 中按真实依赖登记；
需要 vLLM/native 的测试不能仅因使用 CPU 就列为无依赖 CPU 契约。
catalog 变化时，在本 checkout 的正确导入环境运行 tools/gen_tier_matrix.py，
检查 docs/tier-matrix.md；不能让旧安装包生成另一套矩阵。
文档变更本身不需要改 catalog 或重新宣称 GPU 测试通过。

原始启动命令和历史证据见：
[MiniMax-M3](../../../docs/validation/minimax-m3-v033/README.md)、
[GLM-5.3](../../../docs/validation/glm53-channel-fp8-service.md)。
复测时按目标源码重新确认默认布局与环境变量；历史命令中的显式变量不应直接升为全局要求。
