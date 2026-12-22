# TRA-173 v5 · Compressor 复用海光 hipBLASLt

沿用 v4 的 Plugin LayerSplit 入口和重放补齐逻辑。Adapter 对 gfx938、连续 BF16、K=5120、N 为 512 或 1024、257 ≤ M ≤ 32768 的常规执行优先调用独立加载的原生扩展。M ≤ 256 继续使用已有 Split-K。缺少可选模块、禁用 BLASLt、编译或图捕获等情况使用 v4 的 Triton 路径。原生调用失败向上抛出。原始绑定按线程持有 handle，候选限制同一进程内使用首个绑定设备。

## 扩展准备和验证

prepare_hipblaslt.py 核对 Delivery 源文件 SHA256，从原厂函数读取 HIP C++ 字符串，通过 PyTorch load_inline 构建独立模块。运行时只导入构建好的模块，避免加载旧版 vllm_hcu 的注册逻辑。需在配套 HIP PyTorch 环境构建，使用与 worker 一致的 Python 和 DTK。以下为目标环境的待执行命令，源文件可从指定提交单独拷入。

~~~bash
python3.12 -B prepare_hipblaslt.py --source /public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/dsv41-agentx-delivery-20261213/vllm-hcu/vllm_hcu/utils/bf16_fp32_gemm.py --build-dir /tmp/tra173-v5-lt
PYTHONPATH="/tmp/tra173-v5-lt:${PYTHONPATH:-}" python3.12 -B verify_gpu_parity.py --json-out /tmp/tra173-v5.json
~~~

worker 导入路径须包含扩展目录，VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT 默认开启。验证器核对实际扩展调用次数、动态库摘要、FP32 数值、显存及 LayerSplit 重放，在 M=4096 对比 v4 Triton 和 torch.mm。

11 项 Adapter、5 项 Plugin CPU 测试通过。原始绑定提取、错误摘要拒绝、模拟构建参数与调用计数检查通过。此处未生成 gfx938 二进制，实际编译、算子命中、性能和模型精度待验。

## 离线交付

2026-12-16，基于 Delivery vllm-hcu 0f5b844b 和 adapter-das b066c006。采用各仓库独立补丁，manifest.json 和 rsipod_targets.json 记录模块及摘要，实际应用和回退要求重启匹配的 worker。详见 [验证日志](tests.log)。在本目录可执行 `sha256sum -c ready.sha256`。

临时组合覆盖 169 v5、170 v5、173 v5、174 v5、175 v2、176a v3、176b v2。两仓补丁与源码一致，启动脚本语法、Adapter L0、Plugin 边界和 28 项 Adapter CPU 测试通过，部分用例与单项重叠。TRA-175 v2 的独立 GPU 扫参脚本仍依赖旧 Split-K 接口，组合检查只验证了它的启动配置。真实 W11、BS64 和 HumanEval 164 待恢复跑测后验证。
