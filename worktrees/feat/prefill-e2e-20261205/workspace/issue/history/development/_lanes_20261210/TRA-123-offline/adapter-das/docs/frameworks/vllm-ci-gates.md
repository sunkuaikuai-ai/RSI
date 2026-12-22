# vLLM L1.5 上游门禁与 L2 模型验收

入口全部归 Adapter，不修改 Core、Plugin 或上游测试。L1 宿主契约、L1.5 组件数值、L2 真实模型分别留证。

## L1.5

`tests/manifests/vllm_l15_v033.json` 绑定官方 v0.33.0 commit `4ba787ec9959e566d3b587a796dff07673324da5`。首批 20 个精确节点覆盖激活 4、RMSNorm 8、RoPE 4、KV cache 4，包含 FP16/BF16、残差、非连续输入及 FP8 cache。

测试、配置及 conftest 有 SHA256 绑定，执行前后均校验；tracked 上游源码修改会被拒绝。上游只提供原始 tests 和 fixtures，运行时仍加载安装版 DTK Core，不把 upstream/vllm 加入模块路径。每组独立进程，记录版本、路径、架构、精确节点、argv、JSON、JUnit 和原始日志。

组件用例直接构造 `VllmConfig`，不会进入服务/Worker 的初始化入口。门禁在 pytest 配置阶段先调用官方 `vllm.plugins.load_general_plugins()`，确保公开插件生命周期早于上游 fixture；初始化错误直接使该组失败，不关闭 Adapter 的健康检查。

```bash
git clone --depth 1 --branch v0.33.0 https://github.com/vllm-project/vllm.git /tmp/vllm-upstream-v033
python -m pip install --no-deps tblib
HIP_VISIBLE_DEVICES=0 python -m tools.vllm_upstream_gate \
  --up-tree /tmp/vllm-upstream-v033 --collect-only --out results/vllm-l15-collect

# 设备必须已保留给本任务并且空闲。
python -m tools.hcu_ci_preflight --devices 0
HIP_VISIBLE_DEVICES=0 python -m tools.vllm_upstream_gate \
  --up-tree /tmp/vllm-upstream-v033 --out results/vllm-l15
```

空选择、节点漂移、收集错误、超时、缺失报告、skip/xfail/xpass 均不能是 PASS。collect-only 成功只记 `COLLECTED`。首批组是 observe 候选，只有完成相应硬件验证才能改为 blocking；observe 只改变退出码，不改变 artifact 的失败状态，通知仍展示红色结果。当前没有 skip 白名单。

## L2

`tests/manifests/vllm_l2_models.json` 的三个默认模型复用现有本地目录，均为 TP1：

| ID | 相对于 model-root 的目录 |
| --- | --- |
| q25-05b | qwen2.5/Qwen2.5-0.5B-Instruct |
| q3-32b | qwen3/Qwen3-32B |
| q3-30b-a3b | qwen3/Qwen3-30B-A3B |

```bash
python -m tools.hcu_ci_preflight --devices 0
python -m tools.vllm_model_suite q25-05b --devices 0 \
  --model-root /public/opendas/DL_DATA/llm-models --out results/vllm-l2

# 省略模型 ID 时，逐个执行完整默认清单。
python -m tools.vllm_model_suite --devices 0 --out results/vllm-l2-all
```

实际服务 argv 写入每个模型的 `result.json`，等价启动命令为：

```bash
vllm serve /public/opendas/DL_DATA/llm-models/qwen2.5/Qwen2.5-0.5B-Instruct \
  --served-model-name ci-q25-05b-UNIQUE_RUN_ID --host 127.0.0.1 --port 49123 \
  --trust-remote-code --tensor-parallel-size 1 --dtype bfloat16 \
  --gpu-memory-utilization 0.80 --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 4 --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

控制器创建新进程组、唯一模型名和空闲 loopback 端口，确认 `/v1/models` 返回本次身份后先预热，再验证四项：G1 启动存活、G2 非空正常生成、G3 算术精度锚点、G4 至少 2048 个实际 prompt token 的口令召回。四项全通过才是模型 PASS。HTTP 错误、截断、reasoning-only、缺失权重或缺少结果均不能通过。

G3 仅是 smoke 锚点，不代表 HumanEval、GPQA 或完整精度验收。Graph 的请求配置被留档，不把 CPU 控制器测试当作 Graph 实测。只清理本次创建的进程组，不按名称或端口全局 kill；设备必须已分配给本任务。

## CI 与通知

共用作业是 `.github/workflows/vllm-validation.yml`。PR 复用 build 车道的配对 wheel，先核对完整 Git tree（包含 native/sgl_kernel），再核对 Adapter 源码与安装文件逐字节一致；nightly 从相同触发 commit 构建并安装配对 wheel。不能只装纯 Python Adapter 而忽略 native kernel 互锁。

- PR 的 `vllm/ci-vllm/ci-all` 标签选择 L1 与 L1.5；L2 延续 nightly/手动策略，不挂常规 MR。
- Nightly 新增 `vllm-l15` 和 `vllm-l2`；手动 `hosts=vllm` 可只跑 vLLM，`vllm_l2_models=q25-05b` 可先验收小模型。
- L1.5 使用既有单卡 runner，L2 使用既有四卡 runner 池；首批 TP1 配方只用显式设备 0。
- `results/vllm-*/` 上传原始证据，通知按框架和层级展示；observe 的 FAIL 不会被 job success 掩盖。

CPU 回归验证控制器、HTTP 替身和进程生命周期。设备算子、模型准确率及性能的通过证据须来自相应硬件运行。

Qwen3 MoE 的真实 L2 另揭示一处宿主资格差异：旧 Core 的 LL BF16 router 预热仅凭 SM capability 和 CUTLASS 可导入就进入 CUDA-only JIT，而正常 GateLinear 前向已经要求 CUDA 后端。Adapter 在已核对的 v0.33 HCU 接口上修正该 kernel 的 `is_available()`，保留函数对象与已缓存别名；其他预热、通用 capability、共享 vendor cache 及 ROCm/Triton 前向不变。未知或已修复的 Core 接口保留原实现。这不是通过安装 quack 或关闭整个预热来跳过问题。
