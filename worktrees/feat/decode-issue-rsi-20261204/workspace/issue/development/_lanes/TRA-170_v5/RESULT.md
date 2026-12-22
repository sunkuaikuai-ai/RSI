# TRA-170 v5 · PCP Engram 复用 Core 原生预取

Plugin 在 PCP 哈希聚合后调用父类 prepare_embeddings。Core 负责决定主流或后台流、建立依赖、查表和记录事件。消费前通过原生 _finish_prefetch 等待一次。Plugin 负责 PCP 补齐、跨层共用的流、分层事件、Host 映射存储保活、失败清理和 All-to-All。临时绑定的两个字段在 finally 中清空，重复 prepare 也先处理上一轮。Mooncake 的 owner 描述符、FIFO 和异常处置沿用 v4。

固定 Core c440c089fe 的阈值仅在特定 CUDA 设备启用，gfx938 按源码走后台流。CPU 回放覆盖两种选择，设备流、事件和表数据均由替身提供。此次目标是减少重复维护，实际重叠度和耗时待测。

## 验证

24 项生命周期测试、8 项模拟集成检查通过。另从固定 Git 提交加载 Core 的 Engram 函数体，核对两条预取路径、一次等待和表释放时机。7 个传输描述符场景匹配 Delivery。实际 RDMA、图回放、资源释放时序及精度和吞吐待验。以下命令需要带 NumPy 的 Python 环境。

~~~bash
python3.11 -B tests/replay_tra170.py --core-repo /public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/vllm --delivery-repo /public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/dsv41-agentx-delivery-20261213/vllm-hcu
~~~

## 离线交付

2026-12-16，基于 Delivery vllm-hcu 0f5b844b 和 adapter-das b066c006。采用各仓库独立补丁，manifest.json 和 rsipod_targets.json 记录模块及摘要，实际应用和回退要求重启匹配的 worker。详见 [验证日志](tests.log)。在本目录可执行 `sha256sum -c ready.sha256`。

临时组合覆盖 169 v5、170 v5、173 v5、174 v5、175 v2、176a v3、176b v2。两仓补丁与源码一致，启动脚本语法、Adapter L0、Plugin 边界和 28 项 Adapter CPU 测试通过，部分用例与单项重叠。TRA-175 v2 的独立 GPU 扫参脚本仍依赖旧 Split-K 接口，组合检查只验证了它的启动配置。真实 W11、BS64 和 HumanEval 164 待恢复跑测后验证。
