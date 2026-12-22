# TRA-172 v2 · AgentX Delivery 七项 Review 疑点

2026-12-15，nmz47 离线候选。v2 为相对 Delivery 的累计补丁，已包含 TRA-172 v1。使用原版 vLLM Core 和 Plugin / Adapter 交付方式。三个仓库分别对应 vllm-hcu 5b1ff6f、adapter-das 20a56ac、kernels/deepgemm 6a3950f。下列补丁仅供从 Delivery 基线重建候选时各应用一次。

| 补丁 | 仓库基线 | 文件数 |
|---|---|---:|
| [vllm-hcu.patch](vllm-hcu.patch) | vllm-hcu 0f5b844 | 14 |
| [adapter-das.patch](adapter-das.patch) | adapter-das b066c00 | 4 |
| [deepgemm.patch](deepgemm.patch) | kernels/deepgemm c1d743d | 2 |

三份补丁均通过 git apply --check --whitespace=error。对各基线的文件做隔离试打，20 个文件与对应开发提交逐字节一致。Core 使用 c440c089fe9621c5b03e1618cf86a13e95de8bf1，mooncake_connector.py 的 SHA256 与镜像原版一致。TRA-157 的发送与接收保护由 hcu_vllm_das.mooncake_layer_split.OwnerWorker 继承插件内的 LayerSplitTransferWorker 实现。插件 wheel 同时包含两个模块，运行时直接使用镜像提供的 vLLM。

## Review 对照

| 记录 | 候选的处理 | 证据范围和遗留项 |
|---|---|---|
| TRA-137 F-002 | 根据当前 Layer Split 计划，短分段路径只允许 PCP8。缺少状态或 PCP4 走已有回退。 | 覆盖 fresh、continued、replay 等分支。PCP4 性能待测。 |
| TRA-140 F-003 | 每个 MhcMegaRuntime 每设备按 32768 × 5120 × 2 设 320 MiB 的 eager Y 保留上限。增长时释放较早缓存引用，单个超大请求用后不留。Graph 捕获缓冲独立保存。 | 覆盖跨流、扩容、超大请求及 Graph 引用。上限只覆盖缓存持有量，并发在用张量与分配器峰值需要实卡核验。 |
| TRA-149 F-003 | 72 CU 保留 capacity=256 的实测限制，初始化输出 device、CU、dispatchers、local_experts、每 rank 容量和资格。 | 复现共享 LL 的 DSpark 5 步、active 默认 256、budget=256 时 query_rows=1280 或 1536，两组均不进入 72 CU hint。active=32、budget=256 样例可进入。183 每 rank 的实际容量、命中和收益待实测。 |
| TRA-157 F-002 | Layer Split 插件在 ready 后、构造描述符前限流，等待席位与发送分开。D 端可选等待迟到的确认。 | 见下文。尚需真实 RDMA 在途写、跨进程故障与资源回收验证。 |
| TRA-158 F-003 | 每轮对原先命中过缓存的等待请求最多重查 8 条，优先最老与预计最短的请求。未复核的命中本轮按 0 保守估算，保留到达时间。 | 覆盖命中失效后的重排、预算、年龄与探测上限。初始零命中新增缓存机会、512K CPU 开销和 W5/W11 尾延迟仍需测量。 |
| TRA-160 F-004 | 增加 11 种行数的 gfx938 位级对拍用例，257 至 32768 行，含 4102、4128。覆盖重复与非连续位置、524287 边界、抵消输入、NoPE 和原表。以 256 行重建参考值。 | 实卡用例本轮跳过，不能据此判定数值通过。 |
| TRA-160 F-005 | 快路要求有效 Q 行数和物理行数相等。存在 padding 时走 256 行原生路径。 | 目标 Core vllm/v1/worker/gpu/pcp_manager.py 第 627 行会将该批 padding 位置清零。补充路由测试，合成异常位置仅用于模拟分发，未交给真实原生算子。 |

## Mooncake 的行为变化

- P 端扩展等待槽后，每个 worker 的实际构建及发送并发上限为 2 × num_sender_workers。10 线程和 160 等待槽的模拟中峰值为 20 组。排队期间若请求已过期则按对象身份排除，取消时等同步写完成再解除源页保护。组内可含多条请求。
- D 端 kv_connector_extra_config 的 require_write_ack 默认为 false。仅当设为 true 且已提交的 pull 仍有未确认的目标页时，首次接收超时会在同一 socket 等待迟到响应，额外等待最多 60 秒，期间不会重发。若此时仍失联或传输状态不明，则保留目标页、停止报告完成，在下一次结果轮询抛错，接收进程需要重启。此取舍优先保护数据完整性，可能影响可用性。明确返回失败的远端传输仍依赖 TransferEngine 对同步写结束的保证。
- 已覆盖等待槽配置、160 组突发、过期、重复取消、构建异常、写失败、迟到确认、失联、空页和提交前失败。使用 CPU 模拟网络和执行器，需验证真实网络超时、RDMA 写终止与 D 端恢复行为。

## 验证记录

镜像 10.16.1.152:5000/hcu/base_env/vllm:0.33.0-ubuntu22.04-dtk2610-py3.12-20261203-2241，隔离网络、无设备。导入时模拟 gfx938 设备属性。容器中从 adapter_extension 构建并安装 Plugin wheel，校验包内两个 Mooncake 模块和原版 Core 的文件哈希。主回归 606 项通过，11 项 gfx938 Q RoPE 实卡测试跳过。Adapter vLLM host 另测 6 项通过，合计 612 项通过。启用 Adapter 后用安装的插件复跑 Mooncake 两组测试，97 项通过，已计入主回归。独立模拟验证布局缓存未命中、部分响应和迟到确认，校验原版 Core 收发方法保持原绑定。八个对端的 ZMQ 测试使用 CPU 内存复制，覆盖默认模式及显式开启确认保护两种配置。

主回归文件清单

- tests/vllm033/test_fair.py
- tests/vllm033/test_spf.py
- tests/vllm033/test_wait_slots.py
- tests/vllm033/test_hy4_ll_experts.py
- tests/vllm033/test_clamped_int8_admission.py
- tests/vllm033/test_mooncake_layer_split.py
- tests/vllm033/test_pcp_rope_defaults.py
- tests/vllm033/test_pcp_q_rope.py
- tests/vllm033/test_pcp_short_extend.py
- tests/vllm033/test_swa_cache_layer_split.py
- tests/vllm033/test_dsa_cache_pools.py
- tests/vllm033/test_dsa_cache_layout.py
- tests/vllm033/test_dsa_prefill_pages.py
- ../adapter-das/tests/adapter/test_mhc_mega_contract.py
- ../adapter-das/tests/adapter/test_vllm_pcp_kv_allgather.py
- ../kernels/deepgemm/tests/test_cu_probe.py

Adapter host 单跑 tests/adapter/test_vllm_pcp_kv_allgather.py，设置 HCU_ADAPTER_HOST=vllm。

本轮为 nmz47 本地开发候选。实卡数值、真实 RDMA、正式 SLO 与 HumanEval 尚待验证。原 TRA-172 的 W11 结束窗 TTFT P90 曾由 55.62s 升至 84.24s，不能用于评估本版插件。
