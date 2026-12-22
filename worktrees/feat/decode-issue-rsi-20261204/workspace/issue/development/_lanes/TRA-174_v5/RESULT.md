# TRA-174 v5 · WO-A 复用 HIP 分组 GEMM

Plugin 的 WO-B 消费者检查与冷前缀、缓存前缀调度沿用 v4。Adapter 使用 dsv41_int8_cpp 已有的注册和 ABI 检查，按 token-major 布局一次调用 dsv41_int8_gemm_out，参数为 groups=8、tile_n=0、group_major=False、algo_rank=0。输入为 [M,8,4096]，INT32 累加为 [M,8,1024]，复用 _grouped_int8_splitk_s2_quant 的单份累加分支输出 [M,8192] INT8 和 [M,1] FP32。

原厂整套量化用 roundf，原路径用 nearbyint，两者在半整数上有差异。为保持输入舍入语义，v5 复用原 _fast_in_quant_int8。M=4096 时 INT32 中间张量约 128 MiB，需核对峰值。一次 Python 算子调用对应的 GPU kernel 数量及性能由实测决定。

## 验证

9 项 Adapter、9 项组合路由及验证工具 CPU 回归通过。模拟检查覆盖一次分组调用、半整数边界参考、缓存命中、回退、异常传播与重复调用拒绝。真实 HIP 扩展、WO-B 逐字节结果和性能待验。

要求配套 sgl-kernel 的 dsv41_int8_ops 扩展。HCU_DSV41_WOA_SGLANG_INT8=1 会优先走原有整套投影，验证 v5 使用默认 0。HCU_DSV41_WOA_PREFILL_MIN_ROWS 默认 2048，设 0 关闭融合 Prefill。默认在 2048 至 32768 行的合格 eager 输入上尝试新路径。图捕获、编译及扩展缺失时保留 v4 回退。已进入 HIP 调用后异常直接上抛。

~~~bash
HCU_DSV41_WOA_SGLANG_INT8=0 HCU_DSV41_WOA_PREFILL_MIN_ROWS=2048 python3.12 -B verify_gpu_parity.py --json-out /tmp/tra174-v5.json
~~~

验证器记录动态库摘要，核对 4096 行时恰好一次原生分组调用，在相同输入下比较原始路径、v4 八次调用与 v5。实际服务需另行核实 Plugin 的调度命中。

## 离线交付

2026-12-16，基于 Delivery vllm-hcu 0f5b844b 和 adapter-das b066c006。采用各仓库独立补丁，manifest.json 和 rsipod_targets.json 记录模块及摘要，实际应用和回退要求重启匹配的 worker。详见 [验证日志](tests.log)。在本目录可执行 `sha256sum -c ready.sha256`。

临时组合覆盖 169 v5、170 v5、173 v5、174 v5、175 v2、176a v3、176b v2。两仓补丁与源码一致，启动脚本语法、Adapter L0、Plugin 边界和 28 项 Adapter CPU 测试通过，部分用例与单项重叠。TRA-175 v2 的独立 GPU 扫参脚本仍依赖旧 Split-K 接口，组合检查只验证了它的启动配置。真实 W11、BS64 和 HumanEval 164 待恢复跑测后验证。
