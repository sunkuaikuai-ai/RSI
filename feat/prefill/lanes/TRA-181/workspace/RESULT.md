# TRA-181 · BW1000 显式开启 Mega mHC

> 本页保留早期单卡验证时的结论。最新进展见 [2026-12-21 八卡复测](RESULT-8GPU.md)。

2026-12-21，在 m09r2n17 单卡上加载实际 vLLM 0.33、HCU Adapter 和 DeepGEMM。候选使用安装包副本，覆盖 [桥接修改](TRA-181.patch) 和 adapter-das b066c006 的 mhc_mega.py 中已有的 TRA-140 eager 缓存复用实现。其余文件保持容器版本。普通路径采用 TRA-179 的 TileLang 兼容补丁。

## 开关与数值

gfx936 保持默认关闭，仅在 AITER 模式且 HCU_VLLM_MHC_MEGA=1 时允许显式开启。默认和显式路径共用架构判断，保留 ABI、提供方校验、输入条件、首层回退和 gfx938 自动选择。关闭使用 HCU_VLLM_MHC_MEGA=0 并重新启动，恢复原实现可直接移除临时副本。

[单元测试](pytest.log) 161 项通过，覆盖提供方缺失、ABI、输入约束、模式、gfx938 策略与回退。初次运行错误引用了已安装包，新增用例出现 4 个失败，另存 installed-vs-new-tests.log。显式指定工作区包后重新执行全套。gfx938 策略只做单元测试。

[真实单卡脚本](check_bridge.py) 使用 vLLM 的 HcuMHCPreDelayedOp.forward_hip 及注册的自定义算子。每个进程固定 20 次 Sinkhorn，1、64、65、4096 行，带和不带 Norm，首层及连续层。对比独立 delayed_seam_reference 的 residual、post、comb、layer 和 next_pre，未加 Norm 的 layer 取 u_bf16。门限为各输出 calc_diff < 5e-5 且无非有限值。计数器在每组另一次预热后调用中采样，计数不含计时循环。

| 选择 | 通过 | 首层原生调用 | 连续层 adapter seam / DeepGEMM Python / 原生 | 最大 calc_diff |
|---|---:|---:|---:|---:|
| [默认](tilelang/bridge-default.log) | 16/16 | 0 | 0 / 0 / 0 | 4.655e-6 |
| [显式开启](tilelang/bridge-1.log) | 16/16 | 0 | 8 / 8 / 8 | 4.655e-6 |
| [显式关闭](tilelang/bridge-0.log) | 16/16 | 0 | 0 / 0 / 0 | 4.655e-6 |

gfx936 不满足安装版 mhc_boundary_triton 的 gfx938 限制，因此 1、64 行连续层也命中 Mega。五个逻辑输出全部有限。仅验证算子调用，未构建完整模型，尚无八卡 Trace。

## 回退风险与显存

关闭 TileLang 时，对照 [默认](bridge-default.log)、[显式关闭](bridge-0.log) 和 [显式开启](bridge-1.log) 的旧 AITER 路径。65 行普通路径 comb 超差，默认及关闭各 4 组失败，显式开启首层 2 组失败。失败后脚本用参考输出继续下层，后续结果不代表错误被自动恢复。首层仍需普通路径，不推荐把禁用 TileLang 当作精度回退方案。修复版 TileLang 三种配置均通过。

[变长脚本](scratch.py) 在同一流上测 13 次，10 种行数，记录 y 缓冲相对起始 allocated 的增量。实装版存活和峰值均为 110.02 MiB，分配 10 次。候选存活 40.00 MiB、峰值 40.63 MiB，分配 4 次。[实装](scratch-installed.log) · [候选](scratch-fix.log)

下表记录预热后五次连续层调用的单次均值。增量为计时段 PyTorch 已分配量峰值减起点。单卡共享节点的数据仅供定位，不能作为服务提速结论。

| 行数 | Norm | 关闭 μs | 开启 μs | 关闭峰值增量 MiB | 开启峰值增量 MiB |
|---:|---|---:|---:|---:|---:|
| 1 | 无 | 1066.3 | 364.5 | 0.26 | 0.04 |
| 1 | 有 | 1294.4 | 592.2 | 0.26 | 0.10 |
| 64 | 无 | 1076.9 | 350.1 | 16.88 | 2.51 |
| 64 | 有 | 1314.3 | 579.7 | 16.88 | 6.26 |
| 65 | 无 | 1076.4 | 359.7 | 17.14 | 2.55 |
| 65 | 有 | 1211.9 | 529.6 | 17.14 | 6.41 |
| 4096 | 无 | 13073.5 | 1075.9 | 400.00 | 160.38 |
| 4096 | 有 | 13754.1 | 1762.3 | 440.91 | 400.39 |

八卡冷启尝试为 0 次。后续按 181-default、181-off、181-on 同批次独立复测，先看 profile 和各 rank 命中，再看 KV、健康检查、P/D 精度与吞吐。
