# TRA-169 v5 · Prefill 宽行直接调用 LightOp Top512

2026-12-16。离线候选，面向 gfx938。Delivery 基线为 adapter-das b066c006、vllm-hcu 0f5b844b、LightOp 54df6916。开发位置为 decode-issue-rsi-20261204/workspace/issue/development/_lanes/TRA-169_v5。

## 实现

- FP4 Plugin 对无候选表、至少两行、宽度大于 32768 且输出 K 为 512 的块调用宽行选择器。按每行有效长度读取分数。单行、其他 K 及未命中快路的宽行先屏蔽未写尾列再回退。FP8 的无界调用保留整行语义。
- Adapter 将每个块作为一张矩阵送入一次 topk_transform_ragged_v2，K=512，所有偏移为零。原生实现决定内部并行度。v5 对所有符合条件的宽行采用此方式，包括 v4 使用 Top1024 的形状。其余已有选择路径按原接口分发。
- 分数临时缓冲仍占 rows × align4(width) × 4 字节。它处理 NaN、正负零等输入约束。64 × 524288 时约 128 MiB。删除了外层子行、分段候选与归并。对应的原生索引输出由 64 × 16 × 512 减为 64 × 512，int32 从 2 MiB 降到 128 KiB。总显存峰值和速度待实测。
- 依赖当前 LightOp 同分取小列号的行为。原生返回顺序未指定，Adapter 先按列号整理，再按原分数稳定排序，短行按位置输出，无效项填 -1。当第 512 名落在负零时，分数映射可能让靠前的负零挤掉靠后的正零。此时额外扫描有效列，按原始位模式补正零，再用最早的负零补足。大量负零时需关注这次扫描的耗时。

## 交付与校验

- manifest.json 和 rsipod_targets.json 记录四个运行模块的仓库、基线、行号、哈希及加载约束。adapter-das.patch 和 vllm-hcu.patch 均相对指定 Delivery 提交生成，包含测试。可在本目录执行 `sha256sum -c ready.sha256`。
- 正式装载时使用同一版四个模块，并按现有激活逻辑重启 P、D 工作进程。可沿用 Delivery LightOp。v4 与 v5 是备选版本，分别从相同基线加载。组合校验仅在临时目录中进行，现有七项组合包仍引用 v4。

## 2026-12-16 离线结果

详见 [tests.log](tests.log)。

- Adapter 8/8、Plugin 2/2、模块绑定和哈希 9/9。两个补丁在干净导出树中逐文件一致，应用和反向检查通过。Adapter L0 strict 通过，0 告警。完整树另外覆盖 2 项 gfx936 准入测试。
- 临时组合使用 169 v5、170 v4、173 v4、174 v4、175 v2、176a v3、176b v2。两个仓库补丁、脚本语法、CPU 清单、L0、生产边界和 26 项 Adapter 测试通过。组合测试包含上述 8 项，计数有重叠。
- CPU 解释器验证使用 Python 3.11、Torch 2.12.1+cpu 和 Triton 3.9.0。按 `TRITON_INTERPRET=1 python3.11 -B verify_cpu_triton.py` 复现。实际执行分数映射、索引整理、排序和输出转换，LightOp 由 CPU 按有序 FP32 键和小列号优先规则模拟，特意倒序返回候选。两种扫描范围共 32 行、16384 个索引与参考模型一致，输出保护列完整。
- 通用 Triton 3.9.0 对 gfx938 报 unsupported target。另用 gfx942 离线编译分数映射和索引整理两个 kernel 成功。gfx938 设备编译和真实 LightOp 数值、性能仍待验证。

## 实卡验证入口

在具备完整依赖的独立环境中，从本目录分别启动新进程。脚本核对加载来源，记录 LightOp 动态库路径、SHA256、设备、kernel、耗时和显存。脚本采用合成分数，真实模型验收另行进行。

~~~bash
LIGHTOP_FAST_TOPK512=1 python3.12 -B verify_gpu_parity.py --lane-dir . --json-out /tmp/tra169_v5_fast.json
LIGHTOP_FAST_TOPK512=0 python3.12 -B verify_gpu_parity.py --lane-dir . --json-out /tmp/tra169_v5_adaptive.json
~~~

优先在 160 P 的 gfx938 64 CU 上固定 LightOp 版本，对比 Delivery、v4、v5。确认真实 Top512 分发、逐索引一致、临时显存峰值及短有效前缀的耗时。脚本额外覆盖 24 × 131072、有效长度 3073、8192 和 131072。更新 LightOp 时另记动态库哈希。W11、正式 BS64 和 HumanEval 164 均待恢复跑测后验证。
