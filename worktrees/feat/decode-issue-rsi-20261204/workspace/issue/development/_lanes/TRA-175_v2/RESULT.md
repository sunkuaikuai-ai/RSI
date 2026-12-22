# TRA-175_v2 离线候选 · P 端 logits 预算与验证工具

2026-12-16，依据 `05_TRA-175_logits.md` 处理 F-001 至 F-004。生产变更限于 P 端冷启动配置。默认 128 MiB，回退时设置 `AX_MAX_LOGITS_MB=32` 并重启 P。Core 在构造 metadata 时读取预算，Plugin 在初始化 layer 时保存字节数，故标记 `requires_process_restart=true`。D 端使用自己的角色环境。

## 版本与证据

| 组件 | 核对依据 |
| --- | --- |
| Delivery adapter-das | `b066c0064952ff2cb181da8b5154ad60eb1a38f5`，普通包初始化文件及原版宽行选择器第 79 行。原版接口缺少 `bounded`。 |
| Delivery vllm-hcu | `0f5b844bd82e8701312a5f7b42b96d094ef88a9c`，`v41_indexer.py:148`、`fp4_workspace.py:30`、`docs/deployment/dsv41-agentx-pd.md:19`。测试通过 `git show` 读取指定提交的 workspace，SHA256 为 `4b77b84662f0b349c9151b3e564839aa82ea58b70f5e32d00aa0672686d31485`。 |
| Core 只读参考 | `c440c089fe9621c5b03e1618cf86a13e95de8bf1`，`vllm/envs.py:1095` 和 `vllm/v1/attention/backends/mla/indexer.py:1506`。 |
| 联查输入 | TRA-169_v3、TRA-169_v4 各自的四份源码及 `ready.sha256`。两组模块摘要见 `manifest.json` 的 `companion_sha256`。启动样本为 `TRA-170_v3/coldstart/wheel_p.sh`。 |

## 逐项处置

### F-001 · P1 · 稀疏覆盖与来源核验

普通 wheel 包会遮住无初始化文件的候选目录。`verify_tra175_max_logits.py:83` 起按显式 `--lane-dir` 选择候选，兼容 `--tra169-dir` 和 `--tra169-lane-dir`。按所选目录校验四个叶模块和清单，拒绝越界路径、缺失、重复、预载和 SHA256 不符。无 ready 清单的合入树必须匹配 v3 或 v4 的完整摘要组。沿用 TRA-169_v4 工具的定向导入方法，直接编译校验后的字节，加载后核验路径、加载器、哈希、签名和引用绑定。默认检查 Plugin 的 `_select` 归属，导入失败向外抛出。显式 `--skip-vllm` 仍校验四个模块。启动 GPU 扫参前打印来源，JSON 保存 `verified_modules`。

`OverlayTests` 在模拟普通包上加载 v3、v4 真实源码，逐项核对 4/4 来源。覆盖预载、逐文件缺失和篡改、重复清单、错误 Plugin 归属、带初始化文件的合入布局和混版拒绝。完整七包环境和真实 Plugin 初始化待验。

### F-002 · P2 · 全量同分判定

`verify_tra175_max_logits.py:378` 起对基准与实际输出核验 Top512 形状、每行相对有效长度、唯一性及尾部 -1 填充。默认严格比较。仅显式允许同分时，按最多 4 行一批重算所有差异行，逐位检查有效位置的有限 FP32 分数，首四行仅用于报错展示。常规扫参与 `execute` 共用判定。计时循环使用独立输出，避免覆盖 32 MiB 对拍基准。

`ParityTests` 验证 9 行同分按 4+4+1 全部检查、前四行同分而第五行低分时拒绝、末行异号零和 NaN 拒绝，以及严格模式、越界、重复、非法填充和错误基准。

### F-003 · P2 · 真实分块与 profiler 归因

`verify_tra175_max_logits.py:213` 起在非计时轮观察宽行选择器实际调用的候选提供函数，仅在最终写出成功时记录对应分支。普通选择器与 Torch 回退各自计数，Torch 回退先掩掉 `clean_logits=False` 留下的无效尾列。每块保留行数、宽度、`planned_route` 和实际 `route`，扫参与诊断输出 `route_counts`、`chunk_routes`。计时轮不安装探针。`_check_profile` 对固定快路形状检查 MQA、禁用的回退内核、预期分派和三个 Triton 内核的准确次数。集成检查要求观察到完整的快路分块，缺块即失败。

`RouteTests` 执行真实分块循环与 TRA-169 Python 选择器，在张量及内核替身下覆盖 1/2/84/85 行、98304/98308 列、Split-K 拒绝后转单阶段、最终写出失败、普通选择器及 Torch 回退。4096 × 98304、128 MiB 得到 12 个 341 行单阶段块和 1 个 4 行 Split-K 尾块。v3、v4 均覆盖 512 行下的 65536、222690、524288 宽度。合成 profiler 事件缺失、次数错误和意外回退均被拒绝。实际内核启动、耗时与设备回退仍待实测。

### F-004 · P2 · 冷启动覆盖风险

原样本第 23 行固定为 32，再次复制会覆盖预算修改。离线交付提供最终 `coldstart/wheel_p.sh` 和独立 `wheel_p_max_logits.patch`。先生成 TRA-170_v3 冷启动脚本，再以本项成品作为最后版本，或在原样本所在目录应用一次根补丁。第 23 行设置预算，第 24 行将展开后的 MiB 写入已有启动日志。部署前核对最终脚本 SHA256，可设置 `TRA175_WHEEL_P_PATH` 后运行 `python3.12 -B -m unittest test_tra175_max_logits_cpu.ColdstartTests.test_final_p_script_digest` 检查实际文件。

| 文件 | SHA256 |
| --- | --- |
| TRA-170_v3 原样本 | `c36c8f4d72c06fe021a0bb23409616426c12beebe22050cab868cb1ecd5fde28` |
| 根补丁 | `d8f6f546a14dc7e0918e260cdda2d98c6542d8101883f72f18fe386491a39a70` |
| 组合后 P 脚本 | `d9ce1ed9c491d07cd3e834a96ecf74a814dd19c27b555d11aa6d107ad4155f3c` |

`ColdstartTests` 将原样本分别用 `git apply` 与 `patch --fuzz=0 -p1` 重建，均与成品逐字节一致。再复制旧样本会触发摘要错误。Bash 仅展开环境与 NUMA 参数片段，并用位置参数读取 CLI 值。未设置或空字符串均得 128，显式 32/64/128/256 得对应值。外部注入 P=0.90、上下文 524288、步长 32768、SPF=1、`AX_TRA158_WAIT_S=90` 时保持 PCP8、OMP=1、NUMA 节点映射和等待值，覆盖 OMP=2、NUMA=0、等待值 0 也通过。等待值来自外层环境，实际调度效果待验。未启动服务。该疑点已在离线组合样本上闭环，历史线上脚本及最终容器注入未核实。

## CPU 回归与边界

在本目录运行 `python3.12 -B -m unittest -v test_tra175_max_logits_cpu`，最终 **17/17 通过**。两份 Python 文件内存编译和 `bash -n coldstart/wheel_p.sh` 均退出 0。`tests.log` 保留原始命令、输出与退出码，包括首轮张量替身缺少小于比较导致的错误、修复后的路由专项复测和全量复测。测试自动定位相邻离线候选，也可用 `TRA175_LANES_DIR` 指定样本集合目录。合入树可使用本地 `vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_workspace.py` 或通过 `TRA175_FP4_WORKSPACE_PATH` 提供对应实现。

指定参数下，Ratio-1 的 profile 工作区从 326 MiB 增至 608 MiB，增量 282 MiB。按历史 PCP4 瓶颈卡、池布局及其余占用固定的假设，13 份池余量为 100443124 B。`fp4_indexer_lightop.execute` 以 `attn_metadata` 是否为字典区分 profile。真实 KV 容量、分配器碎片和厂商 scratch 须实测。显式 256 仅覆盖参数与估算，P04 默认值为 128。实际分配 OOM 时没有自动降档。

本机 Python 3.12.13，缺少 torch 和 triton。待在完整依赖下核验 160 P 64 CU、183 D 64/72 CU 异构组合的角色环境、32/128 MiB 逐行 Top512、真实 profiler、Core 双层分块、512K 极限输入、各 rank 启动及运行峰值、KV bundle 数、RDMA 传输和等待保护。正式精度、性能和组合验收均待执行。
