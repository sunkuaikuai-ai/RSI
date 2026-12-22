# TRA-169_v4 宽上下文 TopK 离线候选

2026-12-16，基于 TRA-169_v3 稀疏源码修复 01_TRA-169_topk.md 的 2 项 P1、2 项 P2。单项 CPU 验证通过，实卡精度、性能、显存、RDMA 和 BS64 验收待执行。

## 版本与交付范围

| 组件 | 指定提交 | 用途 |
| --- | --- | --- |
| Delivery adapter-das | `b066c0064952ff2cb181da8b5154ad60eb1a38f5` | 3 个运行文件、2 个测试文件和 CPU 清单 |
| Delivery vllm-hcu | `0f5b844bd82e8701312a5f7b42b96d094ef88a9c` | FP4 Plugin 和 1 个 CPU 测试文件 |
| vLLM Core | `c440c089fe9621c5b03e1618cf86a13e95de8bf1` | 只读核对 query 切块 |
| Delivery LightOp | `54df69164e76ac6d3c0416d026d045efb79abd64` | 只读核对 ragged ABI 与 fast512 分发 |

按指定提交用 `git show` 对照原文件。相对 v3，运行代码改动集中在 FP4 分发、Adapter local_topk 准入和分数映射。两阶段归并文件沿用 v3，仍是相对 Delivery 的必装文件。四个运行模块的仓库相对路径、符号行号、候选和基线 SHA256 见 `manifest.json` 及 `rsipod_targets.json`。

**部署要求为 P、D 工作进程重启。** Delivery 的 `v41_indexer_activation.py` 固定 resolver owner 和其中三个文件的摘要，宽行 Triton 模块另需比对哈希。四个文件需同版配套。分仓补丁、ready.sha256、三项清单按路径取并集和组合验证由外层控制器处理。本项 `tests/manifests/cpu_contracts.json` 对 Delivery 仅新增 `tests/test_wide_prefill_topk_cpu.py` 一次。

## 审查发现处置

### F-001 · P1 · FP4 单行尾块与非目标 K

已修复。Core `vllm/v1/attention/backends/mla/indexer.py` 第 1406–1411 行允许剩余 1 行。按 Delivery `fp4_workspace.py` 的容量公式，128 MiB、宽度 524288 时 65 行切成 64 + 1。v3 回退传入 `bounded=wide`，导致原生 ragged 选择器接受任意正宽度，改变同值成员及顺序。

- `fp4_indexer_lightop.py` 第 581–599 行保留 candidate 读写分支的 bounded 选择。非 candidate 分支仅对多行宽 Top512 尝试优化。拒绝时先将有效窗口外的宽行列置为负无穷，再按 Delivery 默认参数调用 `_select`。这样可以隔离未写尾列，又能让单行与 K=1024/2048 使用 Torch 的同值选择。
- `v41_fp8_indexer.py` 第 313–347、402–403 行与 `indexer_topk_lightop.py` 第 197–204 行共同约束回退。此时 valid_lengths 为 None，宽行被普通原生选择器拒绝，单行或非 512 也不会进入无界宽行入口。多行 FP8 仍可按整行选择。
- Plugin CPU 测试执行实际 execute 函数体，替代设备张量、打分和依赖，覆盖 32/128 MiB、三种 pages 状态、宽度边界、满块和单行尾块、拒绝路径、其他 K 与 candidate 读取。Adapter CPU 测试执行实际 _select、local_topk 和原生准入函数体，观察张量 topk 调用和结果传递。Torch 计算与设备后处理用替身。
- 实卡脚本的 FP4 用例按真实 query slice 返回模拟 logits，按同形状分块建立 Torch 参考。24 个配置各覆盖三种 pages 状态，检查全部索引、输出 padding、_select 行数和 bounded 参数、aten::topk 次数及宽行 kernel。覆盖长度 0/511/512/513/width、唯一值、512th 并列、大量同值、交错正负零、负无穷、NaN 和 poison tail。

### F-002 · P1 · Split-K 的无 NaN ABI

已修复。Delivery `python/lightop/fuse_topk_transform.py` 第 170–174 行要求无 NaN。v3 的 0x7fc00000 仍为 NaN。当前 wheel 是否会错选无法由静态实现推断。

- `indexer_topk_lightop.py` 第 19–27、32–56、109–129、188–192 行让三条 scratch 写入路径复用 Delivery 的位映射。两种 NaN 映为正无穷，正非零编码减一，两种零映为负零，负非零保留。传给 LightOp 的每个有效位置满足 ABI，长度与列偏移继续按分块计算。
- `indexer_prefill_wide_topk_triton.py` 第 80–204 行从原 logits 读取候选分值，恢复正负零边界与被截断的并列，按原列顺序稳定排序，最终由 finish_topk 翻译索引。保留 1-Stage、Split-K、设备拒绝与溢出保护。
- CPU 用标量 where 执行生产映射表达式，检查正负 NaN、无穷、最大有限值、最小正负次正规数、正负零的编码。独立归并模型对单块集中与跨块分布的 1/511/512/513/1025 个 NaN 比较全部 512 个索引。另核对 128 MiB 非整除宽度、64/72 CU 规划及设备拒绝。
- 实卡脚本 `test_split_scratch` 在真实 ragged 调用前检查有效分数、长度、偏移与输出形状，随后调用原接口并逐索引对拍。包含非零 storage offset 和 padded stride。需要分别验证 fast512 开关两态。

### F-003 · P2 · 实际模块绑定和输入哈希

已修复。普通包的初始化文件可使单纯加入 sys.path 的稀疏目录失效。

- `verify_gpu_parity.py` 的 `_checked_inputs` 读取候选 ready.sha256，检查四个必需源文件。缺失、重复、越出候选目录或摘要不符均失败。显式 `--lane-dir` 仅覆盖四个叶模块，父包和其他依赖由完整环境提供。未传该参数时从脚本所在 lane 取校验基准并检查实际安装包。
- 导入前拒绝预载目标模块，加载器编译经过哈希校验的源字节，导入后复核真实路径和哈希。检查 Plugin 的 Adapter owner 和 _select 身份。报告记录模块路径、输入路径和 SHA256。默认传播跨仓 ImportError。显式 `--skip-vllm` 仅跳过 Plugin 集成，仍需 Adapter build 使用的 Core 依赖。
- `test_verify_gpu_parity.py` 在隔离的普通 Python 包上跑 9 个用例，覆盖稀疏覆盖、已安装同版包、旧包、混装、预载、缺项/重复/篡改、导入异常、错误绑定与显式跳过。该验证使用合成包。真实容器的四模块绑定仍需实卡启动时复核。

### F-004 · P2 · 负 NaN payload

已修复。`test_dsv41_pc_prefill.py` 第 168–170 行和 `verify_gpu_parity.py` 第 295、325、422、429、555–556 行通过设备 int32 视图写入并回读 -4194303，避免越界字面量和 Python 浮点往返。单测同时放入正无穷。CPU 编译检查定位两处测试文件的写入和检查表达式，用 struct 核实小端字节为 01 00 c0 ff。设备上的 payload 保留待实卡验证。

## 本轮离线验证

原始命令、输出和退出码见 `tests.log`。主机 Python 3.12.13，缺少 Torch、Triton、pytest。CPU 回归使用标准库，未执行 HIP 或 GPU 测试。

| 场景 | 本轮结果 |
| --- | --- |
| 内存编译、JSON 解析、文件身份与符号位置 | 9 个 Python 文件、3 个 JSON、4 个运行模块均通过 |
| 稀疏目录 | Adapter 9/9，Plugin 2/2，绑定工具 9/9 |
| 指定提交临时完整源码树覆盖本项 | Adapter L0 strict GREEN，873 py、56 sh、1085 text，0 warn |
| 完整树 CPU 回归 | Adapter 11/11，含 2 个原有 gfx936 admission 测试。Plugin 2/2。与稀疏目录重叠的用例按场景列出 |

## 待实卡、RDMA 与组合验证

控制器完成 ready.sha256 后，在完整依赖环境中从候选根目录启动两个独立进程。如下命令为待执行项。

```bash
LIGHTOP_FAST_TOPK512=0 python3 -B verify_gpu_parity.py --lane-dir .
LIGHTOP_FAST_TOPK512=1 python3 -B verify_gpu_parity.py --lane-dir .
```

- 与 TRA-175_v2 联测时使用相同的候选路径和四个运行文件哈希。检查 32768/32772、98304/98308、222692、524288 宽度和 1/2/84/85/127/128 行，确认 Triton 编译、实际 fast/adaptive 路由、索引及显存峰值。64 × 524288 的 Split-K 规划为 16 × 32768。主要张量静态合计约 282 MiB，设备分配峰值待测。
- P04 按 PCP8、160 P 64 CU、183 D 6 张 72 CU 和 2 张 64 CU、512K 上下文、32K 步、P 0.90、128 MiB logits、90 秒等待保护复核。D 端覆盖 DSpark 5 步、planner 有无、candidate 读写和 FP8，另查 gfx936 回退。关闭 LIGHTOP_FAST_TOPK512 仅切换底层实现，上层 Split-K 仍可运行。
- 组合 L0、真实权重和 KV 生产路径、跨节点 RDMA、端到端精度、性能及 BS64 正式验收均待验证。本轮未操作在线服务或工单。
