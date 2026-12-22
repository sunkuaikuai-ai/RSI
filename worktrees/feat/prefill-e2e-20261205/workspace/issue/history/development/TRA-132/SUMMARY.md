STATUS: DROP

# TRA-132 单卡交付

InvRoPE 的 52 组输入全部通过逐位对拍和分配检查。按指定 rank0 满步的实际形状折算，预计节省 **8.48 ms/步**。本轮以 DROP 关闭整体验收：LightOp 完成 8 组标准形状，首个额外边界用例被原版入口拒绝；修正测试后，宿主机发现 GPU 7 已被占用，按独占规则中止。没有八卡结果。

## 补丁与运行边界

- 冻结 [vllm-hcu.patch](vllm-hcu.patch)，基线 `f201e578738e91df54327605083b72c86379ef74`，仅修改已有的 `adapter_extension/src/hcu_vllm_das/csrc/inverse_rope.cu`。在指定主工作区 `vllm-hcu` 执行 `git apply --check`，退出码 0（PASS）。SHA-256 为 `5ffab63c3736ed3802a4009abcf6edae93a8d09add75f597d3225c78f8ec695a`。
- LightOp 基线 `a190be7af48e41dae522c29743795a406e9664f1`，隔离仓最终 diff 为空，无 `lightop.patch`。首轮实测的地址计算试验保存在 [build/measured_lightop.cu](build/measured_lightop.cu)，仅供复现。其后的 FP8 打包设想未运行、未纳入补丁。
- GPU 实测使用 nmz30 / `vllm_033_1126_laibao` / `HIP_VISIBLE_DEVICES=7`，进程只见一张 BW1100（gfx938）。参考核由指定 base 的 `git show` 原文独立编译；候选通过隔离仓 `PYTHONPATH` 加载既有的 `inverse_rope_hcu.load_operator()`。编译产物位于 `build/` 和 `torch_ext/`。[冷启编译](build/compile.log) · [首轮 stderr/stdout](test_tra132.log)

## A · Token-Tiled InvRoPE

一个 token 用一个 256 线程 block，每 32 个 lane 处理一个 head，每个 lane 以 32 bit 读写一对 BF16。8 个逻辑组访问同一行 256 B 系数，在线程寄存器中跨 head 复用；没有 LDS 中转或额外张量。两种模式维持原核 FP32 运算次序和 BF16 舍入，使用原加载器的 `-ffp-contract=off`。当 token 少于 128、head 少于 8、起始地址未按 4 B 对齐，或 token/head 的 BF16 stride 为奇数时走原核。零维输入沿用原入口的早退。缺省启用，显式设 `HCU_INV_ROPE_TOKEN_TILED=0` 后新发射的调用走原核，已捕获的 graph 需重新捕获。

与 TRA-91 的历史拒绝相关，本次只改冷启原生算子内部的发射逻辑，复用已有 schema、provider 及 cos/sin 表，不新增 RSI 回调、注册表或常驻表。TRA-91 当时同时启用了三项优化，64K RPS 回退 4.481%，B 正式批记录了 160 条 256 MiB 分配告警，撤销后残留临时 fake 回调；该历史试验不能单独归因到 InvRoPE。[历史结论](../../regression-nmz10-batch2-online-20261207_021329-R66XC07d/TRA-91/linear-body.md)

**对拍和显存。** 两种模式各与原版单独编译的 GPU 核比较，同时检验默认路径和开关关闭路径。全 backing 分块检查 `torch.equal` 以及 int16 位模式，包括未旋转的 448 维、padding 和相邻行。真实 head 布局为 `[T,64,512][...,448:]`；另测 head=1、8、9、11 的边界、奇 token/head stride、奇 storage offset、零 token 和零 head。cache 对拍与计时均使用列 stride 1、行 stride 67 的 FP32 视图。52 组中每组重复 16 次，共 832 次；allocated、reserved、二者峰值增量、分配调用数、重试、OOM 全为 0。新进程加载已编译 provider 的同一组指标也全为 0。首轮合并日志中 C++ allocator 告警 0 条。证据覆盖单卡算子及加载窗口，整套 Python warnings 终检因后续 LightOp 异常未执行。

**GPU median，ms/次。** 相同 GPU 地址、输入、当前 stream；测试夹具在计时区外恢复输入。旧/新路径各建包含 8 次调用的 HIP graph，以 event 计时，3 次预热、11 轮交替顺序，取每调用时间中位数。下表的 T 为单卡实际行数。

| T | positions | FuseCosine=false 原 → 新 | FuseCosine=true 原 → 新 |
|---:|---|---:|---:|
| 672 | int64 | 0.04332 → 0.01440 | 0.04334 → 0.01426 |
| 768 | int64 | 0.04906 → 0.01558 | 0.04906 → 0.01538 |
| 4096 | int32 | 0.24676 → 0.06532 | 0.24672 → 0.06500 |
| 4096 | int64 | 0.24676 → 0.06584 | 0.24674 → 0.06532 |
| 16384 | int32 | 0.97608 → 0.24206 | 0.97602 → 0.24086 |
| 16384 | int64 | 0.97606 → 0.24416 | 0.97602 → 0.24222 |
| 32768 | int32 | 1.94858 → 0.52892 | 1.94854 → 0.52712 |
| 32768 | int64 | 1.94856 → 0.53096 | 1.94856 → 0.52858 |
| 65536 | int32 | 3.89342 → 1.04972 | 3.89338 → 1.04576 |
| 65536 | int64 | 3.89342 → 1.05348 | 3.99076 → 1.08900 |

**满步折算。** 取 `20261208_205917_WVzNWl` 中第一个 `execute_context_6(32768)_generation_0(0)`，host 起点 `5877950356462.504 µs`。按 CPU op 的 External id 归属 GPU kernel，按 `pcp_fork.py` 的 Python 父栈区分 KV 调用。以原核每 block 4 个 head、64 heads 还原本地 T。按每一行实测新旧 median 比例缩放该行 trace 基线，避免把全局 32K 当作 32K 本地输入。[逐步归属记录](build/trace-step.log) · [提取脚本](build/trace_step.py)

| FuseCosine | 本地 T | 调用数 | trace 原核 ms | 预计节省 ms |
|---|---:|---:|---:|---:|
| false | 4096 | 20 | 4.95566 | 3.63340 |
| false | 768 | 20 | 0.96958 | 0.66167 |
| true | 4096 | 20 | 4.91501 | 3.61385 |
| true | 672 | 20 | 0.84622 | 0.56779 |

A 合计 **11.68647 → 3.20976 ms**，预计节省 **8.47671 ms**；直接累加单卡 median 差乘以各自调用次数则为 8.49799 ms。加上同一父栈的 40 次 Core KV insert（2.50892 ms），这 120 次 kernel 的设备时间总和预计 **14.19539 → 5.71868 ms**。估值不含通信重叠、主机调度变化或八卡端到端测量。

## B · QNorm、RoPE 与 KVInsert

**调用归属决定了融合边界。** 上述满步的 40 次 KV 调用（20 × 4096 blocks、20 × 768 blocks）实际来自 `_C::fused_deepseek_v4_kv_rope_insert`，GPU 符号是 Core 的 `fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel<c10::BFloat16, 0, false, false>`。父栈外另有同名 Core 调用 1 次、0.04336 ms，未计入 2.50892 ms。LightOp 的 `...QuantInsertPCPKernel` 在该 trace 出现 0 次，所以本轮 LightOp 试验对满步计入 **0 ms**。同一 `pcp_fork.py:473–515` 分支先 gather KV，使用原表写入缓存，最后调用 `rotate()` 并返回原位 Q。`pcp_q_rope.py` 提供的 closure 只持有 Q 尾部、positions 和负 sine 表，拿不到 gathered KV、slots 或 cache。现有 LightOp PCP op 会对整个 Q 再做 RMSNorm 并施加正向 RoPE，直接替换会改变 Q 数值。合并需要调用方传入完整 KV 上下文、保留 collective 顺序，并新增跳过 QNorm 且逐位匹配 PCP 原舍入的执行契约；超出本次允许改动的接口。理论上可减少 40 次发射，仅凭当前 trace 无法将其换算为确定延迟。

**独立 LightOp 微基准。** 基线以 128 线程按 Q/KV 分区发射；一个逻辑 32-lane 组处理一个 Q token/head 或一个 KV token。每 lane 用两次 16 B 向量读入 head 的 16 个元素。Q 的 RMS 归约和 KV 的每 64 元素 absmax 使用 shuffle。实验只简化 Q 行索引及 2 的幂 page 的除余运算。实际 BF16 code object 的 LDS 和 private segment 均为 0；int64 slots 的 VGPR 75 → 75，SGPR 28 → 24；int32 slots 的 VGPR 75 → 73，SGPR 28 → 24。没有证据支持增加 LDS 同步或改变 grid 带来满步收益。[编译资源](build/resources.log)

下表为 BF16、64 heads、head_dim=512、page=64、PCP8 比例的独立输入。Q 和全部 cache 字节均与 base 一致。计时方法与 A 相同。

| Q 本地行数 | KV 行数 | int64 slots 原 → 试验 ms | int32 slots 原 → 试验 ms |
|---:|---:|---:|---:|
| 512 | 4096 | 0.10968 → 0.10806 | 0.11074 → 0.10724 |
| 2048 | 16384 | 0.40450 → 0.40696 | 0.40410 → 0.39766 |
| 4096 | 32768 | 0.80830 → 0.79978 | 0.79852 → 0.78556 |
| 8192 | 65536 | 1.58678 → 1.56178 | 1.58590 → 1.56054 |

int64 slots 在 16K KV 时略慢，其余标准形状的改善较小。在该满步没有 LightOp 调用，未保留生产改动。

## 阻塞与复现

首轮测试已输出全部 52 组 A 和 8 组标准 B 数据，退出码 **1**。首个额外 B 用例使用非连续 KV，原版 `a190be7a` 的入口即报 `kv must be contiguous CUDA`，尚未发射该用例的候选核。最终脚本将其作为预期拒绝，再以连续 KV 检查 page padding、负 slot、非整组 head 和 FP16/BF16。准备复跑时宿主机记录 HCU Index 7 上 PID **887721**、**40,875 MiB**，门禁退出 **75**，没有启动容器命令或换卡。因此该边界矩阵及脚本最终 PASS 尚未实测。[GPU 7 阻塞快照](build/gpu7-blocked.log)

复现入口为在共享宿主机运行 `python3 test_tra132.py`。脚本自行执行宿主机 KFD 检查、固定容器和设备，加载两份基线及冻结的单卡试验源码。所有执行均为离线单卡。[测试脚本](test_tra132.py)
