STATUS: READY_FOR_8GPU

# TRA-123 · DSV4.1F W4A8 MegaMoE 单卡验证

在 nmz30 的 BW1100（gfx938）GPU 2 上，64K×5120 的 staging 从 **1.063999 ms 降至 0.652159 ms**。用同一个优化版 staging 做对照，独立 CT 输入量化加 staging 为 **1.694078 ms**，staging 一次产出 routed 和 gate-up 两份操作数为 **0.823680 ms**。层级测试中 Shared Expert、routed 和最终加和逐位相同。数值与计时来自单卡，八卡 IPC、峰值显存、CU 竞争和 TTFT 仍待验证。[单卡实测日志](results.log)

## 实际调用链与改动

本次基线为 vllm-hcu `f201e578738e91df54327605083b72c86379ef74` 和 adapter-das `c9f2d194d71739e0e6ea4e8593be503c64f2cddd`。源码改动在隔离 vllm-hcu 的三个 MoE 文件。补丁在指定目标 vllm-hcu 上通过了 `git apply --check`，SHA-256 为 `bf2303ad2c8ccfb8aac0ad9fe7b52edef337a1720d1fcc66d5cb98c42e9ef9ba`。[补丁](vllm-hcu.patch) · [目标仓校验](apply-check.log)

- DSV4.1 AMD 的 `DeepseekV4MoE` 沿用 V4 的 FusedMoE 构造，独立 MLP 通过 `FusedMoEFactory(shared_experts=...)` 交给 runner。`deep_gemm_mega_moe` 由 CT 配置选择 W4A8 quant method。模型层单独启动 MLP 的 AITER 分支不在这条路径上。
- 原始 `MegaPrepare` 为同步 passthrough。Core 在大批次先跑 Shared Expert，小批次可按 Core 自己的策略提前提交，随后 quant method 把 shared wrapper 和输入继续传给 `MegaKernel.apply`。原 kernel 只计算 routed，runner 负责读取 shared 输出、缩放和相加。
- **量化复用**。基线 CT INT8 gate-up 走 `HcuDSV41Int8LinearMethod → TritonInt8ScaledMMLinearKernel → ops.scaled_int8_quant`。实际零行的 CT scale 为 0，LightOp scale 为 7.874016109271631e-13。新 staging 读取一次 BF16，做一次行 absmax 归约。普通行将同一份 nearbyint 结果写给两个消费者。小于 1e-10 的行保持 routed 的 LightOp 下限，同时算出 CT 的原始 scale 与 codes，包括极小值倒数溢出的舍入处理。[量化器对照](tuning.log)
- `stage_ct_w4a8(..., return_quantized=True)` 可返回对称缓冲区内当前 LightOp 操作数的视图，有效期至下次写同一 tile；`ct_pair=(q,s)` 可直接写入本次 shared gate 所需的 INT8/FP32 目的张量。原 CT gate 本来就会分配这对张量。现在在同次 forward 提前分配并通过 adapter 现有作用域交给原 gate，按张量身份匹配。一次 forward 的计划容量为 `M × (H + 4)` 字节，64K×5120 为 320.25 MiB。四个目标形状分别测量 staging 加 CT 输入量化阶段的 PyTorch 峰值增量，两种实现逐形状相同，64K 均为 335,806,464 字节。aux 开启会改变临时量的生存期。
- 准入检查覆盖相同设备、行形状、步幅和起始地址，TP1 本地 MLP、非 preshuffle gate，以及已完成 post-load 的动态对称 channel INT8 Triton 消费者。独立输入、布局或量化后端不匹配时保留原 gate。多 tile 将 CT 输出写入同一完整本地批次对应的行，Shared Expert 只调用一次；零行 tile 仍提交 routed launch。
- **Staging 带宽**。H=5120 且单次 staging 至少 4096 行时，每个 Triton program 处理一行，使用 1 warp、1 stage，保留连续列 load/store 和尾部 mask。原配置使用 8 warps，单行归约需要更多 wave 协作。1/2/4/8/16 warps 扫描中，128–2048 行的结果混合（1024 行 1 warp 为 0.04480 ms，8 warps 为 0.04240 ms），因此小于 4096 行继续使用原配置。[warp 扫描](tuning.log)
- **辅助流**。启用任一新开关时，W4A8 kernel 向 Core 声明由 kernel 负责 shared 调度，只在 Core 实际选择 `MK_INTERNAL_OVERLAPPED` 时接手。复用开启时在最后一个 tile 的 staging 后提交 shared；仅 aux 开启时可在 routed 前提交。aux 等待 main 的 ready event，shared BF16 输入及量化操作数在 aux 上 `record_stream`，shared 输出在 main 上 `record_stream`。main 提交 routed 后等待 done event。异常同样 join，并清空本次输出槽。复用单独开启时在 main 上顺序执行。

## 单卡证据

测试固定 `HIP_VISIBLE_DEVICES=2`，容器为 `vllm_033_1126_laibao`。每次调用由启动脚本先检查宿主机 `hy-smi --showpids`，GPU 2 有 KFD 占用时退出。GPU 事件计时每项预热 5 次、采样 21 次，报告中位数，单位为 ms。输入为本卡的 BF16 `[M,5120]`，top-k=6。基线 kernel 从 `f201e57` 原样复制，以独立 JIT 符号运行。下表只计 staging 和 gate 输入量化。[脚本](test_tra123_offline.py) · [原始数据与软件版本](results.log)

| 本卡行数 | 原 staging | 新 staging | 新 staging + 独立 LightOp | 原 staging + 独立 CT | 新 staging + 独立 CT | 新 staging 直出 CT | 同 staging 消除独立 CT 的降幅 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.073600 | 0.049280 | 0.112160 | 0.146240 | 0.122560 | 0.059840 | 51.2% |
| 16,384 | 0.271680 | 0.171360 | 0.409279 | 0.537760 | 0.437280 | 0.216320 | 50.5% |
| 32,768 | 0.536159 | 0.340959 | 0.812639 | 1.061439 | 0.866879 | 0.421759 | 51.3% |
| 65,536 | 1.063999 | 0.652159 | 1.591198 | 2.105918 | 1.694078 | 0.823680 | 51.4% |

- 原/新 staging 与安装版 LightOp 逐元素验证，CT 第二输出另与安装版 Core 逐位比较。覆盖零行数、全零、低于下限、正负半整数、BF16 极值、偏移 1 个 BF16 的非对齐首地址、5119/5121 列、257 行和四个目标批次。另扫过 32,639 个非零有限 BF16 正最大值，覆盖两种符号与邻近尾数。验证了有效行、路由 ID、权重及尾部哨兵。
- 层级对拍使用真实 `DeepseekV4MLP`、完成 CT post-load 的 gate-up/down、clamp=10、5120→4608→2304→5120，以及 6 个本地专家的 DeepGEMM HIPC W4A8 grouped GEMM。单卡用本地路由和加权归并代替跨 rank 的 MegaMoE IPC。两路沿用 `MegaKernel.apply` 的真实 staging 和输出槽。另在 4,096 本地行上运行复用 + aux OFF/ON，shared、routed 和加和均逐位一致。
- 16 轮随机输入 × 三种开关组合，分别核对 shared、routed、最终和，共 144 项逐位比较。验证同址 view、不同输入回退、多 tile 的空尾 rank。复用命中时 CT 输入量化调用只剩 K=2304 的 down；回退时仍有 K=5120 和 K=2304 两次。用实际 Core `MoERunner._apply_quant_method` 又确认三个模式下 shared 仅执行一次。
- 另跑 24 轮不同 caller stream 上的分配器复用，包含并发显存写入；注入 aux 已提交后的异常，下一轮继续通过。上述测试均通过。仓内 W4A8 单测与 staging 连续/非连续回归合计 36 项通过，详见 [pytest 日志](unit.log)。

## 复现与八卡验证建议

在本交付目录执行以下单卡命令。[带 KFD 检查的启动脚本](run_single_gpu.sh)

```bash
./run_single_gpu.sh
./run_single_gpu.sh --unit
./run_single_gpu.sh --tune
```

两个开关均在加载 W4A8 权重时读取，默认为 0。双 0 沿用 Core 自身的 shared 调度，staging 按行数选择 warp 数。后续在 nmz30 / nmz10 做八卡 A/B 时，各节点先各自保留同配置原始基线。

| 轮次 | HCU_DSV41_MEGA_SHARED_INT8 | HCU_DSV41_MEGA_SHARED_AUX | 八卡核对项 |
|---|---:|---:|---|
| 新 staging | 0 | 0 | 各 rank 的实际本地行数、staging duration、数值与同机原始基线 |
| 仅复用 | 1 | 0 | gate-up 前的 K=5120 量化消失，down 的 K=2304 保留；检查空 rank、峰值显存与请求输出 |
| 两项组合 | 1 | 1 | 主辅流事件顺序、shared GEMM 与 routed MegaMoE 时间线交叠、routed 核是否因 CU 竞争变慢 |
| 仅 aux 对照 | 0 | 1 | 区分 overlap 与复用对关键路径的独立贡献 |

最后用相同工作负载、独立无 profiler 批次比较 P95 TTFT，并核对请求输出。aux 保持显式开启，待八卡 trace 和无 profiler 数据共同确认收益后再评估默认值。
