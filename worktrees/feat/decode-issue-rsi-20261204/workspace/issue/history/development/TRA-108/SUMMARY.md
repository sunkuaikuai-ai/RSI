# TRA-108 · DSV4.1 Flash Decode DeepEP LL 双流

已交付插件补丁、CPU mock 测试和可选单卡 Graph replay 测试。共享专家可以按 `dispatch` 或 `aux` 独立启用。LL-SBO 的插件调度已实现并通过 mock 检查。**1204 wheel 的原生 SBO 准入待确认，目前 EP8 显式请求 SBO 会记录告警并使用原生 LL combine。** 单卡 GPU replay、8 卡精度、性能和 RSIPod 实机验证均待执行。

| 对象 | 核对版本 |
|---|---|
| vllm-hcu lane / 主仓 | `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5` |
| adapter-das lane / 主仓 | `a625e68f65b3170516321d0a6d7059124a37c7a8` |
| 实际对接的只读 Core `opt-aiopt1086-1202/vllm` | `c440c089fe9621c5b03e1618cf86a13e95de8bf1` |
| 只读 DeepGEMM / DeepEP 参考 | `fc246fc4e4104c55a16b88d2f5682be54690469c` / `5926bb02fa64fded2bfde117e3eb50356f87caf6` |
| 用户确认的 1204 wheel 签名 | DeepGEMM `2.1.0+dtk2610.torch2130.2612041616.g6640a7` / DeepEP `1.1.1+dtk2610.torch2130.2612041658.gb3e225` |

用户提供的 dp2 trace 中，target 主干 65.612 ms，含 dSpark 尾部 71.884 ms。Dispatch 80 次共 5.838 ms（send 1.37 ms，recv 4.47 ms），combine 80 次共 9.964 ms（send 5.80 ms，recv 4.17 ms）。现有 shared MLP 约 3.5 ms，集中在 combine send 和 recv 之间。TRA-99 参考使用 Decode worktree 下的 [SUMMARY.md](../../../../../worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-99/SUMMARY.md)。

## 原生 ABI 与准入

### DeepGEMM 返回最终阈值

- 本地 `deepgemm/deepgemm/m_group_gemm_nt_masked.py:133–161` 将 `enable_overlap` 和 `signal` 传给 C++ 并透传返回值。第 154 行对 `ceil_div(N, block_n)` 的描述要结合 C++ 的分支读取。参考 `doc/deepgemm API 接口文档.md:182–213,369–398`。该 checkout 的 405–435 行已进入其他算子说明。
- `deepgemm/csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_masked_hipc.cu:1252–1319` 对 16 行和 32 行计算 tile 分别返回 `{64, 4 × N_tiles}` 和 `{64, 2 × N_tiles}`，其中 `N_tiles = ceil_div(N,128 × N_LOOP_NUM)`。该文件第 1087–1105 行等待写回后对每 64 行的槽位累加，末带不足 64 行时补齐计数。第 1379–1391 行核对信号为连续设备 INT32、至少 `E × ceil_div(M_pad,64)` 个元素。第 1423–1429 行原样返回 `batch_m_and_done_threshold`。
- 例如 H5120 的 mode 1017 使用 16 行计算 tile 和 512 列有效 N tile，返回 `(64,40)`，mode 1644 返回 `(64,10)`。传给 DeepEP 的 `block_m` 是信号槽行宽，`threshold` 直接使用返回第二项。代码对行宽非 64 或阈值非正整数报错，然后才决定是否发射 combine。没有倍率推算，也没有从设备读回阈值。
- `deepgemm/op_test_legacy/test_deepgemm_masked_w8a8_fp8.py:58–88,186–187` 支持 64 行槽位和 INT32 的存储口径，测试调用的是 FP8 LL，并未检查 W4A8 返回元组。DeepEP `tests_mpi/test_low_latency.py:214–239,397–404` 使用预置的 `(64,10,3)` 与模拟信号，证明参数用法。DeepEP `csrc/kernels/internode_ll.cu:1370–1429` 以 `block_m` 计算槽位，按 `== threshold` 等待每个活跃槽位。传错倍率会让内核一直等待。

本机 Git 对象库缺少 `g6640a7` 和 `gb3e225` 对应的提交，未取得 1204 二进制或同版本 C++。上述返回语义以本地 W4A8 C++ 为证据。本轮没有执行 1204 wheel 的设备代码。

### DeepEP 原生 SBO 的待核实项

1. **专家上限。** 本地 `DeepEP/csrc/kernels/internode_ll.cu:1313–1314` 将 `shared_vaild_signal_prefix_sum` 固定为 40 项，`:1369–1378` 按 `num_local_experts` 写前缀和。目标 384 / 8 = 48 个本地专家，参考实现会写越界。需要同版本 C++ 证实可容纳至少 48 项。
2. **Legacy IPC dispatch 的源索引类型。** 本地 `DeepEP/csrc/deep_ep.cu:1737–1747` 在启用 SBO 时分配 INT64 `packed_recv_src_info`，legacy dispatch 在 `:1881–1897` 请求 `data_ptr<int>()`，而 SBO combine 在 `:1974–1978,2132–2153` 要求和读取 INT64。同版本源码需要证明 dispatch 的生产端也写出 SBO 消费端要求的 64 位布局。
3. **Target/draft Buffer 共存。** `DeepEP/csrc/deep_ep.cu:1940–1945` 要求启用 SBO 的 Buffer 每次 combine 都提供 hook 和信号参数。Target 与原生 draft 的布局必须分别绑定合适的 Buffer。参考 `csrc/kernels/runtime.cu:41–80,107–112` 有进程级 ROCSHMEM 初始化、team 状态和 finalize，需要验证同一 rank 内两个 LL Buffer 的分配、析构、布局切换和显存预算。工厂使用两个不同的缓存键，避免同一对象有两个析构所有者。

插件 `ct_w4a8_overlap.py:18–53` 以经过上述验证的 DeepEP wheel 版本及最大本地专家数作为准入，当前表为空。更改开关本身不能改变原生 ABI。准入前仍用同一个原生 buffer 为 target/draft 服务，也保留 target INT8 wire 和 draft BF16 wire。两处参考代码缺陷是本地 C++ 的静态证据，1204 wheel 是否已有修复待核实。

## 调用链与流依赖

下表的插件路径以 `vllm-hcu/adapter_extension/src/hcu_vllm_das/` 为根，Core 路径相对只读仓库。

| 环节 | 实现 |
|---|---|
| 模型及 MK 工厂 | `models/v41_pcp.py:313–321` 绑定 target CT LL 的 rank-local shared MLP。 `quantization/ct_w4a8_method.py:62–78` 调 `moe/ct_w4a8_runtime.py:145` 构造 `HcuCTLLPrepareAndFinalize`、batched experts 和 Core `FusedMoEKernel`。 `vllm/model_executor/layers/fused_moe/all2all_utils.py:250–280` 通过 `all2all_manager=` 获取 LL Buffer。 |
| Buffer 构造和所有者 | Core `vllm/distributed/device_communicators/all2all.py:327–382` 计算容量、QPs 与 RDMA/NVL 内存并用 handle cache 构造 Buffer。 `dspark_ll.py:58–80,98–152` 复用该 manager 的 kwargs 和 cache。只有准入后的 target 专用 key 传 `enable_combine_overlap=True`。模型入口 clean 与 CT 工厂经同一 policy 取得同一 target Buffer。 |
| Router、dispatch 和共享专家 | Core `runner/moe_runner.py:869–914,598–652` 先检查 aux launch，再跑 gate 和 Top-K。 `ct_w4a8_method.py:84–98` 进入 Core MK。 `moe/ct_w4a8_prepare.py:218–311` 保证 split-phase dispatch。 `dispatch` 模式在 send 后在主流 record event，shared 流 wait 后发射共享 MLP，主流继续 dispatch recv hook。 `aux` 模式利用 Core `runner/shared_experts.py:142–194` 在 gate 前发射并在 routed 路径结束后等待。 |
| GateUp、SwiGLU 和 Down | `moe/ct_w4a8_runtime.py:409–452` 继续用 dispatch 给出的 device counts，保留现有 W4A8 配置选择与激活量化。准入后的 Down 前在主流将持久信号 `zero_()`，随后 record ready event、在主流发射 GEMM 并取得返回元组。GateUp 沿原路径发射。 |
| Combine send、recv 和累加输出 | Core `modular_kernel.py:1458–1487` 调插件 `finalize_async`。 `ct_w4a8_overlap.py:168–223` 用独立 comm stream 等 ready event，传入 dispatch handle、同一 counts、物理 Top-K、signal 及实际元组，按 `return_recv_hook=True` 发射 send。Hook 绑定调用时的 stream（DeepEP `csrc/deep_ep.cu:2003–2009,2131–2174`），所以 recv 也在同一 comm stream 发射，然后记录 done，主流 join。若启用 dispatch shared，MK 返回后 join shared 流并填原输出槽。原生 runner 做最终取值、scaling 和累加。 |

### FULL Graph 生命周期

- 图用已建好 stream/event。每层 `comp_signal` 由 MK 的 `post_init_setup` 分配，跨 forward、桶和 replay 复用。以 EP8、capacity=256 为例，`M_pad=2048`，每层 1536 个 INT32（6144 B）。清零是图内操作。激活、counts、物理路由和清零均早于 ready event。Down 与 combine send 正在两条流上，send 通过槽位完成计数取得写回的数据。
- Comm recv 完成后的 done event 使主流在继续下一层之前等待 send、recv 和输出写入。同一个 Graph 的下一层或下一次顺序 replay 中的清零晚于该 join。主流自己也要完成 Down 后才能越过 join。路由张量、Down 输出、workspace 和 combine 输出由本次 MK forward 持有至相应同步边。此设计使用单 worker 的顺序模型执行，DBO/ubatching 的并行模型调用未准入。
- 两条旁路都在 capture 范围内从主流分叉并回接。加法沿原生 runner 使用 shared 和 routed 输出，不在通信侧读 shared。出现共享回调异常时仍调用已提交的 native recv hook 并收回旁路。新调度没有热路径 `.item()`、D2H 或信号 `torch.zeros` 分配。DeepEP 参考内部的 `global_atomic_counter` 仍由其 C++ 实现管理（`deep_ep.cu:1990–1992`）。
- `zero_copy=False`。 `deep_ep.cu:2178–2189` 的 `get_next_low_latency_combine_buffer` 返回按消息 stride 布局的 BF16 view，`csrc/config.hpp:208–226` 在每行 BF16 数据后预留 scale 区。W4A8 GEMM 要求连续输出（`m_grouped_w4a8_gemm_nt_masked_hipc.cu:1419–1421`），且该 view 跟随 Buffer 的 ping-pong index。当前可用的写入路径是原有 contiguous workspace。
- 候选保留 20 桶 `[6,12,18,24,30,36,42,48,60,72,84,96,108,120,144,168,192,216,240,252]` 的形状与容量语义。CPU mock 覆盖这些桶。HIP Graph 原生捕获、跨 rank 进度和显存占用仍需设备验证。

## 开关与消融

| 比较配置 | `HCU_DSV41_LL_SBO` | `HCU_DSV41_LL_SHARED_OVERLAP` | 本轮 EP8 实际路径 |
|---|---:|---|---|
| 基线 | 0 | off | 原生 LL |
| 仅共享专家 | 0 | dispatch | shared 流与 dispatch recv 并行 |
| 仅 LL-SBO | 1 | off | 记录 wheel 未准入，原生 LL |
| LL-SBO + 共享专家 | 1 | dispatch | 记录 wheel 未准入，仅 shared dispatch |
| 共享专家全程双流对照 | 0 或 1 | aux | 从原生 gate 前发射 shared，等 routed 输出后汇合。SBO 仍受独立准入 |

- `HCU_DSV41_LL_SBO_NUM_SMS` 默认 **3**。当原生 provider 准入后，从 **1、2、3、4、6、8** CUs 扫描，优先比 2、3、4。DeepEP send 以该值作为 block grid 大小，recv 用自身配置。该参数不能保证独占 CU，须检查 stalled wave 和跨 rank 进度。
- Shared 复用 Core 已分配的 aux stream，仅绑定 TP1、无 shared 下投影归约、非 DBO 的 target CT LL MLP。已有禁流或原生排序禁用 overlap 时走原生路径。 `aux` 使用本 checkout 的原生 `maybe_forward_async` 接口。适用于其他 routed backend 的构造件是 stream/event fork-join 和原生 shared 输出协议。
- `combine_wait_recv_cost_stats` 可在后续独立诊断调用接入。原生参考要求 device INT64 `[num_ranks]`（`deep_ep.cu:1984–1987,2147–2148`）。本补丁的常规 Graph 不分配 stats 或读取计数。

## RSIPod 边界

- **共享专家调度可以通过热更新加 FULL recapture 切换。** 所有 DP workers 在同一个无进行中模型 step 的更新事务内部署新 Python。已装 binder 的实例可在 recapture 之前切换 `off/dispatch/aux`。从未安装 binder 的旧实例还需 repair cell 在现有 target model 上调用 `bind_shared_overlap(model)`。方法绑定幂等，旧 prepare 缺少 SBO 字段时使用原生 combine。随后重新录制并发布受影响的 20 个 target FULL buckets，再让 live workload 实际 replay 新图。只更新环境变量或 bytecode 会继续 replay 旧图。
- **SBO 开关属于冷启边界。** `enable_combine_overlap` 进入 C++ Buffer 构造，决定 dispatch handle 类型及 combine kernel。切换 SBO 需要所有 ranks 重建相匹配的 Buffer/prepare、重新准备持久信号并重录图。当前 `num_sms` 在 `post_init_setup` 一次读取，现有代码通过冷建实例改变它。旧图仍持有原 launch 参数，重录后变化才可见。
- 参考本地 RSIPod `8436ba2a7a5c5181abf3893ce32a09995bac9ac9` 的 `docs/kernels-and-graphs.md:267–283,375–382`。需在授权环境核对全 rank transaction receipt、worker PID、recapture 桶和更新后真实请求。仅有 capture witness 不足以证明已在线 replay。

## 离线验证与后续 8 卡

补丁由 lane 的 tracked diff 和新增文件生成。已通过 `git diff --check` 和针对主仓 `91d593c` 的 `git -C <主仓 vllm-hcu> apply --check <vllm-hcu.patch>`。adapter-das 无代码改动。两棵主仓工作区均保持干净。

`test_tra108.py` 使用真实 Core MK prepare/finalize、LL 原生回退、runner shared 生命周期和插件调度的 Python 函数体，替换厂商 Buffer、GEMM、activation 和 GPU stream。用 PyTorch CPU tensor 对拍 20 桶 × 6 组合，检查事件依赖、前一轮 recv 到下一轮清零、原生 cache 路由、旧实例字段缺失、异常清理、容量拒绝、阈值透传和输出逐元素相等。8 项测试通过，使用 Python 3.11 与本地缓存的 PyTorch 2.12.1+cpu。测试脚本已通过 `python3 -m py_compile`。

```bash
# 产物目录。需要 Python 和 PyTorch，可用 --plugin / --core 指向其他 checkout
python3 -m py_compile test_tra108.py
python3 test_tra108.py
# 后续获准使用单卡时运行。另需 Triton
python3 test_tra108.py --cuda --device 0
```

可选设备测试用真实 CUDA/HIP streams、Triton release/acquire 信号 mock 和 Graph replay。对 20 桶及 6 组合分别录制，按正序、逆序与交错顺序反复改变输入并对拍，检查信号等待超时和 PyTorch 峰值 reserved 显存 < 2 GiB。本轮纯离线，未运行 `--cuda`。

1. 先在独立授权环境确认 1204 两个 wheel 的确切构建和源码。对 DeepEP 查清 48 项容量、INT64 legacy dispatch 产物和两个 LL Buffer 共存。对 DeepGEMM 至少对拍 mode 1644、16 行聚合和非整 64 行末带，验证返回的 `(64,threshold)` 与 device signal。检查 zero/partial/full counts，跨 rank 用 timeout，确认没有轮询 hang。依据同版本证据确认是否可加入准入表。
2. 在固定 TP1/DP8/EP8、dspark5、budget 256、20 个 FULL 桶及已有 IPC 参数下，先测基线和两种仅 shared 模式。先做同轮精度，覆盖全部桶、DP 长度不均、空 expert、目标/draft 交替及 repeated replay。保存完整 164 条 HumanEval 输出、每请求 token IDs 与可见文本、completed/failed 及输出 token 数。原生准入通过才增加 SBO 两个组合。
3. 精度通过后，用同一 workload、seed、warmup 与样本量测无 profiler 的 P95 TPOT。另开同口径 profile，按 graph correlation 分开 target/draft，确认 dispatch 和 shared 的旁路、Down 与 SBO send 的实际重叠、尾部 join、device occupancy 及 8 rank 到达差。原始 target 比较 `65.612 ms` 与 80 次 dispatch、80 次 combine。记录各 rank 的 capture、replay 和显存高水位。
4. 用 RSIPod 更新事务演练共享模式切换，提交后验证旧请求状态和新请求确实进入新 Graph。带 SBO 的冷启验证记录 Buffer cache 数量、每 rank 内存、退出是否能同时销毁 target/draft Buffer。

[vllm-hcu.patch](vllm-hcu.patch) · [test_tra108.py](test_tra108.py)
