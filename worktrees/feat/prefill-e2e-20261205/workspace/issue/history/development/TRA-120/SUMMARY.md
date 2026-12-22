STATUS: READY_FOR_8GPU

# TRA-120 · PCP8 步首集合通信合并

两个基线 trace 的全部 9 个有效 target 步都有同一对连续通信。Engram L1 和 L14 在 decoder 前分别收集 int32 hash ID；两个输入来自同一次 n-gram 计算，在同一个 PCP8 组上交换，首个消费者在两次准备之后。插件补丁将这两笔合成一笔。按首个 6,656-token 基线步的实际发射序列，替换后步首元数据 gather 为 10 → 9。前 8 笔中 7 笔来自 Core，1 笔来自 adapter 的 CR2 环形缓存。

8 个真实 CPU/Gloo 进程已对比冻结基线、关闭开关和默认开启三条路径。两个 trace 规模的 hash 交换均为 **2 → 1**。没有公共 descriptor 且至少一个 rank 有行时，长度和 hash 交换合计 **4 → 2**。GPU 延迟和端到端收益尚待实测。[补丁](vllm-hcu.patch) · [逐笔通信记录](rank0_collectives.tsv) · [测试脚本](test_tra120.py) · [Gloo 输出](test_tra120.log)

## 采样与计数

| Rank 0 基线 | Async scheduling | 非空 target 步 | all_gather | broadcast | all_to_all | all_reduce |
|---|---|---:|---:|---:|---:|---:|
| [12-08 WVzNWl](../../../../ifb/p/test_prof_p/20261208_205917_WVzNWl/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796734982666369694.pt.trace.json.gz) | 开 | 4 | 244 | 151 | 8 | 0 |
| [12-07 MYAbb6](../../../../ifb/p/test_prof_p/20261207_134443_MYAbb6/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796623038684731380.pt.trace.json.gz) | 关 | 5 | 305 | 184 | 10 | 0 |

两次实际服务日志分别记录了 `async_scheduling=True/False`。配置为 TP1、DP1、PCP8、EP8、eager、LayerSplit、SWA bounded replay、DSpark 5 个 speculative token。12-08 的第 2 个 execute 标记为空步，没有发起集合通信。每个有效步都是 61 次 gather。按候选每步替换一对推算，两个窗口分别为 244 → 240 和 305 → 300；这是调用次数推算。[12-08 服务日志](../../../../ifb/p/test_prof_p/20261208_205917_WVzNWl/vllm_server.log) · [12-07 服务日志](../../../../ifb/p/test_prof_p/20261207_134443_MYAbb6/vllm_server.log)

两份 trace 都带 Python 栈。逐笔从同线程 `nccl:*` 范围找到包围它的 `record_param_comms` 与 Python 调用栈，再用通信记录的 External id 匹配实际 `ncclDevKernel_Generic_4`。逐项核对 kernel 的 Seq、PG、操作、dtype 和进出元素数，共 403 + 499 = **902 笔**，均为 PG 35，成员为 rank 0–7，源码取组为 PCP。没有以 kernel 名字、持续时间或任意字节阈值筛掉记录。两份 trace 的 Python 栈中均未找到 `all_gather_object` 或对象广播。范围限于 trace 可观测的集合通信，DeepEP 专用 kernel 不计作 NCCL 调用。

下表同时给出三种 38 ms 窗口的笔数。CPU 发射和 GPU 开始时间以 host `execute_context_*` 入口为零点；最后一列以该步首个计算 kernel 为零点，按 CPU launch correlation 归属到具体步，排除了 async 中上一批尚在执行的 kernel。步末 `sample_tokens` 的事件计入产生这次采样的 execute 步。逐笔表同时保留三个时间坐标、kernel 时长、stream、序号、消息大小、源码与调用栈。

| Trace / 步 | 请求数 / 本步总 token¹ | 全步 Seq（含采样） | 层前 10 笔 Seq | Engram 两笔 Seq | 采样两笔 Seq | 全步笔数 | CPU <38 ms | GPU <38 ms | 相对首 kernel <38 ms |
|---|---|---|---|---|---|---:|---:|---:|---:|
| 12-08 / 1 | 1 / 6656 | 2952–3047 | 2952–2961 | 2960、2961 | 3046、3047 | 96 | 13 | 13 | 15 |
| 12-08 / 2 | 0 / 0 | — | — | — | — | 0 | 0 | 0 | 0 |
| 12-08 / 3 | 5 / 32768 | 3048–3162 | 3048–3057 | 3056、3057 | 3161、3162 | 115 | 7 | 5 | 9 |
| 12-08 / 4 | 6 / 32768 | 3163–3258 | 3163–3172 | 3171、3172 | 3257、3258 | 96 | 7 | 0 | 15 |
| 12-08 / 5 | 6 / 32768 | 3259–3354 | 3259–3268 | 3267、3268 | 3353、3354 | 96 | 7 | 0 | 15 |
| 12-07 / 1 | 1 / 6656 | 57785–57880 | 57785–57794 | 57793、57794 | 57879、57880 | 96 | 13 | 13 | 15 |
| 12-07 / 2 | 5 / 32768 | 57881–57995 | 57881–57890 | 57889、57890 | 57994、57995 | 115 | 9 | 9 | 10 |
| 12-07 / 3 | 6 / 32768 | 57996–58091 | 57996–58005 | 58004、58005 | 58090、58091 | 96 | 7 | 7 | 10 |
| 12-07 / 4 | 6 / 32768 | 58092–58187 | 58092–58101 | 58100、58101 | 58186、58187 | 96 | 7 | 7 | 10 |
| 12-07 / 5 | 6 / 32768 | 58188–58283 | 58188–58197 | 58196、58197 | 58282、58283 | 96 | 7 | 7 | 10 |

¹ 请求数与总 token 来自 execute 标记。例如 5 / 32,768 表示 5 个请求合计 32,768 token。

## 步首逐笔归因

下表每行是一笔发射，两份 trace 首个 6,656-token 步按实际顺序对齐。时间为实际 GPU kernel 开始距 host 步首的毫秒数。输入 shape 按单 rank 表示，元素数和类型取自通信记录，逻辑维度依据代码还原。所有行的通信组均为 PCP8 / PG 35。AG 表示 all_gather。行号指冻结基线；Core 路径从其 `vllm/` 包开始，插件路径从 `hcu_vllm_das/` 开始，adapter 路径从 `hcu_adapter/` 开始。

| 顺序 | Seq (12-08 / 12-07) | GPU ms (12-08 / 12-07) | 操作和输入 | 发射源码、依赖与归属 |
|---:|---|---|---|---|
| 1 | 2952 / 57785 | 10.153 / 8.959 | AG int64[832] | Core 不可改。主批 SWA builder 的 `cm.positions` → `metadata.cache_positions`，`models/deepseek_v41/sparse_mla.py:93`。 |
| 2 | 2953 / 57786 | 11.318 / 10.143 | AG int64[832] | Core 不可改。下一次 SWA builder 调用，同一源码行。逐笔 trace 可确定发射者，不能据相同 shape 判定两个张量别名。 |
| 3 | 2954 / 57787 | 12.082 / 10.956 | AG int64[832] | Core 不可改。`sparse_mla.py:238`，本地 block table、seq lens、slots 先产生压缩 slot mapping，再恢复跨 rank 的 MLA cache 坐标。 |
| 4 | 2955 / 57788 | 12.793 / 11.719 | AG int64[832] | Core 不可改。`v1/attention/backends/mla/indexer.py:1455` 收集 indexer 自己的 compressed-slot buffer。 |
| 5 | 2956 / 57789 | 16.135 / 15.069 | AG int64[2048] | Adapter 可控。`kernels/pcp_dspark.py:103`，各 chunk 的环尾 (block, position) 编码成 key（空位 -1），一次扁平交换后 stable sort，生成 `ring_write_slots / prev_row_indices`。该准备只有一笔。 |
| 6 | 2957 / 57790 | 18.220 / 17.346 | AG int64[4,128]，dim 1 | Core 不可改。`models/deepseek_v41/nvidia/model_state.py:714` 先裁剪 replay 并 pad slots，再按列收集。EP 开启，:719 的 uint8 padding gather 分支未走。插件的 `FixedHTReplayModelState` 调用 super。 |
| 7 | 2958 / 57791 | 19.573 / 18.709 | AG int64[128] | Core 不可改。裁剪后重建 SWA metadata，`sparse_mla.py:93` 的 replay positions。 |
| 8 | 2959 / 57792 | 21.574 / 20.718 | AG int64[128] | Core 不可改。下一次 replay SWA build，同一源码行。主批和 replay 使用不同的行域。 |
| 9 | 2960 / 57793 | 23.050 / 22.214 | AG int32[832,24] | 插件可控。`v41_engram.py:146`，L1 哈希来自 Core `amd/model.py:760–768` 的同一批 hash 输出，在进入 decoder 前做表查询。 |
| 10 | 2961 / 57794 | 23.625 / 22.834 | AG int32[832,24] | 插件可控。同一循环、同一组、同一行数，L14 的 hash 与 L1 同时就绪。合并第 9、10 笔。 |
| 11 | 2962 / 57795 | 27.354 / 26.313 | AG BF16[832,512] | Adapter `kernels/pcp_fork.py:510`。层内得到 KV 后收集，供 RoPE / SWA 插入使用。 |
| 12 | 2963 / 57796 | 27.906 / 26.760 | broadcast uint8[74752] | 插件 `v41_pcp_layer_split.py:112` → `dsa_cache_layer_split.py:564`。由 SWA owner 发出物理页，依赖已写好的 cache。 |
| 13 | 2964 / 57797 | 37.057 / 35.172 | all_to_all BF16[6656,3,256] | 插件 `v41_engram.py:168`，L1 的已查表 head 分片送至目标 rank，依赖第 9 笔的查询结果。 |
| 14 | 2965 / 57798 | 40.523 / 38.609 | AG BF16[832,512] | 下一层的 SWA KV，同第 11 笔。若以首 kernel 为零点，两份 trace 均在 38 ms 内。 |
| 15 | 2966 / 57799 | 40.850 / 38.972 | broadcast uint8[74752] | 下一层的 SWA 页，同第 12 笔。以首 kernel 为零点同样在窗口内。 |

其他 32,768-token 步沿用前 10 行顺序，主批每 rank 4,096 行，L1/L14 各交换 int32[4096,24]。5 请求和 6 请求步的 replay 行数分别为 640、768；第 6 笔对应 [4,640]、[4,768]，第 7/8 笔对应 [640]、[768]。第 5 笔各步都是 2,048 个元素，符合 `min(本地物理行数, 2 × max_num_seqs) × ring capacity = 256 × 8`。以上表格的序号区间与前 10 行一一对应。每个窗口内进入 decoder 的后续发射也全部列入 TSV。

## 整步其余通信和条件分支

| 调用点（冻结基线） | 实际内容、依赖及是否可合并 |
|---|---|
| 插件 `dsv41/prefill_tra80_79.py:193`，Core `v1/worker/gpu/pcp_manager.py:836` | 每个有效步末尾恰好两笔 PCP8 AG。先取采样 hidden，BF16[R,5120]，R = 1/5/6；后在 draft workspace 投影，再收集 DSpark context，BF16[T,5120]，T = 832/4096。后一笔受采样与 draft 路径约束，均为 activations。两笔 Seq 见整步表。 |
| Adapter `kernels/pcp_fork.py:510`；Core `models/deepseek_v41/compressor.py:355` 及 `attention.py:919` | 层内分别发出 BF16[T,512] 的 KV、FP32[2048,1024] 的 CR2 前驱值和 BF16[T,512] 的 latent。KV 依赖投影，latent 依赖 compressor 处理。T 随主批和裁剪后的 replay 改变。 |
| Core `models/deepseek_v41/attention.py:717,737` | replay cut 的 `forward_kv` 先收集 SWA KV，随后计算并收集 latent。调用栈来自插件 `v41_pcp_layer_split.py:87`，两笔实际发射在 Core，各 BF16[T,512]。 |
| 插件 `v41_pcp_layer_split.py:37,112,139,153–154` → `dsa_cache_layer_split.py:564` | indexer、SWA、压缩 KV 走各自 cache 写入及 owner 选择。每次按接收槽有效性和页计划发送 uint8[rows × width]。两份窗口内合计 72 笔 indexer、227 笔 SWA、36 笔 compressed 页广播。全部可在 TSV 按 field 查到。 |
| 插件 `dsa_cache_layer_split.py:529` | 缺少全局页计划时，PCP device group 先 MAX all_reduce uint8[num_blocks] bitmap，再从 union 和错误位决定页数、列分块和 broadcast；两次操作有数据依赖。基线窗口里这笔 reduce 为零。 |
| 插件 `v41_engram.py:131,146,168,173` | 无公共 descriptor 时，PCP 先收集 int64[1] 行数，再以全组最大值 pad hash。两层可共享一次长度交换。slot 为 0 时所有 rank 共同跳过 payload。两个层内 BF16 head all_to_all 各有自己的消费者。TP1 下 TP head gather 不发射。 |
| 插件 `static_eplb_runtime.py:436`、`dsv41/w4a8_profile.py:152` | 前者在绑定 expert placement 时于 EP **CPU** 组校验 plan fingerprint；后者是跳过 attention 的 dummy profile 专用 PCP hidden-state reduce。两者均未出现在目标步。 |
| 其他已核对入口 | 插件 `v41_pcp.py` 绑定 adapter classes；`models/dsv41_pcp.py` 为注册模型别名。Adapter `pcp_fork.py:399–407` 的两个 backend 沿用 Core builder，仅声明 supports_pcp。`pcp_dspark.py` 插件 facade 指向 adapter；`pcp_dspark_draft.py:14–36` 保留 draft attention PCP1、MoE 使用 target PCP/EP 的配置。FP4 indexer、Q RoPE、inverse RoPE 的相关执行路径做本地索引、打分或旋转，层间通信仍由上表的 KV/cache owner 发射。 |

## 补丁边界与等价性

默认开关为 `VLLM_HCU_PCP_PACK_ENGRAM_HASHES=1`，建模前各 rank 设为 `0` 即走逐层基线；开关在构造时读取。绑定限于 PCP8、恰有两个本插件 Engram 的 target backbone 和已核对的 native forward 源码指纹。不可识别的 forward、层数或实现沿用原路径。源码改动都在插件拥有的模型与 Engram 内。[模型入口](../_lanes_20261210/TRA-120/vllm-hcu/adapter_extension/src/hcu_vllm_das/models/v41_pcp.py) · [合并实现](../_lanes_20261210/TRA-120/vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_engram.py)

第一个 prepare 暂存本层 hash 视图，第二个 prepare 沿列拼成 contiguous int32[T,48]。交换前沿原策略确定 slot，用 -1 填充实物行数不足的 rank。一次 dim-0 gather 得到 [8 × slot,48]，按原列宽切回后，各 rank 的第 r × slot + t 行均来自 rank r 的第 t 行。原生 `ParallelEngramEmbedding.lookup` 读取两个 stride，按原层序查表；hash 全程不做数值转换。两个 staging buffer 分别检查容量，两层的 prepared state 均恢复为本地 (count, slot)。待合并视图属于单次 target forward，第二次 prepare 后即释放，在异常和嵌套调用时通过 ContextVar token 恢复外层状态。主批、replay 与异步续段之间没有按地址或尺寸命中的缓存。

首步每层 hash 输入为 79,872 字节，合并后单 rank 一次发送 159,744 字节，payload 字节总数相同。首步基线两笔 kernel 分别约 44、46 μs（12-08）与 45、45 μs（12-07），其中包含通信等待。打包开销、跨 rank 等待与新 kernel 的耗时需要上卡测量，不能从旧 kernel 时长相减得出。

## CPU 验证和冻结文件

- `nmz30 / vllm_033_1126_laibao`，PyTorch 2.13.0，8 个 Gloo 进程，使用 CPU tensor；每个 rank 均断言 CUDA 未初始化。测试直接从 `git show f201e578738e91df54327605083b72c86379ef74` 加载原 Engram，与同一输入下的开关关/开比较。默认值测试显式删除环境变量。
- 测试执行容器安装的 Core target forward 及其真实逐层 prepare 循环、插件 prepare/embed、adapter CR2 builder、DSpark draft forward 和带页计划的 LayerSplit 传输。哈希生成、权重查表与 decoder 算子使用 CPU 替身，async 用相邻且更换内容和长度的 forward 输入复现。覆盖 832/4096 行、部分和全部空 rank、变长与混合 query、replay padding、共享 cache 槽被 indexer 覆盖后重传、target/draft/target 切换、两层 prepare 中间异常后的下一步。
- 验证逐 rank 的 hash 字节与独立 rank-major oracle、(count, slot)、BF16 收到的 head 数据、CR2 三个字段和 collective 完整有序列表。9 个 target 用例合计 Engram AG **22 → 11**。replay 例的 1 次 CR2 AG、2 次 head all_to_all 和 3 次真实页 broadcast 顺序与结果一致。另跑既有 Engram 回归，**28 passed，44 deselected**。[八 rank 日志](test_tra120.log) · [既有回归日志](test_engram_regression.log)
- 代码基线为 `vllm-hcu f201e578738e91df54327605083b72c86379ef74`、`adapter-das c9f2d194d71739e0e6ea4e8593be503c64f2cddd`。只读 Core 对照版本为 `c440c089fe9621c5b03e1618cf86a13e95de8bf1`。容器实际 target forward 的 SHA-256 为 `2dcf7130c85351422e33be57ae9d639e72e995caa87ed9d94f99cc75d5136304`，与候选识别条件一致。
- 冻结补丁只涉及两个已跟踪的插件文件。隔离仓 `git diff --check` 及指定父 worktree 的 `git apply --check` 均以 0 退出。Adapter 隔离仓无 diff。补丁 SHA-256 为 `3cd50e11c4a35d73403c86e4fb131213449fd118156210eaf8b0aec48179d819`。

在宿主机复现（`test_tra120.py` 从冻结目录自动找到隔离 checkout），或仅检查补丁可应用性：

```bash
P=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205
OUT="$P/workspace/issue/history/development/TRA-120"
ssh nmz30 "docker exec -e HIP_VISIBLE_DEVICES='' -e CUDA_VISIBLE_DEVICES='' -e GLOO_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 vllm_033_1126_laibao bash -c 'export LD_LIBRARY_PATH=/public2/home/laibao/hyhal-lib-share:\$LD_LIBRARY_PATH; HIP_VISIBLE_DEVICES=\"\" CUDA_VISIBLE_DEVICES=\"\" timeout 420 python -B -u $OUT/test_tra120.py'"
git -C "$P/vllm-hcu" apply --check "$OUT/vllm-hcu.patch"
```
