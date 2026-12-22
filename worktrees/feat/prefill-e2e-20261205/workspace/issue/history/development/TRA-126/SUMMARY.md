STATUS: READY_FOR_8GPU

# TRA-126 · 32K Prefill 的 FP4 query RoPE

交付一项默认开启的 vllm-hcu 优化。六请求、32768 token 的 rank0 满步里，8 次 BF16 query RoPE 合计从 **88 个计算核 + 8 次 DtoD** 降为 **8 个计算核**。按该步实际形状加权，nmz30 单卡微基准预计每步少 **1.75 ms**。验证范围为算子数值和局部计时，8 卡端到端收益待测。当前 PCP8 + Layer Split 栈存在显式 eager 门禁，32K 局部图仅有代码级可行性结论。

## Trace 和统计口径

使用指定目录 `workspace/ifb/p/test_prof_p/<run>/torch_profiler/` 下的原始 rank0 Chrome trace。主样本 WVzNWl 文件后缀为 `1796734982666369694.pt.trace.json.gz`，对照 c2yeyp 后缀为 `1796733821953861209.pt.trace.json.gz`。两个 run 都在 nmz10，用 eager、PCP8/EP8、async scheduling、固定容量 W4A8 HT、前缀命中负载。每份均有三个 32K CPU annotation，依次为 `execute_context_5(32768)_generation_0(0)`、两次 `execute_context_6(32768)_generation_0(0)`。下表的 5 和 6 是请求数，序号 0–2 是满步在各自 trace 中的先后次序。

[提取脚本](build/extract.py) 以 CPU annotation 内的 HIP 调用为起点，按 correlation 关联 rank0 的 GPU 活动，在同一 host 线程取嵌套 Python 和 ATen 栈。包含流 101 和 202。异步排队使得单纯按 GPU 时间戳截窗会漏算本步工作、混入之前的采样。例：WVzNWl 第一个六请求窗口内有 58 个设备活动来自窗口外发起的调用，已逐条检查并剔除。[窗口及检查输出](build/windows.log)

| Run | 满步序号 / 请求数 | CPU annotation ms | 计算核及 memcpy 次数 | GPU 累加 ms | rotate 活动次数 / GPU ms |
|---|---:|---:|---:|---:|---:|
| 205917_WVzNWl | 0 / 5 | 526.708 | 4071 | 674.761 | 96 / 2.411 |
| 205917_WVzNWl | 1 / 6 | 530.089 | 4284 | 656.833 | 96 / 2.481 |
| 205917_WVzNWl | 2 / 6 | 541.707 | 4288 | 657.629 | 96 / 2.497 |
| 203631_c2yeyp | 0 / 5 | 504.468 | 4071 | 657.620 | 96 / 2.387 |
| 203631_c2yeyp | 1 / 6 | 2435.466 | 5189 | 810.913 | 96 / 2.456 |
| 203631_c2yeyp | 2 / 6 | 2261.146 | 5193 | 744.460 | 96 / 2.463 |

第一个六请求步，两流的 GPU 活动区间取并集，WVzNWl 为 614.15 ms，c2yeyp 为 769.96 ms。下面按 GPU 活动时长求和；跨流重叠因此可以重复计时。两次历史运行间的差异含其它路径变化，不能用来估算本补丁的收益。

## 非 TC 小算子排名

以各 trace 第一个六请求满步为例。按主 trace 累加时长排序，同列给出调用次数；没有单核时长截断。按设备符号和 host 栈识别 GEMM、稀疏 attention、MQA logits 和含 GEMM 的 mHC 主核，另列通信。这里使用功能分类，未采集硬件 TC 指令计数。每个活动在下表只进一行。Memcpy 优先按传输方向计数，因而下方 clone/contiguous 行仅含实际计算核。普通 CPU view 没有 GPU 调用。六个窗口的完整分组和每个 leaf 的原始符号可复核。[统计表](build/rank.tsv) · [分组明细](build/dispatch_groups.tsv) · [分类脚本](build/rank.py)

| 设备活动族 | 主 trace 次数 | 主 GPU ms | 对照次数 | 对照 GPU ms |
|---|---:|---:|---:|---:|
| Indexer TopK / candidates | 485 | 27.530 | 485 | 27.778 |
| HT expert layout / permute | 200 | 25.670 | 200 | 25.654 |
| RoPE / RMSNorm + insert | 259 | 24.479 | 259 | 23.202 |
| INT8 input quant | 291 | 23.808 | 291 | 23.746 |
| activation / gated quant | 80 | 23.598 | 80 | 23.745 |
| mHC reduce / mix / post | 171 | 17.558 | 171 | 17.546 |
| KV / selector / page gather | 320 | 13.025 | 335 | 13.219 |
| other elementwise | 469 | 5.118 | 471 | 5.056 |
| Memcpy DtoD | 239 | 3.587 | 239 | 3.397 |
| indexed movement | 68 | 2.890 | 207 | 24.823 |
| Fill / sentinel | 473 | 2.888 | 608 | 3.406 |
| Engram hash / lookup / gate | 4 | 2.853 | 4 | 2.869 |
| other reductions / metadata | 140 | 2.278 | 144 | 2.244 |
| MoE router / EPLB | 80 | 2.189 | 80 | 2.012 |
| contiguous materialization | 8 | 1.554 | 8 | 1.548 |
| dtype/device conversion | 59 | 0.949 | 59 | 0.939 |
| cat / stack | 18 | 0.712 | 18 | 0.716 |
| clone kernel | 4 | 0.563 | 4 | 0.561 |
| other copy_ kernel | 10 | 0.243 | 10 | 0.227 |
| Memcpy HtoD | 15 | 0.172 | 186 | 0.894 |
| Memcpy DtoH | 0 | 0.000 | 298 | 14.917 |
| Main GEMM / attention | 637 | 313.735 | 637 | 311.649 |
| Collective + notification | 254 | 161.435 | 395 | 280.767 |

主 trace 按次数排列，前五个非通信、非矩阵主核族为 TopK/candidates 485、fill/sentinel 473、其它 elementwise 469、KV/selector/page gather 320、INT8 input quant 291。小核较多的路径并不都能从当前基线上再次删除。

| 路径 | 当前 trace 或源码证据；本次收益归属 |
|---|---|
| FP4 reader / TopK | 主步 reader 全栈 1191 次、61.241 ms，包含 logits 主核。reader 内有 127 次 zeros_like fill、127 次回写 DtoD。选块属 TRA-119。query RoPE 在调用 reader 前完成，独立计数。 |
| 旧 routed W4A8 HT 与 MegaMoE | trace 执行的是 modular HT。其 routed 专用栈共 760 次、252.964 ms，含 GEMM、dispatch/combine、scatter/gather、clamp+quant 以及 receiver 的 40 次 DtoD（1.233 ms）。W4A8 Mega 的 `MegaKernel.apply → W4A8MegaExperts.run → stage/launch` 替换旧路径。新路径有自身的 staging/IPC 成本，252.964 ms 不能记为净节省。router/EPLB、独立 shared experts 与输出合并需分别核算，例如 router 中的 dtype copy 40 次、0.471 ms；FP4 query RoPE 不经过这些路径。 |
| PR 4a / 4b | 基线上有 contiguous 压缩 KV admission、同源 selector 复用、FlashMLA 输出 storage swap 和 sparse KV dequant（`5ae09b1/385c3a7/98a9ba8/d36698c/8262ddc`）。匹配的 dense gather、重复 selector 构造和结果拷贝已被替代。主步 `try_sparse_dequant_compressed` 仍有 212 个活动、9.368 ms，包含 40 次 DtoD；`mla_sparse_prefill_dtk.try_prefill` 仍有 20 次 DtoD、1.059 ms，输出别名检查失败时保留 copy。页交换 scope 在主步 69 次、19.799 ms，对照达 937 次、168.878 ms。此差值不归本补丁或任何单独 PR。 |
| PR 5 | 基线 `0de1f85` 按 N 分割 compressor 投影。主步 `_try_split_n` 的 3 次投影留下 6 次 mm 和 3 次 cat，合计 1.159 ms，其中 cat 约 0.080 ms。 |
| PR 6 / PR 1 | 基线 `efcff01` 等实现按需 compact sample restore、rank-local projection 和 gated prompt packing；`prefill_runtime.py` 有 typed UVA 写入。sample/RPC 与本表的模型执行窗不同，且 long-prompt RPC pack 遇到 async scheduling 会回退。PR 1 对应基线 `f201e57`，改变 scheduler continuation 和 host 页规划。两者均不消除 `forward_q` 内这 8 次 RoPE，也没有给它们虚列旧 baseline 的收益。 |
| Engram | 主步完整 scope 17 次、9.921 ms，其中 projection 2 次 4.850 ms，lookup 2 次 1.870 ms，post-WKV 2 次 0.983 ms，all-to-all 2 次 1.270 ms。另有 embed 中 reshape/clone 2 次 0.471 ms、prepare 中 contiguous 2 次 0.021 ms。没有把通信、矩阵计算或已融合 gate 当作可删除的搬运。 |
| norm / quant 周边 | `_C::rms_norm` 82 次、4.611 ms；两类 inverse RoPE 共 80 次、11.686 ms；它们各自已有专用核。独立 `FillFunctor` 346 次、2.202 ms，含旧 HT permute 的 80 次和 reader 的 sentinel；473 次 fill 类还含 127 次 logits 专用填充。对这些路径无整组删除依据。 |

## 实现及回退

仅修改 vllm-hcu。将 `Fp4Indexer.forward_q` 导入的 `rotate_bf16` 接到新模块 `hcu_vllm_das/fp4_query_rope.py`。原 BF16 旋转函数继续作为 fallback。官方 packed query、scales、weights 及 TopK 消费者沿用原实现。

每个 Triton program 负责一个 token 的 8 个头。单次 dispatch 直接复制前 64 个 BF16 通道，从 FP32/BF16 表取出 cos/sin，在 FP32 中旋转末 64 个通道，写入独立连续 BF16 输出。禁用 FP contraction 以保留 eager 四次乘法各自的 FP32 舍入。默认开关 `VLLM_HCU_FUSED_FP4_QUERY_ROPE=1`，设为 `0` 可回退。仅命中连续 ROCm BF16 [T,32,128]、512 ≤ T ≤ 4096、合法布局的同设备位置和表；需 autograd 的输入走 eager。位置合法性沿用同一调用中已消费相同 positions 的 packed query kernel 契约。

主步 96 个活动分解为 32 mul、8 add、8 sub、8 gather、16 dtype copy、8 stack/cat、8 clone DtoD 和 8 次旋转后缀回写。该局部链合计 2.481 ms。每次 11 个计算核 + 1 次 DtoD 变为 1 个核。每步少 80 次计算核启动、8 次 DtoD。

## nmz30 GPU 3 单卡对拍与计时

GPU 为 BW1100/gfx938 64 CU，容器 `vllm_033_1126_laibao`，PyTorch 2.13.0 / HIP 7.2.26365。测试在读取 `hy-smi --showpids` 后运行，子进程断言 `HIP_VISIBLE_DEVICES=3` 且只可见一张卡；结束后复查无 HCU 3 KFD 占用。无 profiler 的 GPU event 包住一次完整调用，包含流内可能的发射间隙；每边热身 10 次，交替顺序各采 41 次取中位数。独立 profiler 仅用于数 dispatch。候选直接从隔离仓导入并核对文件路径。固定 seed 126，随机 query、位置和表，包含首尾及重复位置；输出用 BF16 的 int16 bit pattern 逐项比较，检查新输出连续、无输入别名、输入未改写，另对拍非连续 Q fallback。

| T × 32 × 128 | 表 / positions | eager median GPU ms | fused median GPU ms | 每次计算核 + memcpy | 对拍 |
|---|---|---:|---:|---|---|
| 640 | FP32 / int64 | 0.156800 | 0.068480 | 11+1 → 1+0 | bit-exact PASS |
| 768 | FP32 / int64 | 0.180000 | 0.076960 | 11+1 → 1+0 | bit-exact PASS |
| 4096 | FP32 / int64 | 0.570879 | 0.158560 | 11+1 → 1+0 | bit-exact PASS |
| 768 | BF16 / int32，额外覆盖 | 0.198880 | 0.079200 | 13+1 → 1+0 | bit-exact PASS |

历史 trace 未开 record_shapes。每个 token 的 query 为 32×128×2 字节；用每次 clone 的传输字节数除以 8192，得到六请求步 3×4096 + 5×768，五请求步 3×4096 + 5×640。这个乘数是 indexer 调用频次。六请求步逐形状加权的局部时间为 2.613 → 0.860 ms（差 1.752 ms），五请求步预计少 1.679 ms。均为局部投影，未测端到端 TTFT、吞吐或 8 卡输出精度。

复现命令在本目录执行 `bash build/run-gpu.sh`，脚本在 GPU 3 已占用时退出，编译缓存放在本 lane 的产物目录。[验证脚本](test_tra126.py) · [原始输出](test_tra126.log) · [运行入口](build/run-gpu.sh) · [结束占用记录](build/gpu-after.log)

## 32K Piecewise CUDAGraph 审计

**当前配置无法直接开启整步或自动 piecewise 捕获。** 可先划出纯设备计算的小段；是否值得 capture 要在实现分段、固定存储并验证 replay 后单独衡量。主 trace 的服务脚本明确设置 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`、`--enforce-eager`，初始化日志为 `CompilationMode.NONE / CUDAGraphMode.NONE`，capture sizes 为空。

| 环节 | 源码拦截点及具体影响 |
|---|---|
| 构造阶段 | vllm-hcu `dsa_cache_layer_split.py:189` 对非 eager 直接报错。adapter-das `kernels/pcp_fork.py:314` 和 `features/dsv41/fp4_indexer.py:137` 对 PCP8 要求 eager。该 indexer 的通用 piecewise admission 无法覆盖前面的 PCP8 专项门禁。 |
| MegaMoE | vllm-hcu `moe/dsv41_megamoe.py:34` 在配置阶段要求 eager；`MegaExperts.run:257` 在 capture 中直接报错。W4A8 `dsv41_w4a8_megamoe.py:136` 按 batch descriptor 和容量调用 short tile、super 或多 tile，最终都经过该检查。IPC/barrier 要求空 rank 也参加。需将 routed experts 和通信放在图段外并保证各 rank 相同顺序，只放开开关会遇到双重门禁。 |
| 页规划与交换 | `dsa_prefill_runner.py:59,160,186` 在 CPU 依据请求、replay、prefix 和页表构造并上传页列表。命中 host 计划能避免慢路径的 DtoH；fallback `dsa_cache_layer_split.py:367,418,441,530` 有 GPU tensor 到 CPU、tolist、bitmap DtoH 后 nonzero/item；`_broadcast_pages:542` 依页数动态分块、创建 storage view 并 collective。保持这些逻辑 eager，或在图外构建固定容量的 device buffers，每次重放前更新有效长度和内容。 |
| 稀疏注意力与 compressor | `dsv41/prefill_workspace.py:351` 和 `dsv41/sparse_kv_dequant.py:137` 捕获中放弃 selector 复用 / sparse-dequant 快路。前者 436–439 读取 CPU 元数据列表，列表本身没有 DtoH，但它决定了本次 plan。adapter `mla_sparse_prefill_dtk.py:26` 禁止 capture 中 swap output storage；vllm-hcu `dsv41/compressor_gemm.py:272` 放弃 Split-N。直接 capture 可能改变后端或重新引入 copy，不能沿用 eager 收益。 |
| indexer / Engram | FP4 reader 的 `prefill.chunks`、row_start/end、候选宽度和 gather 重用随请求而变。`v41_fp8_indexer.py:94,398,543` 已有 split 注册、eager break 和 unsafe tag。Engram `v41_engram.py:118` 无 batch descriptor 时从 counts 上调用 any/max.item()；有 descriptor 可跳过该同步，仍需处理 host staging、all-gather/all-to-all 和有效行数。 |
| 可先验证的局部段 | 从 `forward_q` 中已投影好的 Q 到这次融合的 BF16 query：固定 Q/positions/table/output 地址及 dtype，先编译、预热；可用图私有池固定输出并持续持有，或改为预分配 out。按实际 T=4096/768/640 分桶，replay 时更新静态输入内容；host page plan、TopK、collectives、MegaMoE、Engram staging 都置于边界外。这个核没有 CPU 标量回读，单独捕获一个核可省的发射有限；扩大到相邻投影或 norm 时须逐项核验 provider、workspaces、流依赖和输出别名。 |

32K 只固定全局 token 总数。上述两种请求数量已实际产生不同的局部 replay 长度；页数、chunk 数和专家负载也无法由 32K 唯一确定。本任务未运行图捕获或多卡服务。

## 补丁冻结

| 仓 | 隔离基线 | 交付 |
|---|---|---|
| vllm-hcu | `f201e578738e91df54327605083b72c86379ef74` | [vllm-hcu.patch](vllm-hcu.patch)，指定非隔离 worktree 上只读 `git apply --check` PASS |
| adapter-das | `c9f2d194d71739e0e6ea4e8593be503c64f2cddd` | 0 改动 |
| lightop | `a190be7af48e41dae522c29743795a406e9664f1` | 0 改动 |

新模块已先 `git add -N` 再导出。补丁只包含 query 端的两个文件，原 `fp4_indexer_lightop.py`、步首 all_gather 和 W4A8 MegaMoE 实现均无变更。[apply 检查、目标 HEAD 与 SHA-256](build/apply-check.log)
