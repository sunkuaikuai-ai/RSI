STATUS: DROP

# TRA-130 · gfx936 单卡离线开发

GPU 3 启动前复查发现外部 KFD 占用。2026-12-10 12:24:55（上海时间）宿主机报告 PID 866459 使用 3726 MiB，PID 866457 使用 4713 MiB。门禁退出码为 1，GPU 数值对拍和候选计时均未启动。本次交付是待验证的源码候选。四种 MQA 分支和 Sparse KV 的 GPU 误差、候选 median、有效带宽与折算单步节省均为 **N/A**。基线 trace 与静态编译数据不足以判定正收益。[宿主机记录](build/guard-20261210-122455-337300364.log) · [验证日志](validation.log)

## Rank 0 满步

使用 `20261208_205917_WVzNWl/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796734982666369694.pt.trace.json.gz`，选取 `gpu_user_annotation execute_context_6(32768)_generation_0(0)`、起点 `5877950490740.964 µs` 的单个窗口。文件里有多个 32K 调度步，重叠的同名 annotation 只取一个。该窗口实测 MQA **127 次 / 29.05457 ms**，bitmap **38 次 / 2.61068 ms**，selected dequant **38 次 / 5.79660 ms**。三项合计 **37.46185 ms**。[提取脚本](build/extract_step.py) · [逐形状数据](build/step.json)

### MQA 的实际调用分布

`fp4_indexer_lightop.execute()` 按 prefill chunk 收集 packed K，按行片调用 `p.prefill((BF16[T,32,128], None), (int8[L,64], int32[L]), weights, ks, ke, False, width, None, None)`；结果的第 j 列相对该行 ks，窗口外为负无穷。实际 sparse KV 消费端是 `prefill_workspace.py → try_sparse_dequant_compressed → dsv4_dequantize_sparse_topk_out`。Bitmap 去重逻辑行，selected dequant 经 full_ids 读取物理行并写回原逻辑行；SWA 和未选行由调用方管理。

T 取相邻 fill kernel 的 grid.x。K 表示聚合后的 packed K 行数，来自 gather 的 16 行粒度和 MQA 的 NTail 标志。非对齐组给出可证区间，对齐组能还原精确 K。T 与单请求原始 prompt 长度不同。耗时单位为 ms，基线为该 GPU annotation 中相同几何的 kernel median。

| T | K 行数 | MTail / NTail | CTAs | 次数 | 基线 median | 候选 median |
|---:|---:|:---:|---:|---:|---:|---:|
| 64 | 65281–65296 | false / true | 1022 | 3 | 0.120319 | N/A |
| 256 | 29601–29616 | false / true | 1856 | 3 | 0.327519 | N/A |
| 27 | 29601–29616 | true / true | 232 | 3 | 0.055519 | N/A |
| 69 | 29601–29616 | true / true | 696 | 3 | 0.128479 | N/A |
| 256 | 32256 | false / false | 2016 | 3 | 0.362558 | N/A |
| 4 | 32256 | true / false | 252 | 3 | 0.052479 | N/A |
| 92 | 32256 | true / false | 756 | 3 | 0.141279 | N/A |
| 256 | 29633–29648 | false / true | 1856 | 12 | 0.329998 | N/A |
| 26 | 29633–29648 | true / true | 232 | 12 | 0.055199 | N/A |
| 134 | 29633–29648 | true / true | 1160 | 12 | 0.214719 | N/A |
| 256 | 32768 | false / false | 2048 | 12 | 0.365039 | N/A |
| 160 | 32768 | false / false | 1280 | 12 | 0.231039 | N/A |
| 32 | 189824 | false / false | 1483 | 5 | 0.117119 | N/A |
| 128 | 64512 | false / false | 2016 | 5 | 0.359038 | N/A |
| 128 | 65536 | false / false | 2048 | 4 | 0.363598 | N/A |
| 127 | 65536 | true / false | 2048 | 16 | 0.360958 | N/A |
| 1 | 65536 | true / false | 512 | 16 | 0.094559 | N/A |

### Sparse KV 与 DtoD

full-ID kernel 每 CTA 生成 256 个逻辑行，表中 N 保留该不确定区间。Bitmap grid.x 可直接读取。小 Q 的真实行数 672 由长度数组的 2688 字节 DtoD 还原，宽度 640 由同组索引拷贝还原。

| 实际 Q / 基线 bitmap CTA | 逻辑 N 区间 | 次数 | 基线 bitmap median | 基线 dequant median | 候选两项 |
|---:|---:|---:|---:|---:|---:|
| 4096 / 4096 | 399105–399360 | 18 | 0.112079 ms | 0.246479 ms | N/A |
| 672 / 1413 | 723201–723456 | 20 | 0.030559 ms | 0.069439 ms | N/A |

按 HIP runtime correlation 与 `try_sparse_dequant_compressed` 的 Python 调用区间交叉定位，20 次小 Q 均拷贝索引 1,720,320 字节和长度 2,688 字节。40 次 DtoD 共 **34,460,160 字节 / 0.22188 ms**。候选的小 Q 路径直接传入原始 tensors。旧 native 继续走 padding。这里记录的 0.22188 ms 是历史拷贝事件的总时长，候选的单步净收益仍待实测。[逐项计数](build/step.json)

## 源码与编译结果

- **MQA**。原核将 FP4 K 的两个 N64 半块依次解码至与 Q 共用的 LDS，每半块分别在写后、读后等待并同步。候选让消费 MMAC 的 lane 按最终 B-fragment 的行列直接读取一个 4 字节 packed word，解出 8 个 BF16，保留在 VGPR 中。每个首次命中窗口的 CTA 省去 K 阶段 4 次 workgroup barrier 及 K 的 LDS 写回、读出。四个相距 16 lane 的消费位置合读同一行 16 字节。代价是原有每 lane 的 16 字节输入向量读改为多个 dword 读，scale 表的构造也分摊到更小的片段。Q 仍使用两级 DirectToLDS，累加保留原 K32 fragment、head 和 MMAC 顺序。grid 仍按 32×128 tile 和最多 16 个 Q 分片调度。trace 中单 CTA 配置均为 256 线程。没有采集硬件 stall、bank conflict、实驻 wave 或 HBM 计数器。
- **Selected dequant**。实现位于 `csrc/kernels/kvcache/dequantize_k_cache_paged.cu`。gfx936 每行改为两 wave，每 lane 解 4 个元素，形成对齐 8 字节 BF16 写；未对齐输出保留标量写。行内 scale 索引、448 个 FP8 列和其后的 64 个 BF16 RoPE 列、FN/FNUZ 和特殊 scale 分支沿用原契约。每轮 grid-stride 可处理的行数减半，两个 wave 读取同一行的元数据，其成本必须在 GPU 上衡量。
- **Bitmap / 适配器**。长度为零的 query 提前退出，其余 query 只遍历有效前缀覆盖的 CTA 批次。全局 bitmap 仍按位原子 OR，队列仍由原子胜者生成。保留原清零 kernel 及 scan/pack 接口。新增独立的 `dsv4_dequantize_sparse_topk_unpadded_out` 入口，使用 N 行完整输出和 N 个队列槽位，允许 `N > Q × topk`。原入口仍执行既有容量检查。适配器仅在小 Q 开关允许且解析到新符号时跳过 padding。trace 所示 1413 个标记 CTA 在该源路径对应 672 个真实 query。TopK 选块代码无改动。

下表取容器内置 `lightop.op` 和独立候选二进制中 gfx936 code object 的编译元数据。VGPR / SGPR 为每个 kernel descriptor 记录的寄存器数。[原始 metadata](build/resources.log)

| Kernel | VGPR 基线 → 候选 | SGPR 基线 → 候选 | LDS / private bytes |
|---|---:|---:|---:|
| MQA false / false | 190 → 187 | 72 → 68 | 16384 / 0 |
| MQA false / true | 190 → 187 | 76 → 72 | 16384 / 0 |
| MQA true / false | 191 → 188 | 73 → 69 | 16384 / 0 |
| MQA true / true | 191 → 188 | 77 → 73 | 16384 / 0 |
| Bitmap BuildQueue=true | 17 → 17 | 35 → 33 | 0 / 0 |
| Selected int32 / FN / aligned | 28 → 24 | 71 → 71 | 0 / 0 |

四个 MQA 变体的 gfx936 ISA 中，静态 `s_barrier` 位置均由 9 个减至 5 个，编译器报告的 Occupancy 均为 1。减少的 VGPR 尚未跨过编译器计算的占用率档位。该数据衡量静态资源，动态 stall 和 SM/CU 活跃度仍待实测。[基线与候选汇编统计](build/isa/report.log)

独立扩展以项目 `setup.py` 的源清单、HIPify 和 BuildReleaseExtension 编译三个目标 TU，使用 gfx936、Torch 2.13.0，链接到 `build/tra130_native.cpython-312-x86_64-linux-gnu.so`。CPU 模式确认候选从 `OUT_DIR/build` 导入，基准从容器内置 `site-packages/lightop/op.*.so` 导入。生产 `export.cpp` 的完整绑定和 focused workspace 绑定均通过编译。适配器 CPU 测试 8/8 通过，包含新版 native 接收原始视图、旧版 padding 回退、小 Q 禁用以及常规路径。CPU 布局检查覆盖 2048 个 K packed-word/scale 位置与 selected dequant 的 512 列映射。[编译日志](build/build-final.log) · [绑定编译](build/export.log) · [CPU 测试](build/adapter-tests.log) · [导入与布局检查](build/test-offline.log)

另从隔离 LightOp 源码复制出干净的构建目录，使用**未裁剪的** `PYTORCH_ROCM_ARCH=gfx936 python setup.py build_ext` 完整构建，退出码 **0**。生成 `lightop.op`、`_router_gemm` 和 `_dsv41_prep`。随后以 `build_py` 将包放在 `OUT_DIR/build/package`，CPU-only 进程经 `PYTHONPATH` 从该目录成功导入，确认原生 MQA、原 sparse、unpadded sparse 三个符号可调用。原 sparse 与新增入口都通过 CPU 参数拒绝路径检查。编译日志包含编译器告警。[完整构建](build/package.log) · [包加载验证](build/package-import.log)

## 单卡验证口径与复现

[验证脚本](test_tra130.py) 包含 4K、16K、32K、64K 四档 K 长度，每档交叉测试 T 对齐/尾块和 K 对齐/尾块。MQA 对比完整 FP32 位模式，包含空窗口和特殊 scale。Sparse 覆盖边界行、重复、负索引、SWA、零长度、额外行跨距、FN/FNUZ、small-Q，以及有选择的行对原生 dense dequant 的复核。输出比较包含未选中行的初始化值。

性能脚本分开采集无 profiler 的交替 A/B GPU event median 与单 kernel 的 profiler median。按表内几何分组加权 127 次 MQA 与 38 次 bitmap、dequant，另报包括真实 padding 分配与 DtoD 的 API 加权差。索引值、实际选中行数、每行 ks/ke 及未记录的精确宽度由可复现的合成数据补足；因此运行后给出的是单卡几何回放估算。有效带宽按每选中行读取 576+7 字节、写入 1024 字节折算。实际 HBM 流量取决于缓存命中、重复物理地址和事务粒度。

从本目录执行以下命令。首条使用无可见 GPU 的编译进程。第二条在宿主机执行 `hy-smi --showpids`，若 GPU 3 有 KFD 占用则在进入容器前退出。

```bash
build/offline.sh python build/build_candidate.py
set -o pipefail
python3 test_tra130.py --repeats 15 2>&1 | tee validation-rerun.log
```

两个非空补丁均在指定集成 worktree 上实测 `git apply --check` 通过。LightOp 基点为 `a190be7af48e41dae522c29743795a406e9664f1`，vLLM-HCU 基点为 `f201e578738e91df54327605083b72c86379ef74`。[LightOp 补丁](lightop.patch) · [vLLM-HCU 补丁](vllm-hcu.patch) · [检查日志与 SHA-256](apply-check.log)
