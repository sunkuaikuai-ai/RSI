# TRA-101 · Decode 稀疏 FP8 MLA

**离线交付完成，待 gfx938 单卡验证。** 候选在 adapter-das 中重排 H64 FlashMLA 的 split-KV 分区，默认关闭。实际内核提速、BF16/LSE 精度、GPU Graph 回放、显存峰值及 RSIPod 热更均待实机验证。开发全程未连接 GPU 节点、未占用 GPU、未启动服务、未推送。

## 基线与调用链

- 复核 dp2 的 `execute_context_0(0)_generation_7(42)`，GPU annotation External ID `39938`，主流 `133`，窗口 **65.612210 ms**。按同一 target `hipGraphLaunch` correlation `80989` 归集，`flash_fwd_splitkv_mla_fp8_sparse_kernel` 为 **40 次、5.080756 ms**，主流 39 次与 stream 688 上 1 次，平均 **127.02 µs**。`flash_fwd_mla_combine_kernel` **40 次、0.208280 ms**，`_fresh_native_plan` **40 次、0.244120 ms**。这是 kernel 时长累加，包含可重叠的辅助流。HCUSim 的 **2.500 ms** 和 **16.0% MBU** 来自任务口径。原始 Trace SHA-256 为 `d76370cd24c0e57683b51c41137d5865cc139cba22394555744326c29c29948a`。[dp2 Trace](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/torch_profiler/dp2_pp0_tp0_dcp0_ep2_rank0.1796575684797523204.pt.trace.json.gz)
- vllm-hcu 接入 Adapter，并提供 DSV4.1 FP4 Indexer 和 DSpark Graph 等扩展。只读 Core 的 `DeepseekV41ROCMAiterMLAAttention._forward_decode` 读取 SWA metadata。压缩层通过 `_decode_topk_ragged` 将共享 indexer 发出的逻辑 ID 按请求页表、压缩比例及 valid-token mask 转成物理 slot，按 index source 与压缩比例复用当步 CSR。SWA builder 同样提供 CSR。Adapter 的 native bridge 启动时换绑这个方法引用的 `rocm_sparse_attn_decode` 模块全局。Core 的 AITER 分支可直接执行，仍走原分流。Core 只读对照为 `c440c089fe9621c5b03e1618cf86a13e95de8bf1`。[vllm-hcu 绑定](../_lanes/TRA-101/vllm-hcu/adapter_extension/src/hcu_vllm_das/dsv41_activation.py) · [Core ROCm Decode](../../../../../../../../vllm/vllm/models/deepseek_v41/amd/rocm.py#L1133) · [Adapter bridge](../_lanes/TRA-101/adapter-das/hcu_adapter/bridges/vllm_flashmla_decode.py#L180)
- `mla_sparse_decode_dtk.try_decode` 将 DSpark 验证的 `[bs,6,H,512]` token 行送为 vendor `[M,1,H,512]`，其中 `M=bs×6`，每行使用独立 selector。它把 CSR 转为物理 slot 的 int32 稠密 `indices[M,1,K]` 和相应有效长度，过滤非法 slot，保留顺序和重复项。主 cache 是 SWA，额外 cache 是压缩 KV；packed `uint8` KV 每 token 584 B，包含 448 个 OCP FP8 NoPE 元素、64 个 BF16 RoPE 元素及页内 scale 字节，KV 数据留在原页。调用 `flash_mla_with_kvcache` 时 `block_table=None`、`cache_seqlens=None`、`head_dim_v=512`、`is_fp8_kvcache=True`，另传 `topk_length`、`extra_indices_in_kvcache`、`extra_topk_length` 和 sink。BF16 mask/copy、inverse RoPE 和 MXFP8 epilogue 沿用原实现。[Adapter native Decode](../_lanes/TRA-101/adapter-das/hcu_adapter/kernels/mla_sparse_decode_dtk.py#L99)
- `get_mla_metadata()[0]` 返回空调度对象。已通过 H64 planner ABI admission 的 gfx938/64 CU 路径，每次将 `int32[64,8]` 的 `tile_scheduler_metadata` 与 `int32[M+1]` 的 `num_splits` 写入该对象。其他情况交由 vendor 生成。前者描述每个分区的首尾行、64-token tile 范围、行内 split ID 和边界 flags。后者是逐行 partial 的前缀和，供 split-KV 和 combine 定位 partial。原 external planner 用 `ceil(max(swa_len,1)/64) + ceil(extra_len/64)` 算有效 tile 数，逐行另计五个调度单位，按 `ceil(sum(tiles+5)/64)` 分配，再在行尾开销区向下一行取整。128K 是输入长度，压缩 KV 的 K2048 最多 32 个 tile，满 SWA 的 K128 再加两个。现有调用已避开按 128K 切分。模型配置索引给出的实际 `index_topk=512`，满 SWA 时为 10 个 tile；Trace 可确认 H64 内核和调用数，未记录各层 live lengths。K2048 另作本任务覆盖。[现有 planner](../_lanes/TRA-101/adapter-das/hcu_adapter/kernels/mla_native_plan_triton.py#L135) · [模型配置](../../../../../../../../data/tools-skills/AI-Infra-Auto-Driven-SKILLS/skills/model-compute-simulation/references/model-config-index.json#L1066)

## LightOp 只读评估

| 入口 | 接口与适配结论 |
| --- | --- |
| `lightop.attention.fused_infer_attention` | 调用 FlashAttention 的 dense BF16 BSND Q/K/V，D128，可表达不等长 `Sq=6`。接口没有 packed FP8 + 页内 scale、物理 sparse indices、双 KV bank 或 sink。其 Graph 属性无法迁移到本路径。 |
| `lightop.attention.mqa.*` 与 `lightop.attention.sparse.*` | paged sparse MQA/FP4 与 INT8 路径生产 Indexer logits/TopK，含 D128 和 68/132 B 量化 Indexer K cache 变体。sparse 子模块提供 ID 转换和选择。它们可以在 Decode 产生索引，接口返回值无法直接提供 D512 MLA value reduction。 |
| `lightop.dsv4_prefill`、`attention.kv_cache`、`attention.qkv` | 含缓存写入或 gather/dequant、prefill 索引构造和 Q 准备。检查的 Python 树没有暴露同时支持 H64/D512、584 B 双 bank、逐行 counts、6-token verify 和 Graph replay 的 `flash_mla` Decode 替代。 |

LightOp 只读提交 `c43e7fc76f18a756079a44505bd21cf950075860`。最终继续调用现有 FlashMLA vendor 内核。[Dense attention](../../../../../../prefill-e2e-20261205/lightop/python/lightop/attention/fused_infer_attention.py) · [Paged MQA](../../../../../../prefill-e2e-20261205/lightop/python/lightop/attention/mqa.py) · [Sparse selector](../../../../../../prefill-e2e-20261205/lightop/python/lightop/attention/sparse.py)

## 候选和 Graph 边界

- `HCU_DSV41_DECODE_BALANCED_MLA=1` 开启候选。缺省、`0` 和其他取值使用原计划。入口为 `hcu_adapter.kernels.mla_native_plan_triton.prepare_native_plan`，复用原有 H64/gfx938 64 CU、provider ABI、cache block 和 int32 counts 检查。局部候选只选 `1≤M≤64`、SWA 宽度 128、额外宽度 512 或 2048 的双 bank。设备端每次读当前 counts，只有所有行在两 bank 都占满其 tile 数时改用均匀分区；尾 tile 可以不足 64 token。padding、短行及变 tile 数批次在同一 Triton kernel 内走原算法，SWA-only、其他形状及 `M>64` 保留原调用。
- 每个分区按 `floor(p × total_tiles / partitions)` 切分全局 row-tile 区间。活跃分区数为 `min(64,total_tiles)`。行内分区边界增加一个 partial，行间边界保持前缀连续。最大分区 tile 数与最小相差至多 1。满长 `M=42` 的离线计划模拟如下。每个 tile 的字节、访存效率和 CU 用时仍需实测。候选可增加跨分区行数，增加 combine 的 partial 读取。较小桶也可能因切分更细而变慢。如完整 A/B 收益不足，应保留默认设置。[候选实现](../_lanes/TRA-101/adapter-das/hcu_adapter/kernels/mla_balanced_plan_triton.py#L11)

| M=42，SWA=128 | 原计划活跃分区 / 每分区 tiles | 候选活跃分区 / 每分区 tiles |
| --- | --- | --- |
| K512 | 42 / 10 | 64 / 6–7 |
| K2048 | 63 / 21–26 | 64 / 22–23 |

- 真实 FULL 桶为 `[6,12,18,24,30,36,42,48,60,72,84,96,108,120,144,168,192,216,240,252]`。20 桶都保有原有路径。候选保持固定 shape、当前 stream、每次新调度对象与图池内分配。长度分流在设备端完成，无 D2H、host sync 或跨层缓存。Python 开关在 eager/capture 时读取。已有 FULL 图回放的是已捕获的 kernel，切换开关需要重捕获才能在该图上生效。[基线脚本](../../../../ifb/d/test_prof_d/20261207_000800_GXAmTR/serve_d.sh#L71)

## RSIPod 热更

1. 先让所有 worker 的 adapter 包路径可导入新模块 `hcu_adapter.kernels.mla_balanced_plan_triton`，JIT 符号是 `balanced_native_plan`。运行中的进程使用 RSIPod 替换现有 `hcu_adapter.kernels.mla_native_plan_triton.prepare_native_plan` 函数体，基线目标为第 292 行。只预置新增文件，保留已加载模块的基线文件和 source hash。若已有 worker 的环境缺省且事务要启用候选，可将事务源码中该函数的 `os.getenv(..., '0')` 缺省改为 `'1'`；显式 `0` 仍优先。离线补丁默认值仍为 `0`。
2. worker 事务显式请求 `"rebuild":["R1"]`，`"recapture":{"modes":["FULL"],"sizes":[6,12,18,24,30,36,42,48,60,72,84,96,108,120,144,168,192,216,240,252]}`。当前 RSIPod 默认 capture 前缀未包含 `hcu_adapter.`，因此必须显式请求重捕获，并在各 rank 的回执中核对全 20 桶及 `prepare_native_plan` 的 `witness_capture`。切回原计划时也核对原图恢复或重捕获回执。离线 `swap.analyze` 对补丁和事务开启版本均解析出单一目标、无函数体外变更、freevars 稳定。用 Python 3.11 运行 RSIPod stage/apply/undo 的 CPU mock，已确认原函数引用继续有效、开关和桶位分流正确、模拟捕获产生 witness，撤销后回到原分流。新 Triton 模块实机首次编译及真实 R1 事务待验证。[RSIPod R1](../../../../../rsibox/repos/vllm/livelab/adapter/host.py#L16)

## 单卡验证

在 **已授权的 nmz16 单卡环境**中，加载与基线匹配的 vLLM 0.33、DTK FlashMLA 和应用了 [adapter-das.patch](adapter-das.patch) 的 Adapter。完整命令覆盖 20 桶和 K2048/K512，quick 口径覆盖指定的四个 batch。脚本自行切换开关，对比 vendor 原计划、Adapter 原计划与候选，逐项校验调度表及 split 前缀，对同一组已录制的两张图更新 Q、slot ID 和有效长度后重放。FP8 KV 用实际 Core packer 写入。M42 还验证 Adapter CSR 的正常入口。有效行输出与 LSE 都报告 max abs/max rel，候选容差使用 `atol=0.002, rtol=0.025`，回退要求逐元素相等。max rel 对参考值使用 `1e-6` 的分母下限。微基准报告同一张图内的 planner + split-KV + combine 事件耗时。

```bash
HIP_VISIBLE_DEVICES=0 python3 test_tra101.py --quick
HIP_VISIBLE_DEVICES=0 python3 test_tra101.py
python3 test_tra101.py --cpu-only
```

两个 packed cache 共约 **81.3 MB**，逐块构建，单场景只保留 Base/Opt 两张图。Torch allocator 上限设为 2.4 GB，脚本要求 allocator 的 allocated/reserved 峰值和采样到的设备显存增量均严格小于 3,000,000,000 B。设备显存采样用于捕获可见的非 allocator 占用，短时外部分配峰值还需上卡 profiler 核对。若实际 wheel 不通过 ABI preflight，脚本直接报错。[单卡测试与微基准](test_tra101.py)

已通过 `python3 -m py_compile test_tra101.py`、Adapter 两文件语法检查、CPU 切分公式对拍、640 组候选函数的 NumPy 语义检查和 RSIPod 文本分析。NumPy 检查覆盖两档 K、1–64 行及满长、同 tile 的短尾、padding、SWA/extra 短行，无法验证 Triton codegen。补丁已对主 adapter-das 的 `a625e68f65b3170516321d0a6d7059124a37c7a8` 通过 `git apply --check --whitespace=error`。vllm-hcu 基线为 `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`，交付只需 Adapter 补丁。
