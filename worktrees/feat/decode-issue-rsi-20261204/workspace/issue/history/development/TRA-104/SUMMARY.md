# TRA-104 — Decode FP4 Indexer paged Top512

STATUS: READY_FOR_GPU_VERIFY

## 基线和范围

- `vllm-hcu` 基线 `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`，`adapter-das` 基线 `a625e68f65b3170516321d0a6d7059124a37c7a8`。两个 lane 的基线与主工作树一致。只读 LightOp 源码 HEAD 为 `c43e7fc76f18a756079a44505bd21cf950075860`。容器内实际安装的 LightOp 仍需通过单卡脚本核对。
- 在给定 dp2 Trace 的 GPU annotation 上复核 `execute_context_0(0)_generation_7(42)`，external ID `39938`，主干 stream `133`，窗口 `65.612 ms`。三项合计 `5.021 ms`，约 `7.7%`。另外观察到 8 次 `_topk_native_output` 合计 `0.101 ms`。

| 核函数 | 次数 | Trace 合计 |
| --- | ---: | ---: |
| `lightop::deep_gemm::fp4_paged_logits_row_reuse<32, false>` | 8 | 3.991 ms |
| `at::native::adaptive_topk_kernel<512, false, false, false, false>` | 8 | 0.735 ms |
| `_topk_live_scores` | 8 | 0.295 ms |

Decode 基线已调用 LightOp 的 ragged adaptive Top512。源码中 PyTorch `logits.topk()` 是 native 路径无法使用时的回退。启动配置使用 block size 64、DSpark 5 个 speculative token、20 个捕获桶，模型上限 262144。128K 是压测输入长度，native score 行宽来自每层 `max_model_len`，有效前缀来自每行 context length。源 Trace 服务日志记录 `FULL_AND_PIECEWISE`，本任务针对其中的 FULL Decode 图。

## 调用链和改动

- Adapter 的 `HcuV41IndexerBase.forward_hip` 在 MXFP4 分支调用插件的 `HcuV41SparseAttnIndexer._fp4_execute`，再进入 `fp4_indexer_lightop.execute`。Decode 展平逐 token metadata，调用 `stage_request_rows`、逐步 FP4 planner 和 `paged_mqa_logits_fp4`。基线 adapter `_select` 先执行 candidate bank 写入或掩码，再调用 `local_topk`。有 planner 时 `local_topk` 使用 bounded ragged TopK，经 `_topk_live_scores` 和 `_topk_native_output`。 [插件调用入口](../_lanes/TRA-104/vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_indexer.py#L169) · [Adapter 调用入口](../_lanes/TRA-104/adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py#L632)
- `vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py:429,536,571` 增加 Decode 的开关和分派。门限为已启用 live planner 的 CUDA/HIP FP4 Decode、`K=512`。candidate bank 的 writer 和 reader 都继续使用原 helper，接入失败时也只处理一次 bank。Prefill、FP8、其它 K 和无 planner 的 Decode 保持现有分派。 [开关](../_lanes/TRA-104/vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py#L429) · [Decode 分派](../_lanes/TRA-104/vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py#L571)
- `adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py:363,396` 增加内部 `out=None` 调用方式，只准备 candidate bank，供 Decode 的 paged Top512 复用。原闭包参数、默认值、freevars 及原输出调用方式保持兼容。 [Adapter selector](../_lanes/TRA-104/adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py#L363)
- `adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py:109` 用预装 `topk_transform_512` 直接读取 score 的有效前缀，省去 `_topk_live_scores` 和整张 FP32 scratch。LightOp 同时写 physical scratch 和 raw logical IDs。既有 `_topk_native_output` 读取 raw IDs，过滤 `-inf`，短行按逻辑 ID 升序，长行按 FP32 得分降序，并以 `-1` 填尾。连续输出直接复用 physical scratch，strided 输出通过定长 scratch 回写。 [Paged Top512](../_lanes/TRA-104/adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py#L109)

## LightOp 接口核对

以下路径相对于只读 LightOp checkout。

| 接口 | 形状、dtype 与 Decode 适用性 |
| --- | --- |
| `topk_transform_512` | FP32 `[M,W]`、score col stride 1，接受 scorer 的 split-256 对齐 row stride。lengths 为同设备连续 int32 `[M]`，page table 为 int32 `[M,P]`、col stride 1，使用 scorer 已规范化的 page size 64。raw 和 mapped 各为连续 int32 `[M,512]`。HIP backend 0 在 GPU 上把 `len` 夹到 score/table 容量并读 live prefix，按当前 stream 发固定 batch grid。相关宽度和 M 上限由 int32 索引界定，覆盖全部桶位和 128K context。paged native 的 raw IDs 沿用现有输出后处理，因此集成不依赖 native 文档的输出顺序描述。源码 `python/lightop/fuse_topk_transform.py:8`、`csrc/kernels/topk/fuse_topk_transform.cu:1235,1307,2970,3015`、`csrc/kernels/topk/adaptive_topk.h:496,692`。 |
| `topk_transform_ragged_v2` | FP32 `[M,W]` stride-aware scores、连续 int32 `[M]` lengths/offsets、连续 int32 `[M,K]` 输出。已有 bounded Decode 路径通过 zero offsets 得到 logits-local ID，并经 FP32 key 归一化。native 读取 device lengths，适用于 FULL replay，也是默认/回退路径。源码 `python/lightop/fuse_topk_transform.py:153`、`csrc/kernels/topk/fuse_topk_transform.cu:3325`。 |
| `dsv41_ragged_topk_postprocess` | shape 可覆盖 K512，接受 FP32 scores、int32 selected/offsets，映射需要一维 INT32/INT64 slots。当前 stream 按行执行，但输出固定按逻辑 ID 升序，`mask_scores=True` 使用 `score > -inf`，会过滤 NaN。Decode 长行使用分数顺序，本候选复用既有 Triton 后处理。源码 `python/lightop/attention/mqa.py:283`、`csrc/kernels/topk/dsv41_ragged_topk_postprocess.cu:30,103`。 |
| `paged_mqa_logits_persisten` | 原生 Q 是 INT8 或指定 gfx938 的 FP8 `[M,1,H,128]`，KV 每记录 132B。当前 FP4 Q 是 UINT8 packed E2M1 `[M,1,32,64]` 加独立 INT32 `[M,1,32]` scale 字，KV 是 UINT8 `[P,64,1,68]`，每页 payload 和 scale 分平面。该接口的 prefix-only 特例还限制 gfx936/80CU、INT8、M=18、group size 3。直接替换 ABI 不匹配，转换会改变 scorer 和量化口径。保留现行 FP4 row-reuse。源码 `python/lightop/attention/mqa.py:68,162`、`csrc/mqa_logits/paged/paged_mqa_logits_persisten.cu:1115,1165`、`csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu:922`。 |
| `dsv41_select_candidate_blocks` / `dsv41_candidate_block_table` | 前者固定 block size 8，输入为对齐的 FP32 logits 与 INT32 live lengths，可生成逻辑 bank，但同时写整张 `[M,W]` bool mask，在 128K 下需 native rank workspace。后者生成的是 physical block IDs。当前 writer 只存逻辑 bank，reader 依赖原有 logical block mask 和稠密逻辑列坐标。用 physical sparse scorer 还需要 sparse 到 logical 的重映射及逐子路径对拍。此轮保留现有 candidate writer 和 reader。源码 `python/lightop/attention/mqa.py:221,245`、`csrc/mqa_logits/paged/dsv41_candidate_block_table.cu:65,194,238`。 |
| `adaptive_top256_logical_ids` / `ordered_top256_logical_ids` | 原生固定输出 256 个逻辑 ID，ordered helper 也要求输入有 256 列。无法表达 Decode 的精确 K512。源码 `python/lightop/attention/mqa.py:269,276`、`csrc/kernels/topk/fuse_topk_transform.cu:3294`、`csrc/kernels/topk/dsv41_ragged_topk_postprocess.cu:86`。 |

Paged 直读候选的输入域是无 NaN 的 FP4 有效 logits，加 candidate mask 写入的 `-inf`。它使用 native 有序 FP32 bit key，现有 ragged 预处理则会合并 `+0/-0` 并把 NaN 提升为最高分。零分恰逢第 512 名时允许等分项 ID 不同，测试会验证分数和排序，并要求无边界并列行的 ID 集合一致。默认关闭保留原 NaN 预处理语义。

## 开关、图和 RSIPod

- `HCU_DSV41_DECODE_LIGHTOP_TOPK=1` 在 gfx938 上启用候选。缺省或 `0` 使用基线。候选要求进程启动时 `SGL_USE_LIGHTOP_TOPK_BACKAND` 未设置或等于 `0`，该值由 LightOp native 第一次使用时锁定。设备、符号或静态 ABI 不满足时，原 selector 接管。输入与输出分派仅检查 shape、dtype、device、stride 和进程配置。
- FULL 图捕获继续用原 FP4 planner，逐次 replay 读取同地址上的 lengths 和 page table。Paged Top512 使用当前 stream，raw/scratch 都是固定 `[M,512]`。新增路径没有设备到主机的 scalar read、数据相关的主机分支或按 live lengths 改变形状的分配。预期减少的是 logits 拷贝和相应 kernel launch，延迟收益由单卡 A/B 给出。
- RSIPod DP 热更可将三个 Python 模块放进同一个 worker transaction 并重捕获 FULL Decode 图。热更模块为 `hcu_vllm_das.fp4_indexer_lightop`、`hcu_adapter.features.dsv41.v41_fp8_indexer`、`hcu_adapter.kernels.indexer_topk_lightop`。前者替换 `execute` 并添加开关函数，中间模块替换 `build.<locals>._select`，最后一个模块只添加 Python helper。复用已加载的 LightOp native 和现有 Triton kernel。用 RSIPod 的内存代码事务保持插件 admission 源文件摘要稳定。对已运行且环境变量缺省的 worker，可在该事务里让 `decode_lightop_topk_enabled` 返回 `True`，回退时恢复此事务并再次重捕获。环境变量和 Python 更新在 eager／重新捕获时生效，捕获过的旧图保留当时记录的 kernel。

## 验证和冻结产物

- 通过 `python3 -m py_compile` 检查三个改动模块及测试脚本。两个 lane 的 `git diff --check` 均通过。
- `vllm-hcu.patch` 和 `adapter-das.patch` 分别在各自主工作树通过 `git apply --check`。只导出 patch，对主工作树执行的是只读检查。
- 使用本地 RSIPod `kernel.swap.analyze` 检查三份修改源码。目标分别为原 `execute:429`、原 `build.<locals>._select:363` 和新增 helper。三份分析均无函数外改动，既有目标 freevars 不变，嵌套 selector 的参数和默认值保持一致。
- [test_tra104.py](test_tra104.py) 可在已加载对应补丁的 nmz10 容器内运行，例如 `HIP_VISIBLE_DEVICES=0 python3 test_tra104.py`。独立 TopK 对拍覆盖全部 20 个桶位、128K 活跃前缀、0/1/511/512/513 边界、非连续输出、混合符号零、`+inf/-inf`、位置去重、排序和 padding。真实 FP4 reader 路径覆盖 M=6/12/42/48/72/252、ratio 1/2、candidate bank 读写和缺少 paged symbol 时回退。两臂各自捕获 CUDAGraph，修改固定地址上的 lengths 和页表后重放，用 CUDA Event 交错测量多轮 replay 并输出两臂样本和中位数。
- 本轮验证限于离线静态检查。单卡精度、图回放、RSIPod 实际事务和延迟数据均待后续 GPU 验证。
