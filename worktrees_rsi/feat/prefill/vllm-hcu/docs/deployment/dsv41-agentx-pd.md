# DSV4.1 Flash：AgentX P/D 共包配置

下列是相对于标准部署需要保留的角色配置，不是一份完整启动命令。两端使用同一套 Wheel，不依赖源码覆盖挂载。权重、设备、RDMA 地址、端口、静态专家映射和服务名由部署环境提供。

## 安装与构建检查

- 与 vLLM Core 0.33 配套构建 `adapter_extension`、`adapter-das`、DeepEP、DeepGEMM、FlashMLA 和 LightOp。先安装到干净环境，确保没有旧版扩展或源码目录覆盖导入路径。
- DeepGEMM 的目标架构包含 `gfx938`，启用 `DG_MEGA_BUILD_W4A8=1`。不要使用 `DG_BUILD_ONLY_MEGAMOE`、`DEEPGEMM_BUILD_ONLY_W8A16` 或 `DEEPGEMM_BUILD_ONLY_W4A8_MASKED` 的裁剪模式。P 端需要 `deepgemm.mega._C.w4a8_mega_moe`，D 端需要 `deepgemm.op` 中的 masked HIPC 路径。两项都要在安装后的环境验证。
- 确认 Wheel 含 gfx938 的 64 CU 和 72 CU 配置：E16/E48 分别覆盖 N4608 K5120 和 N5120 K2304。异构机器上不要全局指定单一 `DEEPGEMM_GPU_CUS`，让每个进程按实际设备选择配置。
- RSI 热更新工具和 profiler 不是推理依赖；验收时不得靠额外的 Python 文件或二进制覆盖来补齐功能。

## 两端共用

模型上限 524288，block size 64，TP1、EP8，DSpark 5 个 speculative tokens，Engram CPU offload，Mooncake RDMA，连接器为 `hcu_vllm_das.mooncake_layer_split.HcuLayerSplitMooncakeConnector`。两端都开启 `hcu_dspark_context`，设置各自的设备名。配置改动需要重启对应角色。

## P：KV producer

- PCP8、DP1、`deepep_high_throughput`、`deep_gemm_mega_moe`，V2 runner，eager，同步 FCFS，启用 chunked prefill、prefix caching、SWA bounded replay 和 layer split。显存预算 0.90，单步 32768 tokens，prefix cache retention interval 8192。
- `AX_TRA155_SPF=1`、`AX_PREFIX_MODE=probe`、`AX_TRA158_WAIT_S=90` 仅在 P 设置。按未命中量排序，续跑时最多预留半步给短请求。90 秒是最老请求获得优先机会的门槛，并不是承诺的等待上限。等待值为 0 时关闭等待保护；不设置 SPF 则走原调度。
- `AX_TRA160_EXACT_ROPE=1` 允许通过当前预填计划、布局和舍入检查的短分段走 Q RoPE 快路。保留 `HCU_DSV41_SHARED_EXPERT_INT8_FUSION=1`、`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32` 和 512 MiB 的 DeepEP 缓冲。
- 在 `kv_connector_extra_config` 中设 `hcu_sender_wait_slots=160`；它调整等待槽数，不是发送线程数。额外配置保留 `hcu_prefill_batch_wait_ms=8`、固定 HT 容量、INT8 sender 和静态 EPLB 专家映射。Engram 的 `embedding_across_dp` 关闭。

## D：KV consumer

- DP8、`deepep_low_latency`、`deep_gemm`，显存预算 0.85，max-num-seqs 256，保留 Graph 路径。不要套用 P 的 SPF、Q RoPE 或 HT 参数。Engram 的 `embedding_across_dp` 开启。
- `HCU_DSV41_LL_SHARED_OVERLAP=aux`、`HCU_DSV41_LL_PINNED_LAYOUT=1`、`HCU_DEEPEP_IPC_FAST=1`、`HCU_INT8_HIP_GEMM=1`、`HCU_VLLM_MHC_MEGA=1`。
- DSpark 使用 `draft_sample_method=probabilistic`、`rejection_sample_method=standard`、`enable_adaptive_verification=false`。

## 回归

分别核对两端加载的扩展、CU 路由和 KV 交接，再测真权重 HumanEval 164。性能按 1800 秒原始回放，按完成时间分窗，同时核对每一条已发请求的完成情况。构建计划检查或 CPU 单测通过不能代替 Wheel 安装、真机精度和性能验证。
