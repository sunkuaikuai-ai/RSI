# TRA-111 LL-SBO 接线复核

**固定 DeepEP 候选 `bbee0779c299` 无法在现有 legacy IPC 进程内同时提供 target SBO 和原生 plain draft LL。** 保留原生 draft LL 时，补丁默认维持共享 plain LL。显式开启 TRA-111 会在 target 构建第二个 Buffer 之前报错。可验证的退路是保留 DSpark，A/B 两组都显式使用 AG/RS draft，只切换 target SBO。

## 原生 draft LL 的阻塞

- **同一个 Buffer 的 ABI。** 归档 `20261208_101134_LWN48N` 的 8 个 rank 都用同一个 rank-local Buffer，容量 256 tokens/rank，target 为 384 专家 INT8，draft 为 128 专家 BF16。候选的构造位 `enable_combine_overlap` 对整个 Buffer 生效，与 dispatch 的量化类型无关。plain dispatch 写 INT32 `src_info`，SBO dispatch 写 INT64 的 rank/token 对。打开构造位后，draft combine 也必须传 recv hook、counts、signal、block_m、threshold 和 num_sms。Python ABI 没有每次调用的切换位。[启动日志](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_101134_LWN48N/vllm_server.log:575) · [构造位](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:139) · [dispatch](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:1948) · [combine](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:2154)
- **两个 cache key 的生命周期。** native cache 按构造参数保存句柄，销毁时逐个调用 `destroy()`。每个非零 RDMA 的 Buffer 在 `sync()` 里通过 `internode::init` 初始化 rocSHMEM，再分配 XDP/HDP 对称内存并取得 peer IPC 映射。固定构建静态内嵌唯一的 `rocshmem::backend` 和 `rocshmem::bootstr`。第二次 init 触碰 `assert(!backend)`，移除断言的构建也会重写这些全局指针。两个 Buffer 的 `destroy()` 都会 barrier、free、finalize 同一个进程级 runtime。即使串行进入 Python cache，也没有第二套所有权。[native cache](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/../prefill-issue-rsi-20261204/vllm/vllm/distributed/device_communicators/all2all.py:248) · [sync](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:445) · [destroy](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:384) · [rocSHMEM init](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/third-party/rocshmem/src/rocshmem.cpp:319) · [finalize](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/third-party/rocshmem/src/rocshmem.cpp:600)
- **容量、reset 和 Graph。** 以 256 tokens/rank、EP8、H=5120 计算，target 和 draft 的 legacy RDMA hint 分别为 2,044,729,472 和 681,576,576 字节。dispatch/combine 均检查布局容量，零 RDMA 无法运行 LL。现有模型入口 hook 用相同的大 Buffer，按各模型布局发射 GPU clean，捕获后 replay 使用当时记录的地址。clean 只清布局相关的信号区，无法切换构造位、重建 IPC 所有权或更新已捕获的指针。延迟创建、销毁后重建或只改 cache key 均无法满足两个模型的捕获与交替 replay。[容量](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/config.hpp:331) · [布局检查](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:1922) · [入口 reset](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-111-wiring/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_ll.py:35) · [共享 cache key](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-111-wiring/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_ll.py:123)

## 显式 AG/RS draft 配对

两组使用同一补丁和二进制，保留 TP1/DP8/EP8、target DeepEP LL、DSpark n=5、相同形状与 graph 桶、同一共享专家设置。两组均传 `--additional-config '{"hcu_dsv41_dspark_draft_backend":"allgather_reducescatter"}'`。现有 DSpark graph loader 为 draft 建一个 AG/RS manager，并借用 target EP group，draft 不再请求 LL Buffer，target 入口的共享布局 clean 也不注册。[DSpark graph loader](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-111-wiring/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_graph.py:264) · [draft policy](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-111-wiring/vllm-hcu/adapter_extension/src/hcu_vllm_das/dspark_backend.py:7)

仅供后续获授权的同容器验证使用。启动模板直接调用 CLI，现有 `ifb/d/serve_d.sh` 随入口重设 `PYTHONPATH`。在同一已配置 DTK 与模型挂载的环境分别执行两组，`SBO=0` 为对照，`SBO=1` 为候选。

```bash
W=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204
P="$W/workspace/issue/history/development/_lanes/TRA-111-wiring/vllm-hcu"
EP="$W/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP"
export PYTHONPATH="$EP:$P:$W/adapter-das:$P/adapter_extension/src:$W/workspace/ifb/assets/prof_p/plugin-site"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_PLUGINS=hcu_adapter HCU_ADAPTER_HOST=vllm VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH=1 HIP_GRAPH_ACCUMULATE_DISPATCH=0
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ROCSHMEM_BACKEND=ipc
export ROCSHMEM_IPC_MNVL=0 DEEP_EP_NORMAL_MNVL=0 DEEPEP_ENABLE_LL_LAYERED_OPT=0
export DEEPEP_ENABLE_LL_LAYERED_DEVELOP=0 DEEPEP_TEST_FORCE_ROUTE_MODE=
export ROCSHMEM_BOOTSTRAP_TIMEOUT=1200 ROCSHMEM_DISABLE_HDP_FLUSH=1 GPU_MAX_HW_QUEUES=3
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCU_DSV41_LL_SHARED_OVERLAP=off HCU_DSV41_LL_SBO=0
export VLLM_HCU_DEEPEP_COMBINE_OVERLAP="${SBO:?set 0 for control or 1 for candidate}"

/usr/local/bin/vllm serve /model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head \
  --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
  --moe-backend deep_gemm --all2all-backend deepep_low_latency \
  --additional-config '{"hcu_dsv41_dspark_draft_backend":"allgather_reducescatter"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm","rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.6,0.6,0.6,0.6,0.6]}' \
  --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.0}}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":true}' \
  --block-size 64 --gpu-memory-utilization 0.85 --max-num-seqs 256 \
  --max-model-len 262144 --max-num-batched-tokens 256 \
  --cudagraph-capture-sizes 6 12 18 24 30 36 42 48 60 72 84 96 108 120 144 168 192 216 240 252 \
  --no-enable-prefix-caching --skip-mm-profiling --reasoning-parser deepseek_v41 \
  --served-model-name dsv41-flash-d --host 127.0.0.1 --port "${PORT:?set a free test port}"
```

加载路径应为 `$P/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_sbo.py` 与 `$EP/deep_ep/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so`。后者本地 SHA256 为 `bbee0779c299371ffc40d6dc66c9dfe997e9a73d155fc5f4aadf48066c4be99a`，与此前 Wave 2 的 8 rank 加载记录逐项一致。本次补丁未起服，AG/RS A/B 的实际加载尚待核验。运行验收时，应核对两组 draft 均为 AG/RS，候选全 rank 显示 48 local experts，并在 target 图看到 `deep_ep::internode_ll::combine_sbo<5120, 16, 16>`。ELF 中普通 `combine<true, 5120, 16, 8>` 的布尔模板参数是 `use_logfmt`，启动保持默认 `False`。[历史加载记录](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-runtime-recovery-v2/candidate/loaded-binaries.json) · [普通及 SBO 分支](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/deep_ep.cu:2310) · [SBO 符号实例化](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/kernels/internode_ll.cu:1633)

## DeepGEMM 和 3 CTA 的证据

- 1204 对应的 DeepGEMM 源码 `6640a76527d4` 中，masked HIPC wrapper 将 `MODE`、`enable_overlap`、`signal` 传给 gfx938 的实现。MODE 1017 选择 persistent BM16、BN128、N-loop 4，W2 N=5120 时返回 `(64, 40)`。producer 在写回完成后聚合 64 行带，末带补齐计数。256×8 行容量下信号为 48×32 个 INT32。本次核对了源码，协调端提供的是同容器 ABI 签名证据，安装的 DeepGEMM 扩展 SHA 和 W2 信号实跑仍未验证。[Python wrapper](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/kernels/deepgemm/deepgemm/m_group_gemm_nt_masked.py:133) · [MODE 1017](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/kernels/deepgemm/csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_masked_hipc.cu:1368) · [signal 写入](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/kernels/deepgemm/csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_masked_hipc.cu:1171)
- `num_sms=3` 控制 **发送 grid 的 3 个 CTA**。接收按设备和 expert 数重算 grid。DeepGEMM 默认 persistent grid 是可见 CU 数乘 2，还能受环境变量覆盖，源码没有给 combine 保留 3 个物理 CU 的逻辑。历史独立 48e probe 的 8 rank plain 和 SBO 均通过，使用预填 signal 而非实际 W2，证据覆盖通信参数与正确性，实际并行程度需要 trace。[DeepEP launcher](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-recovered-build/TRA-111/DeepEP/csrc/kernels/internode_ll.cu:1608) · [DeepGEMM grid](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/kernels/deepgemm/csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_masked_hipc.cu:1204) · [历史 48e 日志](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/wave2-runtime/deepep-48e.log:80) · [预填 signal](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-111/test_tra111_48e.py:122)

## 本地 CPU 验收

补丁仅涉及 CT W4A8 LL 的 prepare、runtime 和 SBO 实现。共享模式的 opt-in 检查在获取 manager 之前执行。AG/RS 配对时，target 的 signal、event 和 stream 随首个 cache entry 准备。每层 dispatch recv、W13 和量化后清零信号，main stream 发 W2，side stream 等 ready 后发 combine send/recv，main 等 done 后继续。CPU 测试覆盖 20 个 graph 桶的依赖和复用、plain 与 overlap admission、缺失 ABI fallback，以及叠加时独立的 TRA-108 aux 流。实际 HIP Graph replay、端到端精度和性能待验证。

| 底座 | `git apply --check` / reverse | `py_compile` | Python 3.12 CPU 测试 |
| --- | --- | --- | --- |
| `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5` | 通过 | 4 文件通过 | 5 通过，1 个 TRA-108 专用用例跳过 |
| 同底座叠加指定 TRA-108 patch | 两份依次通过 apply check，recovery reverse 通过 | 8 文件通过 | 6 通过 |

首版 patch、测试和日志保留。本次只读已归档运行证据，工作范围限于隔离 checkout 与 recovery 产物。
