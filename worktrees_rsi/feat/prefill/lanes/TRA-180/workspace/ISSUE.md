# [Investigation][Prefill] 定位 BW1000 上 32K 预跑时 WQ_B 申请 2 GiB 触发的 OOM

## 1. 需求背景｜Motivation

P 端使用 `deep_gemm` 加载模型，越过前一次 mHC 编译失败点后，在首次预跑时退出。此时尚无外部请求，KV Cache 容量也未确定。需要找出 64 GiB 卡上哪些分配同时存活，并给出可以启动的批次配置及保留 32K 的可行性结论。

## 2. 当前表现与证据｜Current Behavior

- 18:27:24，模型加载占用 50.33 GiB/卡。18:27:27，W4A8 预跑为每卡最多 32768 个路由行预留 3.02 GiB，当前每卡负责 4096/32768 行。前者按专家分发上界预留，后者是本轮本地路由行数。
- 18:27:29，`determine_available_memory → profile_run → _wq_b_proj → scaled_mm → hipblaslt_gemm_channelwise_wrapper` 申请 2.00 GiB 失败。GPU 4 总量 63.98 GiB，空闲 1.42 GiB，PyTorch 已分配 58.07 GiB，保留未用 47.26 MiB。GPU 0 空闲 1.54 GiB，同样失败。
- 若 WQ_B 在 TP1 下投影全部 32768 行，BF16 输出为 `32768 × (64 × 512) × 2 B = 2 GiB`。该估算吻合失败请求，需记录实际输入行数、输出 dtype 与分配栈，确认这笔内存的用途。现有日志不足以认定是 hipBLASLt 私有工作区、碎片或泄漏。

在空闲容器中显式绕过已知的 TileLang 编译错误。原日志记录了环境变量名，未打印其取值，复测时保留完整开关。

```bash
VLLM_HCU_USE_AITER_TILELANG_MHC=0 bash /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/services/p/[serve_p.sh](http://serve_p.sh)
```

## 3. 基线与环境｜Baseline & Environment

- 2026-12-18，`m09r2n17`，8 × BW1000 64 GiB（gfx936，80 CU），容器 `vllm_033_1218_skk`。hycu 6.4.2-V2.1.0，DTK 26.10。
- 权重为 `/data/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`，静态 EPLB 使用 `/public/home/sunkk/P_static64.vllm.json`。
- P 端 TP1 / DP1 / PCP8 / EP8，R64，eager，DSpark 5，`max_num_seqs=256`，`max_num_batched_tokens=32768`，`gpu_memory_utilization=0.90`。
- 容器实装 `vllm 0.33.0+dtk2610.torch2130.2612071457.g3e7a4f`，`hcu-vllm-das-plugin 0.33.0+hcu.2612162043.gf67691`，`hcu-adapter 0.0.1+dtk2610.torch2130.2612162036.g1acfc2`。
- `deepgemm 2.1.0+dtk2610.torch2130.2612161609.gef0832`，`lightop 0.6.0+dtk2610.torch2130.2612161905.g0062f0`。主模型为 `deep_gemm`，DeepEP HT，WQ_B 走 INT8 channelwise GEMM。

## 4. 目标与约束｜Goal & Constraints

保持显存利用率 0.90，逐档只修改 `--max-num-batched-tokens`。该参数控制预跑规模，降低 `gpu_memory_utilization` 不会缩短本次预跑。下表为代码估算，只有首行的工作区和失败申请大小已在日志中观测到。

| 批次 token 上限 | W4A8 预留估算 / 卡 | 假设全行投影的 BF16 输出 | 验证状态 |
| ---: | ---: | ---: | --- |
| 32768 | 3.02 GiB | 2.00 GiB | 预跑 OOM |
| 24576 | 2.31 GiB | 1.50 GiB | 待验证 |
| 16384 | 1.61 GiB | 1.00 GiB | 待验证 |

每档独立冷启。在加载后、预留后、WQ_B 前后和 KV 分配后采样各卡显存。若小批次可启动，单列可用 KV 容量和吞吐影响。保留 32K 的方案应验证峰值与真实分发上界，避免削减必要的专家工作区导致运行期越界。

## 5. 验收标准｜Acceptance Criteria

- 问题：2 GiB 对应哪个张量或工作区？峰值时还有哪些长寿命分配？三档配置中哪些能完成预跑、分配 KV 并进入就绪状态？
- 证据与定位方法：同一镜像、权重和开关，保存各 rank 的分配栈、形状、allocated、reserved、驱动 free、KV 容量及首个失败点。对照更改前后峰值。
- [ ] 给出三档结果表和每档启动成功次数 / 尝试次数。启动成功需附 `/health` 返回 200 的证据，预跑通过和服务就绪分列。
- [ ] 说明 32K 的限制、能否保留及下一步改法。若三档都失败，列出各档首个阻塞点与仍缺的证据。降档成功时保留 32K 故障结论。
- [ ] 交付可复查的分析报告、复测命令和原始日志。对已验证可用档位给出回退方式，并注明是否完成真实 P/D 请求验证。

## 6. 参考资料｜References

- 来源为 BW1000 P 端部署排查对话，提出者问「把显存弄低点是不是就会好些呢？」。
- `/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/run/p/prefill_20261218_182328_DKBzlw.log` 第 27–28、436–444、455–470、485–490、576–579、635–650、2057 行。
- 容器 `site-packages` 下查 `hcu_vllm_das/dsv41/[w4a8_profile.py:70](http://w4a8_profile.py:70)–128`、`hcu_vllm_das/moe/[ct_w4a8_runtime.py](http://ct_w4a8_runtime.py)`、`vllm/models/deepseek_v41/[attention.py:380](http://attention.py:380)–382,909,979` 和 `vllm/v1/worker/[gpu_worker.py:701](http://gpu_worker.py:701),755`。
- TRA-139 的 BS32 长请求在运行中申请 256 MiB 失败。TRA-140 定位到 Mega mHC 变长缓存增长。可复用两单的采样方法，本轮在首次预跑即失败，默认也未启用 Mega mHC。
- `type=Investigation · stage=prefill · module=WQ_B · problem_key=prefill.wqb.gfx936_profile_oom`
