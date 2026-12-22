## 窗口 SLO 判定（连续窗 + 超阈占比）

口径：2min 窗 × 按请求**结束时刻**归窗，窗内取 TTFT P90 / TPOT P90；阈值 TTFT ≤ 20s、TPOT ≤ 30ms；允许每窗最少 5 条样本。

- **SLO-1（连续窗）**：任意连续 **5** 个判定窗口超阈（≈连续 10 分钟）即 FAIL。
- **SLO-2（占比）**：超阈窗口数 / 判定窗口数 ≥ **20%** 即 FAIL。
- **中途空窗计为超阈窗**：整窗没有任何请求结束 = 该时段确实没交付，计入分子分母。末尾到达 duration 后的收尾空窗不计入。
- **数据充足**：判定窗口 ≥ 10 个（2min 窗即 ≥ 20 分钟），否则标 INSUFFICIENT、不给 PASS。
- **卡死请求**：TTFT > 300s 的不计入窗口 P90，单独计数；超过请求数 0.5% 则该档标 INVALID。

| 判定 | 判定窗 | 超阈窗 | 占比 | 最长连续 | 连续超阈段 | TTFT超/TPOT超 | 窗TTFT P90 最大 | 窗TPOT P90 最大 |
|---|---|---|---|---|---|---|---|---|
| **❌ FAIL** | 14 | 9 | 64% | 9 | w0–w8 | 8/6 | 32,087 ms | 34.2 ms |

> ❌ 不达标：连续 9 窗超阈（w0–w8，约 18 分钟）；超阈窗占比 64% ≥ 20%。
> 主因：TTFT 超阈 8 窗、TPOT 超阈 6 窗（窗 TTFT P90 最大 32,087 ms，TPOT P90 最大 34.2 ms）。

### 数据概览

| 项 | 值 |
|---|---|
| 请求总数（成功+失败） | 3,944 |
| 失败/未完成（无 TTFT） | 24 |
| 待判定请求 | 3,920 |
| 卡死请求（TTFT > 300s） | 0 （0.00%） |
| 观测跨度 | 28.1 分钟（15 个 2min 窗格） |
| 判定窗 / 剔除窗 | 14 / 1 |
| AIPerf 记录时长 | 1682s |

<details><summary>逐窗明细</summary>

| 窗 | 起止(分钟) | n | TTFT P90 (ms) | TPOT P90 (ms) | 状态 |
|---|---|---|---|---|---|
| w0 | 0–2 | 309 | 26,778 | 34.2 | ❌ 超阈（TTFT+TPOT） |
| w1 | 2–4 | 350 | 20,533 | 32.1 | ❌ 超阈（TTFT+TPOT） |
| w2 | 4–6 | 225 | 32,087 | 26.6 | ❌ 超阈（TTFT） |
| w3 | 6–8 | 234 | 30,973 | 29.3 | ❌ 超阈（TTFT） |
| w4 | 8–10 | 329 | 24,098 | 31.9 | ❌ 超阈（TTFT+TPOT） |
| w5 | 10–12 | 302 | 18,575 | 31.0 | ❌ 超阈（TPOT） |
| w6 | 12–14 | 329 | 21,513 | 31.9 | ❌ 超阈（TTFT+TPOT） |
| w7 | 14–16 | 300 | 26,137 | 32.3 | ❌ 超阈（TTFT+TPOT） |
| w8 | 16–18 | 318 | 20,720 | 29.0 | ❌ 超阈（TTFT） |
| w9 | 18–20 | 325 | 18,097 | 27.0 | ✅ |
| w10 | 20–22 | 321 | 10,910 | 28.3 | ✅ |
| w11 | 22–24 | 271 | 4,850 | 26.1 | ✅ |
| w12 | 24–26 | 172 | 8,891 | 25.1 | ✅ |
| w13 | 26–28 | 132 | 10,628 | 23.3 | ✅ |
| w14 | 28–30 | 3 | — | — | 样本不足(<5) |

</details>

> **归窗依据**：按请求结束时刻把该请求的 (TTFT, TPOT) 记入窗口。按开始时刻归窗会让长请求污染它启动的那个窗口；实测三种归窗（start/ack/end）在 PASS/FAIL 上结论一致，end 最保守。

---

# 客户端 vs 服务端 指标总表

产物目录：`/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_t143p091_bs64_1800s/conc64`

> ⚠️ 未找到 server_metrics_export.json，服务端列将为空。检查 yaml 的 `server_metrics.enabled`。

## 0. AgentX 原生 goodput 结果（原样输出，未加工）

AIPerf 版本：`1.0.7` ｜ SLA：`time_to_first_token:20000 inter_token_latency:30`（TTFT ≤20s / TPOT ≤30ms）

| AgentX 原生指标 | 值 | 单位 |
|---|---|---|
| `goodput` | **1.5628** | requests/sec |
| `good_request_count` | 2,860 | requests |
| `request_count` | 3,920 | requests |
| `request_throughput` | 2.142052 | requests/sec |
| `good_request_fraction` | 72.52% | ratio |
| `benchmark_duration` | 1,682.283 | sec |
| `error_request_count` | 24 | requests |
| `request_error_rate` | 0.609% | % |

> **`good_request_fraction` 的分母含失败请求**：2,860 ÷ (3,920 + 24) = 72.52%，这正是 AIPerf 的定义（`good_request_fraction_metric.py`）。所以本组达标率是 **72.96%**（2,860/3,920），另有 **24 条失败请求**。

> 一致性校验：`goodput ÷ request_throughput` = 1.562824 ÷ 2.142052 = **0.7296**；`good_request_count ÷ request_count` = 2,860 ÷ 3,920 = **0.7296** —— 一致 ✓

> 两者共用**同一个分母**：`observation_duration()` = profiling 阶段窗口（`metrics/metric_dicts.py:217`）。不能用 `benchmark_duration` 去除 —— 它的定义是「最早请求开始 → 最晚响应结束」，**比阶段窗口短**（窗口还含客户端启动与收尾排空），除出来的值会偏大。

### ⚠️ goodput 不会剔除超限请求

**装了 `goodput` 不等于「输出里只含达标请求」。** AIPerf 的 goodput 是一个**计数标量**，不是过滤后的指标体系：

```
goodput = good_request_count / observation_duration()   (req/s)
          observation_duration() = profiling 阶段窗口
good_request_count = 逐请求判定「TTFT 与 TPOT 同时达标」的条数
```

源码依据（AIPerf 1.0.7）：

- `post_processors/base_metrics_processor.py:113` —— `MetricFlags.GOODPUT` 只是「要不要产出这几个指标」的开关。
- 带该 flag 的指标只有 3 个：`goodput` / `good_request_count` / `good_request_fraction`。
- `time_to_first_token` / `inter_token_latency` / `request_count` **都不带**该 flag，因此它们的 avg / p50 / p90 / p99 是**全量**口径，超限请求原样计入。

所以本报告 §1~§7 的延迟与吞吐指标都是**全量**口径，并不会因为设了 SLA 而变小。

> 想只看「达标请求贡献了多少 token」，AIPerf 原生不提供这个数；本脚本 §5 的 `goodput (tok/s)` 口径是这个需求的替代实现（达标请求的 output token ÷ 窗口），但它**是本脚本算的**，与上面的原生 req/s 不是同一口径，不能混用。

### AIPerf 控制台原始汇总表（`console.log` 原样摘录）

> 下表直接从 `console.log` 抠出，一个字符都没改 —— 上面的 JSON 字段与这里的数值应当完全一致。

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓
┃                                            Metric ┃        avg ┃      min ┃        max ┃        p99 ┃        p90 ┃       p50 ┃       std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩
│                          Time to First Token (ms) │  12,848.31 │   313.88 │  41,424.02 │  33,583.67 │  23,431.88 │ 12,021.16 │  7,865.05 │
│                         Time to Second Token (ms) │      95.51 │     0.00 │   7,644.51 │     397.70 │     197.53 │     68.28 │    202.30 │
│                   Time to First Output Token (ms) │  16,271.51 │   468.09 │ 200,486.96 │  51,418.98 │  28,974.47 │ 14,547.81 │ 11,627.76 │
│                              Request Latency (ms) │  20,636.34 │   712.72 │ 228,242.57 │  83,100.15 │  35,556.44 │ 17,785.55 │ 15,196.19 │
│                              Decode Duration (ms) │   7,788.03 │     0.00 │ 214,475.42 │  67,874.31 │  17,943.40 │  3,780.94 │ 12,844.99 │
│                         Full Decode Duration (ms) │   8,735.95 │     0.49 │ 238,238.79 │  71,645.77 │  19,834.43 │  4,379.27 │ 14,171.94 │
│                          Inter Token Latency (ms) │      19.90 │     0.00 │      97.02 │      39.63 │      30.05 │     19.17 │      7.74 │
│                 Full-Response Inter Token Latency │      22.24 │     0.12 │      97.32 │      39.78 │      30.81 │     21.87 │      6.83 │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Output Token Throughput Per User │      80.26 │    10.31 │  29,603.56 │     293.25 │      89.07 │     51.97 │    571.33 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│     E2E Output Token Throughput (tokens/sec/user) │      17.35 │     0.12 │     416.97 │      62.75 │      34.22 │     13.72 │     15.77 │
│    Full-Response Output Token Throughput Per User │      78.89 │    10.28 │   8,094.31 │     175.42 │      69.96 │     45.72 │    378.60 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│                   Output Sequence Length (tokens) │     356.70 │     2.00 │   7,130.00 │   2,656.48 │     777.00 │    198.00 │    512.57 │
│                    Input Sequence Length (tokens) │  69,491.14 │ 2,186.00 │ 261,963.00 │ 252,552.16 │ 176,652.50 │ 42,180.50 │ 63,391.37 │
│              Output Token Throughput (tokens/sec) │     764.07 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│               Input Token Throughput (tokens/sec) │ 148,853.65 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                 Request Throughput (requests/sec) │       2.14 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                            Goodput (requests/sec) │       1.56 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Completed Requests (Success + Error) │   3,944.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                                        (requests) │            │          │            │            │            │           │           │
│                            Request Error Rate (%) │       0.61 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                          Request Count (requests) │   3,920.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Time to First Token (error-adjusted) │        N/A │   313.88 │        N/A │  36,538.98 │  23,722.75 │ 12,127.62 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Request Latency (error-adjusted) │        N/A │   712.72 │        N/A │  99,602.67 │  36,236.39 │ 17,843.28 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│             Full Decode Duration (error-adjusted) │        N/A │     0.49 │        N/A │  96,542.73 │  20,702.45 │  4,416.10 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│              Inter Token Latency (error-adjusted) │        N/A │     0.00 │        N/A │      43.29 │      30.40 │     19.22 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Decode Duration (error-adjusted) │        N/A │     0.00 │        N/A │  85,667.26 │  18,683.66 │  3,820.55 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                 Full-Response Inter Token Latency │        N/A │     0.12 │        N/A │      43.32 │      31.09 │     21.90 │       N/A │
│                                  (error-adjusted) │            │          │            │            │            │           │           │
│                                              (ms) │            │          │            │            │            │           │           │
└───────────────────────────────────────────────────┴────────────┴──────────┴────────────┴────────────┴────────────┴───────────┴───────────┘
```

> 表中 `Goodput` 小于 `Request Throughput` 是本组**1,060 条请求超限**（占比 27.5%）的体现。**后者没有被裁剪** —— 它统计全部请求，前者只统计达标的那些，两者并列正是为了让你看出「有多少产能是有效的」。

## 摘要（结论速览）

完成请求 **3,920**

**本组实测分位（ms）**：
TTFT p50=12,021 p90=23,432 p99=33,584 ｜ TPOT p50=19.17 p90=30.05 p99=39.63

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 3,887/3,920 | 99.2% | **826.8** | 99.6% | TTFT P100 / TPOT P99 |
| 中等 | ≤50s | ≤35ms | 3,797/3,920 | 96.9% | **805.8** | 97.1% | TTFT P100 / TPOT P97 |
| 较严 | ≤40s | ≤35ms | 3,796/3,920 | 96.8% | **804.9** | 97.0% | TTFT P100 / TPOT P97 |
| 严格 | ≤30s | ≤30ms | 3,436/3,920 | 87.7% | **700.2** | 84.4% | TTFT P97 / TPOT P90 |
| 极严 | ≤20s | ≤30ms | 2,860/3,920 | 73.0% | **573.3** | 69.1% | TTFT P81 / TPOT P90 |

全量输出吞吐（无 SLA）= **829.9 tok/s**；goodput 是其中同时满足 TTFT 与 TPOT 上限的部分。

> **业务口径 SLA（TTFT ≤20s / TPOT ≤30ms）**：达标 **2,860/3,920（73.0%）**，goodput **573.3 tok/s**（全量的 69.1%）。

> **速读**：到「严格」档（TTFT ≤30s / TPOT ≤30ms）goodput 只剩全量的 84.4%，更严的 SLA 下产能会加速流失。

> 判定为**逐请求**口径（TTFT 与 TPOT 同时达标才计入），不是 avg / P50 / P90 整组判定。详见 §5。

## 1. TTFT（Time To First Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 12,848.3 | 12,021.2 | 23,431.9 | 33,583.7 |

> **为什么服务端只有 decode 的 TTFT？**

> PD 分离下，第一个 token 由 **decode worker 生成**。prefill worker 交付 KV cache 后就结束了，它测不到「首 token 返回」这个时刻，因此**不导出** `time_to_first_token`。这不是缺数据，是架构决定的。

> 对照：`e2e_request_latency` 两个 worker 都有，因为那是各 worker **自己**的请求处理时长。

> 两侧 n 相同（每请求一个样本），avg/p50 可直接对比。服务端 p90 可能卡在 histogram 桶边界（如 20.0s），该档精度有限，尾部以客户端为准。

## 2. TPOT（Time Per Output Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) | 样本数 |
|---|---|---|---|---|---|---|
| **客户端** inter_token_latency | — | 19.90 | 19.17 | 30.05 | 39.63 | 3,920.0 请求 |

> **三者的分母不同，不能混用：**

> - 客户端 `inter_token_latency` = `(request_latency − ttft) / (output_len − 1)`，用本批数据算 = (20,636.3 − 12,848.3) / (356.7 − 1) = **19.90 ms**。分母是 token 间隔数，**prefill 等待已被减去**。

> - 服务端 `inter_token_latency_seconds` 是每个 token 间隔的**原始样本**（n ≈ N/A），直接统计所有间隔。

> - 服务端 `request_time_per_output_token_seconds` = `整请求时长 / output_len`，**含 prefill 等待**，所以比前两者都大。

> **建议**：看纯解码速度用客户端值（19.90ms）；看端到端每 token 成本用 request_time（N/Ams）。

## 3. Request Latency（端到端）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 20,636.3 | 17,785.5 | 35,556.4 | 83,100.2 |

## 4. 吞吐

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| 请求吞吐 (req/s) | 2.14 | N/A | — |
| 输出吞吐 (tok/s) | 764.1 | N/A | — |
| 输入吞吐 (tok/s) | 148,853.7 | 见 delta_server_metrics.py | — |

> 服务端 `gen_throughput` 是**单个 dp_rank 的瞬时 gauge**，decode 有 8 个 dp_rank，不能直接和客户端全局值比。本表用 `generation_tokens_histogram.sum / 窗口` 算全局值，这样才和客户端同口径。

## 5. Goodput（SLA 内有效吞吐）

口径：`goodput = Σ(满足 SLA 的请求的 output_tokens) / 窗口(1,684.9s)`。

> **判定粒度是「逐请求」，不是 avg / P50 / P90。**

> 每个请求单独检查 `TTFT ≤ 上限 且 TPOT ≤ 上限`，达标才计入分子。
> 用 avg 或分位数判定会失真：
> (a) avg/P50 会被大量快请求稀释，严重高估；
> (b) P90 是「整组过或整组不过」的开关，
> 反映不了「多少比例的产能是有效的」。
> 业界对 goodput 的标准定义即逐请求 SLO 满足率（DistServe 等）。

本组实测分位（ms）：TTFT p50=12,021 p90=23,432 p99=33,584 ｜ TPOT p50=19.17 p90=30.05 p99=39.63

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 3,887/3,920 | 99.2% | **826.8** | 99.6% | TTFT P100 / TPOT P99 |
| 中等 | ≤50s | ≤35ms | 3,797/3,920 | 96.9% | **805.8** | 97.1% | TTFT P100 / TPOT P97 |
| 较严 | ≤40s | ≤35ms | 3,796/3,920 | 96.8% | **804.9** | 97.0% | TTFT P100 / TPOT P97 |
| 严格 | ≤30s | ≤30ms | 3,436/3,920 | 87.7% | **700.2** | 84.4% | TTFT P97 / TPOT P90 |
| 极严 | ≤20s | ≤30ms | 2,860/3,920 | 73.0% | **573.3** | 69.1% | TTFT P81 / TPOT P90 |

> 「该阈值≈本组分位」一列把绝对阈值翻译成百分位，方便与常见「TTFT P90 < X ms」类 SLA 对照。**但判定本身仍是逐请求的**：

> 例如「中等」档 TTFT 上限 50s 在本组对应 P100，意思是 100% 的请求 TTFT 达标；goodput 只累加这部分请求的 token，而不是「P90 达标就整组算过」。

对照：无 SLA 的全量输出吞吐 = **829.9 tok/s**（即 `output_token_throughput`，含所有超时请求）。

> **业务口径 SLA：TTFT ≤20s / TPOT ≤30ms** → 达标 2,860/3,920（73.0%），goodput **573.3 tok/s**，为全量的 69.1%。

**交叉校验（AIPerf 原生 `goodput` 指标）**：达标请求 2,860 条，本脚本逐请求判定为 2,860 条 —— 完全相等 ✓。

同组阈值下 AIPerf 原生 goodput = **1.563 req/s**（按请求数加权），本脚本为 **573.3 tok/s**（按 token 加权）。**两者单位不同、不可直接比较**：req/s 把一条 361 轮的会话和一条单轮请求算作同一个 1，tok/s 则按实际产出计。
本组平均每条达标请求贡献 **367 output token**（573.3 ÷ 1.563），可用来判断本组负载是「长会话为主」还是「短请求为主」。

> **怎么读这张表**：goodput 与吞吐的差距 = 延迟越界浪费掉的产能。

> - 若某档 goodput 已明显低于全量吞吐（如 <90%），说明该 SLA 下已有相当比例请求不达标，**加并发只会更糟**。

> - **SLA 应由业务方给定**。上表提供敏感度曲线，用于判断「在给定 SLA 下，当前并发是否还划算」。

> - 业务口径已定：TTFT ≤20s / TPOT ≤30ms（见上）。上表用于看阈值再收紧时的损失曲线。

## 6. KV / Prefix Cache 命中率

| 来源 | 引擎 | 命中率 | 口径 |
|---|---|---|---|
| **客户端** overall_usage_prompt_cache_read_pct | — | **N/A** | 服务端 SSE usage 块的**累计**加权平均 |

**token 明细**：命中 N/A / 总计 272,405,284.0 = N/A

> ⚠️ 客户端值是**累计口径**（整个跑测窗口的加权平均），服务端 `cache_hit_rate` 是**瞬时 gauge**。大量采样点落在请求间隙（值为 0），做时序平均会严重低估。**以客户端值为准。**

## 7. Token 总量（整个跑测窗口）

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| **输出 token（生成）** | **1,398,262** | **N/A** | — |
| 输入 token（prompt） | 272,405,284 | N/A | — |
| 　└ 其中缓存命中 | N/A | 见 cache_hit_rate | — |
| reasoning token | 555,907 | 服务端不单独导出 | — |

| 派生指标 | 值 | 口径 |
|---|---|---|
| 平均输出速率 | **764.1 tok/s** | 客户端 `output_token_throughput` |
| 平均输入速率 | **148,853.7 tok/s** | 客户端 `input_token_throughput` |
| 输入/输出比 | **194.8 : 1** | 累计 token 之比 |
| 平均每请求输出 | **356.7 tok** | 累计 / 请求数 |
| 平均每请求输入 | **69,491 tok** | 累计 / 请求数 |

> 吞吐用客户端自报值。

> `output_sequence_length.sum` 与 `total_usage_completion_tokens` 一致（1,398,262）。

## 8. 数据核对

| 来源 | 请求数 |
|---|---|
| 客户端 request_count | 3,920.0 |

> 服务端 count == 客户端 count ⇒ 该窗口无生产流量混入，两侧指标可直接对比。
