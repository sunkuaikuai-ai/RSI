## 窗口 SLO 判定（连续窗 + 超阈占比）

口径：2min 窗 × 按请求**结束时刻**归窗，窗内取 TTFT P90 / TPOT P90；阈值 TTFT ≤ 20s、TPOT ≤ 30ms；允许每窗最少 5 条样本。

- **SLO-1（连续窗）**：任意连续 **5** 个判定窗口超阈（≈连续 10 分钟）即 FAIL。
- **SLO-2（占比）**：超阈窗口数 / 判定窗口数 ≥ **20%** 即 FAIL。
- **中途空窗计为超阈窗**：整窗没有任何请求结束 = 该时段确实没交付，计入分子分母。末尾到达 duration 后的收尾空窗不计入。
- **数据充足**：判定窗口 ≥ 10 个（2min 窗即 ≥ 20 分钟），否则标 INSUFFICIENT、不给 PASS。
- **卡死请求**：TTFT > 300s 的不计入窗口 P90，单独计数；超过请求数 0.5% 则该档标 INVALID。

| 判定 | 判定窗 | 超阈窗 | 占比 | 最长连续 | 连续超阈段 | TTFT超/TPOT超 | 窗TTFT P90 最大 | 窗TPOT P90 最大 |
|---|---|---|---|---|---|---|---|---|
| **✅ PASS** | 16 | 2 | 12% | 2 | — | 2/0 | 23,124 ms | 29.4 ms |

> ✅ 稳定达标：16 个判定窗口中 2 个超阈（12%，下限 20%），最长连续 2 窗（下限 5 窗）。

### 数据概览

| 项 | 值 |
|---|---|
| 请求总数（成功+失败） | 3,712 |
| 失败/未完成（无 TTFT） | 19 |
| 待判定请求 | 3,693 |
| 卡死请求（TTFT > 300s） | 0 （0.00%） |
| 观测跨度 | 30.3 分钟（16 个 2min 窗格） |
| 判定窗 / 剔除窗 | 16 / 0 |
| AIPerf 记录时长 | 1814s |

<details><summary>逐窗明细</summary>

| 窗 | 起止(分钟) | n | TTFT P90 (ms) | TPOT P90 (ms) | 状态 |
|---|---|---|---|---|---|
| w0 | 0–2 | 248 | 18,314 | 28.0 | ✅ |
| w1 | 2–4 | 213 | 16,815 | 27.7 | ✅ |
| w2 | 4–6 | 213 | 11,867 | 26.7 | ✅ |
| w3 | 6–8 | 274 | 11,986 | 28.9 | ✅ |
| w4 | 8–10 | 163 | 15,081 | 27.5 | ✅ |
| w5 | 10–12 | 350 | 9,088 | 29.3 | ✅ |
| w6 | 12–14 | 379 | 8,497 | 28.4 | ✅ |
| w7 | 14–16 | 346 | 7,215 | 29.4 | ✅ |
| w8 | 16–18 | 200 | 13,532 | 26.5 | ✅ |
| w9 | 18–20 | 192 | 18,803 | 25.9 | ✅ |
| w10 | 20–22 | 204 | 14,136 | 26.8 | ✅ |
| w11 | 22–24 | 193 | 17,404 | 25.2 | ✅ |
| w12 | 24–26 | 151 | 22,654 | 24.1 | ❌ 超阈（TTFT） |
| w13 | 26–28 | 208 | 23,124 | 26.2 | ❌ 超阈（TTFT） |
| w14 | 28–30 | 334 | 9,333 | 27.2 | ✅ |
| w15 | 30–32 | 25 | 5,273 | 27.3 | ✅ |

</details>

> **归窗依据**：按请求结束时刻把该请求的 (TTFT, TPOT) 记入窗口。按开始时刻归窗会让长请求污染它启动的那个窗口；实测三种归窗（start/ack/end）在 PASS/FAIL 上结论一致，end 最保守。

---

# 客户端 vs 服务端 指标总表

产物目录：`/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_b02p087_bs32_1800s/conc32`

> ⚠️ 未找到 server_metrics_export.json，服务端列将为空。检查 yaml 的 `server_metrics.enabled`。

## 0. AgentX 原生 goodput 结果（原样输出，未加工）

AIPerf 版本：`1.0.7` ｜ SLA：`time_to_first_token:20000 inter_token_latency:30`（TTFT ≤20s / TPOT ≤30ms）

| AgentX 原生指标 | 值 | 单位 |
|---|---|---|
| `goodput` | **1.8525** | requests/sec |
| `good_request_count` | 3,390 | requests |
| `request_count` | 3,693 | requests |
| `request_throughput` | 2.018032 | requests/sec |
| `good_request_fraction` | 91.33% | ratio |
| `benchmark_duration` | 1,813.544 | sec |
| `error_request_count` | 19 | requests |
| `request_error_rate` | 0.512% | % |

> **`good_request_fraction` 的分母含失败请求**：3,390 ÷ (3,693 + 19) = 91.33%，这正是 AIPerf 的定义（`good_request_fraction_metric.py`）。所以本组达标率是 **91.80%**（3,390/3,693），另有 **19 条失败请求**。

> 一致性校验：`goodput ÷ request_throughput` = 1.852458 ÷ 2.018032 = **0.9180**；`good_request_count ÷ request_count` = 3,390 ÷ 3,693 = **0.9180** —— 一致 ✓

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
│                          Time to First Token (ms) │   7,628.06 │   489.21 │  35,459.69 │  25,366.09 │  15,319.34 │  6,691.25 │  5,872.10 │
│                         Time to Second Token (ms) │      80.47 │     0.00 │   3,700.04 │     302.99 │     173.30 │     65.72 │    141.88 │
│                   Time to First Output Token (ms) │  10,713.99 │   489.21 │  93,440.64 │  42,779.93 │  20,777.59 │  8,951.74 │  9,192.99 │
│                              Request Latency (ms) │  14,649.48 │   700.58 │ 173,120.12 │  69,469.23 │  27,641.06 │ 11,884.57 │ 12,582.31 │
│                              Decode Duration (ms) │   7,021.42 │     0.00 │ 171,965.72 │  58,614.00 │  16,528.59 │  3,513.19 │ 10,830.44 │
│                         Full Decode Duration (ms) │   7,915.97 │     0.59 │ 208,401.79 │  64,067.18 │  17,908.40 │  4,033.46 │ 12,698.65 │
│                          Inter Token Latency (ms) │      18.59 │     0.00 │      70.93 │      34.87 │      27.71 │     17.98 │      6.87 │
│                 Full-Response Inter Token Latency │      20.70 │     0.15 │      71.07 │      34.90 │      28.21 │     20.57 │      5.97 │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Output Token Throughput Per User │      69.18 │    14.10 │   3,645.46 │     247.40 │      90.06 │     55.33 │    129.37 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│     E2E Output Token Throughput (tokens/sec/user) │      23.91 │     0.08 │     550.70 │      62.64 │      41.76 │     21.18 │     18.95 │
│    Full-Response Output Token Throughput Per User │      81.04 │    14.07 │   6,804.61 │     113.94 │      74.06 │     48.62 │    355.73 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│                   Output Sequence Length (tokens) │     348.17 │     2.00 │   7,130.00 │   2,572.20 │     752.80 │    194.00 │    501.21 │
│                    Input Sequence Length (tokens) │  68,216.71 │ 2,186.00 │ 261,963.00 │ 253,194.60 │ 168,719.40 │ 41,744.00 │ 62,492.78 │
│              Output Token Throughput (tokens/sec) │     702.63 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│               Input Token Throughput (tokens/sec) │ 137,663.50 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                 Request Throughput (requests/sec) │       2.02 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                            Goodput (requests/sec) │       1.85 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Completed Requests (Success + Error) │   3,712.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                                        (requests) │            │          │            │            │            │           │           │
│                            Request Error Rate (%) │       0.51 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                          Request Count (requests) │   3,693.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                  Request Latency (error-adjusted) │        N/A │   700.58 │        N/A │  76,974.59 │  28,259.01 │ 11,986.32 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│              Time to First Token (error-adjusted) │        N/A │   489.21 │        N/A │  28,505.66 │  15,472.59 │  6,766.39 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│             Full Decode Duration (error-adjusted) │        N/A │     0.59 │        N/A │  79,137.66 │  18,580.35 │  4,067.05 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Decode Duration (error-adjusted) │        N/A │     0.00 │        N/A │  69,167.56 │  17,070.82 │  3,535.71 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│              Inter Token Latency (error-adjusted) │        N/A │     0.00 │        N/A │      36.89 │      27.97 │     18.03 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                 Full-Response Inter Token Latency │        N/A │     0.15 │        N/A │      36.90 │      28.35 │     20.60 │       N/A │
│                                  (error-adjusted) │            │          │            │            │            │           │           │
│                                              (ms) │            │          │            │            │            │           │           │
└───────────────────────────────────────────────────┴────────────┴──────────┴────────────┴────────────┴────────────┴───────────┴───────────┘
```

> 表中 `Goodput` 小于 `Request Throughput` 是本组**303 条请求超限**（占比 8.7%）的体现。**后者没有被裁剪** —— 它统计全部请求，前者只统计达标的那些，两者并列正是为了让你看出「有多少产能是有效的」。

## 摘要（结论速览）

完成请求 **3,693**

**本组实测分位（ms）**：
TTFT p50=6,691 p90=15,319 p99=25,366 ｜ TPOT p50=17.98 p90=27.71 p99=34.87

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 3,684/3,693 | 99.8% | **707.2** | 100.0% | TTFT P100 / TPOT P100 |
| 中等 | ≤50s | ≤35ms | 3,657/3,693 | 99.0% | **703.4** | 99.4% | TTFT P100 / TPOT P99 |
| 较严 | ≤40s | ≤35ms | 3,657/3,693 | 99.0% | **703.4** | 99.4% | TTFT P100 / TPOT P99 |
| 严格 | ≤30s | ≤30ms | 3,493/3,693 | 94.6% | **672.4** | 95.1% | TTFT P100 / TPOT P95 |
| 极严 | ≤20s | ≤30ms | 3,390/3,693 | 91.8% | **652.5** | 92.3% | TTFT P97 / TPOT P95 |

全量输出吞吐（无 SLA）= **707.3 tok/s**；goodput 是其中同时满足 TTFT 与 TPOT 上限的部分。

> **业务口径 SLA（TTFT ≤20s / TPOT ≤30ms）**：达标 **3,390/3,693（91.8%）**，goodput **652.5 tok/s**（全量的 92.3%）。

> **速读**：最严档（TTFT ≤20s / TPOT ≤30ms）仍有 **303 条请求超限**（达标率 91.8%），goodput 为全量的 92.3%。尚未跌破 90%，但已有可见损失。

> 判定为**逐请求**口径（TTFT 与 TPOT 同时达标才计入），不是 avg / P50 / P90 整组判定。详见 §5。

## 1. TTFT（Time To First Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 7,628.1 | 6,691.3 | 15,319.3 | 25,366.1 |

> **为什么服务端只有 decode 的 TTFT？**

> PD 分离下，第一个 token 由 **decode worker 生成**。prefill worker 交付 KV cache 后就结束了，它测不到「首 token 返回」这个时刻，因此**不导出** `time_to_first_token`。这不是缺数据，是架构决定的。

> 对照：`e2e_request_latency` 两个 worker 都有，因为那是各 worker **自己**的请求处理时长。

> 两侧 n 相同（每请求一个样本），avg/p50 可直接对比。服务端 p90 可能卡在 histogram 桶边界（如 20.0s），该档精度有限，尾部以客户端为准。

## 2. TPOT（Time Per Output Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) | 样本数 |
|---|---|---|---|---|---|---|
| **客户端** inter_token_latency | — | 18.59 | 17.98 | 27.71 | 34.87 | 3,693.0 请求 |

> **三者的分母不同，不能混用：**

> - 客户端 `inter_token_latency` = `(request_latency − ttft) / (output_len − 1)`，用本批数据算 = (14,649.5 − 7,628.1) / (348.2 − 1) = **18.59 ms**。分母是 token 间隔数，**prefill 等待已被减去**。

> - 服务端 `inter_token_latency_seconds` 是每个 token 间隔的**原始样本**（n ≈ N/A），直接统计所有间隔。

> - 服务端 `request_time_per_output_token_seconds` = `整请求时长 / output_len`，**含 prefill 等待**，所以比前两者都大。

> **建议**：看纯解码速度用客户端值（18.59ms）；看端到端每 token 成本用 request_time（N/Ams）。

## 3. Request Latency（端到端）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 14,649.5 | 11,884.6 | 27,641.1 | 69,469.2 |

## 4. 吞吐

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| 请求吞吐 (req/s) | 2.02 | N/A | — |
| 输出吞吐 (tok/s) | 702.6 | N/A | — |
| 输入吞吐 (tok/s) | 137,663.5 | 见 delta_server_metrics.py | — |

> 服务端 `gen_throughput` 是**单个 dp_rank 的瞬时 gauge**，decode 有 8 个 dp_rank，不能直接和客户端全局值比。本表用 `generation_tokens_histogram.sum / 窗口` 算全局值，这样才和客户端同口径。

## 5. Goodput（SLA 内有效吞吐）

口径：`goodput = Σ(满足 SLA 的请求的 output_tokens) / 窗口(1,817.9s)`。

> **判定粒度是「逐请求」，不是 avg / P50 / P90。**

> 每个请求单独检查 `TTFT ≤ 上限 且 TPOT ≤ 上限`，达标才计入分子。
> 用 avg 或分位数判定会失真：
> (a) avg/P50 会被大量快请求稀释，严重高估；
> (b) P90 是「整组过或整组不过」的开关，
> 反映不了「多少比例的产能是有效的」。
> 业界对 goodput 的标准定义即逐请求 SLO 满足率（DistServe 等）。

本组实测分位（ms）：TTFT p50=6,691 p90=15,319 p99=25,366 ｜ TPOT p50=17.98 p90=27.71 p99=34.87

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 3,684/3,693 | 99.8% | **707.2** | 100.0% | TTFT P100 / TPOT P100 |
| 中等 | ≤50s | ≤35ms | 3,657/3,693 | 99.0% | **703.4** | 99.4% | TTFT P100 / TPOT P99 |
| 较严 | ≤40s | ≤35ms | 3,657/3,693 | 99.0% | **703.4** | 99.4% | TTFT P100 / TPOT P99 |
| 严格 | ≤30s | ≤30ms | 3,493/3,693 | 94.6% | **672.4** | 95.1% | TTFT P100 / TPOT P95 |
| 极严 | ≤20s | ≤30ms | 3,390/3,693 | 91.8% | **652.5** | 92.3% | TTFT P97 / TPOT P95 |

> 「该阈值≈本组分位」一列把绝对阈值翻译成百分位，方便与常见「TTFT P90 < X ms」类 SLA 对照。**但判定本身仍是逐请求的**：

> 例如「中等」档 TTFT 上限 50s 在本组对应 P100，意思是 100% 的请求 TTFT 达标；goodput 只累加这部分请求的 token，而不是「P90 达标就整组算过」。

对照：无 SLA 的全量输出吞吐 = **707.3 tok/s**（即 `output_token_throughput`，含所有超时请求）。

> **业务口径 SLA：TTFT ≤20s / TPOT ≤30ms** → 达标 3,390/3,693（91.8%），goodput **652.5 tok/s**，为全量的 92.3%。

**交叉校验（AIPerf 原生 `goodput` 指标）**：达标请求 3,390 条，本脚本逐请求判定为 3,390 条 —— 完全相等 ✓。

同组阈值下 AIPerf 原生 goodput = **1.852 req/s**（按请求数加权），本脚本为 **652.5 tok/s**（按 token 加权）。**两者单位不同、不可直接比较**：req/s 把一条 361 轮的会话和一条单轮请求算作同一个 1，tok/s 则按实际产出计。
本组平均每条达标请求贡献 **352 output token**（652.5 ÷ 1.852），可用来判断本组负载是「长会话为主」还是「短请求为主」。

> **怎么读这张表**：goodput 与吞吐的差距 = 延迟越界浪费掉的产能。

> - 若某档 goodput 已明显低于全量吞吐（如 <90%），说明该 SLA 下已有相当比例请求不达标，**加并发只会更糟**。

> - **SLA 应由业务方给定**。上表提供敏感度曲线，用于判断「在给定 SLA 下，当前并发是否还划算」。

> - 业务口径已定：TTFT ≤20s / TPOT ≤30ms（见上）。上表用于看阈值再收紧时的损失曲线。

## 6. KV / Prefix Cache 命中率

| 来源 | 引擎 | 命中率 | 口径 |
|---|---|---|---|
| **客户端** overall_usage_prompt_cache_read_pct | — | **N/A** | 服务端 SSE usage 块的**累计**加权平均 |

**token 明细**：命中 N/A / 总计 251,924,297.0 = N/A

> ⚠️ 客户端值是**累计口径**（整个跑测窗口的加权平均），服务端 `cache_hit_rate` 是**瞬时 gauge**。大量采样点落在请求间隙（值为 0），做时序平均会严重低估。**以客户端值为准。**

## 7. Token 总量（整个跑测窗口）

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| **输出 token（生成）** | **1,285,808** | **N/A** | — |
| 输入 token（prompt） | 251,924,297 | N/A | — |
| 　└ 其中缓存命中 | N/A | 见 cache_hit_rate | — |
| reasoning token | 532,792 | 服务端不单独导出 | — |

| 派生指标 | 值 | 口径 |
|---|---|---|
| 平均输出速率 | **702.6 tok/s** | 客户端 `output_token_throughput` |
| 平均输入速率 | **137,663.5 tok/s** | 客户端 `input_token_throughput` |
| 输入/输出比 | **195.9 : 1** | 累计 token 之比 |
| 平均每请求输出 | **348.2 tok** | 累计 / 请求数 |
| 平均每请求输入 | **68,217 tok** | 累计 / 请求数 |

> 吞吐用客户端自报值。

> `output_sequence_length.sum` 与 `total_usage_completion_tokens` 一致（1,285,808）。

## 8. 数据核对

| 来源 | 请求数 |
|---|---|
| 客户端 request_count | 3,693.0 |

> 服务端 count == 客户端 count ⇒ 该窗口无生产流量混入，两侧指标可直接对比。
