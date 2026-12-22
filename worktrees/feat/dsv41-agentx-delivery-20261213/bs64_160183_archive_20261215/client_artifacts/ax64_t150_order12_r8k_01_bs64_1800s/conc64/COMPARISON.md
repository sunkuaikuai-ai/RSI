## 窗口 SLO 判定（连续窗 + 超阈占比）

口径：2min 窗 × 按请求**结束时刻**归窗，窗内取 TTFT P90 / TPOT P90；阈值 TTFT ≤ 20s、TPOT ≤ 30ms；允许每窗最少 5 条样本。

- **SLO-1（连续窗）**：任意连续 **5** 个判定窗口超阈（≈连续 10 分钟）即 FAIL。
- **SLO-2（占比）**：超阈窗口数 / 判定窗口数 ≥ **20%** 即 FAIL。
- **中途空窗计为超阈窗**：整窗没有任何请求结束 = 该时段确实没交付，计入分子分母。末尾到达 duration 后的收尾空窗不计入。
- **数据充足**：判定窗口 ≥ 10 个（2min 窗即 ≥ 20 分钟），否则标 INSUFFICIENT、不给 PASS。
- **卡死请求**：TTFT > 300s 的不计入窗口 P90，单独计数；超过请求数 0.5% 则该档标 INVALID。

| 判定 | 判定窗 | 超阈窗 | 占比 | 最长连续 | 连续超阈段 | TTFT超/TPOT超 | 窗TTFT P90 最大 | 窗TPOT P90 最大 |
|---|---|---|---|---|---|---|---|---|
| **✅ PASS** | 16 | 2 | 12% | 1 | — | 2/0 | 23,092 ms | 15.9 ms |

> ✅ 稳定达标：16 个判定窗口中 2 个超阈（12%，下限 20%），最长连续 1 窗（下限 5 窗）。

### 数据概览

| 项 | 值 |
|---|---|
| 请求总数（成功+失败） | 4,906 |
| 失败/未完成（无 TTFT） | 22 |
| 待判定请求 | 4,884 |
| 卡死请求（TTFT > 300s） | 0 （0.00%） |
| 观测跨度 | 30.1 分钟（16 个 2min 窗格） |
| 判定窗 / 剔除窗 | 16 / 0 |
| AIPerf 记录时长 | 1808s |

<details><summary>逐窗明细</summary>

| 窗 | 起止(分钟) | n | TTFT P90 (ms) | TPOT P90 (ms) | 状态 |
|---|---|---|---|---|---|
| w0 | 0–2 | 699 | 11,119 | 15.9 | ✅ |
| w1 | 2–4 | 369 | 21,069 | 12.4 | ❌ 超阈（TTFT） |
| w2 | 4–6 | 425 | 19,134 | 14.0 | ✅ |
| w3 | 6–8 | 466 | 17,707 | 13.6 | ✅ |
| w4 | 8–10 | 419 | 18,928 | 12.6 | ✅ |
| w5 | 10–12 | 340 | 23,092 | 11.0 | ❌ 超阈（TTFT） |
| w6 | 12–14 | 404 | 17,271 | 12.1 | ✅ |
| w7 | 14–16 | 404 | 9,911 | 11.7 | ✅ |
| w8 | 16–18 | 306 | 5,559 | 10.8 | ✅ |
| w9 | 18–20 | 217 | 9,135 | 10.2 | ✅ |
| w10 | 20–22 | 187 | 7,460 | 10.9 | ✅ |
| w11 | 22–24 | 166 | 5,919 | 10.6 | ✅ |
| w12 | 24–26 | 150 | 6,391 | 9.9 | ✅ |
| w13 | 26–28 | 166 | 4,528 | 9.4 | ✅ |
| w14 | 28–30 | 161 | 2,586 | 9.4 | ✅ |
| w15 | 30–32 | 5 | 5,480 | 10.1 | ✅ |

</details>

> **归窗依据**：按请求结束时刻把该请求的 (TTFT, TPOT) 记入窗口。按开始时刻归窗会让长请求污染它启动的那个窗口；实测三种归窗（start/ack/end）在 PASS/FAIL 上结论一致，end 最保守。

---

# 客户端 vs 服务端 指标总表

产物目录：`/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_t150_order12_r8k_01_bs64_1800s/conc64`

> ⚠️ 未找到 server_metrics_export.json，服务端列将为空。检查 yaml 的 `server_metrics.enabled`。

## 0. AgentX 原生 goodput 结果（原样输出，未加工）

AIPerf 版本：`1.0.7` ｜ SLA：`time_to_first_token:20000 inter_token_latency:30`（TTFT ≤20s / TPOT ≤30ms）

| AgentX 原生指标 | 值 | 单位 |
|---|---|---|
| `goodput` | **2.5547** | requests/sec |
| `good_request_count` | 4,618 | requests |
| `request_count` | 4,884 | requests |
| `request_throughput` | 2.701820 | requests/sec |
| `good_request_fraction` | 94.13% | ratio |
| `benchmark_duration` | 1,807.656 | sec |
| `error_request_count` | 22 | requests |
| `request_error_rate` | 0.448% | % |

> **`good_request_fraction` 的分母含失败请求**：4,618 ÷ (4,884 + 22) = 94.13%，这正是 AIPerf 的定义（`good_request_fraction_metric.py`）。所以本组达标率是 **94.55%**（4,618/4,884），另有 **22 条失败请求**。

> 一致性校验：`goodput ÷ request_throughput` = 2.554669 ÷ 2.701820 = **0.9455**；`good_request_count ÷ request_count` = 4,618 ÷ 4,884 = **0.9455** —— 一致 ✓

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
│                          Time to First Token (ms) │   9,418.36 │   174.79 │  37,646.42 │  29,688.30 │  18,159.02 │  8,474.84 │  6,643.49 │
│                         Time to Second Token (ms) │     103.70 │     0.00 │  10,773.89 │   1,192.92 │     239.33 │     27.54 │    290.40 │
│                   Time to First Output Token (ms) │  10,827.21 │   281.51 │  60,466.36 │  33,729.59 │  19,955.33 │  9,565.18 │  7,482.28 │
│                              Request Latency (ms) │  12,798.91 │   509.33 │ 121,190.40 │  42,924.45 │  22,683.16 │ 11,294.48 │  8,937.49 │
│                              Decode Duration (ms) │   3,380.55 │     0.00 │ 105,834.93 │  27,622.03 │   7,572.87 │  1,687.49 │  5,626.06 │
│                         Full Decode Duration (ms) │   3,787.26 │     0.10 │ 105,836.80 │  28,660.31 │   8,478.32 │  1,956.00 │  5,962.95 │
│                          Inter Token Latency (ms) │       8.08 │     0.00 │      72.08 │      17.58 │      12.71 │      7.89 │      3.79 │
│                 Full-Response Inter Token Latency │       9.13 │     0.02 │      72.22 │      17.60 │      13.16 │      9.02 │      3.47 │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Output Token Throughput Per User │     183.49 │    13.87 │  10,808.51 │   1,139.74 │     262.86 │    126.08 │    370.10 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│     E2E Output Token Throughput (tokens/sec/user) │      34.74 │     0.13 │     731.53 │     140.38 │      78.81 │     23.62 │     37.17 │
│    Full-Response Output Token Throughput Per User │     181.74 │    13.85 │  41,383.88 │   1,075.88 │     196.17 │    110.91 │    877.53 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│                   Output Sequence Length (tokens) │     371.01 │     2.00 │   7,130.00 │   2,619.29 │     806.00 │    212.00 │    504.62 │
│                    Input Sequence Length (tokens) │  75,005.41 │ 2,186.00 │ 261,963.00 │ 254,082.00 │ 197,243.50 │ 46,948.50 │ 65,360.93 │
│              Output Token Throughput (tokens/sec) │   1,002.41 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│               Input Token Throughput (tokens/sec) │ 202,651.10 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                 Request Throughput (requests/sec) │       2.70 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                            Goodput (requests/sec) │       2.55 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Completed Requests (Success + Error) │   4,906.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                                        (requests) │            │          │            │            │            │           │           │
│                            Request Error Rate (%) │       0.45 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                          Request Count (requests) │   4,884.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                  Request Latency (error-adjusted) │        N/A │   509.33 │        N/A │  47,933.24 │  22,922.00 │ 11,318.19 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│              Time to First Token (error-adjusted) │        N/A │   174.79 │        N/A │  31,875.56 │  18,291.38 │  8,509.11 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│             Full Decode Duration (error-adjusted) │        N/A │     0.10 │        N/A │  35,492.89 │   8,626.24 │  1,967.96 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Decode Duration (error-adjusted) │        N/A │     0.00 │        N/A │  33,960.36 │   7,775.82 │  1,693.60 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│              Inter Token Latency (error-adjusted) │        N/A │     0.00 │        N/A │      19.61 │      12.83 │      7.91 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                 Full-Response Inter Token Latency │        N/A │     0.02 │        N/A │      19.61 │      13.23 │      9.03 │       N/A │
│                                  (error-adjusted) │            │          │            │            │            │           │           │
│                                              (ms) │            │          │            │            │            │           │           │
└───────────────────────────────────────────────────┴────────────┴──────────┴────────────┴────────────┴────────────┴───────────┴───────────┘
```

> 表中 `Goodput` 小于 `Request Throughput` 是本组**266 条请求超限**（占比 5.9%）的体现。**后者没有被裁剪** —— 它统计全部请求，前者只统计达标的那些，两者并列正是为了让你看出「有多少产能是有效的」。

## 摘要（结论速览）

完成请求 **4,884**

**本组实测分位（ms）**：
TTFT p50=8,475 p90=18,159 p99=29,688 ｜ TPOT p50=7.89 p90=12.71 p99=17.58

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 4,882/4,884 | 100.0% | **1,002.4** | 100.0% | TTFT P100 / TPOT P100 |
| 中等 | ≤50s | ≤35ms | 4,882/4,884 | 100.0% | **1,002.4** | 100.0% | TTFT P100 / TPOT P100 |
| 较严 | ≤40s | ≤35ms | 4,882/4,884 | 100.0% | **1,002.4** | 100.0% | TTFT P100 / TPOT P100 |
| 严格 | ≤30s | ≤30ms | 4,841/4,884 | 99.1% | **991.8** | 98.9% | TTFT P99 / TPOT P100 |
| 极严 | ≤20s | ≤30ms | 4,618/4,884 | 94.6% | **931.0** | 92.9% | TTFT P95 / TPOT P100 |

全量输出吞吐（无 SLA）= **1,002.4 tok/s**；goodput 是其中同时满足 TTFT 与 TPOT 上限的部分。

> **业务口径 SLA（TTFT ≤20s / TPOT ≤30ms）**：达标 **4,618/4,884（94.6%）**，goodput **931.0 tok/s**（全量的 92.9%）。

> **速读**：最严档（TTFT ≤20s / TPOT ≤30ms）仍有 **266 条请求超限**（达标率 94.6%），goodput 为全量的 92.9%。尚未跌破 90%，但已有可见损失。

> 判定为**逐请求**口径（TTFT 与 TPOT 同时达标才计入），不是 avg / P50 / P90 整组判定。详见 §5。

## 1. TTFT（Time To First Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 9,418.4 | 8,474.8 | 18,159.0 | 29,688.3 |

> **为什么服务端只有 decode 的 TTFT？**

> PD 分离下，第一个 token 由 **decode worker 生成**。prefill worker 交付 KV cache 后就结束了，它测不到「首 token 返回」这个时刻，因此**不导出** `time_to_first_token`。这不是缺数据，是架构决定的。

> 对照：`e2e_request_latency` 两个 worker 都有，因为那是各 worker **自己**的请求处理时长。

> 两侧 n 相同（每请求一个样本），avg/p50 可直接对比。服务端 p90 可能卡在 histogram 桶边界（如 20.0s），该档精度有限，尾部以客户端为准。

## 2. TPOT（Time Per Output Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) | 样本数 |
|---|---|---|---|---|---|---|
| **客户端** inter_token_latency | — | 8.08 | 7.89 | 12.71 | 17.58 | 4,884.0 请求 |

> **三者的分母不同，不能混用：**

> - 客户端 `inter_token_latency` = `(request_latency − ttft) / (output_len − 1)`，用本批数据算 = (12,798.9 − 9,418.4) / (371.0 − 1) = **8.08 ms**。分母是 token 间隔数，**prefill 等待已被减去**。

> - 服务端 `inter_token_latency_seconds` 是每个 token 间隔的**原始样本**（n ≈ N/A），直接统计所有间隔。

> - 服务端 `request_time_per_output_token_seconds` = `整请求时长 / output_len`，**含 prefill 等待**，所以比前两者都大。

> **建议**：看纯解码速度用客户端值（8.08ms）；看端到端每 token 成本用 request_time（N/Ams）。

## 3. Request Latency（端到端）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 12,798.9 | 11,294.5 | 22,683.2 | 42,924.4 |

## 4. 吞吐

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| 请求吞吐 (req/s) | 2.70 | N/A | — |
| 输出吞吐 (tok/s) | 1,002.4 | N/A | — |
| 输入吞吐 (tok/s) | 202,651.1 | 见 delta_server_metrics.py | — |

> 服务端 `gen_throughput` 是**单个 dp_rank 的瞬时 gauge**，decode 有 8 个 dp_rank，不能直接和客户端全局值比。本表用 `generation_tokens_histogram.sum / 窗口` 算全局值，这样才和客户端同口径。

## 5. Goodput（SLA 内有效吞吐）

口径：`goodput = Σ(满足 SLA 的请求的 output_tokens) / 窗口(1,807.7s)`。

> **判定粒度是「逐请求」，不是 avg / P50 / P90。**

> 每个请求单独检查 `TTFT ≤ 上限 且 TPOT ≤ 上限`，达标才计入分子。
> 用 avg 或分位数判定会失真：
> (a) avg/P50 会被大量快请求稀释，严重高估；
> (b) P90 是「整组过或整组不过」的开关，
> 反映不了「多少比例的产能是有效的」。
> 业界对 goodput 的标准定义即逐请求 SLO 满足率（DistServe 等）。

本组实测分位（ms）：TTFT p50=8,475 p90=18,159 p99=29,688 ｜ TPOT p50=7.89 p90=12.71 p99=17.58

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 4,882/4,884 | 100.0% | **1,002.4** | 100.0% | TTFT P100 / TPOT P100 |
| 中等 | ≤50s | ≤35ms | 4,882/4,884 | 100.0% | **1,002.4** | 100.0% | TTFT P100 / TPOT P100 |
| 较严 | ≤40s | ≤35ms | 4,882/4,884 | 100.0% | **1,002.4** | 100.0% | TTFT P100 / TPOT P100 |
| 严格 | ≤30s | ≤30ms | 4,841/4,884 | 99.1% | **991.8** | 98.9% | TTFT P99 / TPOT P100 |
| 极严 | ≤20s | ≤30ms | 4,618/4,884 | 94.6% | **931.0** | 92.9% | TTFT P95 / TPOT P100 |

> 「该阈值≈本组分位」一列把绝对阈值翻译成百分位，方便与常见「TTFT P90 < X ms」类 SLA 对照。**但判定本身仍是逐请求的**：

> 例如「中等」档 TTFT 上限 50s 在本组对应 P100，意思是 100% 的请求 TTFT 达标；goodput 只累加这部分请求的 token，而不是「P90 达标就整组算过」。

对照：无 SLA 的全量输出吞吐 = **1,002.4 tok/s**（即 `output_token_throughput`，含所有超时请求）。

> **业务口径 SLA：TTFT ≤20s / TPOT ≤30ms** → 达标 4,618/4,884（94.6%），goodput **931.0 tok/s**，为全量的 92.9%。

**交叉校验（AIPerf 原生 `goodput` 指标）**：达标请求 4,618 条，本脚本逐请求判定为 4,618 条 —— 完全相等 ✓。

同组阈值下 AIPerf 原生 goodput = **2.555 req/s**（按请求数加权），本脚本为 **931.0 tok/s**（按 token 加权）。**两者单位不同、不可直接比较**：req/s 把一条 361 轮的会话和一条单轮请求算作同一个 1，tok/s 则按实际产出计。
本组平均每条达标请求贡献 **364 output token**（931.0 ÷ 2.555），可用来判断本组负载是「长会话为主」还是「短请求为主」。

> **怎么读这张表**：goodput 与吞吐的差距 = 延迟越界浪费掉的产能。

> - 若某档 goodput 已明显低于全量吞吐（如 <90%），说明该 SLA 下已有相当比例请求不达标，**加并发只会更糟**。

> - **SLA 应由业务方给定**。上表提供敏感度曲线，用于判断「在给定 SLA 下，当前并发是否还划算」。

> - 业务口径已定：TTFT ≤20s / TPOT ≤30ms（见上）。上表用于看阈值再收紧时的损失曲线。

## 6. KV / Prefix Cache 命中率

| 来源 | 引擎 | 命中率 | 口径 |
|---|---|---|---|
| **客户端** overall_usage_prompt_cache_read_pct | — | **N/A** | 服务端 SSE usage 块的**累计**加权平均 |

**token 明细**：命中 N/A / 总计 366,326,414.0 = N/A

> ⚠️ 客户端值是**累计口径**（整个跑测窗口的加权平均），服务端 `cache_hit_rate` 是**瞬时 gauge**。大量采样点落在请求间隙（值为 0），做时序平均会严重低估。**以客户端值为准。**

## 7. Token 总量（整个跑测窗口）

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| **输出 token（生成）** | **1,812,035** | **N/A** | — |
| 输入 token（prompt） | 366,326,414 | N/A | — |
| 　└ 其中缓存命中 | N/A | 见 cache_hit_rate | — |
| reasoning token | 682,199 | 服务端不单独导出 | — |

| 派生指标 | 值 | 口径 |
|---|---|---|
| 平均输出速率 | **1,002.4 tok/s** | 客户端 `output_token_throughput` |
| 平均输入速率 | **202,651.1 tok/s** | 客户端 `input_token_throughput` |
| 输入/输出比 | **202.2 : 1** | 累计 token 之比 |
| 平均每请求输出 | **371.0 tok** | 累计 / 请求数 |
| 平均每请求输入 | **75,005 tok** | 累计 / 请求数 |

> 吞吐用客户端自报值。

> `output_sequence_length.sum` 与 `total_usage_completion_tokens` 一致（1,812,035）。

## 8. 数据核对

| 来源 | 请求数 |
|---|---|
| 客户端 request_count | 4,884.0 |

> 服务端 count == 客户端 count ⇒ 该窗口无生产流量混入，两侧指标可直接对比。
