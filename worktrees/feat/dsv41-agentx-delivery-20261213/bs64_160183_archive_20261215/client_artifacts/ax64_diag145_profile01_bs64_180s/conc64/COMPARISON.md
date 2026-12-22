## 窗口 SLO 判定（连续窗 + 超阈占比）

口径：2min 窗 × 按请求**结束时刻**归窗，窗内取 TTFT P90 / TPOT P90；阈值 TTFT ≤ 20s、TPOT ≤ 30ms；允许每窗最少 5 条样本。

- **SLO-1（连续窗）**：任意连续 **5** 个判定窗口超阈（≈连续 10 分钟）即 FAIL。
- **SLO-2（占比）**：超阈窗口数 / 判定窗口数 ≥ **20%** 即 FAIL。
- **中途空窗计为超阈窗**：整窗没有任何请求结束 = 该时段确实没交付，计入分子分母。末尾到达 duration 后的收尾空窗不计入。
- **数据充足**：判定窗口 ≥ 10 个（2min 窗即 ≥ 20 分钟），否则标 INSUFFICIENT、不给 PASS。
- **卡死请求**：TTFT > 300s 的不计入窗口 P90，单独计数；超过请求数 0.5% 则该档标 INVALID。

| 判定 | 判定窗 | 超阈窗 | 占比 | 最长连续 | 连续超阈段 | TTFT超/TPOT超 | 窗TTFT P90 最大 | 窗TPOT P90 最大 |
|---|---|---|---|---|---|---|---|---|
| **❌ FAIL** | 2 | 2 | 100% | 2 | — | 2/2 | 56,447 ms | 31.2 ms |

> ❌ 不达标：超阈窗占比 100% ≥ 20%。
> 主因：TTFT 超阈 2 窗、TPOT 超阈 2 窗（窗 TTFT P90 最大 56,447 ms，TPOT P90 最大 31.2 ms）。

### 数据概览

| 项 | 值 |
|---|---|
| 请求总数（成功+失败） | 404 |
| 失败/未完成（无 TTFT） | 1 |
| 待判定请求 | 403 |
| 卡死请求（TTFT > 300s） | 0 （0.00%） |
| 观测跨度 | 3.5 分钟（2 个 2min 窗格） |
| 判定窗 / 剔除窗 | 2 / 0 |
| AIPerf 记录时长 | 207s |

<details><summary>逐窗明细</summary>

| 窗 | 起止(分钟) | n | TTFT P90 (ms) | TPOT P90 (ms) | 状态 |
|---|---|---|---|---|---|
| w0 | 0–2 | 208 | 56,447 | 31.2 | ❌ 超阈（TTFT+TPOT） |
| w1 | 2–4 | 195 | 22,169 | 30.7 | ❌ 超阈（TTFT+TPOT） |

</details>

> **归窗依据**：按请求结束时刻把该请求的 (TTFT, TPOT) 记入窗口。按开始时刻归窗会让长请求污染它启动的那个窗口；实测三种归窗（start/ack/end）在 PASS/FAIL 上结论一致，end 最保守。

---

# 客户端 vs 服务端 指标总表

产物目录：`/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_diag145_profile01_bs64_180s/conc64`

> ⚠️ 未找到 server_metrics_export.json，服务端列将为空。检查 yaml 的 `server_metrics.enabled`。

## 0. AgentX 原生 goodput 结果（原样输出，未加工）

AIPerf 版本：`1.0.7` ｜ SLA：`time_to_first_token:20000 inter_token_latency:30`（TTFT ≤20s / TPOT ≤30ms）

| AgentX 原生指标 | 值 | 单位 |
|---|---|---|
| `goodput` | **1.0333** | requests/sec |
| `good_request_count` | 217 | requests |
| `request_count` | 403 | requests |
| `request_throughput` | 1.919038 | requests/sec |
| `good_request_fraction` | 53.71% | ratio |
| `benchmark_duration` | 206.930 | sec |
| `error_request_count` | 1 | requests |
| `request_error_rate` | 0.248% | % |

> **`good_request_fraction` 的分母含失败请求**：217 ÷ (403 + 1) = 53.71%，这正是 AIPerf 的定义（`good_request_fraction_metric.py`）。所以本组达标率是 **53.85%**（217/403），另有 **1 条失败请求**。

> 一致性校验：`goodput ÷ request_throughput` = 1.033328 ÷ 1.919038 = **0.5385**；`good_request_count ÷ request_count` = 217 ÷ 403 = **0.5385** —— 一致 ✓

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
│                          Time to First Token (ms) │  22,051.68 │   924.48 │  69,158.68 │  65,713.19 │  45,330.88 │ 17,957.04 │ 13,904.51 │
│                         Time to Second Token (ms) │      70.60 │     0.00 │     258.26 │     215.43 │     163.05 │     62.67 │     59.37 │
│                   Time to First Output Token (ms) │  25,564.43 │ 1,658.47 │ 105,058.00 │  69,038.21 │  49,848.11 │ 20,396.45 │ 15,759.99 │
│                              Request Latency (ms) │  29,121.16 │ 2,527.45 │ 117,401.88 │  96,622.81 │  53,728.64 │ 22,992.50 │ 18,138.53 │
│                              Decode Duration (ms) │   7,069.48 │     0.00 │  91,335.02 │  60,705.21 │  14,503.26 │  3,609.21 │ 11,249.13 │
│                         Full Decode Duration (ms) │   7,680.77 │     0.50 │  91,335.92 │  60,708.17 │  16,754.99 │  4,148.60 │ 11,757.50 │
│                          Inter Token Latency (ms) │      20.80 │     0.00 │      61.16 │      40.36 │      31.00 │     19.96 │      7.92 │
│                 Full-Response Inter Token Latency │      22.91 │     0.13 │      61.19 │      40.37 │      32.00 │     22.54 │      7.22 │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Output Token Throughput Per User │      54.26 │    16.35 │     148.45 │     122.69 │      81.48 │     49.92 │     21.00 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│     E2E Output Token Throughput (tokens/sec/user) │      10.31 │     0.21 │      51.44 │      38.73 │      21.54 │      7.86 │      8.26 │
│    Full-Response Output Token Throughput Per User │     113.81 │    16.34 │   7,967.37 │   3,657.07 │      70.43 │     44.36 │    618.87 │
│                                 (tokens/sec/user) │            │          │            │            │            │           │           │
│                   Output Sequence Length (tokens) │     312.87 │     5.00 │   3,736.00 │   2,479.54 │     622.80 │    182.00 │    443.01 │
│                    Input Sequence Length (tokens) │  57,357.61 │ 7,068.00 │ 249,320.00 │ 238,039.24 │ 122,183.40 │ 34,645.00 │ 52,461.05 │
│              Output Token Throughput (tokens/sec) │     600.42 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│               Input Token Throughput (tokens/sec) │ 110,071.42 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                 Request Throughput (requests/sec) │       1.92 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                            Goodput (requests/sec) │       1.03 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Completed Requests (Success + Error) │     404.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                                        (requests) │            │          │            │            │            │           │           │
│                            Request Error Rate (%) │       0.25 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                          Request Count (requests) │     403.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Time to First Token (error-adjusted) │        N/A │   924.48 │        N/A │  65,884.81 │  45,858.75 │ 17,959.58 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Request Latency (error-adjusted) │        N/A │ 2,527.45 │        N/A │ 109,627.67 │  54,316.18 │ 23,059.86 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│             Full Decode Duration (error-adjusted) │        N/A │     0.50 │        N/A │  72,820.91 │  17,672.21 │  4,150.56 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                  Decode Duration (error-adjusted) │        N/A │     0.00 │        N/A │  63,082.58 │  15,739.40 │  3,625.67 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│              Inter Token Latency (error-adjusted) │        N/A │     0.00 │        N/A │      41.00 │      31.08 │     19.97 │       N/A │
│                                              (ms) │            │          │            │            │            │           │           │
│                 Full-Response Inter Token Latency │        N/A │     0.13 │        N/A │      41.01 │      32.10 │     22.57 │       N/A │
│                                  (error-adjusted) │            │          │            │            │            │           │           │
│                                              (ms) │            │          │            │            │            │           │           │
└───────────────────────────────────────────────────┴────────────┴──────────┴────────────┴────────────┴────────────┴───────────┴───────────┘
```

> 表中 `Goodput` 小于 `Request Throughput` 是本组**186 条请求超限**（占比 46.3%）的体现。**后者没有被裁剪** —— 它统计全部请求，前者只统计达标的那些，两者并列正是为了让你看出「有多少产能是有效的」。

## 摘要（结论速览）

完成请求 **403**

**本组实测分位（ms）**：
TTFT p50=17,957 p90=45,331 p99=65,713 ｜ TPOT p50=19.96 p90=31.00 p99=40.36

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 381/403 | 94.5% | **575.3** | 94.4% | TTFT P95 / TPOT P99 |
| 中等 | ≤50s | ≤35ms | 360/403 | 89.3% | **527.5** | 86.6% | TTFT P93 / TPOT P96 |
| 较严 | ≤40s | ≤35ms | 340/403 | 84.4% | **505.7** | 83.0% | TTFT P87 / TPOT P96 |
| 严格 | ≤30s | ≤30ms | 296/403 | 73.4% | **428.2** | 70.3% | TTFT P83 / TPOT P87 |
| 极严 | ≤20s | ≤30ms | 217/403 | 53.8% | **306.9** | 50.4% | TTFT P62 / TPOT P87 |

全量输出吞吐（无 SLA）= **609.1 tok/s**；goodput 是其中同时满足 TTFT 与 TPOT 上限的部分。

> **业务口径 SLA（TTFT ≤20s / TPOT ≤30ms）**：达标 **217/403（53.8%）**，goodput **306.9 tok/s**（全量的 50.4%）。

> **速读**：到「中等」档（TTFT ≤50s / TPOT ≤35ms）goodput 只剩全量的 86.6%，更严的 SLA 下产能会加速流失。

> 判定为**逐请求**口径（TTFT 与 TPOT 同时达标才计入），不是 avg / P50 / P90 整组判定。详见 §5。

## 1. TTFT（Time To First Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 22,051.7 | 17,957.0 | 45,330.9 | 65,713.2 |

> **为什么服务端只有 decode 的 TTFT？**

> PD 分离下，第一个 token 由 **decode worker 生成**。prefill worker 交付 KV cache 后就结束了，它测不到「首 token 返回」这个时刻，因此**不导出** `time_to_first_token`。这不是缺数据，是架构决定的。

> 对照：`e2e_request_latency` 两个 worker 都有，因为那是各 worker **自己**的请求处理时长。

> 两侧 n 相同（每请求一个样本），avg/p50 可直接对比。服务端 p90 可能卡在 histogram 桶边界（如 20.0s），该档精度有限，尾部以客户端为准。

## 2. TPOT（Time Per Output Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) | 样本数 |
|---|---|---|---|---|---|---|
| **客户端** inter_token_latency | — | 20.80 | 19.96 | 31.00 | 40.36 | 403 请求 |

> **三者的分母不同，不能混用：**

> - 客户端 `inter_token_latency` = `(request_latency − ttft) / (output_len − 1)`，用本批数据算 = (29,121.2 − 22,051.7) / (312.9 − 1) = **20.80 ms**。分母是 token 间隔数，**prefill 等待已被减去**。

> - 服务端 `inter_token_latency_seconds` 是每个 token 间隔的**原始样本**（n ≈ N/A），直接统计所有间隔。

> - 服务端 `request_time_per_output_token_seconds` = `整请求时长 / output_len`，**含 prefill 等待**，所以比前两者都大。

> **建议**：看纯解码速度用客户端值（20.80ms）；看端到端每 token 成本用 request_time（N/Ams）。

## 3. Request Latency（端到端）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 29,121.2 | 22,992.5 | 53,728.6 | 96,622.8 |

## 4. 吞吐

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| 请求吞吐 (req/s) | 1.92 | N/A | — |
| 输出吞吐 (tok/s) | 600.4 | N/A | — |
| 输入吞吐 (tok/s) | 110,071.4 | 见 delta_server_metrics.py | — |

> 服务端 `gen_throughput` 是**单个 dp_rank 的瞬时 gauge**，decode 有 8 个 dp_rank，不能直接和客户端全局值比。本表用 `generation_tokens_histogram.sum / 窗口` 算全局值，这样才和客户端同口径。

## 5. Goodput（SLA 内有效吞吐）

口径：`goodput = Σ(满足 SLA 的请求的 output_tokens) / 窗口(207.0s)`。

> **判定粒度是「逐请求」，不是 avg / P50 / P90。**

> 每个请求单独检查 `TTFT ≤ 上限 且 TPOT ≤ 上限`，达标才计入分子。
> 用 avg 或分位数判定会失真：
> (a) avg/P50 会被大量快请求稀释，严重高估；
> (b) P90 是「整组过或整组不过」的开关，
> 反映不了「多少比例的产能是有效的」。
> 业界对 goodput 的标准定义即逐请求 SLO 满足率（DistServe 等）。

本组实测分位（ms）：TTFT p50=17,957 p90=45,331 p99=65,713 ｜ TPOT p50=19.96 p90=31.00 p99=40.36

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 381/403 | 94.5% | **575.3** | 94.4% | TTFT P95 / TPOT P99 |
| 中等 | ≤50s | ≤35ms | 360/403 | 89.3% | **527.5** | 86.6% | TTFT P93 / TPOT P96 |
| 较严 | ≤40s | ≤35ms | 340/403 | 84.4% | **505.7** | 83.0% | TTFT P87 / TPOT P96 |
| 严格 | ≤30s | ≤30ms | 296/403 | 73.4% | **428.2** | 70.3% | TTFT P83 / TPOT P87 |
| 极严 | ≤20s | ≤30ms | 217/403 | 53.8% | **306.9** | 50.4% | TTFT P62 / TPOT P87 |

> 「该阈值≈本组分位」一列把绝对阈值翻译成百分位，方便与常见「TTFT P90 < X ms」类 SLA 对照。**但判定本身仍是逐请求的**：

> 例如「中等」档 TTFT 上限 50s 在本组对应 P93，意思是 93% 的请求 TTFT 达标；goodput 只累加这部分请求的 token，而不是「P90 达标就整组算过」。

对照：无 SLA 的全量输出吞吐 = **609.1 tok/s**（即 `output_token_throughput`，含所有超时请求）。

> **业务口径 SLA：TTFT ≤20s / TPOT ≤30ms** → 达标 217/403（53.8%），goodput **306.9 tok/s**，为全量的 50.4%。

**交叉校验（AIPerf 原生 `goodput` 指标）**：达标请求 217 条，本脚本逐请求判定为 217 条 —— 完全相等 ✓。

同组阈值下 AIPerf 原生 goodput = **1.033 req/s**（按请求数加权），本脚本为 **306.9 tok/s**（按 token 加权）。**两者单位不同、不可直接比较**：req/s 把一条 361 轮的会话和一条单轮请求算作同一个 1，tok/s 则按实际产出计。
本组平均每条达标请求贡献 **297 output token**（306.9 ÷ 1.033），可用来判断本组负载是「长会话为主」还是「短请求为主」。

> **怎么读这张表**：goodput 与吞吐的差距 = 延迟越界浪费掉的产能。

> - 若某档 goodput 已明显低于全量吞吐（如 <90%），说明该 SLA 下已有相当比例请求不达标，**加并发只会更糟**。

> - **SLA 应由业务方给定**。上表提供敏感度曲线，用于判断「在给定 SLA 下，当前并发是否还划算」。

> - 业务口径已定：TTFT ≤20s / TPOT ≤30ms（见上）。上表用于看阈值再收紧时的损失曲线。

## 6. KV / Prefix Cache 命中率

| 来源 | 引擎 | 命中率 | 口径 |
|---|---|---|---|
| **客户端** overall_usage_prompt_cache_read_pct | — | **N/A** | 服务端 SSE usage 块的**累计**加权平均 |

**token 明细**：命中 N/A / 总计 23,115,115.0 = N/A

> ⚠️ 客户端值是**累计口径**（整个跑测窗口的加权平均），服务端 `cache_hit_rate` 是**瞬时 gauge**。大量采样点落在请求间隙（值为 0），做时序平均会严重低估。**以客户端值为准。**

## 7. Token 总量（整个跑测窗口）

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| **输出 token（生成）** | **126,088** | **N/A** | — |
| 输入 token（prompt） | 23,115,115 | N/A | — |
| 　└ 其中缓存命中 | N/A | 见 cache_hit_rate | — |
| reasoning token | 54,419 | 服务端不单独导出 | — |

| 派生指标 | 值 | 口径 |
|---|---|---|
| 平均输出速率 | **600.4 tok/s** | 客户端 `output_token_throughput` |
| 平均输入速率 | **110,071.4 tok/s** | 客户端 `input_token_throughput` |
| 输入/输出比 | **183.3 : 1** | 累计 token 之比 |
| 平均每请求输出 | **312.9 tok** | 累计 / 请求数 |
| 平均每请求输入 | **57,358 tok** | 累计 / 请求数 |

> 吞吐用客户端自报值。

> `output_sequence_length.sum` 与 `total_usage_completion_tokens` 一致（126,088）。

## 8. 数据核对

| 来源 | 请求数 |
|---|---|
| 客户端 request_count | 403 |

> 服务端 count == 客户端 count ⇒ 该窗口无生产流量混入，两侧指标可直接对比。
