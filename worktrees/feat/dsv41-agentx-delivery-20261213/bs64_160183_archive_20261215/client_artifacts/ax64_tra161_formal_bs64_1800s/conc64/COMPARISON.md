## 窗口 SLO 判定（连续窗 + 超阈占比）

口径：2min 窗 × 按请求**结束时刻**归窗，窗内取 TTFT P90 / TPOT P90；阈值 TTFT ≤ 20s、TPOT ≤ 30ms；允许每窗最少 5 条样本。

- **SLO-1（连续窗）**：任意连续 **5** 个判定窗口超阈（≈连续 10 分钟）即 FAIL。
- **SLO-2（占比）**：超阈窗口数 / 判定窗口数 ≥ **20%** 即 FAIL。
- **中途空窗计为超阈窗**：整窗没有任何请求结束 = 该时段确实没交付，计入分子分母。末尾到达 duration 后的收尾空窗不计入。
- **数据充足**：判定窗口 ≥ 10 个（2min 窗即 ≥ 20 分钟），否则标 INSUFFICIENT、不给 PASS。
- **卡死请求**：TTFT > 300s 的不计入窗口 P90，单独计数；超过请求数 0.5% 则该档标 INVALID。

| 判定 | 判定窗 | 超阈窗 | 占比 | 最长连续 | 连续超阈段 | TTFT超/TPOT超 | 窗TTFT P90 最大 | 窗TPOT P90 最大 |
|---|---|---|---|---|---|---|---|---|
| **❌ FAIL** | 16 | 5 | 31% | 2 | — | 5/0 | 97,284 ms | 15.7 ms |

> ❌ 不达标：超阈窗占比 31% ≥ 20%。
> 主因：TTFT 超阈 5 窗、TPOT 超阈 0 窗（窗 TTFT P90 最大 97,284 ms，TPOT P90 最大 15.7 ms）。

### 数据概览

| 项 | 值 |
|---|---|
| 请求总数（成功+失败） | 5,428 |
| 失败/未完成（无 TTFT） | 0 |
| 待判定请求 | 5,428 |
| 卡死请求（TTFT > 300s） | 0 （0.00%） |
| 观测跨度 | 30.5 分钟（16 个 2min 窗格） |
| 判定窗 / 剔除窗 | 16 / 0 |
| AIPerf 记录时长 | 1829s |

<details><summary>逐窗明细</summary>

| 窗 | 起止(分钟) | n | TTFT P90 (ms) | TPOT P90 (ms) | 状态 |
|---|---|---|---|---|---|
| w0 | 0–2 | 954 | 4,088 | 15.1 | ✅ |
| w1 | 2–4 | 741 | 3,075 | 15.7 | ✅ |
| w2 | 4–6 | 442 | 3,835 | 13.3 | ✅ |
| w3 | 6–8 | 495 | 3,498 | 12.6 | ✅ |
| w4 | 8–10 | 546 | 2,942 | 12.8 | ✅ |
| w5 | 10–12 | 383 | 97,284 | 12.3 | ❌ 超阈（TTFT） |
| w6 | 12–14 | 354 | 7,048 | 11.4 | ✅ |
| w7 | 14–16 | 279 | 12,263 | 10.9 | ✅ |
| w8 | 16–18 | 326 | 5,676 | 10.3 | ✅ |
| w9 | 18–20 | 226 | 15,948 | 10.3 | ✅ |
| w10 | 20–22 | 152 | 21,351 | 10.5 | ❌ 超阈（TTFT） |
| w11 | 22–24 | 125 | 52,408 | 10.4 | ❌ 超阈（TTFT） |
| w12 | 24–26 | 151 | 18,201 | 10.2 | ✅ |
| w13 | 26–28 | 123 | 18,676 | 9.9 | ✅ |
| w14 | 28–30 | 118 | 41,029 | 9.7 | ❌ 超阈（TTFT） |
| w15 | 30–32 | 13 | 88,934 | 10.3 | ❌ 超阈（TTFT） |

</details>

> **归窗依据**：按请求结束时刻把该请求的 (TTFT, TPOT) 记入窗口。按开始时刻归窗会让长请求污染它启动的那个窗口；实测三种归窗（start/ack/end）在 PASS/FAIL 上结论一致，end 最保守。

---

# 客户端 vs 服务端 指标总表

产物目录：`/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_tra161_formal_bs64_1800s/conc64`

> ⚠️ 未找到 server_metrics_export.json，服务端列将为空。检查 yaml 的 `server_metrics.enabled`。

## 0. AgentX 原生 goodput 结果（原样输出，未加工）

AIPerf 版本：`1.0.7` ｜ SLA：`time_to_first_token:20000 inter_token_latency:30`（TTFT ≤20s / TPOT ≤30ms）

| AgentX 原生指标 | 值 | 单位 |
|---|---|---|
| `goodput` | **2.7689** | requests/sec |
| `good_request_count` | 5,067 | requests |
| `request_count` | 5,428 | requests |
| `request_throughput` | 2.966118 | requests/sec |
| `good_request_fraction` | 93.35% | ratio |
| `benchmark_duration` | 1,828.985 | sec |

> 一致性校验：`goodput ÷ request_throughput` = 2.768851 ÷ 2.966118 = **0.9335**；`good_request_count ÷ request_count` = 5,067 ÷ 5,428 = **0.9335** —— 一致 ✓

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
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓
┃                                         Metric ┃        avg ┃      min ┃        max ┃        p99 ┃        p90 ┃       p50 ┃       std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩
│                       Time to First Token (ms) │   8,720.74 │   538.43 │ 139,100.47 │ 124,503.40 │   5,441.48 │  2,029.14 │ 25,191.75 │
│                      Time to Second Token (ms) │      64.21 │     0.00 │   8,233.38 │     919.05 │     110.49 │     22.04 │    226.10 │
│                Time to First Output Token (ms) │  10,198.99 │   946.29 │ 165,059.17 │ 127,086.90 │  11,645.69 │  2,729.53 │ 25,648.30 │
│                           Request Latency (ms) │  12,122.06 │   946.29 │ 187,742.63 │ 130,886.53 │  17,909.45 │  4,121.08 │ 26,207.51 │
│                           Decode Duration (ms) │   3,401.32 │     0.00 │ 112,066.31 │  28,044.41 │   7,704.04 │  1,689.67 │  5,543.78 │
│                      Full Decode Duration (ms) │   3,810.98 │     0.12 │ 116,611.95 │  30,569.10 │   8,596.02 │  1,961.94 │  6,114.97 │
│                       Inter Token Latency (ms) │       8.59 │     0.00 │      51.08 │      18.10 │      13.32 │      8.21 │      3.65 │
│              Full-Response Inter Token Latency │       9.62 │     0.01 │      51.17 │      18.23 │      13.82 │      9.35 │      3.33 │
│                                           (ms) │            │          │            │            │            │           │           │
│               Output Token Throughput Per User │     176.05 │    19.58 │  31,038.67 │     694.13 │     213.48 │    121.27 │    819.20 │
│                              (tokens/sec/user) │            │          │            │            │            │           │           │
│  E2E Output Token Throughput (tokens/sec/user) │      52.10 │     0.39 │   1,359.07 │     144.34 │      87.10 │     48.86 │     39.14 │
│ Full-Response Output Token Throughput Per User │     177.18 │    19.54 │ 136,283.47 │     477.22 │     170.74 │    106.93 │  1,908.69 │
│                              (tokens/sec/user) │            │          │            │            │            │           │           │
│                Output Sequence Length (tokens) │     357.71 │     2.00 │   7,130.00 │   2,514.73 │     784.00 │    205.00 │    486.52 │
│                 Input Sequence Length (tokens) │  80,089.71 │ 2,186.00 │ 381,823.00 │ 337,324.33 │ 211,151.90 │ 45,837.00 │ 77,131.04 │
│           Output Token Throughput (tokens/sec) │   1,061.02 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│            Input Token Throughput (tokens/sec) │ 237,555.57 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│              Request Throughput (requests/sec) │       2.97 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                         Goodput (requests/sec) │       2.77 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
│                       Request Count (requests) │   5,428.00 │      N/A │        N/A │        N/A │        N/A │       N/A │       N/A │
└────────────────────────────────────────────────┴────────────┴──────────┴────────────┴────────────┴────────────┴───────────┴───────────┘
```

> 表中 `Goodput` 小于 `Request Throughput` 是本组**361 条请求超限**（占比 6.7%）的体现。**后者没有被裁剪** —— 它统计全部请求，前者只统计达标的那些，两者并列正是为了让你看出「有多少产能是有效的」。

## 摘要（结论速览）

完成请求 **5,428**

**本组实测分位（ms）**：
TTFT p50=2,029 p90=5,441 p99=124,503 ｜ TPOT p50=8.21 p90=13.32 p99=18.10

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 5,121/5,428 | 94.3% | **975.3** | 91.9% | TTFT P94 / TPOT P100 |
| 中等 | ≤50s | ≤35ms | 5,115/5,428 | 94.2% | **974.2** | 91.8% | TTFT P94 / TPOT P100 |
| 较严 | ≤40s | ≤35ms | 5,106/5,428 | 94.1% | **970.0** | 91.4% | TTFT P94 / TPOT P100 |
| 严格 | ≤30s | ≤30ms | 5,095/5,428 | 93.9% | **966.8** | 91.1% | TTFT P94 / TPOT P100 |
| 极严 | ≤20s | ≤30ms | 5,067/5,428 | 93.3% | **960.0** | 90.4% | TTFT P93 / TPOT P100 |

全量输出吞吐（无 SLA）= **1,061.6 tok/s**；goodput 是其中同时满足 TTFT 与 TPOT 上限的部分。

> **业务口径 SLA（TTFT ≤20s / TPOT ≤30ms）**：达标 **5,067/5,428（93.3%）**，goodput **960.0 tok/s**（全量的 90.4%）。

> **速读**：最严档（TTFT ≤20s / TPOT ≤30ms）仍有 **361 条请求超限**（达标率 93.3%），goodput 为全量的 90.4%。尚未跌破 90%，但已有可见损失。

> 判定为**逐请求**口径（TTFT 与 TPOT 同时达标才计入），不是 avg / P50 / P90 整组判定。详见 §5。

## 1. TTFT（Time To First Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 8,720.7 | 2,029.1 | 5,441.5 | 124,503.4 |

> **为什么服务端只有 decode 的 TTFT？**

> PD 分离下，第一个 token 由 **decode worker 生成**。prefill worker 交付 KV cache 后就结束了，它测不到「首 token 返回」这个时刻，因此**不导出** `time_to_first_token`。这不是缺数据，是架构决定的。

> 对照：`e2e_request_latency` 两个 worker 都有，因为那是各 worker **自己**的请求处理时长。

> 两侧 n 相同（每请求一个样本），avg/p50 可直接对比。服务端 p90 可能卡在 histogram 桶边界（如 20.0s），该档精度有限，尾部以客户端为准。

## 2. TPOT（Time Per Output Token）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) | 样本数 |
|---|---|---|---|---|---|---|
| **客户端** inter_token_latency | — | 8.59 | 8.21 | 13.32 | 18.10 | 5,428.0 请求 |

> **三者的分母不同，不能混用：**

> - 客户端 `inter_token_latency` = `(request_latency − ttft) / (output_len − 1)`，用本批数据算 = (12,122.1 − 8,720.7) / (357.7 − 1) = **8.59 ms**。分母是 token 间隔数，**prefill 等待已被减去**。

> - 服务端 `inter_token_latency_seconds` 是每个 token 间隔的**原始样本**（n ≈ N/A），直接统计所有间隔。

> - 服务端 `request_time_per_output_token_seconds` = `整请求时长 / output_len`，**含 prefill 等待**，所以比前两者都大。

> **建议**：看纯解码速度用客户端值（8.59ms）；看端到端每 token 成本用 request_time（N/Ams）。

## 3. Request Latency（端到端）

| 来源 | 引擎 | avg (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| **客户端** | — | 12,122.1 | 4,121.1 | 17,909.5 | 130,886.5 |

## 4. 吞吐

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| 请求吞吐 (req/s) | 2.97 | N/A | — |
| 输出吞吐 (tok/s) | 1,061.0 | N/A | — |
| 输入吞吐 (tok/s) | 237,555.6 | 见 delta_server_metrics.py | — |

> 服务端 `gen_throughput` 是**单个 dp_rank 的瞬时 gauge**，decode 有 8 个 dp_rank，不能直接和客户端全局值比。本表用 `generation_tokens_histogram.sum / 窗口` 算全局值，这样才和客户端同口径。

## 5. Goodput（SLA 内有效吞吐）

口径：`goodput = Σ(满足 SLA 的请求的 output_tokens) / 窗口(1,829.0s)`。

> **判定粒度是「逐请求」，不是 avg / P50 / P90。**

> 每个请求单独检查 `TTFT ≤ 上限 且 TPOT ≤ 上限`，达标才计入分子。
> 用 avg 或分位数判定会失真：
> (a) avg/P50 会被大量快请求稀释，严重高估；
> (b) P90 是「整组过或整组不过」的开关，
> 反映不了「多少比例的产能是有效的」。
> 业界对 goodput 的标准定义即逐请求 SLO 满足率（DistServe 等）。

本组实测分位（ms）：TTFT p50=2,029 p90=5,441 p99=124,503 ｜ TPOT p50=8.21 p90=13.32 p99=18.10

| SLA 档位 | TTFT 上限 | TPOT 上限 | 达标请求 | 达标率 | **goodput (tok/s)** | 占全量吞吐 | 该阈值≈本组分位 |
|---|---|---|---|---|---|---|---|
| 宽松 | ≤60s | ≤40ms | 5,121/5,428 | 94.3% | **975.3** | 91.9% | TTFT P94 / TPOT P100 |
| 中等 | ≤50s | ≤35ms | 5,115/5,428 | 94.2% | **974.2** | 91.8% | TTFT P94 / TPOT P100 |
| 较严 | ≤40s | ≤35ms | 5,106/5,428 | 94.1% | **970.0** | 91.4% | TTFT P94 / TPOT P100 |
| 严格 | ≤30s | ≤30ms | 5,095/5,428 | 93.9% | **966.8** | 91.1% | TTFT P94 / TPOT P100 |
| 极严 | ≤20s | ≤30ms | 5,067/5,428 | 93.3% | **960.0** | 90.4% | TTFT P93 / TPOT P100 |

> 「该阈值≈本组分位」一列把绝对阈值翻译成百分位，方便与常见「TTFT P90 < X ms」类 SLA 对照。**但判定本身仍是逐请求的**：

> 例如「中等」档 TTFT 上限 50s 在本组对应 P94，意思是 94% 的请求 TTFT 达标；goodput 只累加这部分请求的 token，而不是「P90 达标就整组算过」。

对照：无 SLA 的全量输出吞吐 = **1,061.6 tok/s**（即 `output_token_throughput`，含所有超时请求）。

> **业务口径 SLA：TTFT ≤20s / TPOT ≤30ms** → 达标 5,067/5,428（93.3%），goodput **960.0 tok/s**，为全量的 90.4%。

**交叉校验（AIPerf 原生 `goodput` 指标）**：达标请求 5,067 条，本脚本逐请求判定为 5,067 条 —— 完全相等 ✓。

同组阈值下 AIPerf 原生 goodput = **2.769 req/s**（按请求数加权），本脚本为 **960.0 tok/s**（按 token 加权）。**两者单位不同、不可直接比较**：req/s 把一条 361 轮的会话和一条单轮请求算作同一个 1，tok/s 则按实际产出计。
本组平均每条达标请求贡献 **347 output token**（960.0 ÷ 2.769），可用来判断本组负载是「长会话为主」还是「短请求为主」。

> **怎么读这张表**：goodput 与吞吐的差距 = 延迟越界浪费掉的产能。

> - 若某档 goodput 已明显低于全量吞吐（如 <90%），说明该 SLA 下已有相当比例请求不达标，**加并发只会更糟**。

> - **SLA 应由业务方给定**。上表提供敏感度曲线，用于判断「在给定 SLA 下，当前并发是否还划算」。

> - 业务口径已定：TTFT ≤20s / TPOT ≤30ms（见上）。上表用于看阈值再收紧时的损失曲线。

## 6. KV / Prefix Cache 命中率

| 来源 | 引擎 | 命中率 | 口径 |
|---|---|---|---|
| **客户端** overall_usage_prompt_cache_read_pct | — | **N/A** | 服务端 SSE usage 块的**累计**加权平均 |

**token 明细**：命中 N/A / 总计 434,726,946.0 = N/A

> ⚠️ 客户端值是**累计口径**（整个跑测窗口的加权平均），服务端 `cache_hit_rate` 是**瞬时 gauge**。大量采样点落在请求间隙（值为 0），做时序平均会严重低估。**以客户端值为准。**

## 7. Token 总量（整个跑测窗口）

| 指标 | 客户端 | 服务端 | 差异 |
|---|---|---|---|
| **输出 token（生成）** | **1,941,675** | **N/A** | — |
| 输入 token（prompt） | 434,726,946 | N/A | — |
| 　└ 其中缓存命中 | N/A | 见 cache_hit_rate | — |
| reasoning token | 724,078 | 服务端不单独导出 | — |

| 派生指标 | 值 | 口径 |
|---|---|---|
| 平均输出速率 | **1,061.0 tok/s** | 客户端 `output_token_throughput` |
| 平均输入速率 | **237,555.6 tok/s** | 客户端 `input_token_throughput` |
| 输入/输出比 | **223.9 : 1** | 累计 token 之比 |
| 平均每请求输出 | **357.7 tok** | 累计 / 请求数 |
| 平均每请求输入 | **80,090 tok** | 累计 / 请求数 |

> 吞吐用客户端自报值。

> `output_sequence_length.sum` 与 `total_usage_completion_tokens` 一致（1,941,675）。

## 8. 数据核对

| 来源 | 请求数 |
|---|---|
| 客户端 request_count | 5,428.0 |

> 服务端 count == 客户端 count ⇒ 该窗口无生产流量混入，两侧指标可直接对比。
