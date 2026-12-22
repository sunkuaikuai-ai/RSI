# 服务端增量（生产流量剥离）

产物目录：`/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_tra151_512k_order12_all_bs64_5400s/conc64`

> 用测试前后两份 /metrics 快照做差分。TP 复制（prefill）取一份，DP 副本（decode）求和。

## 请求量与时延

| 角色 | 请求增量 | e2e 总时长增量 (s) | e2e 平均延迟 (s) |
|---|---|---|---|

## Prefill 排队时间（容量瓶颈的直接证据）

| 角色 | 请求增量 | 排队总时长 (s) | 平均排队 (s) | 人均排队/请求 |
|---|---|---|---|---|

> decode 的 queue_time 是每个 dp_rank 各一份、彼此独立，上面已按 DP 语义求和；prefill 是 TP 复制，只取一份。

## Token 吞吐

分母：**1,545.0s**（客户端 `benchmark_duration`）

| 角色 | prompt tok 增量 | generation tok 增量 | 平均生成速率 (tok/s) |
|---|---|---|---|

> prefill 的 generation tok 只含它自己产出的少量 token（如 speculative 草稿），主体生成在 decode；**看输出吞吐请用 decode 行**。

> 本表是**服务端计数差分**，与 COMPARISON.md 的客户端自报吞吐口径不同（服务端计数器在跑测窗口边界上会有少量泄漏，短跑测下差异更明显）。**对外报数一律用 COMPARISON.md 的客户端值**，本表用于确认两侧量级一致。

## 生产流量占比估算

客户端测试请求数：**3,862**

| 角色 | 窗口内总请求 | 其中我们的测试 | 生产流量 | 生产占比 |
|---|---|---|---|---|

> 生产流量 = 服务端窗口内增量 − 客户端请求数。占比 >1% 或绝对数 >3 时标 ⚠️，说明该窗口混入了明显的外部流量，指标需谨慎引用。

