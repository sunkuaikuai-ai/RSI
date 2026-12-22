# AgentX 160/183 BS64 验收结果与离线优化归档（2026-12-15）

本目录由 160 / 183 共享 NFS 只读同步至 bw47，用于留存 AgentX BS32/BS64 压测结果、严格审计报告与 160 P 端离线优化补丁，不改动同级 7 个 Delivery Git 仓库。

## 来源与目录结构

| 本地子目录 | 160 共享 NFS 源路径 | 内容说明 |
|---|---|---|
| `client_artifacts/` | `/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client/artifacts/ax64_*` | 31 个 `ax64_*` 客户端压测目录（含 `WINDOW_SLO.md`、`VALIDATION.md`、`profile_export_aiperf.{json,csv}`、`profile_export.jsonl`、`console.log`、`*.prom`） |
| `verification/` | `/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/verification/` | `ax64_*` 严格审计（`strict_audit.json`、`final.json`、`verdict.json`、`pd.jsonl`）、`he164_*` HumanEval 精度结果、`tra163_w11_live04*` 与 `tra171_w11_*` 短回放结果 |
| `development_lanes/` | `/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/` | `TRA-158` 至 `TRA-176b` 共 25 个离线开发与复现目录（含 `TRA-163/live04`、`TRA-164` profile 分析、`TRA-169_v3`、`TRA-170_v3`、`TRA-172`、`TRA-173_v3`、`TRA-174_v3`、`TRA-175`、`TRA-176a_v2`、`TRA-176b`） |

> 注意：`development_lanes/TRA-169` 至 `TRA-176b` 均属于 160 隔离离线验证候选（及 Review P1 修复包 `TRA-172`），**尚未合入**同级 `vllm-hcu`、`adapter-das`、`kernels/*` 的 Delivery 原版七包仓库。

## 13 轮 1800s BS64 正式压测索引

### 第一阶段：262K 口径（2026-12-12，定位并解决 D 端 72 CU 回退）

| 运行标签 | 关键改动（对应 TRA） | 完成请求 | 整体 TTFT P90 | 整体 TPOT P90 | 窗口超限（TTFT / TPOT） |
|---|---|---:|---:|---:|---|
| `ax64_t143p091_bs64_1800s` | 262K 初始基线 | 3,920 | 23.43s | 30.05 ms | 9/14（64%，8 / 6）FAIL |
| `ax64_fix140p091_01_bs64_1800s` | `TRA-140` mHC 显存限高 | 4,118 | 24.55s | 29.79 ms | 9/16（56%，8 / 5）FAIL |
| `ax64_mix72_cap262_r8k_b_bs64_1800s` | `TRA-148/149` 放行 72 CU | 4,787 | 20.65s | 12.66 ms | 4/16（25%，4 / 0）FAIL |
| `ax64_t150_order12_r8k_01_bs64_1800s` | `TRA-150` 路由与参数收敛 | 4,884 | 18.16s | 12.71 ms | 2/16（12%，2 / 0）窗口 PASS（22 未完成） |

### 第二阶段：512K 正式口径（2026-12-13 至 12-14，主攻 160 P 端排队与单步耗时）

| 运行标签 | 关键改动（对应 TRA） | 完成请求 | 整体 TTFT P90 | 整体 TPOT P90 | 窗口超限（TTFT / TPOT） |
|---|---|---:|---:|---:|---|
| `ax64_tra151_512k_order12_bs64_1800s` | 512K 正式基线 | 4,385 | 30.21s | 13.09 ms | 15/16（94%，15 / 0）FAIL |
| `ax64_tra152_cap16k_512k_bs64_1800s` | `TRA-152` 降步长 cap=16K | 4,193 | 33.31s | 12.27 ms | 16/16（100%，16 / 0）FAIL |
| `ax64_tra156_spf_512k_bs64_1800s` | `TRA-156` 启用 SPF 调度（19 分钟停测） | 4,176 | 20.89s | 13.66 ms | 4/10（40%，4 / 0）FAIL |
| `ax64_tra157_spf_kv160_512k_bs64_1800s` | `TRA-157` KV 等待槽扩至 160 | 5,119 | 11.97s | 12.92 ms | 3/16（19%，3 / 0）窗口 PASS（6 空流 5 取消） |
| `ax64_tra158_fair90_kv160_512k_bs64_1800s` | `TRA-158` 加 90s 老请求保护 | 5,302 | 6.34s | 12.65 ms | 5/16（31%，5 / 0）0 空流，取消 2 |
| `ax64_tra161_formal_bs64_1800s` | `TRA-160/161` 短续段 Q RoPE（P 0.925） | 5,428 | 5.44s | 13.32 ms | 5/16（31%，5 / 0）0 错，取消 1 |
| `ax64_tra171_w3_p02_bs64_1800s` | Wave-3 P02（P 0.90 + 9 模块） | 5,554 | 6.14s | 13.12 ms | 3/16（19%，3 / 0）窗口 PASS（176a OOM 重试告警，取消 1） |
| `ax64_tra171_w3_p03_bs64_1800s` | Wave-3 P03（`176a_v2` 消 OOM + `WAIT_S=70`） | 5,513 | 6.88s | 13.15 ms | 5/16（31%，5 / 0）0 OOM，取消 2 |
| `ax64_tra171_w4_p04_bs64_1800s` | Wave-4 P04（恢复 `WAIT_S=90` + 12 模块） | 5,583 | 5.96s | 13.99 ms | 4/16（25%，4 / 0）0 OOM，早测 HE164 158/164 |

## 精简省略的大体积内容（保留在 160 共享 NFS 原目录）

为将同步规模从约 `4.4 GB` 精简至约 `465 MB`，以下大文件未同步回 bw47：

1. `client_artifacts/*/conc64/profile_export_aiperf_timeslices.{csv,json}`（总计约 2.1 GB 的按时间切片导出，核心 `profile_export_aiperf.{csv,json}` 与 `profile_export.jsonl` 已保留）。
2. `verification/` 下 90 至 211 MB 级的整套服务端容器运行日志、备份与原始 trace 目录（如 `tra168_wheel_pd_01`、`tra151_512k_72cu_d01`、`tra171_w3_*`、`tra171_w4_p04`、`tra164_w11_prof_p01` 等）。
3. `development/_lanes/` 中 `TRA-139` 至 `TRA-157` 早期目录（主要包含 `TRA-139` 与 `TRA-149` 内约 432 MB 的临时仓库克隆副本）。
