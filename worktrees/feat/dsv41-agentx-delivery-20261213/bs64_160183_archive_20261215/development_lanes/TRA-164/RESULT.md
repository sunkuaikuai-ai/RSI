# TRA-164 · 第四版 W11 回放的 P 端 32K 定向 Profile

2026-12-13（节点时间）。8 个 rank 均取得可解压、可解析的 trace，匹配到同一段连续执行的 8 个全局步。前 7 步有完整的相邻边界，全部为 1–2 个请求、32719–32768 行、至少一条续跑。捕获的是 BS64 尾段短测场景，不是全程固定 64 并发，也不用于 SLO 判分。

## 运行条件和核对

- 共享目录 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue。分支 feat/decode-agentx-rsi-20261213，vllm-hcu 054f65e、adapter-das 6151e15、rsibox bd7ac16，加原有修改和隔离挂载。160 P 用 TRA-161 的 512K、PCP8、chunk 32768、0.925、SPF90、KV160、TRA-160 exact Q RoPE。183 D cdb63c557824 及 Router 2594981 不切换。
- 原 P 未开 profiler。空闲及锁、卡、端口归属核验后，160 P 单独切到 f0e37ef4c46a，使用已校验的 TRA-159/serve_p.sh；与无采集版本的启动差异仅为 profiler 目录及配置。P 冷启动，D 未清缓存。复用 TRA-163/live04 的 replay.py 和 plan.jsonl，清单 6f662418ef6bbecf315a12e592b2d10f33b6a606883d99639f65753d43c9ad21。
- 19:42:22 启动 driver 3482243，21 条前序、21 条在途及 272 条后续共 314/314 成功，输入输出长度对齐，0 错误、0 取消。预热 4576 的 P 记录晚于客户端结束，未强配；非预热 293 条全部匹配到 P。P 8 卡每卡 39 个内存采样点均为 0 重试、0 OOM。
- 19:46:09 在 W11 +10.16 秒触发，P 运行 1、等待 11；延迟 2 步采集 8 步，详细注解，不抓调用栈或内存。19:46:27 自动停止。第 301 步至下一入口间隔约 11.77 秒，包含导出干扰；不计入步周期。不要用本次 TTFT 与无采集的 45.64 / 49.18 秒对比判断收益。

## 时间线

用 execute 注解、HIP launch correlation 和 GPU 活动定位每步边界，以当前首个关联 GPU 活动到下步首个关联活动计周期，空隙为所有流 kernel / memcpy / memset 活动并集之外的时间。下表为各步八卡中位数，毫秒。

| Step | 行数 | 请求数 | 续跑请求数 | 周期 | GPU 空隙 | MegaMoE | Indexer 相关 | 通信 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 294 | 32719 | 2 | 1 | 810.4 | 49.6 | 214.3 | 117.7 | 126.7 |
| 295 | 32768 | 1 | 1 | 747.6 | 43.7 | 205.2 | 166.2 | 47.3 |
| 296 | 32768 | 2 | 1 | 754.6 | 27.3 | 226.3 | 140.6 | 42.9 |
| 297 | 32720 | 2 | 1 | 732.2 | 39.6 | 196.0 | 91.6 | 108.5 |
| 298 | 32735 | 2 | 1 | 697.3 | 23.6 | 192.4 | 121.3 | 64.0 |
| 299 | 32768 | 1 | 1 | 688.1 | 17.5 | 199.9 | 145.7 | 40.0 |
| 300 | 32768 | 1 | 1 | 741.3 | 45.4 | 205.2 | 169.7 | 35.0 |

- 7 个全局周期 × 8 卡的中位：周期 741.3 ms、GPU 空隙 29.1 ms；按核名分组 MegaMoE 204.6 ms、MQA/Top-K 139.5 ms、GEMM 97.1 ms、通信 48.4 ms、mHC 46.4 ms、MLA 42.0 ms、Q RoPE 9.0 ms。组间可重叠并可能包含跨卡等待，不能直接相加或当成净收益。旧 TRA-159 采样只有 4–15 请求的满步，不能跨负载直接计算加速比。
- 在 56 个 rank-step 中共识别 7131 个 mbtopk::fill，全部在同流 FP4 MQA 与 _indexer_topk_post 之间的邻域内。每卡每步中位 132 次选择、1320 个 mbtopk 内核，mbtopk 核累计中位 79.32 ms，FP4 MQA 核 57.29 ms。可优先核对当前宽度与行数下 Top-K 走原生实现的条件和调用拆分，并单独验证相同分数并列值及有效长度；本次未更改算子。
- 同轮采集区间前后剔除 5 步及采集本身，用 32000 行以上 rank0 入口间隔作旁证：单请求 119 个中位 662.43 ms，双请求 90 个中位 682.59 ms。不是 GPU 纯核时，也不是独立无 profiler 服务的验收值。

## 产物索引

- 原始 gzip：verification/tra164_w11_prof_p01/profiles/；profiles.sha256 用于在该目录中校验。可逐个载入 Perfetto。默认不上传外部服务。
- 回放：verification/tra164_w11_live04_profile01/，含 plan.jsonl、issued.jsonl、responses.jsonl、anchor_ns、capture.log、pd.jsonl、prefill_verified.log 和 summary.json。
- 本目录 development/_lanes/TRA-164/：analysis.json、validation.json、indexer_breakdown.json、rows.csv、overlap.jsonl、parsed/ 和解析脚本。8 卡用同一批采集时间线，非 56 次独立实验。
- 非 profiler 版恢复独立使用 verification/tra164_exact_restore_p01/，以 controller.log 和 controller.exit 判定启动结果；后续取日志应以实际容器挂载的 /axlog 为准。
