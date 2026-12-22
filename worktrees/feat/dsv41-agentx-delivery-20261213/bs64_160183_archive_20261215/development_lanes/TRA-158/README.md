# TRA-158 · 160 P / 183 D 调度验证

本目录不修改客户回放脚本、请求、数据集及主仓。结果目录相对于 `workspace/issue/verification`。
TRA-157 的 `ax64_tra157_spf_kv160_512k_bs64_1800s` 保留纯 SPF 和 160 个异步 KV 等待槽（10 个发送线程）。不能用 aggregate P90 或 REPORT_READY 当作 PASS。

## 诊断证据

- `paired.py` 以会话 ID、turn index、相同输入输出 token 数做交集对比，同时保留两轮各自的完成窗。交集不替代完整性对账。
- `../TRA-157/stages.py` 只在成功请求上拆阶段并显式报告排除的失败数；P→D 含交付和接收回调的秒级时间差，非纯网络耗时。失败请求用 `../TRA-147/transfer_audit.py` + D/P 日志逐 transfer 归因。
- `control01.log` 纯 SPF 与 `guard02.log` 保护候选相同的六个 GPU 依赖缺卡；`guard03.log` 最终 CPU 子集 68 passed, 7 deselected。运行在无 GPU、无网络和只读挂载镜像。未验证真实端到端前不接纳。
- `stall_case.py` 使用 3 个未能等到 P 就绪的上下文长度和模拟到达、冷算及混排测试，使用实际 vLLM 0.33 调度器，检查 token 数、全部完成和池回收。输出单位为步，不是实测 TTFT。见 `stall01.log`。

## 隔离候选

`AX_TRA158_WAIT_S=90` 是触发保护的等待时间，非响应上限。当前续跑需要切片且留了收尾预算时，仅让已记入预算的任务在本步参与新准入，防止仅余几个 token 却再启动一个跨步长请求。遇到可接纳的边界，保持最多一半可用预算给 ≤4096 未命中 token 的小请求，再优先最早入队且达到保护时间的一个请求。禁用时沿用原版 SPF；其他特殊队列走原生逻辑。

`handover.sh` 只处理已记录的旧任务，非通用重启入口。复核驱动、请求错误、锁、卡/端口归属、P/D 排空及文件摘要后才允许切换。新 P 独立挂载 `dsa_cache_scheduler.py`，不换 183 D、不改服务超时。服务名标签 `tra157_fair_kv160_512k_p01`，本次验证标签 `ax64_tra158_fair90_kv160_512k_bs64_1800s`。

`after_fair.sh` 与 `gate.py` 判定 BS64 原版 1800 秒 WINDOW_SLO、VALIDATION、runner 和逐条响应完整性。全部通过才在同一 160/183 服务跑 HumanEval 164，达到 155 才启动 BS128；任一步不满足则停止升级。BS128 仍使用客户原始 151 sessions 和 512K，`replay.sh` 仅扩展隔离外壳的并发准入，`coverage.py` 仅调整到 conc128；`--full` 仅离线读原始数据对账，不额外发送请求。
