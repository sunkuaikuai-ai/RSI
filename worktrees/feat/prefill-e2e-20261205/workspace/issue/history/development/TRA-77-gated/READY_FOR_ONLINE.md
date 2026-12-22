# TRA-77-gated readiness

**可交主验收做代理侧门控验收。** [candidate.json](candidate.json) 替换 Worker 的 `hcu_vllm_das.fp4_indexer_lightop:_gather_prefill_chunk:416`。CPU 路由和字节对拍、真实 RSI 库的本地安装/撤销均已通过。当前候选的设备字节对拍、gfx938 JIT 与 RPS 仍待主验收。[离线证据](evidence.md)

- 安装前核对八 rank 活动模块的完整 SHA-256 和当前保留事务。清单绑定 `947c66a`、`6a1648f` 和历史 TRA-80 保留事务，主代理需要核对交棒时叠加的改动。4K cold/64K warm 的计分窗口前先完成 64K 候选路径的 JIT warmup，分开记录编译耗时和 workload witness。
- 当轮 4K、64K 的 helper 都应在八 rank 命中。`kernel_witness_per_workload` 要求正式 4K cold 内每 rank **零候选 kernel**，64K warm 内每 rank **正候选 kernel**。既有 runner 的 `proof_per_workload` 对普通 `witness` 要求每组都为正，清单因此把 helper 放在 `witness` 并保留 kernel 的单独门控。主验收用 `python3 -B issue/history/development/TRA-77-gated/check_workload_witness.py <B目录>` 检查原始 `prove-4k/64k-before/after.json`，在采用性能结论前确认两组门控。
- 保存完整 4K/64K 请求结果与同轮 A/B。重点复核 4K 无回退、64K 历史约 2% 收益是否延续，并按主验收的准确率和撤销指纹口径确认。通用 runner 的内置 RPS gate 要求两组严格正收益，报告 4K 持平或处于噪声带时需保留原始 A/B 并按该票验收口径判断。[现有 runner](../../rps-tools/run.py)

离线复跑 `bash issue/history/development/TRA-77-gated/run_offline.sh`，或用 `TRITON_INTERPRET=1` 并传入 `check_interpreter.py` 执行精确 kernel 的 CPU 对拍。
