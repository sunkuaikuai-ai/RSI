## 保留的源码改动

- 18:12 的 `v30_ck_2buf` 48×80 tile 在独占运行时有用。保留这项调优，只在 CT 的 `after_router` 共享分支处理 M=48 时，用 `ContextVar` 标记本次调用。现有的 scaled-mm bridge 在无 bias、GateUp 权重为 (4608,5120) 或 Down 权重为 (5120,2304) 时优先使用厂商 GEMM。计算完成或抛出异常都会恢复前一上下文；自定义 op 仍使用原有 PIECEWISE 分组与 plan 管理。
- 已加载的 bridge 提供可选能力，旧版 adapter 继续使用原有分派。若厂商 plan 冷启动或资源不足返回未命中，新 bridge 在该形状回退到原生 tile。模拟 plan 未命中的正式 CT 测试逐次验证了先尝试 vendor 再回退 native 的顺序。全新进程故意仅预热 `aux` 后直接捕获 `after_router`，也能正确退出并回放；要得到上表的命中性能，应按部署方式预热实际捕获的分支。[正常与未命中对照](product_contract.6lDmrUTV/check.log) · [冷缓存采集](cold_plan.0ILxAiro/candidate.log)
- 相对 18:12，新增源码改动只有 `adapter-das/hcu_adapter/bridges/vllm_scaled_mm.py` 和 `vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py`。原有 router reduce、M=48 原生 kernel 以及 DeepEP 完成计数优化继续保留。lightop 源码无改动。
