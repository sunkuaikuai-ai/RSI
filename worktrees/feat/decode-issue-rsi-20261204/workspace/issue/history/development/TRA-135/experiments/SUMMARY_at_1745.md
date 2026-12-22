# TRA-135 Phase-2 离线验收记录

**正在验证，尚未达到累计 2.2–3.2 ms 门禁。** 原始 Wave 4 的 10.06 ms 为工单参考值。独立 nmz30 代理图使用 40 层轮转权重、预生成 Top-6 路由、真实 LL 调用与合成 routed expert 输出。

- M=24 的独立进程记录 `gold_aux.log` 与 `gold_after_router.log` 为 3.451195 和 3.266236 ms。两个结果的输出 SHA256 一致。每步核时间需取 hipprof 完整时间线。
- 采用最后一个 CTA 发布全局信号的版本，M=24 单卡 1.6088 → 2.245 ms，双卡约 1.821 → 3.026 ms，否决。保存源码于 `experiments/group_v4.patch`。
- 单 launch 的 LDS 融合在五档 M、每档五次变化输入下，INT8 与 FP32 scale 均逐位一致，replay 分配计数增量为 0。M=24 SharedExpert 单独 1.666878 → 2.941277 ms，性能门禁失败。

## 已导出补丁与恢复点

- `DeepEP_inc.patch` 保留分段单 rank 本地计数、同流 Combine 可见性，以及多 rank 的完成计数简化。对应的 `token_v5` 五档双卡 Cold-L2 对拍通过，M=24 rank 0 为 1.8466 → 1.746 ms（正式精确值由原始日志给出）。`experiments/token_v6.patch` 的每 token 共用一次等待在双卡更慢。
- `adapter-das_inc.patch` 含 48 行 GateUp/Down 的 80 列 tile、双缓冲 A 和与 hipBLASLt 相同的 scale 相乘顺序。减小 Router reduce 的 block 后，顺序累加方式一致。M=48 的 SharedExpert 独占 40L 初测从 2.226237 降至 2.138084 ms。
- `vllm-hcu_inc.patch` 新增 `HCU_DSV41_LL_SHARED_OVERLAP=after_router`。CT 已得到路由输入后发起共享分支，dispatch hook 识别该分支的输出，规避重复计算。正常作用域通过事件在调用者消费前合流。
- 三个补丁均在各自 `phase2-base` 的独立源码快照上通过 `git apply --check`，实际应用后逐文件 `cmp` 相同。见 `apply_check.log`。adapter 严格 L0 基线和补丁均为 1 个相同的历史命名 FAIL，新增 0。见 `l0_compare.log`。
- 当前树的 Router、LightOp clamp、vLLM overlap 单测合计 122 passed / 380 skipped。DeepEP 既有 parity、布局切换、Graph replay 等门禁通过，详见 `units_v5.log`。历史 TRA-121 离线脚本导入了集成基线缺少的实验 API，保留收集错误 `unit_router.log`。
- 完整运行时入口检查见 `overlap_entry.log`，使用真实 CT 调度函数、真实 HIP 流与事件，人造 routed 分支。原模型八卡拓扑、跨 rank 尾延迟和原始 10.06 ms 链路仍待专门复测。
