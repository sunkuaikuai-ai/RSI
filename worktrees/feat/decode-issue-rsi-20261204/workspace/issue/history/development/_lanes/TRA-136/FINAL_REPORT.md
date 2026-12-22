**TRA-136 单卡验收部分通过。** 已在 `nmz30 HCU[6]` 完成中断的 mHC 预取和 WO-A checkpoint 对拍、Cold-L2 HIP Graph 验证，并重新导出三仓补丁。17:37 报告和 17:45 退出码 143 的记录均已保留。[最终报告](../../TRA-136/SUMMARY.md) · [17:37 原报告](../../TRA-136/before_resume_1745/SUMMARY.md)

| M=24，真实 checkpoint | `phase2-base` | 默认交付路径 | 真单核原型 |
|---|---:|---:|---:|
| mHC，79 seam | 1.832319 ms | **1.764799 ms** | 1.818559 ms |
| WO-A，40 层 | 1.518879 ms | **1.518879 ms** | 1.737758 ms |

mHC 预取单核在五个 M 桶、全部 79 个 seam 上最大误差为 **1 BF16 ULP**，INT8 与 scale 逐位一致。WO-A 的 40 层、七个 M 桶共 560 组对拍全部逐位一致。非默认流 Graph 分别捕获 79 和 40 个纯 kernel 节点，五次重放的 PyTorch 分配计数增量均为零。两项单核均未达到目标耗时，保留为可复现实验原型。[续跑日志](../../TRA-136/resume_1750/) · [节点审计](../../TRA-136/resume_1750/nodes_final_candidates.log)

默认补丁交付了 mHC Stage-2 列归约、CT Draft 三层 QKV/Router/Norm 接线和 SWA 元数据融合。M=6 的三项 Draft 微基准合计节省 **0.101280 ms**。Target 在 `uniform_random` 模拟路由下，M=24 的 40 层另省 **0.224800 ms**。整图收益尚未验证；报告已列出 `18.809 ms` 毛刺的逐 rank 证据和最小调度实验。

**290 项相关测试通过。** 三份补丁均已在各自干净的 `phase2-base` 上通过 `git apply --check`。`adapter-das` 严格 L0 的基线与最终补丁均为同一条既有 FAIL，新增 FAIL 为零。[合入检查](../../TRA-136/apply_check.log) · [adapter-das 补丁](../../TRA-136/adapter-das_inc.patch) · [vllm-hcu 补丁](../../TRA-136/vllm-hcu_inc.patch) · [lightop 补丁](../../TRA-136/lightop_inc.patch)