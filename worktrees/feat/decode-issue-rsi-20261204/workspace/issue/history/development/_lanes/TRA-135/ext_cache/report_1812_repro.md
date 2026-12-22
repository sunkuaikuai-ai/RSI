## 补丁与复现

三个文件都是对各仓 `phase2-base` 的**完整增量**。旧版文件保留在上一级目录。每份新补丁都执行了 `git diff --check phase2-base`、`git diff phase2-base` 导出、独立基线快照的 `git apply --check`、实际应用及逐文件 `cmp`；DeepEP 补丁与 18:12 逐字节一致。[重验及 SHA-256](apply_product.log)

| 仓库 / 基线 | 相对 phase2-base 的源码清单 | 补丁 |
|---|---|---|
| adapter-das · `e68cfe07b53b1a1e639b81a196a60b876bcee3fe` | `hcu_adapter/bridges/vllm_scaled_mm.py`、`hcu_adapter/kernels/int8_hip_gemm.hip`、`hcu_adapter/kernels/int8_hip_gemm.py`、`hcu_adapter/kernels/router_stagger_triton.py` | [adapter-das_inc.patch](patches_product/adapter-das_inc.patch) |
| vllm-hcu · `c795fd35bf922405f8bb185c78706ea575d24226` | `adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py`、`adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py` | [vllm-hcu_inc.patch](patches_product/vllm-hcu_inc.patch) |
| DeepEP · `b8db0b95593a03de832cad678dbcf7d1bd719c76` | `csrc/kernels/internode_ll_ipc_fast.cuh` | [DeepEP_inc.patch](patches_product/DeepEP_inc.patch) |
| lightop · `5081646e4149ac367d21a8f694f56b2764b5f5c4` | 源码 diff 为空 | 无 |

在本文所在目录运行。脚本使用现有 lane 的基线与 accepted DeepEP DSO、lightop overlay 和隔离缓存；需要重建这些依赖时，入口见 [18:12 报告](../SUMMARY.md)。`checkpoint_1812` 保存 18:12 源码，`bridge_1812` 保存本轮验收源码。重放时每个实验创建新的日志目录。

```bash
bash prepare_replay.sh
bash product_matrix.sh
bash product_trace.sh candidate
bash product_trace24.sh
# 对本次产物校验退出码、两侧摘要、样本中位数、分配计数并重建表格
python3 -B compare_product.py product.ZG7W7UMZ long_product.FFhsrdeO
python3 -B report_ablation.py
```

## 八卡待验项

本轮未在 nmz10 执行命令。原模型需单独复测八卡普通、热点及空专家路由，覆盖 M=24 和 M=48、真实 routed FFN 与 TopK、Target/Draft 切换、FULL/PIECEWISE 实际 capture 顺序及 vendor plan 未命中情形。各 rank 记录 GateUp / Down 内核名称、Router 与 Shared 窗口、四个 IPC 核、Combine 与计算的交集，另外用无 profiler 墙钟核验关键路径。原 Wave 4 的 10.06 ms 和累计净省 2.2–3.2 ms 仍以这次八卡对照为准。

已将两处保留改动同步到本 lane 的默认 `adapter-das` 与 `vllm-hcu` 源码目录，再从这两个工作树重新导出、校验补丁。18:12 的源码另存于 lane 下 `checkpoint_1812`，上一级三个补丁和两个原报告的哈希均已复核。[默认工作树核验](primary_apply_check.log) · [保留文件](promote.log) · [旧交付完整性](old_delivery_hash_check.log)
