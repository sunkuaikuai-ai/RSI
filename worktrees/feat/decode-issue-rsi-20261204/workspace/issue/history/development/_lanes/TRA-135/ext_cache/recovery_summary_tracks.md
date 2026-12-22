以上原始事件、每轮样本与退出码分别见 [HCU 1](recovery.B30vnXQD/)、[双卡 IPC](pair_cold.i9LTjOGH/) 和 [双卡链路](pair_chain.eR1KrPOC/)。正式墙钟来自 HIP events。区间分解来自独立的 hipprof 进程，两者不要求数值相等。

## 三项优化的取舍

**A · Router 与辅助流。** 新增可选模式 `HCU_DSV41_LL_SHARED_OVERLAP=after_router`，CT 收到路由 ID 和权重后发起 SharedExpert，dispatch hook 跳过已经发起的计算，消费前用事件合流。小桶 Router reduce 的 block 从 512 调整为 256，保留 FP32 分段累加顺序。单卡 trace 的 Router 核和减少 **0.526400 ms**，从 1.066240 降至 **0.539840 ms**；Shared 逐层总窗增加 **0.016477 ms**。链路墙钟有收益，严格的 Router ≤0.50 ms 和 Shared 总窗零回退两项均未通过。此前保留 4–24 个 CU 的掩码实验在 M=24 的逐层双流图耗时为 2.788–2.834 ms，轮转基线为 2.302 ms。[完整 trace](recovery.B30vnXQD/accepted_hipprof.json.gz) · [CU mask 示例](mask_nb8.log)

**B · SharedExpert。** 源码补丁为无 bias 的 M=48 GateUp / Down 选择 48 行 × 80 列 tile，双缓冲 A，并按原 vendor 的次序乘两个 scale。显式 Cold-L2 的独占 Shared 窗口在 M=48 净省 **0.093914 ms**，M=24 仅省 **0.000796 ms**。融合实验中，40 层 Shared 分支的 launch 数从 120 降到 80。M=24 同用 40 组轮转权重、不加显式 scrub 时，基线、CK 协作融合、LDS 融合、逐行计数、四组计数配向量量化依次为 **1.666878 / 2.693757 / 2.941277 / 2.134085 / 1.910878 ms**。最后一种在五档共 25 组变化输入上对原基线 INT8、FP32 scale 均逐位相同，但仍须跨 CTA 做行归约，且写读 `[M,2304]` scratch。融合未通过性能门禁，交付补丁保留分离的 clamp-quant。[launch 计数](shared_launch_counts.log) · [融合数值](fusion_gate.JhAOqnPk/vector_l1.log) · [融合墙钟](recovery.B30vnXQD/vector_ticket_ab.log)

**C · DeepEP。** 分段单 rank dispatch 在同一 launch stream 上直接计数和消费，本地无统计的分段 combine 省去冗余等待。多 rank dispatch 将等式改为“clean tag + 已发送 token 数”，省去每专家一次原子加，保留对端发布前的完成检查。M=24 单卡独立 IPC 净省 **0.237600 ms**，双卡按逐轮慢 rank 净省 **0.048319 ms**。单卡完整代理图里，Combine 从 0.756639 增至 0.920480 ms，与 Shared 的实际交集由 0.001440 增至 **0.920480 ms**。收益来自关键路径缩短，Combine 自身执行时间增加。

只读 TRA-108-v4 中 `buffer.py` 与集成基线相同，`deep_ep.cu` / `internode_ll.cu` 额外管理本地 cached workspace 及 ping-pong 清零，`internode_ll_ipc_fast.cuh` 实现 last-CTA 的 peer 通知。独立 barrier 探针衡量局部同步成本。整段 IPC 中，尝试最后一个 CTA 发布信号的候选在 M=24、双卡 rank 0 从 **1.821438 增至 3.022877 ms**，单卡从 **1.608958 增至 2.245117 ms**。进一步裁剪单卡空闲 CTA 的版本，M=24 测得 1.396803 ms，当前补丁为 1.393119 ms。跨 rank 合并信号方案未收入补丁，八卡目标 2.0–2.4 ms 待测。[历史实现核对](reference_audit.log) · [信号合并实验补丁](experiments/group_v4.patch) · [双卡实验](final_pair_group.log) · [CTA 裁剪](stability.dfdsry0a/trim_idle_ipc.log)

**M=48 的回退。** 正式双卡链路从 5.271994 增至 5.390715 ms，慢 0.118721 ms。另用同一候选二进制、同一进程捕获两张图并交替 replay，单卡 `aux / after_router` 为 4.787835 / 4.573916 ms，双卡逐轮较慢 rank 为 5.564155 / 6.230554 ms；两个模式输出逐位一致。两种拓扑的时序收益方向相反，八卡 M=48 必须单独验收。双图实验仅作同进程时序对照，其绝对值未并入单图墙钟统计。[单卡时序对照](m48_solo_schedule.s6ackNsL/compare.log) · [双卡时序对照](m48_ipc_schedule.KKJ4PRw7/compare.log)

