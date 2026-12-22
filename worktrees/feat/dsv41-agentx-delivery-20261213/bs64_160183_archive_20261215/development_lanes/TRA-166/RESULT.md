# TRA-166 | AgentX 160 P，TRA-165 BS32 收尾故障离线分析

结论：优先排查驱动显存余量与回收策略，不建议先改写 Engram。Engram 的 all_to_all_single 是 HIP OOM 的暴露点；尚未确定失败分配的来源、字节数或是否为异步报错。没有证据认定 Engram 持续泄漏。本文不代表已修复或验收。

## 证据与边界

- 160/183 共用 /nfs/laibao/decode-agentx-rsi-20261213，vllm-hcu 054f65e、adapter-das 6151e15、rsibox bd7ac16，含本地变更与挂载。以 verification/tra164_exact_restore_p01/mixed.sha256 和实际挂载为准。
- 相对 workspace/issue：verification/ax64_tra165_512k_bs32_1800s 为客户端产物。20:33:03 停发，20:33:33 客户端取消两条未完成请求。20:33:35 仍有 258307 token 请求的 KV 传输。20:33:39 P rank2 报 HIP OOM，20:38:39 execute_model 超时、引擎退出。不能把早于报错的两次取消直接归因于此 OOM。
- verification/tra164_exact_restore_p01/startup.log:22518、22599、22600、22606、22870、22919。转储中只有一个续算请求 6e1bc600，315218 已算 + 12940 本步 = 328158，输出 0。v41_engram.py:168 的通信栈报错，不是前一行 empty_like 的显式 PyTorch OOM。
- 本目录 audit.py 对比 7 份服务日志，audit.exit=0，产物 audit.log、memory.json、timeline.json。rank2 的 177 个采样点中，allocated 70971–70977 MiB，reserved 71282→80410 MiB，驱动 free 8962→0 MiB。20:24:33–20:33:33 连续 53 次采样 free 显示 0 MiB（整数截断，不是连续监控）；末次采样距报错约 6 秒，不是失败瞬间。reserved−active=9203 MiB，不等价于全可释放或全是碎片。历史 TRA-161 也有 7 卡采到 0 MiB 而无同类 fatal，低余量不是充分条件。
- development/_lanes/TRA-159/dsv41_forward_pool.py:169，步前按约一秒或空闲后检查，低于 6 GiB 后还要同形状的估算外部占用档位超过历史高点才回收。因此 free 恶化本身不保证回收。rank2 的最后一次显式回收在 20:22:53，形状 (16,1,19)。故障尾块按 :78 计算为 (14,1,19)，该形状全日志无回收记录。若在低水位对该新形状执行检查，首次本应可回收；不能断言是同形状去重直接挡住了故障步，可能未到检查时点。缺少逐步 free 和决策记录。

## 建议验证，尚未执行

1. 在安全的 step 边界按卡记录检查是否到期、free、reserved/active、形状、回收决策和回收前后余量，补充通信申请与错误信息，避免在 collective 之间插入同步。
2. 单变量对照：先验证低余量时独立于历史档位的应急回收，考虑可释放量、冷却和恢复水位，避免每步清缓存。备选单独下调 gpu_memory_utilization 0.925→0.91，评估 KV 容量和排队代价；不保证实际腾出所需余量。
3. 先构造持续低余量再接长请求尾块，观察各卡余量、回收开销和 TTFT/TPOT；最终用原 BS32 1800s 加完整排空验证，核对零取消、零失败、无 OOM/RPC 超时和服务可用性。单条冷启动或短测通过不能认定修复。

本轮仅离线分析，未修改运行代码、恢复服务或发压。
