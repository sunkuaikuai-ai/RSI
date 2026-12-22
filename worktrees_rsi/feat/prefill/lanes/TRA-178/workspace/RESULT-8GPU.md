# TRA-178 · BW1000 八卡冷启与 EP8 分块对拍

2026-12-21，m09r2n17，容器 vllm_033_1218_skk。固定主模型 deep_gemm_mega_moe、DSpark 5 使用 deep_gemm，PCP8、EP8、TP1、DP1、R64 静态专家布局、eager、W4A8_HANG_FIX=1，批次 32768、上下文 1048576、256 序列，显存利用率 0.90。基线和候选都使用普通 TileLang mHC，显式关闭 Mega mHC。对比仅覆盖 [TRA-178.patch](TRA-178.patch) 的运行时代码。联合轮再加 TRA-179 的 TileLang 补丁。

**初始化 OOM 已在原 32K 配置下消除。** 冷启动成功以 /health 200 计，进入预跑单列。下表各行独立冷启一次。

| 版本及日志 | 完成加载 | 进入 profile | 完成 profile / KV | 服务就绪 | 首个失败点 |
|---|---:|---:|---|---:|---|
| [实装](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/178-base-20261221_114137-P25fXM/console.log) | 0/8 | 0/8 | 0/8 · 0/8 | 0/1 | 256 行备用 Local 申请 629.92 MiB 失败 |
| [仅 TRA-178](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/178-fix-20261221_094345-e90MWO/console.log) | 8/8 | 8/8 | 0/8 · 0/8 | 0/1 | 普通 mHC 编译要求 gfx938 或 gfx92a 指令 |
| [TRA-178 与 TRA-179](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/178-stack-20261221_115035-r8zkuw/console.log) | 8/8 | 8/8 | 0/8 · 0/8 | 0/1 | _alloc_attn_out 申请 2 GiB 失败 |

实装全部 rank 在 _process_weights 的 short_capacity 分支，经 _layer_buffer → W4A8HangFix.alternate → allocate_hip_local_buffer 报 hipMalloc OOM。仅 TRA-178 轮已记录各 rank 到达普通 mHC 并发生编译失败，引擎失败后手动结束本轮等待退出的进程组，status.json 标记 interrupted。

联合轮 8 个 rank 均进入 pre_big_fuse_tilelang，6 个记录到返回，随后引擎退出。rank 0、2、3、6 首个明确失败为 vllm/models/deepseek_v41/attention.py:680、783 的 _alloc_attn_out。该处在 QKV 投影之前按 [num_tokens, padded_heads, head_dim] 申请输出。结合 gfx936 的 amd/rocm.py:603、模型配置和实际 32768 行 BF16 输入，估算 32768 × 64 × 512 × 2 B = 2 GiB，吻合异常。此处的驱动空闲为 0，低于下表采样点。没有记录到 _wq_b_proj 进入。与 deep_gemm 路线 TRA-180 的 2 GiB 全行 WQ_B 输出分配需分别处理。保留 32K 时应检查整个注意力层分配时序以及分块消费的可行性。

## 逐卡内存

[缓冲区构造与回收事件](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/buffers.tsv) 保存驱动 free、PyTorch allocated、reserved 和采样峰值。[冷启汇总](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/ranks.tsv) 按 rank 列出各阶段数据。下表为 8 个 rank 的最小值至最大值，单位 GiB。

| 版本 | 分配前 free | 主双缓冲完成后 free | 加载后 free | 最低采样 free | PyTorch 采样峰值 |
|---|---:|---:|---:|---:|---:|
| 实装 | 13.15–13.28 | 0.43–0.62 | 未完成 | 0 | 50.16 |
| 仅 TRA-178 | 13.15–13.28 | 7.00–7.18 | 3.36–3.55 | 0.23–0.42 | 53.84 |
| TRA-178 与 TRA-179 | 13.15–13.28 | 7.00–7.18 | 3.36–3.55 | 0.23–0.42 | 53.84 |

- 4608 行主区每槽 IPC 376619648、Local 6292664320 字节。256 行短区每槽 IPC 21304960、Local 660514816 字节。原版每卡发起 2+2 槽分配，进入短区备用槽前采样 free 已为 0。缺少构造返回的槽不能计为分配成功。
- 候选每卡只建两个 2048 行主槽，每槽 IPC 167611008、Local 2979635200 字节。短序列复用，保留防挂起机制。两组都没有切换主模型后端。构造与销毁事件存在嵌套和重复调用，不能按 destroy 次数推算显存释放量。
- [单卡同驻实验](RESULT.md) 中分别成功分配全部缓冲的驱动占用为 13.70 与 5.86 GiB，降幅 7.84 GiB 仅适用于该实验。HIP 原生分配不完整计入 PyTorch 指标，两轮失败阶段不同，不能把两轮 PyTorch 峰值之差当作缓冲区成本。

## EP8 真实通信与专家计算

[对拍脚本](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/ep_verify.py) 使用 8 张实际设备、NCCL 进程组和已安装 DeepGEMM，固定 448 个专家、每卡 56 个、top-k 6、hidden 5120、intermediate 2304。为让两份缓冲同时驻留，使用固定种子的合成权重与输入，通过真实 W4A8MegaExperts.run 分别执行 4608+256 原策略和 2048 分块策略。两者共享权重和路由，直接注入批次描述符，或显式测试缺失描述符。

| 输入 | 组数 × rank | 2048 分块调用次数 / rank | 输出逐位相同 |
|---|---:|---|---:|
| 各卡等长，255、256、257、2048 | 4 × 8 | 1 | 32/32 |
| 各卡等长，2049、4096、4608 | 3 × 8 | 2、2、3 | 24/24 |
| 2049、4608，不等长且 rank 7 为空 | 2 × 8 | 2、3 | 16/16 |
| 4608，不等长且缺少描述符 | 1 × 8 | 3 | 8/8 |

[原始逐项结果](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/ep8-20261221_114033-7YhoS8/) 的 80 条记录全部通过。分块输入的专家 ID 和路由权重按顺序拼回后逐位相同。空 rank 在三组不均衡测试中按共同上界参加全部调用。BF16 输出最大绝对差及最大 calc_diff 均为 0，要求 calc_diff < 5e-5。此处比较分块前后实现，真实模型的 P/D 精度与吞吐仍待验证。

## 复测

```bash
cd /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219
bash series.sh 178-base 178-fix 178-stack
bash ep_verify.sh
python3 check_operators.py runs/ep8-20261221_114033-7YhoS8
```

最后一行校验本次留档，新一轮请用 ep_verify.sh 打印的目录。回退只需移除临时覆盖。
