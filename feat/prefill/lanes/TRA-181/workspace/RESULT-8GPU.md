# TRA-181 · BW1000 上 Mega mHC 的八卡验证

2026-12-21，m09r2n17，vllm_033_1218_skk，8 × gfx936 64 GiB。主模型与 DSpark 后端均为 deep_gemm。PCP8、EP8、TP1、DP1、R64、DSpark 5、eager、256 序列，显存利用率 0.90。为在 WQ_B 和稀疏索引器显存限制下验证开关，将批次从 32768 改为 4096、上下文从 1048576 改为 8192。三种模式采用同一权重、相同配置与临时包，仅改变 HCU_VLLM_MHC_MEGA。

候选组合为 [TRA-181.patch](TRA-181.patch) 中的 Adapter 架构判断、adapter-das b066c006 已有的 eager 临时张量复用以及 [TRA-179 普通路径补丁](../../TRA-179/workspace/tilelang-gfx936.patch)。保留 AITER 的 ABI、输入和模式检查。在 gfx936 上默认关闭，使用 HCU_VLLM_MHC_MEGA=1 显式启用。可设为 0 并重启回退。服务复测结束即回收，安装目录保持原样。

## 三次独立冷启

| 设置与健康检查 | 预跑 / KV 初始化 | 就绪 | 每个 rank 的 seam / Python / 原生调用 | 每个 rank 的普通 TileLang 调用 | KV 内存 / 容量 | 从启动到 HTTP 200 |
|---|---|---|---|---:|---|---:|
| [1](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/181-on-20261221_112322-bzpUZu/health.txt) | 8/8 · 8/8 | 1/1 | 248 / 248 / 248 | 10 | 4.51 GiB / 1,236,992 tokens | 316.1 s |
| [0](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/181-off-20261221_113000-OykETo/health.txt) | 8/8 · 8/8 | 1/1 | 0 / 0 / 0 | 258 | 3.71 GiB / 983,040 tokens | 276.1 s |
| [未设置](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/181-default-20261221_113512-0EzOrC/health.txt) | 8/8 · 8/8 | 1/1 | 0 / 0 / 0 | 258 | 4.69 GiB / 1,286,144 tokens | 276.1 s |

[采样脚本](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/rank_trace.py) 记录 Adapter 的 MhcMegaRuntime.seam 返回、deepgemm.mega_mhc 返回和 deepgemm.op.mega_mhc 的 C_RETURN。开启组共 1984 次原生调用，覆盖预跑和预热。每卡仍有 10 次普通路径，保留首层回退。以上为调用计数，没有采集指令级 trace。每轮以独立 HTTP 探针确认 P 端就绪，再由脚本结束本轮进程组，因此 status.json 中 exit_code 为 -15。11:29 的关闭组端口检查在模型启动前失败，修正端口复用检测后重试，表中只计实际发起的冷启。

[逐 rank 记录](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/ranks.tsv) 显示，开启、关闭、默认三轮加载后驱动空闲分别为 12.70–12.82、11.27–11.66、12.70–12.82 GiB。首次 profile 返回时 PyTorch 峰值分别为 51.77、51.58、51.58 GiB。开启与默认两轮初始空闲接近，开启轮可用 KV 少 0.18 GiB。每种模式仅一次有效冷启，有编译、缓存和采样开销。不能据此判断稳定吞吐、实际请求时延或显存收益。三组启动日志均记录 Unbundle Objects Error / Z_DATA_ERROR，来源未定位，均完成预热和健康检查。

## 算子与正确性

[单卡历史记录](RESULT.md) 包含 161 项单元测试、48 组带与不带 Norm 的数值验证、变长 scratch 显存和计时。旧 AITER 在 65 行 comb 存在偏差，关闭 TileLang 仅用于诊断。gfx938 的策略由单元测试覆盖，未实机验证。

[本轮独立设备对拍](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/mhc-20261221_115519-POS0aF/) 在 8 张卡各自运行 [check_bridge.py](check_bridge.py)，每个设置每卡 16 组。覆盖 1、64、65、4096 行，带与不带 Norm，首层及连续层，Sinkhorn 20 次。与 delayed_seam_reference 对拍 residual、post、comb、layer、next_pre。开启、关闭、未设置均为 128/128 组通过，无非有限值。最大绝对 calc_diff 为 4.655e-6，门限 5e-5。独立计数阶段开启组 64 个连续层用例均命中原生调用，首层 0 次，关闭与未设置均 0 次。先前因暂停而中断的 09:59 轮未计入。

| 4096 行连续层 | 不带 Norm 单步 μs / 峰值增量 MiB | 带 Norm 单步 μs / 峰值增量 MiB |
|---|---|---|
| 开启 | 1074.5 / 160.38 | 1758.9 / 400.39 |
| 关闭 | 13089.2 / 400.00 | 13759.7 / 440.91 |
| 未设置 | 13073.1 / 400.00 | 13758.5 / 440.91 |

各卡预热后连续 5 次调用取均值，表中时间和 PyTorch 分配峰值相对起点的增量分别取八卡中位数。该组为各卡独立的算子实验，未进行跨卡计算。服务的多进程开关计数来自上面的整机冷启。

仅完成短上下文 P 端验证。保持 gfx936 默认关闭。1M 上下文、32K 批次、真实 P/D 传输、IFB Bench 及 IFB Acc 仍待验收。

## 复测命令

```bash
cd /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219
bash series.sh 181-on:4096:8192 181-off:4096:8192 181-default:4096:8192
bash mhc_devices.sh
```
