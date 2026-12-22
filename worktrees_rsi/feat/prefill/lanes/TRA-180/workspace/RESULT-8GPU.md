# TRA-180 · BW1000 八卡冷启动实测

2026-12-21 在 m09r2n17、容器 vllm_033_1218_skk 上执行。主模型与 DSpark 都使用 deep_gemm，PCP8、TP1、DP1、R64、eager、DSpark 5，保留 256 序列、1,048,576 上下文和 0.90 显存利用率。三档统一禁用 TileLang 和 Mega mHC，仅改批次上限。这是故障诊断配置，普通 AITER 在 65 行的已知数值问题仍需留意。

## 结果

| 批次上限 | W4A8 预留 / 卡 | 每卡路由行数 | WQ_B BF16 输出 | 首个失败点 | profile / KV / 健康检查成功次数 |
|---:|---:|---:|---:|---|---|
| [32768](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/180-32768-20261221_111815-TpcUA9/console.log) | 3.02 GiB | 4096 | 2 GiB | channelwise GEMM 申请输出 OOM | 0/1 · 0/1 · 0/1 |
| [24576](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/180-24576-20261221_111348-oNpqqp/console.log) | 2.31 GiB | 3072 | 1.5 GiB | 稀疏索引器申请 96 GiB | 0/1 · 0/1 · 0/1 |
| [16384](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/180-16384-20261221_110906-t09nW7/console.log) | 1.61 GiB | 2048 | 1 GiB | 稀疏索引器申请 96 GiB | 0/1 · 0/1 · 0/1 |

以上按八个 rank 全部加载并进入预跑的独立启动计数。32K 另有两次无效尝试，09:55 其他进程占用导致启动前显存不足，11:22 修改运行中的批处理脚本导致重复发起，已在模型加载前主动中断。包括两次无效尝试时 32K 共发起 3 次，健康检查成功 0 次。24K 的自动汇总命令受脚本更新影响，已用原始日志重建 summary.json。无可推荐的原配置回退档位，无真实 P/D 请求、吞吐或服务精度结果。

## 分配证据

[各 rank 的采样数据](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/ranks.tsv) 和每轮目录的 rank-*.jsonl 中保存了形状、调用栈、驱动 free、PyTorch allocated、reserved 和采样峰值。下表单位为 GiB。GEMM 取第一次调用前，峰值为记录到的最大 PyTorch allocated 峰值。

| 批次 | 加载后 free | 工作区后 free | GEMM 前 free | GEMM 前 allocated / reserved | 采样峰值 |
|---|---|---|---|---|---:|
| 32768 | 10.34–10.47 | 7.33–7.45 | 1.42–1.55 | 58.07 / 59.83 | 58.07 |
| 24576 | 11.02–11.14 | 8.70–8.83 | 4.26–4.38 | 55.66 / 56.99 | 58.33 |
| 16384 | 11.69–11.81 | 9.85–9.97 | 6.84–6.97 | 53.25 / 54.14 | 55.03 |

- 32K 此轮记录到 rank 0、2、5、6 进入 GEMM。其余进程在引擎错误传播后停止。另一次使用修复后 TileLang 的 [TRA-179 32K 实验](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/179-fix-20261221_095015-qVuFwo/) 记录到全部 rank 进入该调用，rank 1、3、4、7 成功返回 [1, 32768, 32768] BF16。结合 [单卡地址匹配](profile.log)，2 GiB 正好对应全行输出。设备 free 在 GEMM 前只有约 1.42–1.54 GiB，部分 rank 能释放缓存完成输出，整组仍然失败。没有证据将其归为泄漏。
- 24K、16K 全部 rank 的前两次 WQ_B 均成功返回，随后在 rocm_aiter_mla_sparse.py 的 rocm_aiter_sparse_attn_indexer 预跑分支第 1244 行失败。该分支为 decode logits 预留带 head 维度的 FP32 工作区。按模型和代码计算，32 个索引头 × min(批次, 256 × 6) 行 × (1,048,576 / 2) 列 × 4 字节恰好为 96 GiB。两个批次都大于 1536，缩小批次不改变这个上界。32 MiB 的预填充分块配置没有限制这笔 decode 预留。
- 保留 32K 需要同时控制 WQ_B 输出与其他长寿命张量的重叠，以及核对 HCU 的实际 decode 路径与 profiling 预留是否一致。优先验证分块投影与逐块消费，检查 FP8 Indexer 对最大解码行数、上下文和头数的真实需求。不能直接缩小已锁定的运行期工作区。

## 复测

在 /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219 从宿主机执行。需要空闲八卡及运行中的测试容器。

```bash
bash series.sh 180-16384 180-24576 180-32768
```
