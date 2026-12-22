# TRA-80 真实设备影子检查

在 `nmz16` 宿主机上，由在线验收负责人从 workspace 用本次启动的新身份文件运行。身份文件必须是 `8f64168` / `6a1648f`，并按 rank 排列八个 worker。脚本复用节点双锁、`rps-tools/run.py` 和固定客户端的阶段 hook。它将本轮产物写到 `TRA-80/shadow-nmz16-*`。

```bash
bash issue/history/development/TRA-80/run_shadow.sh /绝对路径/新实例/service-identity.json
```

检查 `shadow-result.json`、`worker-*.jsonl`、`undo-workers.json`、`restored-at-base.json` 和 `run.exit`。`diagnostic/` 保存固定客户端的逐请求结果。启动器只运行一轮影子负载。发生客户端或 RSI 异常时，监督器会在 `finally` 中尝试撤销，并核对八卡的事务、模块指纹和进程身份。`service_restored` 只有在这些核对通过后才设为 `true`。

## 对拍范围

- 每种负载最多探测四种不同的本地 padding M。用阶段、请求 ID、prompt 长度、已计算行数和调度行数的摘要对齐同一个八卡 step。64K 选取已计算至少 58,880 token 的批次，固定客户端另外核对请求级缓存命中。
- 全部 logits 输入行按原顺序对拍。选取每个 canonical owner 的首行、四分位行和末行，再并入全部 logits 行作为上下文投影样本。记录精确 global row、owner 的线性索引、padding M、全局 M、位置和 stock slot。每个 owner 对拍自己的 BF16 字节，其余七个 rank 的 stock 样本通过 SHA-256 核对一致性。相同的字节和有限值才通过，无误差容忍值。
- 投影使用冻结候选的 `_project_pcp_context`，输入是真实的三份本地 aux，采用完整的本地 padding M。GPU 候选临时张量在 stock restore 前释放。投影权重、归一化权重和可选 bias 分块复制到 CPU 计算 SHA-256，一份 ABI 在每个 worker 内复用。
- 满足投影守卫需要至少 512 MiB 驱动空闲显存。Padded M 为 4,096 时需要 576 MiB。守卫按输入和中间张量估算，并记录探测前后的空闲和保留字节。低于守卫时通过已有 GPU 行的视图核对 canonical logits 输入，只产生 `logits_only` 证据。`complete` 要求同一 step 的八个 rank 都有投影和 logits 证据，并且两种负载都至少有一个这样的 step。
- 采样、四次 stock gather、DSpark context write 和请求结果沿用原逻辑。影子检查读取 stock KV 写入使用的上下文特征、位置和 slots。当前覆盖范围止于这些输入及已完成的 stock 写入。候选两次 RCCL gather 的实机执行、compact sampler、未抽样的投影行、候选 context-only KV 写入和物理 KV 字节需另行验证。影子结果不用于 RPS 对比。

## 离线复演

用已安装 CPU Torch 和 NumPy 的 Python 执行。`check_shadow.py` 用本地 Worker RSI 安装并撤销生成的计划，对拍 stock 回放，模拟八个 rank 验证两阶段 BF16 记录和低显存分支。它还注入客户端失败，检查监督器的撤销入口。 [离线回执](shadow-offline.json)

```bash
rsi=${PWD%/worktrees/*}/data/frameworks/rsibox
PYTHONPATH="$rsi/repos/vllm/livelab:$rsi/core/livelab${PYTHONPATH:+:$PYTHONPATH}" \
  CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
  python3.11 -B issue/history/development/TRA-80/check_shadow.py
```
