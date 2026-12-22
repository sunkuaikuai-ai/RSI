# TRA-80 nmz30 影子准入重试

首轮在 `nmz30:1659` 的 48 条记录均为 logits-only。`mem_get_info` 返回 0，`reserved - allocated` 为 18.70–19.47 GiB。logits 零差异，RSI 回滚已核验。该差值包含可能被活跃分配占住的碎片，只用于判断是否值得发起一次缓存释放。 [首轮结果](../TRA-80-shadow-nmz30-20261206_134918_9FHgbQ/shadow-nmz30-TRA-80-20261206_141222-q3xWSGik/shadow-result.json)

每个 worker 在 4K 和 64K 各最多调用一次 `torch.cuda.empty_cache()`。只在原 headroom 门槛未满足、缓存差值至少覆盖缺口、allocator 为 `native` 且当前流未在捕获时调用。记录调用耗时及释放前后的驱动空闲、Torch allocated 和 reserved。只有实测的 `free_at_gate` 达到 `required_free` 才运行冻结版 local packet 和完整本地 padded M 的候选 projector。门槛最低 512 MiB，M=4096 时是 576 MiB。未达到门槛则只取 logits 行，释放异常记为诊断错误。采样、响应和 KV 写入沿用 stock 路径。

准入仍要求 4K 和 64K 各至少一个八 rank 对齐的完整 step，覆盖全部 logits 行和原抽样规则选出的 context 行。保留 owner BF16 逐位相等、有限值、stock 跨 rank 哈希及 RSI witness 核对。只有 `run.exit` 为 0，且 `shadow-result.json` 中 `evidence.passed` 和 `service_restored` 都为 `true` 时接受本轮影子证据。`worker-*.jsonl` 与汇总的 `records[].memory` 保存观测值。

## 操作员命令

在 `nmz30` 宿主机上从同一个 workspace 根目录执行。launcher 沿用现有双锁、容器、RSI supervisor 和固定客户端，每次创建独立的 `shadow-nmz30-TRA-80-retry-*` 目录。身份文件使用首轮存档，supervisor 在安装前实查 API `26056`、Core `26713` 和八个 worker 的 PID、父进程、进程组、启动 ticks、健康状态及 RSI 状态。进程替换后拒绝执行。

```bash
base=issue/history/development/TRA-80
first="$base/TRA-80-shadow-nmz30-20261206_134918_9FHgbQ/shadow-nmz30-TRA-80-20261206_141222-q3xWSGik"
bash "$base/TRA-80-shadow-nmz30-cache-retry/run_shadow.sh" "$first/service-identity.json"
```

`empty_cache()` 可释放进程内所有符合条件的缓存段。调用次数有上限，释放字节数及同步耗时取决于 allocator。它可能等待流事件、拉长当前请求并改变后续分配延迟，其他分配也可能消耗刚释放的空闲量。`service_restored` 核验进程与 RSI 模块回滚，缓存状态会由后续分配重新建立。此轮只判断抽样的数值准入，候选 RCCL gather、候选 KV 写入及性能仍未覆盖。

## 离线检查

```bash
retry=issue/history/development/TRA-80/TRA-80-shadow-nmz30-cache-retry
rsi=${PWD%/worktrees/*}/data/frameworks/rsibox
bash -n "$retry/run_shadow.sh"
PYTHONPATH="$rsi/repos/vllm/livelab:$rsi/core/livelab" python3.11 -B "$retry/check_offline.py"
```

已通过 shell 语法、冻结计划比对、同实例身份限制、模拟 allocator 门槛及每阶段上限、准入 reducer 和模拟客户端失败后的 supervisor 回滚入口。未执行线上诊断，实际释放字节数及实机投影结果待测。
