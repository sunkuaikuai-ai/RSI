# O 复用 DeepEP HT 原生设备专家计数

O 面向现有 PCP8/EP8 固定 sender INT8 服务的 4K 和 64K Prefill RPS。以 detached `ae9f97e0e40bfeb7abc396e7251279845790b976` 开发。唯一源码差异在 `adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py`。快路径沿用 E 的 48 SM Prefill 配置，要求 416 个物理专家、top-k 6、单节点以及已核验的 `g70d2b2` provider。`Buffer.dispatch` 额外接收 `num_recv_tokens_per_expert_as_cuda=True`，接收闭包在原有 event 等待后把同设备、连续的 `int64[52]` 转成下游所需的 `int32[52]`。原扫描承担 BF16、动态接收、replay、其他形状和不合契约的返回。Provider 检查按 dispatch 函数和 runtime 类型缓存，检查 wheel 版本、显式关键字以及已加载 Python 和 native 模块文件的 wheel RECORD SHA-256。替换或来源不明的 provider 保持原调用。 [O.patch](O.patch) · [RSI 计划](rsi-plan.json)

## 原生计数与固定容量

- 已安装 `g70d2b2` Python 源码确认，非缓存 intranode dispatch 将 native tuple 的 CUDA 计数返回为第 4 项，原有 handle 和 event 位置一致。历史实机 Prof 记录每个 rank 有 200 次 `notify_dispatch<8, 128>`，签名中有 `long*` 输出。参考树 `5926bb02fa64fded2bfde117e3eb50356f87caf6` 解释该 ABI。`csrc/deep_ep.cu` 第 742–743、775–790、934–948 行在 CUDA 设备分配连续一维 `torch::kLong` 向量，将指针传给 notify，固定容量跳过 CPU 读数，随后保持 compute stream 对 comm stream 的等待。03:55 在目标镜像内以 GPU 不可见模式核对了已安装 `buffer.py` 和 native `.so` 的 wheel RECORD SHA-256，并执行了补丁原样的 provider 准入函数。它接受目标 provider 并拒绝替代 runtime 类型。该检查覆盖文件身份和 Python 签名。目标 wheel 的 GPU 计数和原生溢出行为仍待实机验证。 [已安装 Python 摘录](installed-native-counts.txt) · [wheel 校验](installed-wheel-check.json) · [DeepEP C++ 参考](../../../../../../../../data/reference/codebase/DeepEP/csrc/deep_ep.cu#L737) · [历史 trace 归因](trace-cost.json)
- `layout.cu` 第 26–32 行对有效 expert ID 逐槽累加，重复 ID 每槽各记一次。第 74–91 行只对发往同一 rank 的**行**去重。`intranode.cu` 第 44–50、69–82 行按目标 rank 切取连续物理专家范围，并跨发送 rank 求和。`expert_alignment=1` 使计数等于真实路由槽数。第 374–387、612–625、657–666 行逐槽保留本地专家 `global_physical_id - rank * 52`，远端和无效槽置为 `-1`，未使用的接收行也填 `-1`。这些规则与 Core `count_expert_num_tokens(local_ids, 52, None)` 对每个本地 ID 的相等比较逐槽等价。合法路由 ID 由本服务的物理专家路由器给出。 [布局计数](../../../../../../../../data/reference/codebase/DeepEP/csrc/kernels/layout.cu#L26) · [notify 求和](../../../../../../../../data/reference/codebase/DeepEP/csrc/kernels/intranode.cu#L69) · [本地 ID 重映射](../../../../../../../../data/reference/codebase/DeepEP/csrc/kernels/intranode.cu#L374) · [补齐 `-1`](../../../../../../../../data/reference/codebase/DeepEP/csrc/kernels/intranode.cu#L657)
- 公开 `Buffer.dispatch` 保持普通非融合路径和原 `num_worst_tokens`。参考内核第 450–456 行断言每个 sender/channel 的完整接收区间落在容量内，第 463–654 行继续接收完整区间。固定容量限制每个 rank 的**接收行**，每行仍保留全部 top-k 槽位。服务的 `_fixed_ht_capacity` 从 PCP 分片前的全局调度行数推导容量 `T + (PCP - 1) * replicated`，覆盖所有发送者的路由行数及每 rank 至多一份的接收行。准入排除 replay 特有的容量收紧和 fused scatter。单专家计数至多 `capacity * 6`，补丁以 `INT32_MAX` 为界。实际安装版 native 溢出分支没有本机运行证据。源级无丢弃证明使用参考断言和现有调度上界，CPU 模型覆盖恰好 4096 行和第 4097 行的拒绝。 [接收区间断言](../../../../../../../../data/reference/codebase/DeepEP/csrc/kernels/intranode.cu#L450) · [全局容量](vllm-hcu/adapter_extension/src/hcu_vllm_das/dsv41/w4a8_profile.py#L169) · [CPU 验证](local-rsi.json)

## 历史查重与预期

两仓 `git log --all -G 'num_recv_tokens_per_expert_as_cuda|num_recv_tokens_per_expert_cuda'`、本轮台账、兄弟 RSI 历史和 C35 条目均未找到在固定 W4A8 sender INT8 路径消费此返回值的试验。N 调整 BF16 combine 的 NVL 块，D/C30 调整下游 256 行对齐，C35 通过主机读取计数收缩 workspace，K 合并独立的对齐行数归约。O 消除接收 ID 扫描，节点间的 dispatch/combine 配对、sender 量化、padded workspace、两次 GEMM 和后续行数归约保持现状。 [本轮台账](../../decisions.tsv) · [C30 证据](../../../../../../prefill-issue-rsi-20261204/workspace/issue/history/L4-c30-fixed-int8-padding.md) · [K 证据](../K/evidence.md) · [N 证据](../N/N.md)

归档 64K 五步 Prof 中，八卡各有 200 次 52 CTA 的 `_count_expert_num_tokens`，每卡累计 GPU kernel 时间 5.089–5.158 ms，Python inclusive 时间 23.170–23.794 ms。脚本以 HIP correlation 关联计数 launch，以线程和时间范围关联 Python helper。O 用一个 52 元素的设备 cast 取代这次扫描，预期减少每层固定容量路由表的读取。该历史时间只描述原扫描，cast 时间、4K 和 64K RPS 均待线上测量。 [归因数据](trace-cost.json) · [复现脚本](trace_cost.py)

## 本地 RSI

- 本地使用 rsibox `8436ba2a7a5c5181abf3893ce32a09995bac9ac9` 和已有启动对象，重放 E 后完成 O 的 stage、validate、apply、proof 和 undo。计划只替换 `HcuCTHTPrepareAndFinalize._dispatch_fixed` 的基线第 174 行，基线文本哈希为 `05bae933e6560eb4`。新增计数引用放在本次 dispatch 的新路由 Tensor 对象上，接收闭包保留基线 freevars。撤销时成功恢复一个尚未执行的候选接收闭包，随后该闭包走基线扫描。销毁前的 E 指纹和原 bound method code object 均已恢复。 [本地 RSI 回执](local-rsi.json)
- 八个 CPU 模型 rank 的所有本地专家计数与收到的路由 ID 扫描一致。验证覆盖重复 ID、跨 rank 路由、`-1`、固定容量边界、回退组、轮换前已抓取的闭包和保持 48 SM 的配对 handle。回执来自一个本地 RSI participant 上的八次模拟执行。精确 witness 是 `hcu_vllm_das.moe.ct_w4a8_prepare:_fixed_ht_native_counts_int32:130`，本地为 8 次，回退不计数。兼容验收器的 prefix 为 `hcu_vllm_das.moe.ct_w4a8_prepare:_fixed_ht_native_counts_int32`。 [验证脚本](verify.py) · [回执](local-rsi.json)
- 原端点退出后留存本地产物和目标镜像的只读校验。截至 03:55 尚无 O 的 GPU 对拍、本地提交或线上 RPS。 [补丁与计划哈希](SHA256SUMS)

从 workspace 复跑本地 RSI 验证。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../../../../data/frameworks/rsibox/core/livelab \
  python3.12 issue/history/development/O/verify.py
```
