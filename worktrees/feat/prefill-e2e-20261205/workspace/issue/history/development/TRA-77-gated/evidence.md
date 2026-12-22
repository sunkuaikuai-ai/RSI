# TRA-77-gated · FP4 Indexer 长序列门控

**候选已冻结。** 在原 P 的 `_gather_prefill_chunk` 增加 `chunk.max_seqlen_k >= 8192`，单位是单请求的压缩 K rows。4K cold 与并发 4K 累计行数超过门限时都沿用 LightOp 原 gather。64K warm 的请求在比值 1 和 2 下分别有约 65536 和 32768 个压缩 K rows，符合条件的 chunk 仍走原 P 的合并 kernel。[补丁](TRA-77-gated-vllm-hcu.patch) · [清单](candidate.json)

## 历史与绑定

P 在第一次正式试验中 64K 为 +1.60%，4K 为 −8.73%。Pwarm 复测为 64K +2.01%、4K −2.04%。选择单请求门限可避免短请求在 c16 时仅因总 rows 达标而启动 Triton。`max_seqlen_k` 已由 Core 从 `compressed_seq_lens_cpu` 按 chunk 求最大值，包含已读缓存 K 的长度。门控无需新 CPU/GPU 数据交换。对 mixed chunk 中的短请求，长请求仍可使整个 chunk 使用合并 gather，保持一次 gather 的结果顺序和复用约定。[P](../../rps-P-20261205_085645-tp073dsr/result.json) · [Pwarm](../../rps-Pwarm-20261205_100754-O6jX8ZIw/result.json) · [Core 构建器](../../../../../../../../vllm/vllm/v1/attention/backends/mla/indexer.py#L1955)

`947c66a` 的模块与 P 原底稿 SHA-256 同为 `5ca1349f99b3f9dfebaff0fdca52a7a908a8194ad0a937c8ec9d5d6ad0846bb0`。Adapter `6a1648f`。P 的 Triton kernel（含 decorator）与归档中通过厂商 gfx938 编译的内核源码逐字节相同。原 P 的 32/64 record、设备、capture、provider 与布局检查继续生效。`execute` 保持原代码对象，query-slice 复用、scores、TopK 和 Decode 都沿用原路径。高缓存命中用于定义验收 workload，门控本身按实际 chunk 的 K 长度决策。[P 合约](../P/evidence.md) · [编译绑定](compile-gfx938.json)

## 离线验证

- 10 组 CPU mock dispatch 覆盖比值 1/2 的 4K、4K c16、8191/8192 边界、64K、混合长度、128-record fallback 与 capture fallback。4 组发射候选 kernel，6 组调用 native mock。10 组的 payload、scales、dtype、shape 和 strides 一致。[离线结果](offline-check.json)
- 用实际 RSI 库在现存 worker mock 中安装 `_gather_prefill_chunk:416`，校验旧 hash 默认拦截，观察 helper 和实际新增 kernel hook 的对应计数。撤销恢复原 helper 和 `execute` code object，清除 kernel 符号和 hook，重跑与基线一致。[检查脚本](check_candidate.py)
- CPU Triton interpreter 执行精确候选 kernel，8 例逐字节通过。泛用 Triton 3.9.0 成功编译 gfx942 的常规两种 page stride 和宽地址用例。其 gfx938 编译报 `unsupported target`。历史厂商 Triton 3.7.0 的 gfx938 通过记录绑定到同一 kernel 源码，当前候选在 gfx938 的新编译及设备执行仍待主验收。[解释器](interpreter-parity.json) · [本轮 gfx942](compile-gfx942.json) · [本轮 gfx938](compile-gfx938.json) · [历史 gfx938](../P/installed-compile-wide-gfx938.json)
- `check_workload_witness.py` 离线读取各 workload 前后 RSI 快照。合成验收覆盖 4K 零 launcher、64K 正 launcher 及三类反例，每组八 rank。[校验脚本](check_workload_witness.py) · [合成验证](witness-check.json)
