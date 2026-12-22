# TRA-102 — DSV4.1 Flash Decode mHC

STATUS: READY_FOR_GPU_VERIFY

候选在 gfx938 的 Adapter mHC boundary 内调用 LightOp `hc_mix_stats_sinkhorn_bf16x3`。默认关闭。补丁和单卡脚本已通过静态检查。nmz10 预装 LightOp 的实际版本、数值通过率、Graph 重放和耗时待上卡确认。

## 基线和调用链

- 同一 dp2 Trace 中用 `gpu_user_annotation` 的 `External id=39938` 定位 `execute_context_0(0)_generation_7(42)`。stream 133 的标注时长为 65.612210 ms。在此时间窗口内，stream 133 有 76 对分段核，stream 688 有 1 对。两条流合计 `_boundary_partials` 77 次、1.543760 ms，`_mix_reduce` 77 次、1.210162 ms。2.753922 ms 是 kernel 时长之和，约为主流标注时长的 4.20%。
- 基线服务记录为 BW1100/gfx938、BF16、TP1/DP8/EP8、DSpark5、V2 Model Runner、`FULL_AND_PIECEWISE`。`serve_d.sh:71` 指定 20 个捕获桶，从 6 到 252。`serve_d.sh:103-112` 分别给精度与压测配置 Mooncake `kv_consumer` 和 `DecodeBenchConnector`。
- `vllm-hcu` 的入口 `adapter_extension/src/hcu_vllm_das/dsv41_activation.py:19` 经 `_seams.py:160-189` 注册 DSV4.1 DSpark draft、FULL Graph bridge 和载入回调。`dspark_graph.py:507-518,530-543` 在 draft forward 上安装其 FULL Graph 上下文。基线脚本通过 `workspace/ifb/runtime.sh:70-84` 选择 `hcu_adapter` 和这些扩展。目标模型的 mHC 分段核归 Adapter 所有。
- 只读 vLLM 0.33 源码中，`vllm/models/deepseek_v41/amd/vl_model.py:308-317` 的 `DeepseekV41ForCausalLM.forward` 委托 `language_model`。`amd/model.py:277,375-419,435-454` 由 decoder 的 attention/FFN seam 调用 `MHCPreDelayedOp`，使用当前 `hc_attn_fn` 或 `hc_ffn_fn` 投影和上一子层的 `pre_mix`。首层折叠 embedding、Engram 注入后的无 Post seam、`hc_head` 有各自既有路径。
- Adapter `hcu_adapter/bridges/vllm.py:677-679` 安装 mHC OOT。`hcu_adapter/bridges/vllm_mhc.py:410-472` 的 `HcuMHCPreDelayedOp.forward_hip` 对满足条件的 seam 走 `torch.ops.vllm.hcu_adapter_mhc_boundary`。同文件 `:357-367` 的 custom op 实现调用 `MhcAiterRuntime.boundary`，最后按现有层规范应用可选 RMSNorm。原路由的 `select_splits(auto)` 在 `0 < M <= 64` 使用 split 分支，`mhc_boundary_triton.py:311-357` 依次发射 `_boundary_partials` 和 `_mix_reduce`。较大 M 的既有 auto 分支调用 `post` 和 `delayed`。若外层已经选中 Mega、Torch 或其他 OOT 实现，沿该实现运行。

只读 Core 对照来自相邻 `prefill-issue-rsi-20261204/vllm` 的 `647b570b130d2bc2694336dcd958cfe0d15d4288`，用于定位模型类和 Graph 元数据接口。基线的已安装 Core 补丁版本未在本机导入。

## LightOp 源码对齐

只读 `prefill-e2e-20261205/lightop` 为 `c43e7fc76f18a756079a44505bd21cf950075860`。以下文件均相对此仓。

| 接口 | 参数与实现 | 对本次的影响 |
| --- | --- | --- |
| `hc_mix_stats_sinkhorn_bf16x3` | `python/lightop/hc_mix_stats.py:63-70,81-95` 和 `csrc/pybind/export.cpp:2303-2305`。位置参数为 `x, weight_parts, scale, base, sinkhorn_iters, rms_eps, hc_eps, hc_mult=4`。`x` BF16 `[M,20480]`，3 个 BF16 `[24,20480]`，FP32 `scale[3]` 与 `base[24]`。返回 FP32 `pre[M,4]`、`post[M,4]`、`comb[M,4,4]`。 | `csrc/kernels/hc_mix_sinkhorn.cu:412-459,473-497` 限制同设备、连续 strided 布局、正的 FP32 epsilon、`hc_mult=4`。gfx938 支持 `0..131072`，gfx928/gfx936 仅支持 `0` 或 `4096..65536`。本候选限制为 gfx938 的 `1..252`。设备 kernel 用 `row < M` 掩掉尾行。 |
| BF16x3 权重与对齐 | `split_bf16_hc_weight` 用 FP32 原权重构造 BF16 high、FP32 残差上的 BF16 middle 和剩余 BF16 low。原核 `:188-258` 用 BF16 标量装载拼寄存器片段。`csrc/kernels/hc_mix_sinkhorn.cu:462-467` 仅在 gfx938 的 `M >= 512` 且四个指针 16 B 对齐时选择 MLS。 | 投影权重在载入后预拆，三份都检查 dtype、shape、device、连续性、view bit 和 16 B 对齐。输入为新分配的连续 BF16 `updated[M,4,5120]`，用零拷贝 `view(M,20480)`。行跨度为 40960 B，当前桶全部在标量装载分支。 |
| Sinkhorn 与 eps | `csrc/kernels/hc_mix_sinkhorn.cu:334-387` 先归约 FP32 投影和平方和，使用 `rsqrt(sum_sq/20480 + rms_eps)`。前 4 路为 `sigmoid + hc_eps`，接着 4 路为 `2 * sigmoid`。组合部分先做行 softmax、加 epsilon、列归一，再执行 `repeat - 1` 次行列归一。 | 与 `mhc_boundary_triton.py:120-138` 的轴、乘数、epsilon 位置和迭代定义一致。调用传入模型的 `hc_sinkhorn_iters`，脚本合成输入覆盖 `1/20` 并可从 checkpoint 读取实际配置。只有 `hc_pre_eps == hc_sinkhorn_eps` 且 `post_mult == 2.0` 才进入候选。两种 projection 的 MMAC 和 FP32 归约顺序不同，门值按容差验收。 |
| `hc_mix_stats_sinkhorn_deepgemm` | `python/lightop/hc_mix_stats.py:74-78,98-108` 和 `csrc/pybind/export.cpp:2306-2308`。输入同样为 BF16 `[M,20480]`，改用两份 FP32 `[24,20480]`，用位截断得到 TF32 high，残差在 native 内按 TF32 RNE。`hc_mix_sinkhorn.cu:193-211,469-470,489-492` 是 LightOp 自身的 TF32 MMAC。 | 是同一语义的备选投影。本次选 gfx938 的 BF16x3 区间实现，保留单一候选用于对拍。 |
| `fuse_mhc` 和 `bf16_mhc_solution` | `python/lightop/attention/mhc.py:26-77`、`csrc/pybind/export.cpp:2284-2291`、`csrc/kernels/fuse_mhc.cu:638-711`。`x[T,H]`、`residual[T,4,H]`、`rmsnorm_weight[H]` 为 BF16，`H=4096/5120`。接受 FP32 `fn[24,4H]` 或指定 BF16 pack，`pre/post[T,4]` 或 `[T,4,1]`、`comb[T,4,4]`、`scales[3]`、`bases[24]` 为 FP32。多数输入需要 16 B 对齐，scale/base 需要 4 B。默认 20 次 Sinkhorn，独立 pre/sinkhorn epsilon 和 post scale，返回 `(updated, normalized_y, pre, post, comb)`。 | native `:693-695` 要求 gfx936。服务的 seam 还需要原始 BF16 collapse 再走现有 RMSNorm。其 tuning 在 `tuning/__init__.py:18-50,107-109` 按 arch/CU 查询 CSV 中 `(M,48,4H)` 的 Lt solution，未命中返回 `-1`。首次查询可能读表。`fuse_mhc.cu:706-711,749-768` 的 hipBLASLt 分支要求对应 pack、`T >= 2048` 和 80 CU。BF16x3 接入口不经过这条 wrapper/tuning 链。 |

候选先用一个短 Triton kernel 写出 Post 和 collapse。四路 Post 累加使用与基线相同的显式 FP32 FMA 顺序，Post 的乘法和最终加法分开，得到 BF16 `updated` 后再按上一 seam 的 `pre_mix` 累加 collapse。LightOp 读取同一 BF16 `updated`。Adapter 把 LightOp 的 `post` 扩回 `[M,4,1]`，保持 `(updated, post, comb, layer, next_pre)`；decoder RMSNorm 沿原 seam 生效。

## 改动与开关

| 文件 | 行号 | 作用 |
| --- | --- | --- |
| `adapter-das/hcu_adapter/kernels/mhc_decode_lightop.py` | `34,40,60,78,130,139,165` | 稳定的启用入口、预装 LightOp Python/native 符号检查、载入期预拆、更新保护、Post/collapse 及 BF16x3 dispatch。 |
| `adapter-das/hcu_adapter/kernels/mhc_aiter.py` | `426-454` | 现有 opaque custom op 内先检查候选，随后执行原 auto split 或 unsplit 分支。 |
| `adapter-das/hcu_adapter/bridges/vllm_worker.py` | `57-73` | Adapter Worker 的 post-load 时点按配置预拆，先于 Graph 捕获。 |
| `adapter-das/hcu_adapter/bridges/vllm_mhc.py` | `226-242,631-635` | 核心权重更新入口先处理派生 weight pack，计算编译指纹时包含新源码。 |
| `adapter-das/hcu_adapter/infra/hcu_env.py` | `169-173` | 注册 `HCU_DSV41_DECODE_LIGHTOP_MHC`。 |

`HCU_DSV41_DECODE_LIGHTOP_MHC=1` 在正常启动时开启预拆，`0` 为默认值并在下次启动选用原路径。候选还要求已准备的目标 Fn、Adapter AITER 的 boundary 与 `split_k=auto`、gfx938、匹配的张量元数据和 eps，以及 DSV4.1 SWA CPU 元数据确认当批为纯 Decode。`num_prefills>0`、PIECEWISE、未知元数据、不同形状或 dtype、缺少 LightOp 符号都在 kernel launch 前走原路径。默认不改变 Mega 的外层启用规则。正常启动会记录 `TRA-102 prepared N LightOp BF16x3 projection weights`。

## CUDA Graph 和 RSIPod

- V2 `vllm/v1/worker/gpu/cudagraph_utils.py:462-502,735-777` 在 graph 外准备 SWA metadata，FULL 捕获体以 `CUDAGraphMode.NONE` 执行 forward。候选用 `num_prefills`、`num_decodes`、`num_decode_tokens` 这组 host 整数判定，另外显式排除 PIECEWISE。捕获和 eager warmup 都能经过同一个候选入口。
- pack 的 GPU 地址在载入期固定并一直持有，准备结束时等待一次写入 stream。forward 只读元数据、版本和预拆缓存。Post/collapse 输出与 LightOp 输出、scratch 均按固定捕获桶从 PyTorch 分配器分配。`hc_mix_sinkhorn.cu:390-409,448-461` 使用设备 guard、当前 stream 和 `C10_CUDA_KERNEL_LAUNCH_CHECK`。捕获体没有 `.item()`、设备到主机拷贝、CPU 等 GPU、按 tensor 值分支、权重预拆、hipBLASLt 计划或 CSV 读取。Triton specialization 走现有的捕获前 warmup。每份 pack 约 2.81 MiB。`reload_weights` / `_start_weight_update` 在候选已准备且启用 Graph 时要求使用新图对应的新进程，避免在现有图里读旧 pack。Eager 权重修改前清除 pack 并回退。
- RSIPod 现有 worker Python body-swap 和 FULL recapture 能承载该候选。对于已运行的 Base，先让所有 worker 可导入新增的 Python 模块。第一笔 worker 事务在 `hcu_adapter.bridges.vllm_worker.Worker._check_graph_dispatch` 的原检查之后调用 `prepare_for_worker(self)`，同时更新 `hcu_adapter.bridges.vllm_mhc.prepare_weight_mutation` 的函数体。通过一次 Base 请求触发准备，并核对各 rank 出现非零的准备记录。预拆阶段保持 `enabled()` 为假，原图可以继续跑。
- 第二笔 worker 事务切换 `hcu_adapter.kernels.mhc_decode_lightop.enabled()` 为 `True` 并使用本补丁的 `MhcAiterRuntime.boundary` 函数体。计划使用 `"rebuild": ["recapture"]`、`"recapture": {"modes": ["FULL"]}`，让目标模型的全部 FULL 桶在 DP ranks 协调重录。以 recapture receipt 的各 rank 桶位和新 Trace 中的 `_post_collapse`、`hc_parts_project`、`hc_reduce_sinkhorn` 为准。对该事务执行 RSIPod `undo` 可恢复原 Python 体和已记录的 Base 图。`rsibox/repos/vllm/livelab/adapter/dp.py:61-91` 和 `recapture.py:212-258` 是此兼容性的源码依据。此次未执行任何线上事务。

## 冻结交付和验证

- `adapter-das.patch` 基于 `a625e68f65b3170516321d0a6d7059124a37c7a8`，已对 Decode 主 worktree 执行 `git apply --check`。`vllm-hcu` checkout 为 `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`，无源码补丁。
- `test_tra102.py` 与变更的五个 Python 文件均通过 `python3 -m py_compile`。`git diff --check` 通过。主 worktree 仅执行只读检查。
- 单卡脚本逐项检查输出 shape、dtype 和设备。Post residual 与 BF16 collapse 用零容差，FP32 gate 使用 LightOp CI 的 `atol=rtol=1e-4`。默认覆盖全部 20 个服务桶和 MMAC 分段边界，包含缺包时的生产 fallback 对应的禁用路径、未准备 Fn、空/过界 M、非连续、非 Decode 和不匹配的 eps/乘数。脚本在关键桶也对照实际 `auto` 基线，并用 FP64 gate 公式独立对拍。它在每个服务桶捕获候选，改变静态输入内容后重放三次，并记录重点桶的 eager/Graph CUDA Event 样本及中位数。微基准的比较项是 Trace 中的两段 Triton boundary，`M > 64` 的实际 Base 走不同的 auto 分支。
- 后续 nmz10 用同容器的预装 vLLM/AITER/LightOp 和应用补丁的 Adapter 运行以下命令。`--model` 可选，用于读取指定 checkpoint 的首、中、末层 attention/FFN 权重。

```bash
HIP_VISIBLE_DEVICES=0 python3 test_tra102.py
HIP_VISIBLE_DEVICES=0 python3 test_tra102.py --model /model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head
```

候选在支持的 seam 发射 1 个 Post/collapse kernel 和 LightOp 的 2 个 kernel。原小桶 boundary 发射 2 个 Triton kernel。性能取决于投影节省能否覆盖额外发射成本，当前没有候选 GPU 计时或服务级 TPOT 数据。
