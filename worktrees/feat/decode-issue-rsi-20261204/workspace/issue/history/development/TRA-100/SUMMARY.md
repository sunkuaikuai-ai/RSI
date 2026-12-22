# TRA-100 · Decode 小矩阵 W8A8

STATUS: READY_FOR_GPU_VERIFY

候选通过现有 Adapter scaled-MM bridge 调用预装 LightOp `fused_bmm`。默认关闭，覆盖目标机型的七个 TP1 线性层 shape 及 `serve_d.sh` 的 20 个 Decode Graph 桶。当前证据来自指定 Trace、只读源码及静态检查。nmz10 容器的实际 wheel、BF16 对拍、GPU 耗时、FULL Graph 和 RSIPod 事务结果有待上卡验证。

## 基线归因

- dp2 主窗口为 `execute_context_0(0)_generation_7(42)`，GPU annotation External ID `39938`、stream `133`、时长 `65.612210 ms`。以同一 CPU 窗口内首个 target `hipGraphLaunch` 的 correlation `80989` 收集 GPU `scaled_mm_kernel`，得到 stream 133/687/688 分别为 201/4/5 次，共 **210 次、9.637704 ms**。下一次 draft launch `81738` 有独立的 24 次调用。
- 三条 stream 的 kernel duration 相加后除以主窗口长度为 **14.69%**。辅助流可以与主流重叠，该比例是算子累加时间比。原始 Trace gzip SHA-256 为 `d76370cd24c0e57683b51c41137d5865cc139cba22394555744326c29c29948a`。
- Trace 配置关闭 shape 和 stack 记录。下表根据同一 graph correlation 内的 stream 顺序和相邻 kernel 归因，矩阵维度来自 Core 层构造、插件已审阅的 INT8 contract 和本地模型配置索引。Trace 设备字符串为 `BW1100`、64 CU。任务中的 `bw1101` 和 `43.9%` MBU 来自 HCUSim 口径。

| 层 | `(M,N,K)` | 调用数 | 合计 ms | 归因与输入量化 |
| --- | --- | ---: | ---: | --- |
| `attn.fused_wqa_wkv` | `(42,1792,5120)` | 40 | 1.459319 | `exact_rms_int8_kernel<640>` 后。每层一次，合并 `wq_a` 的 1280 列与 attention `wkv` 的 512 列 |
| `attn.wq_b` | `(42,32768,1280)` | 40 | 2.088119 | 动态 token INT8 quant 后、`_q_rope_native_512` 前。64 Q 头 × 512 |
| `attn.indexer.wq_b` | `(42,4096,1280)` | 8 | 0.104152 | Q latent 动态 token INT8 quant 后进入 Indexer query RoPE/quant。32 头 × 128，主流和 aux stream 687 各 4 次 |
| `attn.wo_b` | `(42,5120,8192)` | 40 | 2.806838 | `_grouped_int8` 完成 `wo_a` 后，动态 token INT8 quant → GEMM → FFN 侧 mHC。8 组 × 1024 输入列 |
| `ffn.shared_experts.gate_up_proj` | `(42,4608,5120)` | 40 | 1.864759 | 动态 token INT8 quant 后、`swiglu_clamp_quant_kernel` 前。gate/up 各 2304 列 |
| `ffn.shared_experts.down_proj` | `(42,5120,2304)` | 40 | 0.949879 | 直接消费 `swiglu_clamp_quant_kernel` 的 INT8 codes 和 token scale，随后进入专家结果合流 |
| `engram.wkv` | `(42,25600,6144)` | 2 | 0.364638 | `_engram_select_rows_kernel` → 动态 token INT8 quant → GEMM → `_fused_engram_post_wkv_kernel`。层 1/14，K = (4−1) × 8 × 256，N = (4+1) × 5120 |
| 合计 | | **210** | **9.637704** | 5 × 40 + 8 + 2 |

每个 40 次的投影在主流出现 39 次，在 stream 688 出现一次。上表各行的 GEMM 都消费对称 INT8 权重和 FP32 channel scale，以及对称 INT8 activation 和 FP32 token scale。INT32 累加后先乘 token scale 再乘 channel scale，最后转 BF16。SwiGLU、RMS 等已有量化生产者仍通过原有 CT custom op 交付各自的 codes/scale。Index query GEMM 的输入协议与随后写出的 FP4 indexer 数据格式无关。`wo_a` 是相邻的 grouped INT8 kernel，独立于这 210 次计数。

源码定位如下。

- 已审阅 Core 参考树 `worktrees/feat/prefill-issue-rsi-20261204/vllm`（`647b570b130d2bc2694336dcd958cfe0d15d4288`）的 `vllm/models/deepseek_v41/attention.py:371`、`:404`、`:1372`、`:1523` 和 `common/engram.py:1626`、`:1760`。基线日志所载运行版为 vLLM 0.33.0。模型维度索引位于 `data/tools-skills/AI-Infra-Auto-Driven-SKILLS/skills/model-compute-simulation/references/model-config-index.json:1066`、`:1142`。
- 插件 `hcu_vllm_das/int8_wq_b.py:32`、`:315`、`shared_expert_int8.py:72` 和 Adapter `features/dsv41/dsv41_int8_linear.py:117`、`:130` 给出相关权重布局和预量化入口。Core `kernels/linear/scaled_mm/triton.py:42`、`:100`、`:192` 接入 `int8_scaled_mm_func`。Core `compressed_tensors/triton_scaled_mm.py:133`、`:146`、`:151` 给出累加与 scale 顺序。

## LightOp ABI 和 Graph 审核

只读 LightOp 参考提交为 `c43e7fc76f18a756079a44505bd21cf950075860`。

| 接口 | gfx938 及 shape 核对 | Capture 审核 |
| --- | --- | --- |
| `gemm_w8a8_asm` | `python/lightop/gemmopt.py:702` 要求 128×128 block-scale，native forward 使用 `PERBLOCK_ACTIVE_ASM`。CT 的 `[M,1]` / `[N,1]` 无法直接代入。参考树的 `hsa/gfx938/` 无对应 `gemm_w8a8_block` 对象 | `csrc/asm/asm_gemm_w8a8.cu:136` 初始化静态 ASM 对象，`csrc/include/aiter_hip_common.h:55` 首次加载 code object。此协议排除出候选 |
| `gemm_w8a8_smooth` | 支持 channel/token scale ABI。严格 `input_scale_first=True` 路径限定 gfx936、M>16、N%256=0、K%128=0。在 gfx938/64 CU 的 M=6、12，七类 shape 中小 M 表只命中 `wo_b`，均为 split-K=4。gfx938/72 CU 两个桶均 miss。对 M=42/48/72，64 CU ASM 独立配置也只有 `wo_b` 命中，tile ID 分别为 3/3/6，其余走默认 tile 选择。72 CU 这三桶七类均走默认选择 | `gemmopt.py:130`、`:244` 和 `config_smooth_gemm.py:4983`、`:8600`、`:9628`。小 M C++ wrapper 即使 split-K=1 也先初始化静态 workspace，首次调用有 `hipMalloc/hipMemset`，split-K 还复用 workspace 和 semaphore。大 M ASM 有惰性模块加载及不同 scale 结合顺序。见 `csrc/kernels/w8a8_smooth.cu:664`、`csrc/asm/gemm_w8a8_smooth_asm.cu:2234` |
| `scaled_w8a8_solution` | `tuning/__init__.py:41`、`:103` 按实际设备架构、CU、dtype/layout、精确 M/N/K 筛选。`configs/GEMM_Tunning/gfx938_gemm.csv` 只有表头，七类 shape 和全部桶均 miss。gfx936 solution ID 未移植 | CSV 首次查找含文件读取，BLASLt 冷路径含 handle/descriptor 创建与 heuristic 查询。见 `csrc/lmslimquant_native/hipblaslt/int8_blaslt_cached.cu:31`、`:103`。脚本只在 capture 外查看实际 wheel 的表项 |
| `fused_bmm` | 公开接口为 `lightop.gemm_ops.fused_bmm`，底层 BF16 分支直接读取预量化 INT8 codes。MODE 0/1 分别为 16×64×128 和 16×128×128。七类 K/N 都是 128 的倍数。A 的 M 尾读钳位到最后一行，输出写回检查 M 边界。两种 mode 的写回线程都一次覆盖完整 16 行 tile | `gemmopt.py:1394`、`csrc/kernels/bmm_scale/fused_bmm_config.h:120`、`fused_bmm_utils.h:21`、`fused_bmm.cu:379`、`:401`、`:442`、`:647`。使用当前 HIP stream，gfx938 INT8 MMAC 见 `intrinsic.h:264`，BF16 RNE 见 `:477`。Python wrapper 的输出来自 PyTorch allocator，CUDA Graph 由其 graph pool 管理。该分支含一次 kernel launch，源码没有 host sync、手工 GPU workspace、tuning 文件 I/O 或 ASM 动态加载 |

当 BF16 输出无 bias，且四个输入张量匹配以下布局时，Adapter 才进入候选。

| CT 操作数 | BMM 视图 |
| --- | --- |
| contiguous INT8 `A[M,K]` | `[M,1,K]` |
| INT8 `B[K,N]`、stride `(1,K)` | `B.t().unsqueeze(0)` → contiguous `[1,N,K]` |
| contiguous FP32 `As[M,1]` | `[M,1,1]` |
| contiguous FP32 `Bs[N]` 或 `[N,1]` | `[1,N,1]` |
| BF16 输出 `[M,N]` | LightOp `[M,1,N]` 的零拷贝 view |

候选的设备、dtype、stride、shape、scale 和 offset 分派只读元数据。每个桶在录图时固定 view 和 tile，replay 读取同地址的新 codes 和 scale。N 方向的 BMM 向量读写按整 tile，故只允许表内对齐形状。对这些 K，最坏 INT8 dot 也低于 INT32 上限。`bias` 保留原路，因为该 BF16 BMM epilogue 未启用 bias。此补丁不重做 `swiglu_clamp_quant`、QKV RMS 量化或 inverse RoPE。

## 修改与开关

- `adapter-das/hcu_adapter/bridges/vllm_scaled_mm.py:85` 在现有 bridge 安装时检查 public API 签名和 native symbol。`:108` 在原 INT8/BF16 gfx938 分派先尝试候选，复用已有 opaque custom-op 和 fake 注册。
- `adapter-das/hcu_adapter/kernels/scaled_mm_lightop.py:11` 定义实际 shape/桶位，`:28` 提供策略入口，`:35` 校验 CT 布局并生成 BMM 视图。
- `HCU_DSV41_DECODE_LIGHTOP_W8A8=1` 在 Decode worker 启用。默认未设置，`=0` 走既有分派。显式禁用原 Adapter scaled-MM bridge 或缺少 LightOp BMM ABI 时也走原分派。
- `HCU_DSV41_DECODE_LIGHTOP_W8A8_BMM_MODE=auto|0|1`。默认 `auto` 在 128-wide tile 至少能发出 64 个 CTA 时使用 MODE 1，否则使用 MODE 0。64 取自基线 CU 数，阈值是静态起点。脚本对每个 shape/桶记录两种 tile 的 Graph replay 微基准及胜出模式。当前未据实测替换调度表。
- RSIPod worker 在载入本补丁及兼容 LightOp 后，可用 worker 函数体事务替换 `hcu_adapter.kernels.scaled_mm_lightop.decode_w8a8_policy`，返回 `"auto"` / `"0"` / `"1"` 开启或调 tile，返回 `None` 切回。目标为该模块函数及其实际首行，`base_hash` 取正在运行的源文件。事务使用 `rebuild=["recapture"]`、`recapture={"modes":["FULL"]}`，在暂停 admission 的间隙由各 DP worker 重录全部 FULL 桶，undo 可恢复旧函数和 Graph。此处需要 R1 重录，已有 Graph replay 不读取环境变量和 Python 函数。当前 rsibox `bd7ac16d481190080b712659d080427b2d3476f0` 的 `adapter/dp.py:61`、`:141` 和 `adapter/recapture.py:212` 提供 worker 级路径。仍用旧 bridge 的进程需要先载入补丁，纯策略热更以已安装入口为前提。

## 冻结与验证

- `adapter-das.patch` 相对 `a625e68f65b3170516321d0a6d7059124a37c7a8` 导出，主工作树同一提交上的 `git apply --check` 通过。`vllm-hcu` 仍在 `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`，本批仅交付 Adapter 补丁。
- 修改的两个 Python 文件与 `test_tra100.py` 均通过 `python3 -m py_compile`，补丁通过 `git diff --check`。静态检查比对了 7 类矩阵、20 个 Graph 桶与 serve 配置，并校验 tile 对齐和累加范围。
- 单卡脚本默认覆盖 7 类矩阵 × 全部 20 个桶及 M=1/5/16/17/253/256 越界或非桶回退，另测 M=0、scalar scale、非零 offset 和 bias 回退。用实际 `torch.ops.vllm.int8_scaled_mm_func` 验证路由，报告 BF16 mismatch 和 ULP，默认要求逐值一致。同时抽样比对独立 INT64 CPU dot。GPU 测速用 CUDA events 比较同一 shape 的关开关 Graph，分开验证 eager、首次录图和同地址更换 codes/scale 后的重放。切换环境变量后用已录图重放，验证 Graph 路由绑定在录图阶段。
- 在 nmz10 Decode 容器内，从冻结目录运行以下命令。它只需单卡与部署依赖，构造实际 shape 的合成 operands。

```bash
lane_dir=$(realpath ../_lanes/TRA-100)
HIP_VISIBLE_DEVICES=0 \
PYTHONPATH="${lane_dir}/adapter-das:${lane_dir}/vllm-hcu:${lane_dir}/vllm-hcu/adapter_extension/src${PYTHONPATH:+:${PYTHONPATH}}" \
  timeout 1800 python3 -B test_tra100.py
```
