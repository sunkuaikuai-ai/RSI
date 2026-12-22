# TRA-78 · DSpark `main_proj` 双布局

本地候选已基于 Plugin `8f64168998d838e84b89e733159ee87465141b05` 冻结。**只在 `M == 32768` 使用第二份 BF16 布局**。64K 启动 Prof 在八卡上都有该形状。6,656 行实测使用第二布局会退化。4K 正式归档缺少对应的 Prof 和形状见证，4K 的命中与收益待验。CPU 复演已通过，待目标 ROCm 实机准入。本文的旧实例身份和 AD 撤销回执用于解释归档 trace。新实例身份由发起方核对。 [任务书](../../../codex-rps-goal.md#12-月-5-日晚nmz16-续跑) · [原 AD 撤销后状态](../../rps-nmz16-AD-20261205_204538-RqEHgXED/post-undo-readback/status.json#L365)

## 冻结胶囊

- `base.py` 是 `8f64168` 的完整原文件，Git blob `042eea52a7f968f65682602512ca2a93dbad2eb5`，RSI base hash `4a475bb39e12a645`。补丁和完整候选来源相同，补丁已通过 `git apply --check --whitespace=error-all`。 [冻结基线](base.py) · [候选源码](candidate.py) · [TRA-78.patch](TRA-78.patch)
- 计划只编辑 Worker 的 `hcu_vllm_das.models.dsv41_dspark`。基线没有这两个 Plugin override，manifest 的 `targets` 为空，RSI 仍 journal 新增定义和导入绑定。通过投影及原 `main_norm` 后才调用 `_dspark_main_proj_packed_result`。验收统计这个 witness。现有 runner 的 `install_only` 只用于容纳 `load_weights` 在请求期间的预期零命中，同时保留原始 prove。manifest 的 `accepted_txns: []` 是离线初值，发起方按新实例和 TRA-79 结束后的实际保留事务填入自己的运行副本。 [RSI manifest](candidate.json) · [验收 runner](../../rps-tools/run.py#L206)
- 缓存槽由 RSI journal 的导入哨兵 `NotImplemented` 起始，首次成功 pack 后替换成 `(owner 弱引用, weight 弱引用, data_ptr/版本, 线程和流, packed tensor)`。锁以新增函数的默认值构造，staged 计划只持哨兵和不含 tensor 的锁。槽满后其他对象或流走继承方法。符合目标形状的调用发现权重对象、地址或版本变更时释放并退役该槽。原生 `load_weights` 能通过 `.data` 更新且不递增版本，因此 override 在交给原 loader 前释放该 owner 的槽。版本不可读的 inference Parameter 走原方法。新实例验证窗口须保持权重固定，尤其是绕过 `load_weights` 和版本计数的外部同址写入。 [候选源码](candidate.py#L13)
- ABI 还要求存量 `ReplicatedLinear` 和 `UnquantizedLinearMethod` 使用 Core 的 ROCm provider，当前形状由原 provider 路由到 `F.linear`。batch-invariant、AITER 其它路径、autocast、启用梯度、capture、设备不符及层级前向 hooks 均保留继承路径。保留原 `main_proj.weight` 对象、布局、值和数据地址。 [候选源码](candidate.py#L29)
- 首次 pack 前查当前设备 driver free，至少 **726 MiB** 才尝试，含 **150 MiB** packed 权重、**320 MiB** 输出及 **256 MiB** 暂定瞬时余量。driver free 口径不含 allocator 缓存中的可复用块。显存查询失败、低于门槛、pack 或候选计算发生 PyTorch `OutOfMemoryError`，均释放或拒绝槽并回到原方法，本次 RSI 安装期间不再 pack。常驻槽建立后，复用时不重复查询显存。其它计算异常会按原异常传播。256 MiB 是本地拒绝策略中的预留值，目标 BLAS 工作区和暖态实测余量仍需核准。 [候选源码](candidate.py#L81)

从 `workspace` 在 CPU 上复演，使用 Python 3.11+ 标准库和项目 rsibox 源码。

```bash
python3.11 -B issue/history/development/TRA-78/check_candidate.py
```

本次使用真实 `RoleEndpoint` 执行 `prepare`、`validate`、`commit` 和 `undo`，加载冻结 Plugin 基线，复用 Core 的两级 `combine_hidden_states` 和 `ReplicatedLinear.forward` 方法体。tensor、ROCm 和小矩阵算术均为 CPU fixture。已存在的模型通过新 override 命中 **2 次**，packed 权重只建立 **1 份**。覆盖 10 种输入、8 种运行上下文和 provider 回退、10 种权重和投影 ABI 回退、第二对象和流、四种权重失效，以及首次和暖态 OOM 回退。撤销恢复 **15 项** journal 记录，原类字典、方法对象和代码指纹相同。保留 staged 对象时 packed 弱引用也已失效。RSI 依协议在模块保留自己的 no-op witness hook。 [复演脚本](check_candidate.py) · [本次回执](local-rsi.json)

## 启动版本和补丁点

- nmz16:1659 的启动回执记录 Plugin `91863429787136bf305dadc451d88b1fd040be86`、Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba`，E/I/R 已载入。API PID `95418`，EngineCore PID `95949`，RSI 路径 `/tmp/ifb-rsipod.Tx4c7Bbd/ctl`。vLLM 0.33.0、TP1/DP1、PCP8/EP8、draft attention PCP1、draft expert PCP8、DSpark5、eager、32,768 token step cap。实验工作区 Plugin `8f64168998d838e84b89e733159ee87465141b05` 只比启动版多 AB 对 `ct_w4a8_runtime.py` 的修改，TRA-78 入口的文件内容一致。 [服务身份](../../recovery-nmz16-20261205_190332-8n4HOiUE/service-identity.json) · [启动参数](../../../../ifb/p/test_prof_p/20261205_190727_ghtbRr/vllm_server.log#L36) · [AB 保留回执](../../rps-nmz16-AB-20261205_193226-0iw6D09M/post-commit/retained-workers.json)
- **Plugin `adapter_extension/src/hcu_vllm_das/models/dsv41_dspark.py:101`**。在 `HcuDSparkDeepseekV41ForCausalLM._is_unused_draft_weight` 前加同签名 `combine_hidden_states(self, aux_hidden_states)` override。命中时 `self.model.main_norm(F.linear(aux_hidden_states, packed_weight))`。其余输入直接 `super().combine_hidden_states(aux_hidden_states)`。注册链是 `_seams.py:186` → `HcuDSparkDeepseekV41ForCausalLM` → Adapter 的 `HcuDSV41DraftWeightAliasModel` → `vllm.models.deepseek_v41.amd.dspark.DSparkDeepseekV4ForCausalLM`。Core 归档调用行是 `dspark.py:333` 委托 `DSparkDeepseekV4Model.combine_hidden_states`（`:145–150`）。同一条调用链从 `sample_tokens` 进入 DFlash speculator 的 `propose()` / `_store_hidden_states()`，拼接辅助层再投影，写入 draft hidden 后用来生成 draft context KV。两个本地 Core 镜像的 `dspark.py` blob 同为 `62b663ff86b3f1bc673afb7bbb8bcc30aeb16e90`，与 Prof 的调用行吻合。 [Plugin 补丁点](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/models/dsv41_dspark.py#L101) · [Plugin 注册](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/_seams.py#L186) · [Adapter 原生基类](../../../../../adapter-das/hcu_adapter/features/dsv41/dsv41_draft_weight_alias.py#L31) · [Core 投影](../../../../../../../../vllm/vllm/models/deepseek_v41/amd/dspark.py#L145) · [DFlash 消费点](../../../../../../../../vllm/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L397)

## 归档形状和耗时

固定客户端每组 c16、64 请求、输出 1 token。4K 输入 4,096、缓存命中 0，seed 43。64K 输入 65,536、缓存命中 58,880，seed 42，单请求新后缀 6,656。nmz16 固定热态 RPS 为 `5.990869076801788`、`3.728434998639055`。启动 Prof 是单独的 64K 诊断窗口，完成 15、取消 16、跳过 33，八份 trace 到齐。 [固定客户端](../../recovery-nmz16-20261205_190332-8n4HOiUE/warm-FWHCotwB/A/client.sh) · [热态基线](../../recovery-nmz16-20261205_190332-8n4HOiUE/warm-baseline.json) · [Prof 请求归档](../../../../ifb/p/test_prof_p/20261205_190727_ghtbRr/prof/bench_result.json) · [八卡 trace](../../rps-nmz16-slow-prof-20261205_203116-R1nSGYsM/startup-traces)

逐 rank 用同线程嵌套把 `amd/dspark.py(145): combine_hidden_states` 下的 `ReplicatedLinear` 和 `aten::linear` 对到 HIP launch，再用 `correlation` 对到 device GEMM。调用在前一个 `execute_context` 标注结束后的 `sample_tokens` 中。每 rank 为 `[6656, 32768, 32768, 32768, 32768]`，全为 `generation_0(0)`。trace 未录 tensor shapes，行数由 scheduler 标注、`_store_hidden_states` 的切片和 device grid 共同支持。`Cijk_Alik_Bljk_BBH_MT256x256x16` 在小形状 grid 为 `[15360,26,1]`、WGM1，大形状为 `[15360,128,1]`、WGM4。rank 0 第一轮 32K 可用 correlation `141827` 复查。下表只计关联到该投影的 GPU GEMM。

| rank | M=6,656 一次 ms | M=32,768 四次合计 ms |
| ---: | ---: | ---: |
| 0 | 4.773 | 87.431 |
| 1 | 4.777 | 86.866 |
| 2 | 4.786 | 88.104 |
| 3 | 4.772 | 87.353 |
| 4 | 4.776 | 88.014 |
| 5 | 4.782 | 87.266 |
| 6 | 4.779 | 87.145 |
| 7 | 4.767 | 87.325 |

32K 一共 32 次，单次中位 21.847 ms，范围 21.578–22.160 ms。八卡合计 699.505 rank-ms。6,656 行一共 8 次，单次中位 4.776 ms，范围 4.767–4.786 ms。八卡投影在同一调度步上并行。按 nmz30 的差额估算，单个 32K 步可省约 6.23 ms，约占归档相邻 32K 调度步起点间隔 1.05 s 的 0.6%。同实例 RPS 待验。 [启动 trace](../../rps-nmz16-slow-prof-20261205_203116-R1nSGYsM/startup-traces)

nmz30 的单卡微基准为 gfx938 BW1100、Torch 2.13.0、HIP 7.2.26365。它用同名模型目录的真实权重、种子 42 的随机 BF16 激活、每布局每形状 5 次预热和 20 次交替 HIP event 计时。两份权重元素相等，预打包开销在计时区外。分析采样中两布局使用不同 `Alik` / `Ailk` 方案。nmz16 启动卡型是 BW1101，且使用服务脚本配置的 ROCBLAS Tensile 库。 [微基准代码](../../dspark-main-proj-nmz30-20261205/bench.py#L51) · [原始耗时与 kernel](../../dspark-main-proj-nmz30-20261205/results.jsonl) · [服务的 BLAS 库](../../../../ifb/p/test_prof_p/20261205_190727_ghtbRr/serve_p.sh#L47)

| M | 原布局中位 ms（min–max） | 第二布局中位 ms（min–max） | 延迟变化 | BF16 输出差异 |
| ---: | ---: | ---: | ---: | --- |
| 6,656 | 4.999（4.838–5.115） | 5.738（5.729–5.775） | +14.79% | 10,882 / 34,078,720 元素，max abs 0.125，relative L2 5.449e-5 |
| 32,768 | 21.863（21.733–22.275） | 15.629（15.611–15.855） | −28.51% | 52,639 / 167,772,160 元素，max abs 0.125，relative L2 5.377e-5 |

## 权重 ABI、内存和撤销

- checkpoint 为 `model-00044-of-00048.safetensors` 中的 BF16 `mtp.0.main_proj.weight`，Core 映射成 `model.main_proj.weight`。`ReplicatedLinear` 无 bias、`return_bias=False`。期望目标层为 `UnquantizedLinearMethod`，输入由三份 H=5,120 的目标辅助态按现有顺序拼成连续 BF16 `[M,15360]`，输出 BF16 `[M,5120]` 后跑同一个 `main_norm`。原权重逻辑形状 `[5120,15360]`，归档 checkpoint 微基准原 stride `(15360,1)`，第二布局 `weight.detach().t().contiguous().t()` 为 `(1,5120)`；offset 0。ROCm 默认权重 padding 在本地 Core 只针对 gfx11。nmz16 的实际已加载 Parameter 类别、dtype、shape、stride、offset、设备、identity 与 GEMM provider 仍须逐 rank 做入场核验。CT W4A8 的模型级量化名并不能代替 `main_proj` 的逐层准入。其他量化、bias、非连续或不匹配的输入以及 capture 路径使用原方法。 [Core 构造](../../../../../../../../vllm/vllm/models/deepseek_v41/amd/dspark.py#L92) · [权重映射](../../../../../../../../vllm/vllm/models/deepseek_v41/amd/dspark.py#L524) · [CT 选择器](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/ct_w4a8.py#L90) · [ROCm padding](../../../../../../../../vllm/vllm/model_executor/layers/utils.py#L313)
- 一份第二权重为 `5120 × 15360 × 2 = 157,286,400 B = 150 MiB` 每 worker，八卡总计 `1,258,291,200 B = 1,200 MiB`。首次 pack 至少读写合计 300 MiB/卡，之后复用。两布局的 32K 输入为 960 MiB、输出为 320 MiB，数学工作量均为 5.154 TFLOP/次。单布局运行仅让一个 GEMM 输出进入原 `main_norm`；同时算两布局并保留完整输出会多出 320 MiB/卡。主方案外还需实测 target BLAS 工作区、allocator 分配峰值和暖态余量。旧日志记录过 256 MiB 分配重试，启动 KV 预算无法证明当前有余量。 [nmz16 分配日志](../../../../ifb/p/test_prof_p/20261205_190727_ghtbRr/vllm_server.log#L638)
- RSI 可用 add-only Python override。把权重写进既有实例属性或捕获在 staged 计划持有的可变默认值里，会使常规代码撤销无法证明释放。冻结版把权重与这些对象隔开。工作负载发压前完成定向预热和峰值测量。eager 服务可以沿用已有 ABI、拓扑、KV 配置和进程。 [RSI 新增成员与回滚](../../../../../../../../data/frameworks/rsibox/core/livelab/kernel/swap.py#L1640)

## 早期 RSI 复演回执

使用实际启动 Plugin 模块全文加载 HCU 类，替换 Torch、Adapter 及 Core 基类依赖为本地 mock。用工作区 RSI 的 `swap.stage`、`swap.apply`、`Journal.undo_to` 操作已经存在的实例。stage 使用 `auto`，新增方法没有旧 target 行。mock 验证 `M=6656` 走继承方法且优化计数为零，`M=32768` 两次复用同一 payload，第二个 owner 回到原方法。撤销还原 class 字典和原方法对象。即使保留整个 staged 对象，payload 弱引用仍失效。输出的 SHA-256 对应启动 Plugin 模块原文。真实 ROCm 计算、八卡部署与 HumanEval 尚未执行。

```json
{
  "scope": "local mock using exact startup Plugin source",
  "source_sha256": "4a475bb39e12a64550b792d3a95b399e5e90370606b3cf25ae400d74eeabbb29",
  "stage_targets": [],
  "stage_findings": [],
  "apply": {"ok": true, "changes": 7, "findings": []},
  "override_hits": 4,
  "packed_branch_hits": 2,
  "undo": {"ok": true, "undone": 7, "findings": []},
  "restored_inherited_method": true,
  "released_payload_while_stage_retained": true
}
```

## 最低对拍与准入

1. 同一目标 ROCm/Torch/BLAS，用实际存量 Parameter 和代表性真实辅助态（带真实辅助态顺序和请求边界）确认打包逐元素/逐字节等值、offset/stride 和 dtype 正确。确认八卡的 weight 类型、可读版本计数、原权重对象与地址、当前 provider、stream、driver free、allocator 峰值和加热后用时。覆盖 32,768、6,656、实际 4K 调度形状及短 decode/mixed，并用不匹配权重和输入覆盖回退。回退调用原方法且输出逐位一致。
2. 对 32,768 行比较投影前后及 `main_norm` 后的 BF16 结果。报告 finite、max abs、max ULP、relative L2 和与 FP32 参考的偏差，明确允许的误差后再准入。nmz30 随机输入的差异是已有观测。核验各请求位置/槽映射一致、有效 draft KV 的数值/编码差异、无效槽不写及下一步草稿 token/accept 路径，避免单看 GEMM 输出。
3. 发起方确认替换实例及正式 A 臂的实际保留版本后，同实例双锁串行验证。固定客户端先 A 后 B、profiler 关闭、两组都 64/64 且 RPS 都升。记录每组的真实 `M`，八卡都要命中实际第二布局的分支并保存原始 prove。通过后跑完整 HumanEval 164 题、最多 16,000 tokens、thinking off、至少 157 题正确。失败撤销并核对八卡原对象与代码指纹及 packed 引用释放。 [任务书](../../../codex-rps-goal.md) · [正式验收脚本](../../rps-tools/run.py#L197)

## nmz16 实机旁路准入

原版在替换实例的两组真实负载均命中 `M=32768`，投影点 driver free 分别为 0 MiB 和 126–356 MiB。虽然设备在静态空闲时有约 4 GiB，原版的 726 MiB driver-only 守卫使 16 个目标调用全部回退。此轮两组各 64/64，旁路事务 `txn-c767d505` 已撤销。 [原版旁路数据](../../rps-nmz16-TRA78-shadow-20261205_220237-YqxHwpP5/shadow-result.json)

`allocator-v2` 保留单次打包上限和 OOM 回退。准入量使用 driver free 与 PyTorch large pool 中 `reserved_bytes − active_bytes` 的合计。CPU RSI 复演通过，补充覆盖 driver free 为 0 时从 allocator 取块，以及空闲总量充足但碎片化导致打包 OOM 后回退。 [候选补丁](allocator-v2/TRA-78.patch) · [冻结 manifest](allocator-v2/candidate.json) · [复演脚本](allocator-v2/check_allocator.py) · [复演回执](allocator-v2/local-rsi.log)

在同一实例复验时，8 卡的 driver free 均为 0，large pool 空闲为 9,285–9,918 MiB。两组各 64/64，16 个目标调用全部打包成功，原布局和新布局的权重逐位相同。每卡每组选 256 个实际归一化输出行，总计 20,971,520 个 BF16 元素。全部有限，最大差异 2 ULP。4K 的最大绝对误差为 `4.8828125e-4`，相对 L2 为 `6.8523e-5`。64K 分别为 `1.2207031e-4` 和 `1.2627e-5`。服务始终返回原结果，两组的下游 KV 和 token 精度仍由正式 HumanEval 验收。 [allocator-v2 旁路数据](../../rps-nmz16-TRA78-cache-shadow-20261205_220631-JN0NECTY/shadow-result.json)

八卡各有 2 次数值比较 witness。原始 `prove ok=false` 的 8 条 finding 均来自运行期间未调用初始权重加载方法 `load_weights`。`txn-6dfb8c53` 已在八卡撤销，指纹恢复，RSI `at_base=true`，同一 API 健康。`allocator-v2` 可进入正式固定 A/B。旁路测量包含对拍，未计入正式吞吐。 [原始见证](../../rps-nmz16-TRA78-cache-shadow-20261205_220631-JN0NECTY/prove.json) · [撤销回执](../../rps-nmz16-TRA78-cache-shadow-20261205_220631-JN0NECTY/undo-workers.json)

## 正式结果

`allocator-v2` 单次双负载 A/B 均下跌，八卡各 20 次投影见证。真机旁路对拍留作数值证据。正式 RPS 4K −3.06%、64K −2.41%，候选已撤销。原始 `prove=false` 恰为八张卡启动期 `load_weights` 零见证，`target_path_proven=true`。 [正式结果](../../rps-nmz16-TRA78-formal-20261205_222612-GzsZ1O4b/result.json) · [原始证明](../../rps-nmz16-TRA78-formal-20261205_222612-GzsZ1O4b/prove.json) · [撤销](../../rps-nmz16-TRA78-formal-20261205_222612-GzsZ1O4b/undo-workers.json)
