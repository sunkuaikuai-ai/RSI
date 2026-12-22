# TRA-174_v4 离线候选 · 2026-12-16

合并 TRA-174_v2 的 Adapter Scheme-A 与 TRA-174_v3 的 Plugin 缓存前缀调度。完成 F-001 至 F-005 的本项修复与 CPU 离线验证。部署标记为 **需重启 worker**。正式精度、性能、显存、图回放及 RDMA 验收均待执行。

## 版本与边界

以 Delivery 的指定提交为基线，用 `git show` 核对原文件。稀疏源码相对基线的两个生产目标如下，完整 SHA256 和行号见 `manifest.json` 与 `rsipod_targets.json`。

| 仓库及基线 | 仓内文件 | SHA256 前缀，基线 → v4 |
|---|---|---|
| adapter-das @ b066c0064952ff2cb181da8b5154ad60eb1a38f5 | hcu_adapter/kernels/dsv41_grouped_int8_triton.py | 5b4e1e6cda7c21ad → 6ce25d51550249a5 |
| vllm-hcu @ 0f5b844bd82e8701312a5f7b42b96d094ef88a9c | adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py | 3a5ead8391dfa10a → 53677ed68da74d30 |

Core 只读依据为 `c440c089fe9621c5b03e1618cf86a13e95de8bf1`。Adapter 相对 Delivery 增加模块导入、带缓存的解析器和 JIT 核，Plugin 在模块导入时保存原始方法引用。两仓一起加载，两个清单均标记 `requires_process_restart=true`。清单中 `targets` 记录原定义行，`added` 记录新增定义行，`target_details` 记录新旧行及装饰器位置。容器内实际安装与绑定待核对。此次只生成离线候选。

## 逐项处置

### F-001 · P1 · WO-B 消费方法覆盖

Core 的 `compressed_tensors.py:1143–1146` 经实例调用 `scheme.apply_weights`，`rocm.py:957–962` 在普通路径调用 `self.wo_b(zf)`。旧版比较相同类上的方法，实例重绑时确实可误入融合。实际 P04 是否发生过重绑仍未知。

Plugin 第 23–70 行保存 CT、scheme、kernel 原始方法，核对实际绑定的接收者和函数身份。HCU 方法依据 Delivery Adapter 的 `dsv41_int8_linear.py:232` 原始 apply 引用校验。自定义方法、错绑实例、hooks 或非空输入零点等情况回到原消费链。第 97 行起保留显式 packaged provider 优先级。融合未命中时，完整 prompt 且有缓存前缀先试 cached provider，再回到 grouped，最终由原 WO-B 消费。类方法身份保护从 Plugin 模块加载时起生效。

`test_offline.py` 执行实际 Plugin 与 Adapter Python 路由。M=2048/4096、冷和缓存前缀四组分别验证 +17 的实例包装生效、vendor 调用为零、恢复后八组 GEMM 调度命中。另覆盖类替换、错误接收者、CT/HCU apply、kernel、forward、全局和模块 hook 标志、缺失接口、首/中/末组返回 None、缓存量化器缺失、绑定拒绝与 packaged 命中。Adapter 测试确认 vendor ABI 异常仍上抛。真实 torch hook 和 CT 消费链回归已补在 `tests/vllm033/test_tra174_cached_prefix_routing.py`，待依赖环境执行。

### F-002 · P2 · 测试分类冲突

`adapter-das/tests/manifests/cpu_contracts.json` 对 Delivery 的唯一增量是 CPU 列表第 172 行的 `tests/test_tra174_grouped_int8_prefill_cpu.py`。按基线原顺序加这一条后与候选 JSON 完全相等。首轮自检曾假设基线全局有序，核对后改为验证原插入点和其余清单完整性。单项分类和严格 L0 通过。多候选相同插入点的文本补丁仍有冲突风险。控制器负责按路径并集保留 TRA-169/173/174 的 CPU 项和 TRA-173 的 GPU 分类，并执行组合验证。

### F-003 · P2 · WO-B 量化参考和验收

Core `scaled_mm/triton.py:132–136` 先调用 `ops.scaled_int8_quant` 再执行 `int8_scaled_mm_func`。`scaled_quant.cu:167` 使用 absmax / 127，零行 scale 为零。旧脚本把 WO-A 输入量化的 1e-10 下限用于 WO-B，且全局余弦可掩盖局部偏差。

`verify_gpu_parity.py:132–240` 使用 Triton consumer 实际绑定的动态对称量化，仅 WO-A 输入对照使用 LightOp。M=2047 检查融合拒绝及两条 fallback 对照，2048/2049/4096/8192 分别对照冷 grouped 与缓存 try，缺失应测参考直接报错。逐 token 比较 INT8 codes、FP32 scales 和最终 BF16 WO-B 输出的字节，校验形状、类型和有限值。任一差异判失败。增加零行、极小非零、半整数舍入、INT8 权重两端和 `--checkpoint-scales` 入口。脚本默认使用合成权重及 scale，该选项读取同层 `wo_a`、`wo_b` 两个 FP32 通道向量，分别长 8192、5120。计时中的层数折算为估算值。

CPU 使用替身验证参考调用参数、冷缓存选择、缺失参考、非对称返回和三个比较项各自出现单 token 差异时的失败门禁。真实 GPU 的字节比较、hipBLASLt epilogue 舍入和 checkpoint 数值仍待验。

### F-004 · P2 · 显存强引用

原预热变量和末轮结果元组会跨采样保留 Tensor。`verify_gpu_parity.py:260–339` 将投影、parity、审计和计时置于各自作用域，外层只保存 Python 统计。测量函数直接丢弃预热和三次重复调用的返回值，采样前回收并同步。逐形状和全矩阵均要求 PyTorch allocated 净增量为零。另测一对合计 67,141,632 字节的对照输出，核验峰值和释放。分别记录峰值 allocated、reserved 和设备可用字节。后两项不能单独归因于 vendor 分配。

CPU 弱引用对照两次测得模拟基线和结束存活量均为零，刻意保留输出时检出 6144 模拟字节增长。实卡峰值、常驻及供应商库资源仍待测。

### F-005 · P2 · Prefill 阈值和 Decode

Adapter 第 357–406 行以原始配置值为键缓存解析结果，最多 16 项。`HCU_DSV41_WOA_PREFILL_MIN_ROWS` 未设置或空串取 2048。去除两端空白后接受最多十位 ASCII 十进制整数，正值上限 2147483647。`0`、`off` 和 `false` 关闭 Scheme-A，文本忽略大小写。纯空白、负数、浮点、超限和其他非法值在缓存未命中时记录告警并回退 2048。关闭 bridge 的 `HCU_DISABLE_OPS=vllm_scaled_mm` 无法代替该开关。

M=1–48 先执行原 Decode Split-K，未满足 Decode 合同的小 M 直接返回 None。即使阈值 16，Scheme-A 最早从 M=49 尝试。逐个 M 验证 bm=16/32/64、bn=128、bk=256、split_k=2 和阈值解析零次。对照 Delivery，原 Adapter 辅助函数和 Decode 发射主体 AST 一致。覆盖 0、49、127/128、256/257、2047/2048/2049、4096、8192 和 16/1024/2048/8192 配置切换。实卡 Decode 时延与 graph 行为待验。

## CPU 复核结果

最终命令、逐例结果及退出码见 `tests.log`。Python 3.12.13 使用 `-B`，主机缺少 torch、triton、pytest 和 vllm。

| 检查 | 结果 |
|---|---|
| 稀疏 Adapter unittest | 8/8 通过 |
| lane 联合路由和验证工具 unittest | 8/8 通过，其中 5 项路由、3 项验证工具 |
| 两个指定提交临时源码副本覆盖本项后 | Adapter 同一组 8/8 复跑通过，分类 172 CPU / 129 GPU，严格 L0 GREEN、0 warn |
| Plugin 生产边界 | vllm_hcu 457 文件、adapter_extension 下 hcu_vllm_das 343 文件均通过 |
| 内存编译、清单 | 6 份 Python 源码通过。两份清单的版本、路径、哈希、目标、行号、导入及重启标记校验通过 |

## 待验证

- 完整依赖环境运行 Plugin 新增回归及 Delivery 的 `test_dsv41_packaged_int8_routing.py`、`test_wo_a_routing_contract.py`，检查真实全局和模块 hook、加载顺序和量化方法绑定。控制器另验组合分类、组合补丁和 L0。
- gfx938 运行 `verify_gpu_parity.py` 的合成及真实通道 scale 对照，核查真实 checkpoint 链路、各 rank 路由、冷 capture / plan 不可用、显存和 kernel 记录。检查 gfx936 拒绝绑定及原始回退。
- 按 P04 的 PCP8、160 P 64 CU、183 D 异构 64/72 CU、512K 上下文、32K 步、P 0.90、128 MiB logits、90 s 等待保护验证。覆盖冷、缓存、续块、混合请求、LayerSplit replay、DP8 DSpark 5 步 Decode 和 RDMA，实测小 M、端到端时延、精度、OOM、取消与超时。旧 P04 组合结果无法证明本候选单项收益或归因。
