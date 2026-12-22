# TRA-176b_v2 · Wave-3/4 页复制 Review 修复（离线候选）

2026-12-16。仅修改本 lane 的 Plugin、测试、验证工具和清单。未修改 Adapter、Core、旧 lane 或仓库；未做组合合入、提交、在线热更、服务操作或实卡验收。由外层控制器校验、生成补丁并归档。审查报告 07_TRA-176b_page_copy.md 共 3 项 P2，无 P1。

## 版本和部署边界

- Delivery：vllm-hcu `0f5b844bd82e8701312a5f7b42b96d094ef88a9c`，adapter-das `b066c0064952ff2cb181da8b5154ad60eb1a38f5`。只读参考 Core `c440c089fe9621c5b03e1618cf86a13e95de8bf1`；本地 rsibox `bd7ac16d481190080b712659d080427b2d3476f0`，kernel 目录相对该提交无已跟踪差异。
- 唯一生产文件：`vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py`。Delivery SHA256 `2a3196ddaf8325a57073d8ef74ff538d4e914f6e001843df7aec1ebb25fc144e`；旧版 `34b7acc7926e1cab473be32f90bf078bc25dce538a75c7196cda53c274de5554`；v2 `6f5066bd34190c070433ffad181d399527e31553432bc135c3d3e8575c707479`。
- **需重启，禁止据模拟结果直接热更。** `manifest.json` 与 `rsipod_targets.json` 以 Delivery 为基线而非旧候选；容器目标沿用原安装路径，未在线核验。变更 `_broadcast_pages` 基线 547 → 548；新增 `_copy_pages_u64_kernel` 装饰器 633、定义 634；引入 HAS_TRITON、tl、triton。没有新常驻 buffer；未测显存。回滚应恢复指定 Delivery 文件、复核完整 SHA256 并重启。关闭 LayerSplit 是关闭功能，不等于对单个 kernel 回滚。

## 逐项处置

### F-001 · P2 · 已修复可选依赖

- 核实 Delivery `v41_pcp_activation.py:117`、`dsa_cache_layout.py:19` 在 `builder_for_config` 分支前就导入本模块；插件依赖未直接要求 Triton。v2 在第 30 行复用指定 Core 的 `vllm.triton_utils`；第 569 行先检查 `HAS_TRITON`。Core 关闭 Triton 时使用其占位装饰器，不会索引或启动占位函数。未改原开关、eager/capture 校验、PCP 顺序或内核主体；不捕获 launch 错误重试 collective。
- 离线隔离执行指定 Core 的 importing、tensor_descriptor 和包入口源码，以及 Delivery 配置与布局源码。模拟无包、可发现包但 backends 导入失败两种情况，均验证模块导入、默认关闭、显式关闭下 D consumer builder 选择、对齐 owner/peer 回退。Mooncake 校验和宿主依赖为桩；日志中的 Triton backend 警告是故障注入。依赖 Core 自身能正常提供 facade；没有声称能修复 Core 包自身损坏或所有驱动错误。

### F-002 · P2 · 已修复回滚基线及生命周期测试

- `test_tra176b_swap_cpu.py:62` 用未改前缀和逐字固定的旧函数重建包含末尾换行的完整 Delivery 源码，强校验 SHA256；本次还与 `git show 0f5b844…:adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py` 逐字比较。生命周期不访问 HEAD、索引或工作树差异，不复制缺依赖的稀疏包；仅临时加载隔离模块。通过祖先目录或 `RSIBOX_LIVELAB` 找真实 rsibox，不因相邻目录缺失而跳过。
- `test_tra176b_swap_cpu.py:85` 验证实际 changed_targets、analyze、stage_and_apply、witness_uneven、undo_to。禁用子进程访问 Git 后仍通过；8 个模拟 rank 各跑 owner 0/4 两层，广播、JIT、launch 三键逐 rank 均为 2，无不均。撤销 11 项，核对原函数及 code 对象身份、计数清理和 4 个新增符号消失。真实 rsibox 仅操作隔离副本，JIT 协议与张量为模拟；没有触碰运行中的 worker。
- 这消除了“干净 HEAD 已含候选”与“无 Git 对象”的分支差异。未创建提交或实际组合 checkout；合入后测试要求本文件未被其他候选改写，否则固定哈希会拒绝漂移。完整依赖下使用实际 Triton JIT 和 CPU 模拟 launch 的 pytest 仍待运行。

### F-003 · P2 · 类型差异已修复；未证实原 P04 触发

- Delivery `dsa_prefill_runner.py:61` 的上传和 v2 第 523、539 行动态 bitmap 都用 int64。不能据此断言所有目标 Torch 构建都会拒绝 int32，也没有证据表明 P04 请求已触发。
- v2 第 592–593 行仅当本分片回退且 IDs 为 int32 时转 int64，owner 和 peer 一致；int64、对齐 int32 快路径无转换，其他非法类型不静默截断。GPU reference 在非空 int32 时单独转 long，不修改待测输入。保持原 stride、地址对齐、64 位寻址和分片策略，无额外 host 同步。
- CPU 字节模型同时对照生产调度、GPU 脚本 reference 与独立期望内存，检查两种 dtype 的逐分片路由、转换次数、页内容、未选页、null、padding、wire 边界。覆盖 19008/2304/37440/4608 B、114048/63360 B stride、整页、4608 B 分片、4612=4608+4 混合尾片、宽度或步距不满足 8B 对齐、非连续 IDs、空集合、CPU 和不可用回退。另测 owner/peer 启动失败不重试、共享请求去重、非法 ID 拒绝、失败不发布 ready、同槽覆盖使 prepared KV 失效。生命周期就绪测试使用真实 Delivery PrefillPages，复制函数为桩。
- `test_tra176b_scatter_pages_cpu.py` 补齐真实 Torch CPU 两种索引、对齐和各守卫、混合分片、int16 双侧真实算子拒绝及 gfx938 两种 IDs × 两种标量宽度编译用例。CPU 模型不执行 Triton 指令，不能代替这些用例。

## 本轮验证与待验

原始命令和输出见 `tests.log`。Python 3.12.13 内存编译 5 文件、`verify_cpu_offline.py`、固定基线和两份清单一致性校验通过。主机无 pytest、torch、triton，pytest 命令退出 1（No module named pytest，未收集用例），未下载依赖。没有沿用旧版通过数。稀疏验证按日志传入 Delivery vllm-hcu 和 Core 仓路径；完整 pytest 需要可导入的配套 Plugin、Core、Torch 及 rsibox，编译验证另需目标 Triton。

- 后续在隔离环境运行完整 pytest、LayerSplit 相关回归及真实 JIT 编译。按 `verify_gpu_parity.py` 在 gfx938 做逐字节、快慢核命中、混合分片、显存及计时；大池起点 2.125 GiB 和高行号 40000 × 63360 = 2534400000 B 分开验证。脚本仍是同设备队列，不是多 rank 证明。gfx936 没有架构专用回退，使用前另验编译和 parity。
- P04 不改配置：160 P PCP8 64 CU，183 D 异构 64/72 CU，512K 上下文、32K 步、P 0.90、128 MiB logits、90 s 等待保护。待实卡验证动态 bitmap、PCP8 真实广播、主/辅助流依赖、接收槽连续复用、异步 Mooncake/RDMA 并发下 owner/peer/D 一致性和完整服务重启/回滚。未作正式精度、性能或 BS64 验收。
