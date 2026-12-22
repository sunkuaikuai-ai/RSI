# TRA-160 · PCP8 纯 Prefill 混入短分段时的有界快路

2026-12-13，160 gfx938。共享 NFS 的 vllm-hcu @054f65e、adapter-das @6151e15，叠加既有 TRA-137 和主线隔离补丁。只在本工单目录开发。差分 TRA-160.patch 相对现有 NFS 文件而非裸 HEAD，git apply --check 已过；校验见 ready.sha256。

## 路径

- 仍要求原先的纯 Prefill 证明、非回放、布局、KV、policy 和 provider 检查；不改变元数据，不把真实 Decode 误当作 Prefill。小于等于 256 行沿用旧路。KV 仍由原函数在旋转 Q 前写入一次。
- 在新 P 隔离容器显式启用 AX_TRA160_EXACT_ROPE=1。64 头、BF16 连续布局且已由 provider 确认时，仅原地旋转末 64 维。gfx938 当前 Core 的实部分量 lane 0/8/16/24 分开舍入，其余和虚部分量使用 cosine FMA。enable_fp_fusion=False 加显式 fma，初始化在该设备用两行抵消样本对照本机原生算子，未匹配则不发布快路，保留原 256 行分片。不能把这条数学路径推广到其它 Core 构建。
- 原先普通长预填的 rotate 不变。不改模型参数、512K 上限、32K 步预算、SPF/90s、KV 160 槽、D、采样或客户请求。仅只读挂载两个 Python 文件；不覆盖全局包、主仓和 D。

## 离线结果

- 非 GPU 容器会在导入 vLLM ROCm 时访问设备，见 cpu01.log。用 160 空载时的隔离容器补跑真实导入，原回归及新增路由合计 35 passed，见 route01.log。用 Python 3.12 / -S / PYTHONPATH=/work 隔离 site-packages，strict L0 在基线与候选均为 GREEN 0 warn，见 l0_baseline.log 和 l0_candidate.log。
- probe02.log：单卡 257、511、4096、4102、4128 行全 Q 按 int16 比较差异全 0；覆盖 0/524287 位置。每个 shape 4 次热身后 10 轮交替次序，HIP event 计时包括原分片及拷回，不包括输入重置。4102 行旧版 8.11841 ms，新版 0.15344 ms，Torch 额外峰值 16 MiB→0。首次 probe01 在可用显存检查处提前退出，无数值结果。
- ranks01.log：在旧 P 排空且释放八卡后，独立容器真实 RCCL all_gather，对原 32768 全局请求形状重建，实际每卡 4066–4102 行，补齐到 4102，short=3/4/6。8/8 Q bitwise 相同、KV 全缓存逐字节相同，复用 Q、无新 Torch 峰值，原路径 16 MiB。不是全模型精度结论。
- TRA-161 负责在线短筛、正式验收和条件精度，不用局部加速比推断整步收益或 BS64 是否通过。回退用其 switch.sh 恢复不带候选挂载的 TRA-157/launch_fair.sh，前置条件是核对容器、183 客户端锁、卡位和服务均已排空。
