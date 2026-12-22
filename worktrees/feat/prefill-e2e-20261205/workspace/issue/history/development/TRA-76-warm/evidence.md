# TRA-76-warm 离线验证

`adapter-das 6a1648f` 的 `hcu_adapter/kernels/mla_sparse_prefill_dtk.py` 与历史 Y 的原始文件逐字节匹配，SHA-256 为 `651e0e0432082e0bd02d18e5c8996a5080a6e65d314d498c236894e8938ad03e`。候选 SHA-256 `a5a9aa1e359cc7138d44893b3ad3ac28f37ef7ad35a358a0c80cf5432d01d2cb` 与 Y、Y-target、历史 RSI plan 及安装环境 gfx938 编译回执一致。补丁通过 `git apply --check --whitespace=error-all`。`947c66a` 的两个 Plugin reader 源码与历史 Y 依赖的 reader blob 一致，本地 mock 直接加载 `947c66a` 的 Git 对象。 [冻结清单与 SHA-256](candidate.json) · [历史编译回执](../Y-target/installed-compile.json) · [冻结脚本](freeze_candidate.py)

保留私有 int32 selector 缓冲区，合并原来的 `arange`、比较和 `where`。gfx938 eager native FlashMLA、BF16 D512、64 heads、连续 `[Q, 1, K]` selectors、连续 int32 lengths 且 `K` 为 128 或 640 时进入单 kernel。原 provider 调用、lengths、sink 和 `output.copy_` 继续使用原 ABI。 [精确源码补丁](TRA-76-warm-adapter.patch) · [历史 provider ABI 调查](../Y/evidence.md)

CPU 对拍使用 Triton interpreter、归档 FlashMLA Python wrapper 和 CPU mock native provider。5 项 reader 路径覆盖 stock、prepared bounded replay、SWA-only、decline、mixed decode。16 项 direct 路径覆盖掩码边界、两个宽度、partial tile、对齐偏移、strided fallback、capture、非目标架构/设备/provider 和错误传播。mock provider 原地改写私有 selectors，并读取逻辑长度外的有效索引来暴露 NaN padding。输入和输出逐项对拍，28 次融合调用与 witness 一致。 [离线回执](offline-check.json) · [CPU 脚本](verify.py)

Worker `LocalParticipant` 完成 prepare、validate、commit、witness 和 undo。撤销后原 `try_prefill` 函数对象和代码指纹回归、候选 kernel 和 hooks 移除、`at_base` 通过，五项 reader 重新走基线路径并对拍。历史 Triton 3.7.0 的八组 gfx938 HSACO 编译回执用于交接源码归因，本轮执行范围为 CPU interpreter 和本地 mock。 [离线 RSI 回执](offline-check.json) · [历史编译回执](../Y-target/installed-compile.json)

历史首轮 4K 的降幅集中在前 16 条，并同期写入两份候选 Triton 缓存。已有缓存时复测 4K 为 `−0.78%`、64K 为 `+0.32%`，仍未通过当时的 4K 门槛。当前包明确要求在 4K 与 64K 预热验零新增编译后才进入正式 A/B。 [历史首轮](../../rps-Y-20261205_101652-ord1NjpV/result.json) · [历史热态结果](../../rps-Ywarm-20261205_101931-9ku4q9V3/result.json) · [预热交接](READY_FOR_ONLINE.md)

在本目录执行 `bash local-python.sh verify.py` 可重跑 CPU 对拍和 mock RSI 验证。该入口屏蔽 GPU 可见性，使用本机 Python 3.11 与已归档的 CPU 验证依赖。 [离线入口](local-python.sh)
