# TRA-179 · TileLang BF16 向量转换

> 本页保留早期单卡验证时的结论。最新进展见 [2026-12-21 八卡复测](RESULT-8GPU.md)。

2026-12-21，在 m09r2n17 的 gfx936 单卡、容器 vllm_033_1218_skk 上执行。[工单与版本](ISSUE.md) · [补丁](tilelang-gfx936.patch) · [数值脚本](check_tilelang.py)

安装版 g75c22f 的 HCU 代码生成器对 2、4、8 路转换都发出 packed builtin。为直接验证已发布的二进制，候选通过 HCU 公共模板头的兼容宏处理该调用，仅在编译目标定义 __gfx936__ 时将两个非饱和输入分别按 BF16 最近偶数舍入，低位存前一分量，高位存后一分量。遇到饱和请求会在编译时拒绝。gfx938 仍走原指令。补丁在临时副本应用，未修改系统包。该宏属于此版本的兼容补丁，后续上游可在代码生成器内直接按目标分派。

## 冷编译与执行

基线、候选各使用新建的缓存和编译目录，关闭 TileLang 磁盘缓存。基线三次均在 aicc 报 gfx938-insts 或 gfx92a-insts；候选两个独立内核都编译成功，65 和 4096 行共享动态行数、split=1 的内核。两份实际生成的源码也通过 gfx938 交叉编译，未在 gfx938 上执行。编译命令、生成源码和诊断分别在 [baseline](baseline/) 与 [candidate](candidate/) 中。

| 行数 | split | post 最大绝对差 | comb 最大绝对差 | layer 最大绝对差 | layer calc_diff |
|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 1.19e-7 | 8.94e-8 | 0.000977 | 1.60e-12 |
| 65 | 1 | 2.38e-7 | 1.04e-7 | 0.007813 | 1.01e-10 |
| 4096 | 1 | 1.19e-7 | 1.79e-7 | 0.015625 | 3.27e-11 |

真实 AITER pre_big_fuse_tilelang 与 Torch 参考对拍，固定 hc_mult=4、hidden=5120、Sinkhorn 20 次。所有输出均有限，calc_diff < 5e-5，post 和 comb 另过 atol=rtol=1e-5。[候选数值](candidate.log) · [基线错误](baseline.log)

[向量测试](vectors.py) 对 2、4、8 路分别执行 393216 个有限 FP32 分量，含正负零、次正规数、奇偶中点及其两侧。对照整数舍入参考逐分量核对，每组 0 个错误。[源码](vector.cpp) · [编译与位模式记录](vectors.log)

单卡编译和数值通过。八卡服务尝试 0 次，未确认服务越过 mHC、后续 WQ_B 或健康检查。复测 179-base、179-fix。回退使用原始包，直接关闭 TileLang 的 65 行普通 AITER 路径另有数值风险，见 TRA-181。
