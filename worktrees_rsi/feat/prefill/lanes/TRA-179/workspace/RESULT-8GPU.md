# TRA-179 · TileLang gfx936 八卡编译与执行对照

2026-12-21 在 m09r2n17、容器 vllm_033_1218_skk 上执行。PCP8、EP8、R64、TP1、DP1、eager、DSpark 5，主模型 deep_gemm，批次 32768、上下文 1048576、256 序列、显存利用率 0.90。AITER 的普通 mHC 路径保持 VLLM_HCU_USE_AITER_TILELANG_MHC=1、HCU_VLLM_MHC_MEGA=0。两次启动使用独立的新 JIT 缓存和编译目录。仅候选组临时覆盖 TileLang 包。

## 结论

**gfx936 冷编译及实际执行均通过，32K 服务尚未就绪。** 生成器发出的 __builtin_hcu_cvt_pk_bf16_f32 需要 gfx938-insts 或 gfx92a-insts。实装包 g75c22f 的 [兼容补丁](tilelang-gfx936.patch) 仅在 __gfx936__ 目标下，在 tilelang/src/tl_templates/hcu/common.h 逐分量转换并拼接非饱和 BF16 对。gfx938 保持原路径。移除覆盖即可回退。

| 版本和日志 | 权重加载 / 进入预跑 | pre_big_fuse_tilelang 进入 / 返回 | WQ_B 首次进入 / 返回 | 预跑完成 / KV 初始化 | 就绪 |
|---|---|---|---|---|---|
| [实装](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/179-base-20261221_114558-dIpxpx/console.log) | 8 / 8 | 8 / 0 | 0 / 0 | 0 / 0 | 0/1 |
| [修复](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/runs/179-fix-20261221_095015-qVuFwo/console.log) | 8 / 8 | 8 / 8 | 8 / 4 | 0 / 0 | 0/1 |

表中流程计数为 rank 数，末列为就绪次数 / 独立冷启次数。实装轮 8 个 rank 都有 gfx936 编译器诊断。修复轮 8 个 rank 均从真实算子返回，之后 rank 1、3、4、7 记录到 BF16 输出 [1,32768,32768]，其余 4 个 rank 未记录到 WQ_B 返回。日志可见申请 2.00 GiB OOM，整组在预跑阶段退出。两轮权重加载后驱动空闲都在 10.34–10.47 GiB，修复轮首次 GEMM 前仅 1.42–1.54 GiB。见 [逐 rank 记录](/public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219/ranks.tsv) 和 [TRA-180 调查](../../TRA-180/workspace/RESULT-8GPU.md)。

## 其他证据及限制

[单卡对拍与编译产物](RESULT.md) 使用空缓存保留了生成源码、命令和诊断。2、4、8 路每组各 393216 个有限 FP32 分量，BF16 位模式均与参考一致。64、65、4096 行各输出均有限，calc_diff < 5e-5。gfx938 已交叉编译，未实机执行。关闭 TileLang 的旧 AITER 实现在 65 行 comb 已见偏差，不能据此推荐关闭开关。

配合 TRA-181 的缩短配置，三种 Mega mHC 模式的 P 端均已返回 HTTP 200。该测试更改了批次和上下文，独立于上表。尚未验证真实 P/D 请求和 IFB 指标。

## 复测

```bash
cd /public/home/sunkk/pkg/dcu/deepseelv4.1-flash/test/issues/bw1000-prefill-20261219
bash series.sh 179-base 179-fix
```
