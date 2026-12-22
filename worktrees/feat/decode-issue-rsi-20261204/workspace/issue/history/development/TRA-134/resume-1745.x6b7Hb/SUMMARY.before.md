# TRA-134 单卡离线验收进度

已在 nmz30 的 vllm_033_1126_laibao 容器完成 phase2-base 基线以及一版完整双轨测量。M=24 的独立层图从 A 3.1235、B 2.9947 ms 降至 2.9300、2.4587 ms，合计减少 0.7295 ms。累计 2.0–2.5 ms 目标仍有差距。后续候选的补丁、二进制与数据还在重新核验，以下记录用于区分版本。

- 已通过版本的 [A 精度](l1_final_A.log)、[B 精度](l1_final_B.log)、[基线](base.log)、[同口径图计时](opt.log)、[捕获与重放](opt_graph.log)。
- [完整 FP4/Top-512 与 staging GPU 单测](gpu_units.log)为 297 通过、4 跳过。[CPU 单测](cpu_units.log)为 27 通过，含 4 个 subtest。FlashMLA 仓库独立参考包含五档并发。
- [基线显式清 L2 复测](base_cold.log)在每次 GPU 起始事件前读写 256 MiB，设备报告 L2 为 8 MiB。
- [基线 L0](l0_final_base.log) 与 [候选 L0](l0_final_opt.log)均仅报已有 int8_hip_gemm.py 命名失败。
- [各仓补丁校验](apply_check.log)记录最近一次导出的 SHA。后续试验代码只有在结果与版本核对完毕后才进入交付补丁。
