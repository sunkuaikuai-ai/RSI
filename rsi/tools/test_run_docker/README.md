# 1202 Base 自动化回归

来源：worktrees/base/workspace/tool/test_run_docker 的 P/D 服务脚本、Router、Decode 扫描、GPQA 和 Profile 逻辑。仅保留回归所需源码；不复制旧容器配置、账户、同步计划、运行历史、二进制和大型资产。独立于 Lane IFB；只针对单宿主机、host 网络与共享绝对路径的测试容器。

| CLI | 本地脚本 | 口径 |
|---|---|---|
| rsi verify base p | bash test.sh p perf-p | 4 卡 PCP4，32K/1，单并发 |
| rsi verify base d | bash test.sh d perf-d | 4 卡 DP4，DecodeBenchConnector，DSpark 合成接受率 |
| rsi verify base pd | bash test.sh pd acc-pd | 同机 4+4 卡，Router，GPQA Diamond（可选） |

这些是旧版本回归口径，不替代 8 卡 W11、HumanEval 164 或 Lane 单项验收。默认仅预览七仓 HEAD 与配置缺项。--check 仅在临时目录做本地脚本语法、启动脚本生成检查，不连接 Docker / SSH，不验证容器内挂载或 GPU。--profile 用于单独诊断，不能用来裁定正式速度。

## 真实运行的前提

以下变量必须由操作者按已批准的环境提供。没有默认宿主机或容器。路径为绝对路径，Base、测试目录、资产和结果目录须在容器内同路径可见且有必要读写权限。先确认端口、卡、服务、容器归属和重启许可；同一容器的任务不得并发。

- RSI_CONTAINER、RSI_HOST_IP：本机专用测试容器和宿主机 IPv4。
- RSI_RUNNER、RUN_DOCKER_CONFIG：受信任的 run-docker 启动程序及独立测试配置文件（关闭通知、上传与自动同步）。不读取旧测试的 sync 配置。
- RSI_MODEL_PATH：容器内已校验的 W4A8 模型；RSI_SERVER_ASSETS：兼容的版本化资产目录（plugin-site 和 dpsk-v41-dp8ep8-lib）。原目录 server/assets/20261122 可作为外部资产候选，仅在确认版本后显式指定。镜像须提供驱动库、vllm 和相关依赖，不自动安装。
- P：RSI_P_DEVICES（逗号分隔的四个 HIP 序号）、RSI_EXPERT_MAP（与模型匹配的 PCP4 映射 JSON）。D：RSI_D_DEVICES。PD 需两组不重叠的四卡、RSI_ROUTER_SITE、RSI_ROUTER_LIB_DIR、RSI_ACC_DATA_PATH 和预装 EvalScope。
- 端口默认 P 20141、D 20142、Router 10140。复核 server/ 中的 RDMA 子网、并行及模型参数，必要时先适配目标环境。

只在获得明确授权后将 --check 替换为 --run <完整容器名>。这会执行容器内检查并调用 run-docker -re，**将重启目标容器**。提交时检查 Base 六仓的 rsi/base 分支、共享 rsi/tools/rsibox 的 detached HEAD 和全部工作树的清洁状态。启动时再核对实际 Plugin、Adapter 提交。base/workspace/verification/test_run_docker/<批次>/ 保留计划、启动脚本、结果和提交记录。
