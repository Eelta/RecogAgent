# RecogAgent

![Status](https://img.shields.io/badge/status-WIP-orange)
![License](https://img.shields.io/badge/license-MIT-blue)

RecogAgent 是一个面向工业视觉异常检测的**工具增强多模态智能体**研究原型，目前处于开发中（WIP）。模型在有限工具预算内主动检索产品先验知识、裁剪放大可疑区域，并输出结构化的异常判定与定位结果。项目围绕 Qwen3-VL-8B-Instruct 提供教师轨迹采集、筛选、SFT 热启动和两阶段 Agent-RL 训练流程。

## 核心特性

- **按需调用工具**：模型可自行决定是否查询先验知识、裁剪局部或请求 TIPS 候选区域，而非固定串行流水线。
- **结构化检查结果**：最终响应包含 `is_anomaly`、`confidence`、`defect_type` 和 `regions`；异常需给出缺陷类别与至少一个区域，正常则类别为空、区域为空。区域框采用原图归一化的 0–1000 坐标 `[xmin, ymin, xmax, ymax]`。
- **两阶段 Agent-RL**：Stage-1 侧重检测质量（分类、置信度校准、定位与缺陷类型），并设置准确率底线与退化保护；Stage-2 在准确率约束下降低工具调用成本，同时以固定参照 LoRA 的 KL 约束保留已有能力。
- **完整训练链路**：支持教师模型轨迹采集、第二视觉模型筛选、LoRA SFT 热启动以及 GRPO 风格的智能体强化学习。

## 工具与智能体

| 工具 | 作用 |
| --- | --- |
| `tprior` | 按产品名称与问题通过工具服务检索先验知识，并由 Qwen3-VL-2B 压缩为简明检查要点。结果仅作参考，不替代图像证据。 |
| `tcrop_a` | 按归一化框从原始图像裁剪一个或多个区域，返回保持原始分辨率的局部图，用于细看或复核。 |
| `tcrop_ex` | 调用 TIPS 返回候选可疑区域及放大图。候选框仅供参考，默认每张图最多调用一次。 |

智能体基于 LangChain/LangGraph 构建，使用 `InspectionAnswer` 作为结构化输出。总工具调用次数、`tcrop_ex` 调用上限、近期裁剪图窗口及解码参数由 [Utils/config.example.json](Utils/config.example.json) 的 `agent` 段配置；工具预算中间件会在预算耗尽时推动模型结束检查。

## 训练流程

1. **SFT 热启动**：`Train/SFT_data.py` 采集教师模型的多模态检查轨迹，`Train/SFT_filter.py` 使用第二视觉模型筛选，`Train/SFT_agent.py` 基于 Unsloth 对 Qwen3-VL-8B-Instruct 进行 4-bit LoRA 微调，产出供 RL 使用的适配器。
2. **Stage-1 质量优化**：通过 ART 结合 LangChain/LangGraph rollout 与 LoRA 训练，以分类、置信度、定位和缺陷类型构成综合奖励；准确率和奖励的稳定性监控用于保护已选出的较优 checkpoint。
3. **Stage-2 工具成本优化**：使用固定参照 LoRA、错误惩罚与 KL 约束继续训练，通过全量验证在准确率达标的前提下选择工具调用更少的模型。

RL 由 ART `LocalBackend` 管理 vLLM 生命周期并热加载 LoRA，训练配置集中在 [Train/train.json](Train/train.json)，奖励与验证参数均以其实际字段为准。`run.command` 支持 `preflight`、`rollout`、`train`；`train.stage="auto"` 会自动续跑未完成阶段并衔接 Stage-1 与 Stage-2。

## 目录结构

```text
Train/          轨迹采集/筛选、SFT、两阶段 Agent-RL、评估与回归测试
Tools/          Tprior、Tcrop 工具实现，统一工具服务 Service.py，Test_agent.py 与 NMS.py
Tools/Tcrop/TipsV2-ZALD/   TIPS 零样本定位模型代码、训练配置与依赖
Utils/          可复用智能体、评估指标、配置加载器与配置模板
VLLM/           vLLM Dockerfile，以及 Qwen 基础模型 / LoRA 适配器的 compose 配置
DataProcess/    标注 JSON 生成与数据集划分辅助脚本
```

## 环境与数据准备

完整流程面向 Linux / WSL2 环境，训练与评估需要 NVIDIA GPU、CUDA 及相应驱动。使用前需自行准备：

- Python 3.12、`uv`、Neo4j，以及 Docker + NVIDIA Container Runtime（仅使用 vLLM compose 时需要）。
- 所需模型权重：Qwen3-VL-8B-Instruct 及对应 FP8 版本、Qwen3-VL-2B-Instruct、BGE-M3、TIPSv2 权重；路径按配置与 compose 挂载调整。
- 工业异常检测图像、标注和产品规格知识。`DataProcess/1.Get_Json.py` 从标注掩码生成图像与缺陷记录，默认从项目根目录 `datasets/` 读取，可通过环境变量 `RECOG_DATA_ROOT` 重定向；`DataProcess/2.Get_Json_Split.py` 生成数据划分；`Tools/Tcrop/TipsV2-ZALD` 默认使用 `datasets/Real-IAD-Variety`。Tprior 需要预先构建并导入 Neo4j 图谱，相关脚本位于 `Tools/Tprior/`。

仓库**仅包含关键源码与配置模板**。数据集、标注清单、模型权重、TIPS checkpoint、知识图谱、向量索引、训练产物、日志和任何密钥均不随仓库提供。

## 快速开始

以下命令均假设在项目根目录执行。

### 1. 生成本地配置

```bash
cp Utils/config.example.json Utils/config.json
```

然后编辑 `Utils/config.json`：`tools.NEO4J_USERNAME` 和 `tools.NEO4J_PASSWORD` 默认为空，必须填写；并按实际环境核对 Neo4j、Tprior、TIPS、Qwen3-VL-2B 的服务地址、端口、模型路径与超时。不要提交该本地文件或任何凭据。

### 2. 安装 SFT / RL 训练环境

`Train/setup_agent_rl_env.sh` 通过 `uv` 创建或复用统一虚拟环境，安装 [Train/requirements-agent-rl.txt](Train/requirements-agent-rl.txt) 并执行 preflight。默认环境为 `~/.venv-agent-rl`，可通过 `RL_ENV` 覆盖；`UV_BIN` 可指定 `uv` 可执行文件，未指定时使用 `PATH` 中的 `uv`。

```bash
bash Train/setup_agent_rl_env.sh
source "$HOME/.venv-agent-rl/bin/activate"
```

### 3. 启动工具服务

先在 Neo4j 中导入先验知识，再在已安装工具服务依赖的环境中启动统一服务：

```bash
python Tools/Service.py
```

该服务提供 Tprior 检索、TIPS 分析以及 Qwen3-VL-2B 等依赖的健康检查，具体环境变量与依赖以其脚本及 [Tools/Tcrop/TipsV2-ZALD/requirements.txt](Tools/Tcrop/TipsV2-ZALD/requirements.txt) 为准。注意：`train.json` 中的训练数据清单、`sft_config.json` 中的模型/数据路径及其他训练参数应按本机目录布局核对。

### 4. SFT 数据与训练

```bash
python Train/SFT_data.py --config Train/sft_config.json
python Train/SFT_filter.py --help
python Train/SFT_agent.py --config Train/sft_config.json
```

`SFT_data.py` 和 `SFT_filter.py` 需要可用的 OpenAI 兼容教师/裁判模型端点与凭据，以及 Tprior/TIPS 工具服务；相关模型、路径、并发与采样参数在 `Train/sft_config.json` 及筛选脚本参数中配置。`SFT_agent.py` 输出训练好的 LoRA 适配器，并将推荐权重整理至 `Train/sft_output/best_adapter/` 供后续 RL 使用。更多参数可使用 `--help` 查看。

### 5. 两阶段 Agent-RL

编辑 `Train/train.json`（至少检查 `run.command`、`train.stage` 及路径字段），然后运行：

```bash
python Train/LangChain_Agent_RL.py
```

该入口不读取训练命令行参数，所有 RL 参数以 `Train/train.json` 为准，工具预算与采样设置取自 `Utils/config.json`。首次运行前可将 `run.command` 设为 `preflight` 检查依赖。SFT 适配器默认从 `Train/sft_output/best_adapter` 加载为起始 checkpoint；训练状态、导出的 LoRA 权重与日志写入模型/导出目录。旧版 Stage-2 产物清理可先预览：`python Train/reset_stage2.py --dry-run`（实际执行会删除产物）。

### 6. 本地评估

使用 vLLM 单独部署 SFT LoRA 适配器后，可运行：

```bash
read -rs -p "vLLM API key: " VLLM_API_KEY; echo
export VLLM_API_KEY
docker compose -f VLLM/qwen-lora/docker-compose.yml up -d

python Train/evaluate_adapter.py loss --adapter Train/sft_output/best_adapter
python Train/evaluate_adapter.py agent --workers 50
```

`VLLM/qwen-lora/docker-compose.yml` 部署服务名为 `Qwen3-VL-8B-Instruct-SFT` 的 LoRA 服务，`VLLM/qwen/docker-compose.yml` 部署基础 FP8 模型。使用前请按本机布局调整 compose 中的模型挂载路径；`evaluate_adapter.py agent` 的连接地址、密钥与模型名可通过环境变量或 `--base-url`、`--api-key`、`--model` 指定。`Tools/Test_agent.py` 提供独立的智能体评测入口。RL 训练阶段由 ART 管理推理服务，不依赖这些 Docker 服务。

在已安装依赖的训练环境中，复制配置模板后即可运行回归测试，无需下载模型或填写真实凭据：

```bash
python -m unittest Train.test_agent_rl
```

## 限制与说明

- **WIP**：这是研究原型，不是生产级系统。接口、配置字段、奖励定义与训练状态格式可能变更，跨版本续训不保证兼容；运行前请核对源码、配置与预检结果。
- **非开箱即用**：仓库不包含任何数据、权重、评测结果或性能承诺；缺少上述资产、外部教师/裁判 API 或工具服务时，只能阅读源码或运行有限的本地测试。
- **资源依赖**：SFT、RL 与智能体评估依赖 GPU 推理和服务可用性；具体显存与时延取决于模型精度、批量及部署方式。Tool 调用失败、超时与无效输出均可能影响训练或评测结果。
- **合规使用**：引入数据集、基础模型及第三方权重时，请自行遵守其许可与使用条款，不要将私有数据、凭据或未脱敏日志提交到公开仓库。

TIPS 定位模块集成自 [Eelta/TipsV2-ZALD](https://github.com/Eelta/TipsV2-ZALD)（MIT）。使用 `tcrop_ex` 前，请另行准备 `best.pth` 和 `best_zero_shot_config.json`，并核对 `TIPS_CHECKPOINT_PATH`、`TIPS_CONFIG_PATH`。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
