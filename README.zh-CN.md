# 恋爱军师 Agent

[English](README.md)

一个注重隐私、支持本地部署的恋爱沟通辅助系统。项目采用多智能体协作、混合检索、聊天截图 OCR 和本地用户记忆，帮助用户分析沟通情境并生成可执行的表达策略。

> 本项目用于沟通分析和文字辅助，不能替代心理健康、法律或人身安全方面的专业建议。

## 核心特性

- **多智能体编排**：Vision、Analysis、Research、Strategy、Memory 五类专职 Agent
- **混合检索**：BM25、BGE-M3 向量检索、RRF 融合和 Cross-Encoder 重排
- **聊天截图识别**：解析微信等聊天截图中的时间、发送者和消息内容
- **用户记忆**：按用户保存关系档案、咨询记录和策略记录
- **本地优先推理**：通过兼容 Bonsai MLX API 的本地模型服务完成生成
- **FastAPI 后端**：提供集成接口和健康检查
- **Gradio 界面**：提供开箱即用的本地 Web UI
- **评估与消融实验**：包含检索质量、生成质量、延迟和消融实验脚本
- **Docker Compose 部署**：支持可选的 Prometheus 和 Grafana 监控

## 系统架构

```text
                    +------------------+
                    |  FastAPI / UI    |
                    +---------+--------+
                              |
                    +---------v--------+
                    |  Orchestrator    |
                    +--+---+---+---+---+
                       |   |   |   |   |
          +------------+   |   |   |   +------------+
          |                |   |   |                |
    Vision Agent    Analysis Agent  Strategy Agent  Memory Agent
          |                |   |   |                |
          +----------------+---+---+----------------+
                              |
                    +---------v--------+
                    | Research / RAG   |
                    +---------+--------+
                              |
             BM25 + BGE-M3 + RRF + Reranker
                              |
                    本地 Bonsai MLX API
```

## 技术栈

- Python 3.10+
- FastAPI、Uvicorn、Gradio
- PaddleOCR
- BGE-M3 与 `bge-reranker-v2-m3`
- Chroma 与 Faiss
- SQLite
- Docker Compose

## 环境要求

- Python 3.10 或更高版本
- 如果在本机运行 OCR、Embedding 和 Reranker 模型，建议内存不低于 16 GB
- 兼容的本地 LLM 服务。默认地址为 `http://127.0.0.1:8080`
- 模型权重需要单独下载或挂载，本仓库不会包含模型文件

## 快速开始

```bash
git clone https://github.com/richardhappy976/love-advisor-agent.git
cd love-advisor-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

请先单独启动本地 LLM 服务。仓库内包含一份 `data/parsed/` 下的合成示例，用于验证数据流程。生产环境请替换或补充你有权使用的解析后 JSON 资料。

```bash
python scripts/build_vectorstore.py
python run_ui.py
```

打开 `http://127.0.0.1:7860` 访问 Gradio 界面。

如需启动 API 服务：

```bash
HOST=127.0.0.1 python -m src.api.server
```

API 默认监听 `http://127.0.0.1:8000`，健康检查接口为 `/health/live` 和 `/health/ready`。

## 配置

复制 `.env.example` 为 `.env`，再根据本机环境修改。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | API 监听地址，Docker 容器内会覆盖为 `0.0.0.0` |
| `UI_HOST` | `127.0.0.1` | Gradio 监听地址，Docker 容器内会覆盖为 `0.0.0.0` |
| `UI_PORT` | `7860` | Gradio 端口 |
| `BONSAI_API_URL` | `http://127.0.0.1:8080` | 本地 LLM 服务地址 |
| `BONSAI_API_KEY` | 空 | 可选的 LLM 服务密钥 |
| `LLM_MODEL` | `mlx-community/Qwen3-1.7B-4bit` | LLM 服务使用的模型标识 |
| `LLM_ENABLE_THINKING` | `false` | 是否开启模型思考模式 |
| `API_TOKEN` | 空 | API Bearer Token，对外部署前必须设置 |
| `CORS_ORIGINS` | `http://localhost:7860` | 逗号分隔的跨域白名单 |
| `USERS_DIR` | `users` | 本地用户数据目录 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

`.env`、数据库、用户对话、截图、模型权重、向量索引和日志都不应提交到 Git。

## 数据与隐私

本发布版不包含用户数据库、历史对话、聊天截图、模型权重、向量索引、原始教材或本地日志。请在本机提供自己的数据，并在导入知识资料前确认授权和许可证。

网络搜索默认关闭。只有在接受将检索查询发送到 DuckDuckGo 时，才应在 `configs/optimization_config.yaml` 中开启它。

## 评估

仓库提供检索评估、生成评估、延迟基准和消融实验脚本。这些流程需要本地模型和私有评估数据。

```bash
python scripts/demo_evaluation.py
bash scripts/run_evaluation.sh
python scripts/run_ablation.py
```

默认 CI 只运行不依赖模型的单元测试和集成测试。依赖模型权重的测试会标记为 `slow`，应在具备完整模型环境时手动运行。

## 测试与质量检查

```bash
pytest tests/unit tests/integration
python -m compileall -q src
```

## Docker 部署

```bash
cp .env.example .env
# 对外暴露服务前设置 API_TOKEN
docker compose up -d
```

Gradio UI 和监控栈通过 Compose profile 启动：

```bash
docker compose --profile ui up -d
docker compose --profile monitoring up -d
```

## 目录结构

```text
src/          应用代码和 Agent
scripts/      构建、评估、基准测试和迁移工具
tests/        单元、集成和回归测试
configs/      运行时与实验配置
docs/         技术设计和性能说明
web/          Web 资源
data/         合成示例和本地数据目录
users/        本地用户数据目录，发布版为空
monitoring/   Prometheus 和 Grafana 配置
```

## 贡献

欢迎提交 Issue 和 Pull Request。请勿提交私人对话、聊天截图、数据库、模型文件、生成索引、凭据或未经授权的版权资料。

## 许可证

本项目代码采用 [Apache License 2.0](LICENSE)。第三方依赖和模型权重适用各自的许可证。
