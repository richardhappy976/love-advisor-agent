# Love Advisor Agent

[简体中文](README.zh-CN.md)

A privacy-first, locally deployable relationship-advice assistant built with a multi-agent workflow, hybrid retrieval, conversation screenshot OCR, and persistent user memory.

> This project is for communication analysis and writing assistance. It does not replace professional mental-health, legal, or safety advice.

## Highlights

- **Multi-agent orchestration** with dedicated vision, analysis, research, strategy, and memory agents
- **Hybrid retrieval** using BM25, BGE-M3 embeddings, reciprocal-rank fusion, and cross-encoder reranking
- **Screenshot understanding** for extracting chat messages from WeChat-style screenshots
- **Personal memory** stored per user with a local SQLite database and user workspace
- **Local-first inference** through a compatible Bonsai MLX API service
- **FastAPI backend** and **Gradio web UI**
- **Offline evaluation and ablation tooling** for retrieval and generation quality
- **Docker Compose deployment** with optional Prometheus and Grafana monitoring

## Architecture

```text
                         +------------------+
                         |  FastAPI / UI    |
                         +---------+--------+
                                   |
                         +---------v--------+
                         |  Orchestrator    |
                         +--+---+---+---+---+
                            |   |   |   |   |
             +--------------+   |   |   |   +--------------+
             |                  |   |   |                  |
       Vision Agent      Analysis Agent  Strategy Agent  Memory Agent
             |                  |   |   |                  |
             +------------------+---+---+------------------+
                                   |
                         +---------v--------+
                         | Research / RAG   |
                         +---------+--------+
                                   |
                  BM25 + BGE-M3 + RRF + Reranker
                                   |
                         Local Bonsai MLX API
```

## Technology

- Python 3.10+
- FastAPI, Uvicorn, Gradio
- PaddleOCR
- BGE-M3 and `bge-reranker-v2-m3`
- Chroma and Faiss
- SQLite
- Docker Compose

## Requirements

- Python 3.10 or newer
- 16 GB RAM recommended when OCR, embedding, and reranker models run locally
- A compatible local LLM service. The default configuration expects `bonsai-mlx-api` at `http://127.0.0.1:8080`
- Model weights are downloaded or provided separately. They are intentionally excluded from this repository.

## Quick start

```bash
git clone https://github.com/richardhappy976/love-advisor-agent.git
cd love-advisor-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start the local LLM service separately. The repository includes one synthetic document under `data/parsed/` so the data-validation workflow can run. Replace it or add licensed documents in the parsed JSON format before building a production index.

```bash
python scripts/build_vectorstore.py
python run_ui.py
```

Open the Gradio UI at `http://127.0.0.1:7860`.

To run the API server instead:

```bash
HOST=127.0.0.1 python -m src.api.server
```

The API listens on `http://127.0.0.1:8000` by default. API health endpoints are available at `/health/live` and `/health/ready`.

## Configuration

Copy `.env.example` to `.env` and adjust the values for your environment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | API bind address. Docker overrides this to `0.0.0.0` inside the container |
| `UI_HOST` | `127.0.0.1` | Gradio bind address. Docker overrides this to `0.0.0.0` inside the container |
| `UI_PORT` | `7860` | Gradio port |
| `BONSAI_API_URL` | `http://127.0.0.1:8080` | Local LLM service URL |
| `BONSAI_API_KEY` | empty | Optional LLM service key |
| `LLM_MODEL` | `mlx-community/Qwen3-1.7B-4bit` | Model identifier expected by the LLM service |
| `LLM_ENABLE_THINKING` | `false` | Enable model thinking mode |
| `API_TOKEN` | empty | Bearer token for the API. Set it outside local development |
| `CORS_ORIGINS` | `http://localhost:7860` | Comma-separated CORS allowlist |
| `USERS_DIR` | `users` | Local user data directory |
| `LOG_LEVEL` | `INFO` | Application log level |

Keep `.env`, databases, user conversations, screenshots, model weights, and generated indexes out of version control.

## Data and privacy

The public repository contains no user database, conversation history, screenshots, model weights, vector index, raw teaching material, or local logs. Supply your own data locally and review licenses before importing any knowledge source.

Web search is disabled by default. Enable it in `configs/optimization_config.yaml` only when you accept sending search queries to DuckDuckGo.

## Evaluation

The repository includes scripts for retrieval evaluation, generation evaluation, latency benchmarks, and ablation studies. These workflows require local models and private evaluation data.

```bash
python scripts/demo_evaluation.py
bash scripts/run_evaluation.sh
python scripts/run_ablation.py
```

The default CI suite runs model-independent unit and integration tests. Model-heavy tests are marked `slow` and should be run manually in an environment with the required weights.

## Testing and quality checks

```bash
pytest tests/unit tests/integration
python -m compileall -q src
```

## Docker

```bash
cp .env.example .env
# Set API_TOKEN before exposing the service
docker compose up -d
```

Optional profiles are available for the Gradio UI and monitoring stack.

```bash
docker compose --profile ui up -d
docker compose --profile monitoring up -d
```

## Repository layout

```text
src/          Application code and agents
scripts/      Build, evaluation, benchmark, and migration utilities
tests/        Unit, integration, and regression tests
configs/      Runtime and experiment configuration
docs/         Technical design and performance notes
web/          Web assets
data/         Synthetic example and directories for local data
users/        Local-only user data mount point, empty in this release copy
monitoring/   Prometheus and Grafana configuration
```

## Contributing

Issues and pull requests are welcome. Please avoid committing private conversations, screenshots, databases, model files, generated indexes, credentials, or copyrighted source material.

## License

The project code is licensed under the [Apache License 2.0](LICENSE). Third-party dependencies and model weights are governed by their own licenses.
