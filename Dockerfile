# 恋爱军师 Docker 镜像
# 多阶段构建：builder 装依赖，runtime 只带依赖 + 代码
# 说明：模型权重（embedding / reranker / OCR）与向量库不烤进镜像，
#      通过卷挂载，保证镜像体积可控、模型可独立升级。

# ============================================
# Stage 1: 依赖构建
# ============================================
FROM python:3.10-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# 安装到独立前缀，便于整体拷进 runtime 镜像
RUN pip install --prefix=/install -r requirements.txt

# ============================================
# Stage 2: 运行镜像
# ============================================
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    # HuggingFace / Paddle 模型缓存统一放 /app/models，挂卷持久化
    HF_HOME=/app/models/hf \
    SENTENCE_TRANSFORMERS_HOME=/app/models/hf \
    PADDLE_HOME=/app/models/paddle \
    # 默认走容器内环境变量，可被 docker-compose / -e 覆盖
    HOST=0.0.0.0 \
    BONSAI_API_URL=http://host.docker.internal:8080 \
    BONSAI_API_KEY="" \
    LOG_LEVEL=INFO \
    LOG_FILE=/app/logs/love-advisor.log

WORKDIR /app

# 运行时系统库：PaddleOCR/Pillow 需要 libgl/libglib，faiss 需要 libgomp
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

# 只拷运行期必需的代码与资源（与 src/ 布局一致）
COPY src/ ./src/
COPY web/ ./web/
COPY configs/optimization_config.yaml ./configs/optimization_config.yaml
COPY run_ui.py ./
COPY start.sh ./

# 运行期可写目录（容器内创建，挂卷时被覆盖）
RUN mkdir -p /app/logs /app/users /app/models /app/data/cache

# 非 root 运行
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860 8000

# 就绪探针：真实检查 FastAPI /health/ready（含依赖可用性）
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health/ready || exit 1

# 默认启动 FastAPI（Gradio UI 可用 docker-compose 的 ui 服务单独起）
CMD ["python", "-m", "src.api.server"]
