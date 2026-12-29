"""运行时配置（环境变量优先，代码内默认值兜底）

统一入口：所有环境相关配置都从这里读，避免各模块散落 os.getenv。
启动时调用 `validate_settings()` 做 fail-fast 校验。
"""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List

_TRUE = {"1", "true", "yes", "on", "y", "t"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"环境变量 {name} 需要整数，实际为 {raw!r}") from e


def _env_list(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """应用配置快照"""

    # ---- 服务 ----
    app_name: str = "恋爱军师 API"
    app_version: str = "0.1.0"
    host: str = "127.0.0.1"
    ui_host: str = "127.0.0.1"
    ui_port: int = 7860
    port: int = 8000
    reload: bool = False
    log_level: str = "INFO"
    log_file: str = "logs/love-advisor.log"

    # ---- 鉴权 ----
    # 为空表示不启用鉴权（仅限本机开发）；对外暴露时必须设置
    api_token: str = ""
    auth_enabled: bool = False

    # ---- CORS ----
    cors_origins: List[str] = field(default_factory=lambda: ["http://localhost:7860"])

    # ---- LLM ----
    # 本地推理服务地址（默认指向 bonsai-mlx-api 兼容的 OpenAI 接口，现运行 Qwen3-1.7B）
    bonsai_api_url: str = "http://127.0.0.1:8080"
    bonsai_api_key: str = ""
    # 推理模型名：需与服务端 /v1/models 返回的 id 一致
    llm_model: str = "mlx-community/Qwen3-1.7B-4bit"
    # Qwen3 思考模式：本应用需要结构化 JSON，默认关闭；开启后思考内容不会进入正文
    llm_enable_thinking: bool = False
    llm_timeout_seconds: int = 300
    llm_max_concurrency: int = 2
    llm_max_retries: int = 2
    llm_retry_backoff: float = 1.5

    # ---- 请求 ----
    request_timeout_seconds: int = 90
    max_queue_size: int = 32

    # ---- 存储 ----
    users_dir: str = "users"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """读取环境变量生成配置（进程内只构建一次）"""
    api_token = os.getenv("API_TOKEN", "").strip()
    return Settings(
        host=os.getenv("HOST", "127.0.0.1"),
        ui_host=os.getenv("UI_HOST", "127.0.0.1"),
        ui_port=_env_int("UI_PORT", 7860),
        port=_env_int("PORT", 8000),
        reload=_env_bool("RELOAD", False),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        log_file=os.getenv("LOG_FILE", "logs/love-advisor.log"),
        api_token=api_token,
        auth_enabled=bool(api_token),
        cors_origins=_env_list("CORS_ORIGINS", ["http://localhost:7860"]),
        bonsai_api_url=os.getenv("BONSAI_API_URL", "http://127.0.0.1:8080").rstrip("/"),
        bonsai_api_key=os.getenv("BONSAI_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "mlx-community/Qwen3-1.7B-4bit").strip(),
        llm_enable_thinking=_env_bool("LLM_ENABLE_THINKING", False),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 300),
        llm_max_concurrency=max(1, _env_int("LLM_MAX_CONCURRENCY", 2)),
        llm_max_retries=max(0, _env_int("LLM_MAX_RETRIES", 2)),
        llm_retry_backoff=float(os.getenv("LLM_RETRY_BACKOFF", "1.5")),
        request_timeout_seconds=_env_int("REQUEST_TIMEOUT_SECONDS", 90),
        max_queue_size=_env_int("MAX_QUEUE_SIZE", 32),
        users_dir=os.getenv("USERS_DIR", "users"),
    )


def validate_settings() -> Settings:
    """启动期配置校验：发现问题立即失败，不要带病运行"""
    s = get_settings()
    problems = []
    if s.port <= 0 or s.port > 65535:
        problems.append(f"PORT 非法: {s.port}")
    if s.ui_port <= 0 or s.ui_port > 65535:
        problems.append(f"UI_PORT 非法: {s.ui_port}")
    if s.llm_max_concurrency < 1:
        problems.append(f"LLM_MAX_CONCURRENCY 必须 >= 1: {s.llm_max_concurrency}")
    if s.request_timeout_seconds <= 0:
        problems.append(f"REQUEST_TIMEOUT_SECONDS 必须 > 0: {s.request_timeout_seconds}")
    if not s.bonsai_api_url.startswith(("http://", "https://")):
        problems.append(f"BONSAI_API_URL 需要 http(s) 前缀: {s.bonsai_api_url}")
    if s.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        problems.append(f"LOG_LEVEL 非法: {s.log_level}")
    if problems:
        raise RuntimeError("配置校验失败:\n  - " + "\n  - ".join(problems))
    return s
