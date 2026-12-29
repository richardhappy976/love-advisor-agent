"""鉴权与请求上下文

- Bearer Token 鉴权（API_TOKEN 为空时关闭，仅限本机开发）
- request_id 贯穿全链路（日志关联）
- 统一异常处理器（不把内部堆栈泄露给调用方）
"""

import hmac
import logging
import time
import uuid
from contextvars import ContextVar
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..utils.settings import get_settings

logger = logging.getLogger(__name__)

#: 当前请求 trace id；由中间件写入，任何日志/Agent 都可读取
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    return request_id_ctx.get()


def new_request_id() -> str:
    rid = uuid.uuid4().hex[:16]
    request_id_ctx.set(rid)
    return rid


# auto_error=False：未带 token 时由我们返回统一的 401，而不是 403
_bearer = HTTPBearer(auto_error=False, scheme_name="Bearer")


async def require_token(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> None:
    """校验 Bearer Token

    API_TOKEN 未配置时不鉴权（本机/内网开发），配置后所有业务接口强制校验。
    使用 hmac.compare_digest 防时序攻击。
    """
    settings = get_settings()
    if not settings.auth_enabled:
        return

    supplied = credentials.credentials if credentials else ""
    if not supplied:
        supplied = request.headers.get("X-API-Token", "")

    if not supplied or not hmac.compare_digest(supplied, settings.api_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少或无效的 API Token",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def attach_request_context(request: Request, call_next):
    """中间件：注入 request_id、记录耗时、统一记录访问日志"""
    rid = request.headers.get("X-Request-ID") or new_request_id()
    request_id_ctx.set(rid)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed = (time.perf_counter() - start) * 1000
        logger.exception(
            "request failed",
            extra={"request_id": rid, "path": request.url.path,
                   "method": request.method, "duration_ms": round(elapsed, 1)},
        )
        raise
    elapsed = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = rid
    logger.info(
        "request",
        extra={"request_id": rid, "path": request.url.path, "method": request.method,
               "status_code": response.status_code, "duration_ms": round(elapsed, 1)},
    )
    try:
        from ..monitoring.metrics import record_request
        record_request(request.method, request.url.path, response.status_code, elapsed)
    except Exception:
        pass
    return response


async def handle_unexpected_error(request: Request, exc: Exception):
    """兜底异常处理：对外只返回 request_id，不泄露内部细节"""
    rid = get_request_id()
    logger.exception("unhandled error", extra={"request_id": rid, "path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"detail": "服务内部错误，请稍后重试", "request_id": rid},
        headers={"X-Request-ID": rid},
    )
