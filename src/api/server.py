"""FastAPI 服务器

提供恋爱咨询 API
"""

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse, Response
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager
import asyncio
import json
import logging
import time

from ..agents.analysis_agent import AnalysisAgent
from ..agents.strategy_agent import StrategyAgent
from ..agents.research_agent import ResearchAgent
from ..agents.memory_agent import MemoryAgent
from ..models.agent_io import (
    AnalysisAgentInput,
    StrategyAgentInput,
    StrategyAgentOutput,
    ResearchAgentInput
)
from ..models.message import Message
from ..utils.cache import get_cache
from ..utils.model_loader import start_background_warmup
from ..utils.opt_config import get_opt_config
from ..llm.bonsai_client import LLMOverloadedError
from ..monitoring.metrics import record_request, record_queue_depth, registry
from ..utils.settings import get_settings, validate_settings
from .security import (
    attach_request_context,
    handle_unexpected_error,
    require_token,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时后台预热检索模型（不阻塞服务启动，首个请求不再承担模型冷启动）"""
    start_background_warmup(research_agent.warmup)
    yield


# 创建 FastAPI 应用
app = FastAPI(
    title="恋爱军师 API",
    description="基于 AI 的智能恋爱咨询系统",
    version="0.1.0",
    lifespan=lifespan
)

# 按配置收敛 CORS（默认只放行本地 Gradio，生产环境用 CORS_ORIGINS 覆盖）
_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 请求上下文（request_id + 访问日志），及统一异常兜底
app.middleware("http")(attach_request_context)
app.add_exception_handler(Exception, handle_unexpected_error)

# 初始化 Agents
analysis_agent = AnalysisAgent()
strategy_agent = StrategyAgent()
research_agent = ResearchAgent()
memory_agent = MemoryAgent()


# ============================================================================
# API 模型定义
# ============================================================================

class MessageInput(BaseModel):
    """消息输入"""
    sender: str
    time: str  # ISO 格式时间
    content: str
    message_type: str = "text"
    reply_delay_seconds: Optional[int] = None


class ConsultationRequest(BaseModel):
    """咨询请求"""
    username: str
    conversation: List[MessageInput]
    user_description: Optional[str] = None


class ConsultationResponse(BaseModel):
    """咨询响应"""
    window_status: Dict[str, Any]
    relationship_stage: str
    key_insights: List[str]
    strategies: List[Dict[str, Any]]
    recommended_strategy: str
    knowledge_sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]


# ============================================================================
# API 路由
# ============================================================================

@app.get("/")
async def root():
    """根路径 - 返回 Web UI"""
    web_path = Path(__file__).parent.parent.parent / "web" / "index.html"
    if web_path.exists():
        return FileResponse(web_path)
    return {
        "name": "恋爱军师 API",
        "version": "0.1.0",
        "status": "running"
    }


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Prometheus 指标（供 monitoring/prometheus.yml 抓取）"""
    from ..llm.bonsai_client import _QUEUE_DEPTH

    record_queue_depth(_QUEUE_DEPTH["current"])
    return Response(registry.snapshot(), media_type="text/plain; version=0.0.4")


@app.get("/health")
@app.get("/health/live")
async def health_live():
    """存活探针：进程活着即可"""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/health/ready")
async def health_ready():
    """就绪探针：依赖可用才算 ready（K8s / docker healthcheck 用这个）

    检查外部 LLM 服务与向量库是否就绪；任一不满足返回 503。
    """
    checks: Dict[str, Any] = {}

    # LLM 服务
    try:
        resp = await analysis_agent.llm_client.client.get(
            f"{analysis_agent.llm_client.base_url}/health"
        )
        checks["llm"] = resp.status_code == 200
    except Exception as e:
        checks["llm"] = False
        checks["llm_error"] = str(e)

    # 向量库（检索是否可用）
    checks["retriever_ready"] = bool(
        research_agent.retriever and research_agent.retriever.bm25_index
    )

    ready = bool(checks.get("llm") and checks.get("retriever_ready"))
    status_code = 200 if ready else 503
    return JSONResponse(
        {"status": "ready" if ready else "not_ready", "checks": checks},
        status_code=status_code,
    )


def _validated_username(username: str) -> str:
    """校验用户名（阻断路径穿越），非法时返回 400 而不是 500"""
    try:
        return MemoryAgent.validate_username(username)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"用户名非法: {e}")


def _to_messages(request: ConsultationRequest) -> List[Message]:
    """转换消息格式"""
    return [
        Message(
            sender=m.sender,
            time=datetime.fromisoformat(m.time),
            content=m.content,
            message_type=m.message_type,
            reply_delay_seconds=m.reply_delay_seconds
        )
        for m in request.conversation
    ]


async def _timed(timings: Dict[str, float], name: str, coro):
    """执行协程并记录耗时（毫秒）"""
    start = time.perf_counter()
    try:
        return await coro
    finally:
        timings[name] = round((time.perf_counter() - start) * 1000, 1)


def _parallel_research_query(request: ConsultationRequest, conversation: List[Message]) -> str:
    """并行模式的检索查询：不依赖分析结果，用用户描述 + 最近的对方消息构造"""
    n = get_opt_config().get("agent", {}).get("query_recent_messages", 3)
    others = [m.content for m in conversation if m.sender == "对方"] or [m.content for m in conversation]
    parts = [request.user_description or "聊天窗口分析"] + others[-n:]
    return " ".join(p for p in parts if p)


async def _analyze_and_research(request: ConsultationRequest, conversation: List[Message],
                                user_memory: Optional[Dict], timings: Dict[str, float]):
    """情境分析 + 知识检索

    parallel_research=true：两者并行，总耗时 ≈ max(分析, 检索)
    parallel_research=false：先分析，再用窗口类型补充检索查询（原串行逻辑）
    """
    analysis_coro = analysis_agent.execute(AnalysisAgentInput(
        conversation=conversation,
        user_description=request.user_description,
        user_memory=user_memory
    ))

    if get_opt_config().get("agent", {}).get("parallel_research", True):
        logger.info("并行执行情境分析与知识检索...")
        start = time.perf_counter()
        analysis_result, research_result = await asyncio.gather(
            _timed(timings, "analysis_ms", analysis_coro),
            _timed(timings, "research_ms", research_agent.execute(ResearchAgentInput(
                query=_parallel_research_query(request, conversation),
                max_results=5,
            ))),
        )
        timings["analysis_research_wall_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return analysis_result, research_result

    logger.info("执行情境分析...")
    analysis_result = await _timed(timings, "analysis_ms", analysis_coro)

    logger.info("执行知识检索...")
    # 构造检索查询
    search_query = request.user_description or "聊天窗口分析"
    if analysis_result.window_status.get("type"):
        search_query += f" {analysis_result.window_status['type']}"

    research_result = await _timed(timings, "research_ms", research_agent.execute(ResearchAgentInput(
        query=search_query,
        max_results=5,
        analysis_context=analysis_result.__dict__
    )))
    return analysis_result, research_result


def _build_response(analysis_result, research_result, strategy_result: StrategyAgentOutput,
                    timings: Dict[str, float]) -> ConsultationResponse:
    """构造响应"""
    return ConsultationResponse(
        window_status=analysis_result.window_status,
        relationship_stage=analysis_result.relationship_stage,
        key_insights=analysis_result.key_signals,
        strategies=[
            {
                "version_name": s.version_name,
                "core_strategy": s.core_strategy,
                "specific_actions": s.specific_actions,
                "expected_outcome": s.expected_outcome,
                "risk_level": s.risk_level,
                "rationale": s.rationale,
                "timeline": s.timeline,
                "success_criteria": s.success_criteria,
                "confidence": s.confidence
            }
            for s in strategy_result.strategies
        ],
        recommended_strategy=strategy_result.recommended_version,
        knowledge_sources=[
            {
                "source": r.get("source", ""),
                "content": r.get("content", "")[:200],  # 只返回前 200 字
                "relevance_score": r.get("relevance_score", 0)
            }
            for r in research_result.rag_results[:3]
        ],
        metadata={
            "analyzed_at": datetime.now().isoformat(),
            "processing_time": f"{timings.get('total_ms', 0) / 1000:.2f}s",
            "timings_ms": timings,
            "model_version": get_settings().llm_model,
        }
    )


@app.post("/api/v1/consult", response_model=ConsultationResponse)
async def consult(request: ConsultationRequest, _: None = Depends(require_token)):
    """
    恋爱咨询主接口

    Args:
        request: 咨询请求

    Returns:
        咨询结果（分析 + 策略）
    """
    username = _validated_username(request.username)
    try:
        logger.info(f"收到咨询请求: 用户={username}, 消息数={len(request.conversation)}")
        start = time.perf_counter()
        timings: Dict[str, float] = {}

        # 1. 转换消息格式 + 加载用户记忆
        conversation = _to_messages(request)
        user_memory = memory_agent.load_user_memory(username)

        # 2. 情境分析 + 知识检索
        analysis_result, research_result = await _analyze_and_research(
            request, conversation, user_memory, timings
        )

        # 3. 策略生成
        logger.info("生成策略...")
        strategy_result = await _timed(timings, "strategy_ms", strategy_agent.execute(StrategyAgentInput(
            analysis_result=analysis_result.__dict__,
            user_memory=user_memory,
            research_results=research_result.__dict__
        )))

        # 4. 保存记忆
        logger.info("保存咨询记录...")
        memory_agent.save_consultation(
            username=username,
            conversation=conversation,
            analysis=analysis_result,
            strategy=strategy_result
        )

        timings["total_ms"] = round((time.perf_counter() - start) * 1000, 1)
        logger.info(f"咨询处理完成: {timings}")
        return _build_response(analysis_result, research_result, strategy_result, timings)

    except LLMOverloadedError as e:
        logger.warning(f"推理过载: {e}")
        raise HTTPException(
            status_code=503, detail=str(e), headers={"Retry-After": "5"}
        )
    except asyncio.TimeoutError:
        logger.error("咨询处理超时")
        raise HTTPException(status_code=504, detail="处理超时，请减少对话长度后重试")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"咨询处理失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/v1/consult/stream")
async def consult_stream(request: ConsultationRequest, _: None = Depends(require_token)):
    """
    恋爱咨询流式接口（SSE）

    事件顺序：
    - stage:  {"stage": "analysis", ...}  情境分析 + 知识检索完成
    - token:  {"text": "..."}             策略生成的增量文本（逐段推送）
    - result: ConsultationResponse        最终结构化结果
    - error:  {"detail": "..."}           出错时推送

    前端需用 fetch + ReadableStream 读取（EventSource 只支持 GET）
    """
    username = _validated_username(request.username)

    async def event_stream():
        try:
            start = time.perf_counter()
            timings: Dict[str, float] = {}

            conversation = _to_messages(request)
            user_memory = memory_agent.load_user_memory(username)

            analysis_result, research_result = await _analyze_and_research(
                request, conversation, user_memory, timings
            )
            yield _sse("stage", {
                "stage": "analysis",
                "window_status": analysis_result.window_status,
                "relationship_stage": analysis_result.relationship_stage,
                "key_insights": analysis_result.key_signals,
                "timings_ms": dict(timings),
            })

            strategy_start = time.perf_counter()
            strategy_result = None
            async for item in strategy_agent.execute_stream(StrategyAgentInput(
                analysis_result=analysis_result.__dict__,
                user_memory=user_memory,
                research_results=research_result.__dict__
            )):
                if isinstance(item, StrategyAgentOutput):
                    strategy_result = item
                else:
                    if "strategy_first_token_ms" not in timings:
                        timings["strategy_first_token_ms"] = round((time.perf_counter() - strategy_start) * 1000, 1)
                    yield _sse("token", {"text": item})
            timings["strategy_ms"] = round((time.perf_counter() - strategy_start) * 1000, 1)

            memory_agent.save_consultation(
                username=username,
                conversation=conversation,
                analysis=analysis_result,
                strategy=strategy_result
            )

            timings["total_ms"] = round((time.perf_counter() - start) * 1000, 1)
            response = _build_response(analysis_result, research_result, strategy_result, timings)
            yield _sse("result", response.model_dump())

        except LLMOverloadedError as e:
            logger.warning(f"流式推理过载: {e}")
            yield _sse("error", {"detail": str(e), "retryable": True, "retry_after": 5})
        except Exception as e:
            logger.error(f"流式咨询失败: {e}", exc_info=True)
            yield _sse("error", {"detail": f"处理失败: {str(e)}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/stats")
async def stats(_: None = Depends(require_token)):
    """推理加速统计：缓存命中率、Rerank 跳过次数"""
    retriever = research_agent.retriever
    return {
        "cache": get_cache().get_stats(),
        "retrieval": retriever.stats if retriever else None,
    }


@app.get("/api/v1/users/{username}/memory")
async def get_user_memory(username: str, _: None = Depends(require_token)):
    """获取用户记忆"""
    username = _validated_username(username)
    try:
        memory = memory_agent.load_user_memory(username)
        return {
            "username": username,
            "memory": memory,
            "last_active": memory.get("last_active") if memory else None
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"用户不存在: {str(e)}")


@app.post("/api/v1/users/{username}/create")
async def create_user(username: str, _: None = Depends(require_token)):
    """创建新用户"""
    username = _validated_username(username)
    try:
        memory_agent.create_user(username)
        return {
            "username": username,
            "status": "created",
            "created_at": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"创建失败: {str(e)}")


@app.get("/api/v1/search")
async def search_knowledge(query: str, top_k: int = 5, _: None = Depends(require_token)):
    """知识库搜索"""
    try:
        research_input = ResearchAgentInput(
            query=query,
            max_results=top_k
        )
        result = await research_agent.execute(research_input)

        return {
            "query": query,
            "results": result.rag_results,
            "total": len(result.rag_results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")


# ============================================================================
# 启动服务
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    settings = validate_settings()
    uvicorn.run(
        "src.api.server:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower(),
    )
