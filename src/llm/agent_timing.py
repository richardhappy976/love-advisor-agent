"""Agent 阶段耗时与 LLM 调用指标的统一上报入口

Agent 执行方法里用它来：
- record_stage("analysis", ms)：记录该 Agent 端到端耗时
- record_llm_call(agent, ms, ok)：记录内嵌 LLM 调用的耗时与成败

所有上报都吞异常（metrics 不应影响业务主链路）。
"""

import time
from contextlib import asynccontextmanager
from typing import Optional


@asynccontextmanager
async def stage_timer(agent: str):
    """异步上下文：包住 Agent.execute 主体，自动记阶段耗时"""
    start = time.perf_counter()
    try:
        yield
    finally:
        _record_stage(agent, (time.perf_counter() - start) * 1000)


def record_llm(agent: str, duration_ms: float, ok: bool) -> None:
    _record_llm_call(agent, duration_ms, ok)


def _record_stage(agent: str, ms: float) -> None:
    try:
        from ..monitoring.metrics import record_stage
        record_stage(agent, ms)
    except Exception:
        pass


def _record_llm_call(agent: str, ms: float, ok: bool) -> None:
    try:
        from ..monitoring.metrics import record_llm_call
        record_llm_call(agent, ms, ok)
    except Exception:
        pass
