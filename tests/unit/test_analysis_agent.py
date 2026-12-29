"""AnalysisAgent 单元测试（FakeLLM 桩，不依赖真实模型）

覆盖：正常 JSON 解析 / 乱码降级 / 缺字段降级 / LLM 抛错降级
"""

import asyncio
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.analysis_agent import AnalysisAgent
from src.models.agent_io import AnalysisAgentInput
from src.models.message import Message

# 复用 tests/helpers 下的 FakeLLMClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.fake_llm import FakeLLMClient  # noqa: E402

VALID_JSON = (
    '{"window_status": {"type": "反感窗口", "confidence": 0.8}, '
    '"relationship_stage": "冷战期", '
    '"key_insights": ["信号A", "信号B"]}'
)


def _input(**kwargs):
    msg = Message(
        sender="对方",
        time=datetime.now(),
        content=kwargs.get("content", "在吗"),
    )
    return AnalysisAgentInput(conversation=[msg], **kwargs)


def _run(coro):
    return asyncio.run(coro)


def test_parse_valid_json():
    agent = AnalysisAgent(llm_client=FakeLLMClient([VALID_JSON]))
    out = _run(agent.execute(_input()))
    assert out.relationship_stage == "冷战期"
    assert out.key_signals == ["信号A", "信号B"]
    assert out.window_status.get("type") == "反感窗口"


def test_fallback_on_malformed_json():
    """LLM 返回乱码，不 crash，返回 fallback 结果"""
    agent = AnalysisAgent(llm_client=FakeLLMClient(["这不是JSON{{"]))
    out = _run(agent.execute(_input()))
    assert out.relationship_stage == "未知" or out.relationship_stage
    assert out.metadata.get("fallback") is True


def test_fallback_on_missing_required_fields():
    """缺 window_status / relationship_stage，走降级"""
    agent = AnalysisAgent(llm_client=FakeLLMClient(['{"foo": "bar"}']))
    out = _run(agent.execute(_input()))
    assert out.metadata.get("fallback") is True


def test_fallback_on_llm_exception():
    """LLM 客户端抛异常，must not crash，返回降级"""
    class Boom:
        async def generate(self, **kw):
            raise RuntimeError("llm down")
    agent = AnalysisAgent(llm_client=Boom())
    out = _run(agent.execute(_input()))
    assert out.metadata.get("fallback") is True


if __name__ == "__main__":
    fns = [test_parse_valid_json, test_fallback_on_malformed_json,
           test_fallback_on_missing_required_fields, test_fallback_on_llm_exception]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
