"""Agent 模块

采用惰性导入（PEP 562）：`from src.agents import MemoryAgent` 保持可用，
但不会因为导入 MemoryAgent 而连带加载 PaddleOCR / sentence-transformers
等重依赖。这样单元测试与纯逻辑模块可以零重依赖运行。
"""

from typing import TYPE_CHECKING

__all__ = [
    "MemoryAgent",
    "VisionAgent",
    "AnalysisAgent",
    "ResearchAgent",
    "StrategyAgent",
    "Orchestrator",
]

_LAZY = {
    "MemoryAgent": (".memory_agent", "MemoryAgent"),
    "VisionAgent": (".vision_agent", "VisionAgent"),
    "AnalysisAgent": (".analysis_agent", "AnalysisAgent"),
    "ResearchAgent": (".research_agent", "ResearchAgent"),
    "StrategyAgent": (".strategy_agent", "StrategyAgent"),
    "Orchestrator": (".orchestrator", "Orchestrator"),
}

if TYPE_CHECKING:  # 仅类型检查期提供符号，运行期不触发导入
    from .memory_agent import MemoryAgent
    from .vision_agent import VisionAgent
    from .analysis_agent import AnalysisAgent
    from .research_agent import ResearchAgent
    from .strategy_agent import StrategyAgent
    from .orchestrator import Orchestrator


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr = target
    value = getattr(import_module(module_name, __name__), attr)
    globals()[name] = value  # 缓存，避免重复解析
    return value


def __dir__():
    return sorted(__all__)
