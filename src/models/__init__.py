"""数据模型定义"""

from .message import Message, Conversation
from .agent_io import (
    VisionAgentInput,
    VisionAgentOutput,
    AnalysisAgentInput,
    AnalysisAgentOutput,
    ResearchAgentInput,
    ResearchAgentOutput,
    StrategyAgentInput,
    StrategyAgentOutput,
    MemoryAgentInput,
    MemoryAgentOutput,
)
from .memory import UserProfile, Relationship, StrategyRecord

__all__ = [
    "Message",
    "Conversation",
    "VisionAgentInput",
    "VisionAgentOutput",
    "AnalysisAgentInput",
    "AnalysisAgentOutput",
    "ResearchAgentInput",
    "ResearchAgentOutput",
    "StrategyAgentInput",
    "StrategyAgentOutput",
    "MemoryAgentInput",
    "MemoryAgentOutput",
    "UserProfile",
    "Relationship",
    "StrategyRecord",
]
