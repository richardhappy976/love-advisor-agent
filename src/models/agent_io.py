"""各 Agent 的输入输出模型"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from .message import Message, Conversation


# ============ Vision Agent ============

@dataclass
class VisionAgentInput:
    """Vision Agent 输入"""
    image_path: str
    screenshot_time: Optional[str] = None


@dataclass
class VisionAgentOutput:
    """Vision Agent 输出"""
    contact_name: str
    screenshot_time: str
    conversation: List[Message]
    metadata: dict = field(default_factory=dict)


# ============ Analysis Agent ============

@dataclass
class AnalysisAgentInput:
    """Analysis Agent 输入"""
    conversation: List[Message]
    contact_name: str = "未知"
    user_description: Optional[str] = None  # 用户补充说明
    user_memory: Optional[Dict[str, Any]] = None


@dataclass
class AnalysisAgentOutput:
    """Analysis Agent 输出"""
    window_status: str  # "开窗" / "半开窗" / "关窗"
    relationship_stage: str  # "初识" / "暧昧" / "恋爱" / "冷战" / "复合"
    emotion_analysis: Dict[str, Any]  # 情绪分析
    key_signals: List[str]  # 关键信号
    metadata: dict = field(default_factory=dict)


# ============ Research Agent ============

@dataclass
class ResearchAgentInput:
    """Research Agent 输入"""
    query: str
    analysis_context: Optional[AnalysisAgentOutput] = None
    max_results: int = 5


@dataclass
class ResearchAgentOutput:
    """Research Agent 输出"""
    rag_results: List[Dict[str, Any]]
    web_results: List[Dict[str, Any]]
    relevant_cases: List[Dict[str, Any]]
    metadata: dict = field(default_factory=dict)


# ============ Strategy Agent ============

@dataclass
class StrategyAgentInput:
    """Strategy Agent 输入"""
    analysis_result: Dict[str, Any]  # 分析结果
    user_memory: Optional[Dict[str, Any]] = None  # 用户记忆
    research_results: Optional[Dict[str, Any]] = None  # 检索结果
    conversation: Optional[List[Message]] = None  # 对话记录（可选）


@dataclass
class StrategyVersion:
    """单个策略版本"""
    version_name: str  # "保守版" / "平衡版" / "进取版"
    core_strategy: str
    specific_actions: List[str]
    expected_outcome: str
    risk_level: str  # "低" / "中" / "高"
    rationale: str
    timeline: str = ""  # 时间线
    success_criteria: str = ""  # 成功标准
    confidence: float = 0.5  # 置信度


@dataclass
class StrategyAgentOutput:
    """Strategy Agent 输出"""
    strategies: List[StrategyVersion]
    recommended_version: str
    ab_test_plan: Optional[Dict[str, Any]] = None  # A/B 测试计划
    metadata: dict = field(default_factory=dict)


# ============ Memory Agent ============

@dataclass
class MemoryAgentInput:
    """Memory Agent 输入"""
    username: str
    operation: str  # "load" / "save" / "update" / "query"
    data: Optional[Dict[str, Any]] = None
    query_params: Optional[Dict[str, Any]] = None


@dataclass
class MemoryAgentOutput:
    """Memory Agent 输出"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    message: str = ""
    metadata: dict = field(default_factory=dict)
