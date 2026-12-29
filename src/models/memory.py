"""记忆系统模型"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Optional


@dataclass
class UserProfile:
    """用户档案"""
    username: str
    created_at: datetime
    updated_at: datetime
    preferences: Dict[str, Any] = field(default_factory=dict)
    personality_traits: List[str] = field(default_factory=list)
    goals: List[str] = field(default_factory=list)


@dataclass
class Relationship:
    """关系档案"""
    contact_name: str
    relationship_type: str  # "暧昧对象" / "女友" / "前女友" 等
    current_stage: str  # "初识" / "暧昧" / "恋爱" / "冷战" / "复合"
    first_met_date: Optional[datetime] = None
    key_events: List[Dict[str, Any]] = field(default_factory=list)
    personality_notes: str = ""
    interaction_patterns: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyRecord:
    """策略实施记录"""
    strategy_id: str
    contact_name: str
    created_at: datetime
    strategy_content: str
    version_name: str
    implemented: bool = False
    outcome: Optional[str] = None
    effectiveness_score: Optional[int] = None  # 1-10
    notes: str = ""
