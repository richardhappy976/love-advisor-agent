"""Memory Agent - 记忆管理系统"""

import os
import re
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

from ..models.agent_io import MemoryAgentInput, MemoryAgentOutput
from ..models.memory import UserProfile, Relationship, StrategyRecord
from ..storage.sqlite_store import SQLiteStore


class MemoryAgent:
    """记忆管理 Agent

    负责用户档案的加载、保存、更新和查询
    """

    def __init__(self, base_dir: str = "users", db_path: Optional[str] = None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        # 存储后端：默认 SQLite（users.db 放在 base_dir 下，便于备份/挂卷）
        self.db_path = db_path or str(self.base_dir / "users.db")
        self.store = SQLiteStore(self.db_path)
        self.store.initialize()

    async def execute(self, input_data: MemoryAgentInput) -> MemoryAgentOutput:
        """执行记忆操作"""
        operation = input_data.operation.lower()

        if operation == "load":
            return await self._load_user_data(input_data.username)
        elif operation == "save":
            return await self._save_user_data(input_data.username, input_data.data)
        elif operation == "update":
            return await self._update_user_data(input_data.username, input_data.data)
        elif operation == "query":
            return await self._query_user_data(input_data.username, input_data.query_params)
        else:
            return MemoryAgentOutput(
                success=False,
                message=f"不支持的操作: {operation}"
            )

    #: 用户名允许的字符集（不含路径分隔符、点、空格，天然阻断穿越）
    _USERNAME_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff]{1,64}$")

    @classmethod
    def validate_username(cls, username: str) -> str:
        """校验用户名，非法直接抛 ValueError

        安全要点：用户名会被用作目录名，必须阻断 `../`、绝对路径、空字节等
        穿越向量，否则 /api/v1/users/{username}/memory 可读写任意路径。
        """
        if not isinstance(username, str):
            raise ValueError("username 必须是字符串")
        candidate = username.strip()
        if not candidate:
            raise ValueError("username 不能为空")
        # 显式拦截路径分隔符与穿越片段（正则已挡住，这里是双保险 + 更清晰的报错）
        if any(bad in candidate for bad in ("..", "/", "\\", "\x00")):
            raise ValueError(f"username 含非法字符: {username!r}")
        if not cls._USERNAME_RE.match(candidate):
            raise ValueError(
                f"username 只允许字母/数字/下划线/连字符/中文，长度 1-64: {username!r}"
            )
        return candidate

    def _get_user_dir(self, username: str) -> Path:
        """获取用户目录（已做穿越校验 + 落盘后复核）"""
        safe_name = self.validate_username(username)
        base = self.base_dir.resolve()
        user_dir = (base / safe_name).resolve()
        # 复核：解析后必须仍在 base 目录内（防止符号链接等间接穿越）
        if user_dir != base and base not in user_dir.parents:
            raise ValueError(f"username 解析后越界: {username!r} -> {user_dir}")
        user_dir.mkdir(parents=True, exist_ok=True)
        return user_dir

    async def _load_user_data(self, username: str) -> MemoryAgentOutput:
        """加载用户完整数据"""
        user_dir = self._get_user_dir(username)

        # 读取用户档案
        profile_path = user_dir / "profile.json"
        if not profile_path.exists():
            return await self._create_new_user(username)

        with open(profile_path, "r", encoding="utf-8") as f:
            profile_data = json.load(f)

        # 读取关系档案
        relationships = await self._load_relationships(username)

        # 读取策略记录
        strategies = await self._load_strategies(username)

        return MemoryAgentOutput(
            success=True,
            data={
                "profile": profile_data,
                "relationships": relationships,
                "strategies": strategies,
            },
            message="用户数据加载成功"
        )

    async def _create_new_user(self, username: str) -> MemoryAgentOutput:
        """创建新用户"""
        user_dir = self._get_user_dir(username)

        # 创建子目录
        (user_dir / "relationships").mkdir(exist_ok=True)
        (user_dir / "conversations").mkdir(exist_ok=True)
        (user_dir / "strategies").mkdir(exist_ok=True)
        (user_dir / "reflections").mkdir(exist_ok=True)

        # 创建初始档案
        profile = {
            "username": username,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "preferences": {},
            "personality_traits": [],
            "goals": []
        }

        profile_path = user_dir / "profile.json"
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)

        return MemoryAgentOutput(
            success=True,
            data={"profile": profile, "relationships": [], "strategies": []},
            message=f"新用户 {username} 创建成功"
        )

    async def _load_relationships(self, username: str) -> List[Dict]:
        """加载所有关系档案"""
        user_dir = self._get_user_dir(username)
        rel_dir = user_dir / "relationships"

        relationships = []
        if rel_dir.exists():
            for file in rel_dir.glob("*.json"):
                with open(file, "r", encoding="utf-8") as f:
                    relationships.append(json.load(f))

        return relationships

    async def _load_strategies(self, username: str) -> List[Dict]:
        """加载策略记录"""
        user_dir = self._get_user_dir(username)
        strat_dir = user_dir / "strategies"

        strategies = []
        if strat_dir.exists():
            for file in sorted(strat_dir.glob("*.json"), reverse=True):
                with open(file, "r", encoding="utf-8") as f:
                    strategies.append(json.load(f))

        return strategies[:20]  # 只返回最近 20 条

    async def _save_user_data(self, username: str, data: Optional[Dict]) -> MemoryAgentOutput:
        """保存用户数据"""
        if not data:
            return MemoryAgentOutput(success=False, message="数据为空")

        user_dir = self._get_user_dir(username)

        # 更新档案
        if "profile" in data:
            profile_path = user_dir / "profile.json"
            with open(profile_path, "w", encoding="utf-8") as f:
                json.dump(data["profile"], f, ensure_ascii=False, indent=2)

        return MemoryAgentOutput(success=True, message="数据保存成功")

    async def _update_user_data(self, username: str, data: Optional[Dict]) -> MemoryAgentOutput:
        """更新用户数据"""
        if not data:
            return MemoryAgentOutput(success=False, message="数据为空")

        user_dir = self._get_user_dir(username)

        # 保存对话记录
        if "conversation" in data:
            conv_dir = user_dir / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            contact = data.get("contact_name", "unknown")
            conv_path = conv_dir / f"{timestamp}_{contact}.json"

            with open(conv_path, "w", encoding="utf-8") as f:
                json.dump(data["conversation"], f, ensure_ascii=False, indent=2)

        # 保存策略记录
        if "strategy" in data:
            strat_dir = user_dir / "strategies"
            strat_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            strat_path = strat_dir / f"{timestamp}.json"

            with open(strat_path, "w", encoding="utf-8") as f:
                json.dump(data["strategy"], f, ensure_ascii=False, indent=2)

        # 更新关系档案
        if "relationship" in data:
            rel_dir = user_dir / "relationships"
            rel_dir.mkdir(parents=True, exist_ok=True)
            contact = data["relationship"].get("contact_name")
            rel_path = rel_dir / f"{contact}.json"

            with open(rel_path, "w", encoding="utf-8") as f:
                json.dump(data["relationship"], f, ensure_ascii=False, indent=2)

        return MemoryAgentOutput(success=True, message="数据更新成功")

    async def _query_user_data(self, username: str, query_params: Optional[Dict]) -> MemoryAgentOutput:
        """查询用户数据"""
        if not query_params:
            return MemoryAgentOutput(success=False, message="查询参数为空")

        # 实现查询逻辑（根据需求扩展）
        return MemoryAgentOutput(
            success=True,
            data={},
            message="查询功能待实现"
        )


    # ========================================================================
    # 便捷方法（用于 API 调用）
    # ========================================================================
    
    def load_user_memory(self, username: str) -> Optional[Dict[str, Any]]:
        """同步加载用户记忆（SQLite 优先，JSON 文件回退兼容旧数据）"""
        # 先走 SQLite
        user = self.store.get_user(username)
        if user is not None:
            user["relationships"] = self.store.list_relationships(username)
            user["strategies"] = self.store.list_consultations(username, limit=20)
            return user

        # 旧 JSON 目录兼容
        user_dir = self._get_user_dir(username)
        profile_file = user_dir / "profile.json"
        if not profile_file.exists():
            return None
        try:
            with open(profile_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    
    def create_user(self, username: str) -> bool:
        """创建新用户（SQLite）"""
        if self.store.get_user(username) is not None:
            return False
        self.store.upsert_user(username, {})
        # 兼容保留 JSON 目录结构（供旧版读取）
        self._get_user_dir(username)
        return True
    
    def save_consultation(
        self,
        username: str,
        conversation: List[Any],
        analysis: Any,
        strategy: Any,
        contact_name: str = "未知",
    ):
        """保存咨询记录（SQLite，事务保证原子性）"""
        # 提取 analysis / strategy 关键字段（analysis/strategy 可能是 dataclass 或 dict）
        analysis_dict = getattr(analysis, "__dict__", analysis)
        analysis_record = {
            "window_status": _pick(analysis, "window_status"),
            "relationship_stage": _pick(analysis, "relationship_stage"),
            "key_signals": _pick(analysis, "key_signals"),
        }
        strategy_record = {
            "recommended": _pick(strategy, "recommended_version", "recommended"),
            "strategies": [
                {
                    "version_name": _pick(v, "version_name"),
                    "core_strategy": _pick(v, "core_strategy"),
                    "risk_level": _pick(v, "risk_level"),
                }
                for v in _pick_list(strategy, "strategies")
            ],
        }

        self.store.add_consultation(
            username=username,
            conversation=[
                {
                    "sender": msg.sender,
                    "time": msg.time.isoformat(),
                    "content": msg.content,
                }
                for msg in conversation
            ],
            analysis=analysis_record,
            strategy=strategy_record,
            contact_name=contact_name,
        )


def _pick(obj: Any, *keys: str) -> Any:
    """从 dataclass 或 dict 中按顺序取第一个存在的字段"""
    if obj is None:
        return None
    if isinstance(obj, dict):
        for k in keys:
            if k in obj:
                return obj[k]
        return None
    for k in keys:
        if hasattr(obj, k):
            return getattr(obj, k)
    return None


def _pick_list(obj: Any, key: str) -> List[Any]:
    """取列表字段，兼容 dataclass / dict，且保证返回 list"""
    value = _pick(obj, key)
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]
