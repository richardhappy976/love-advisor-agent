"""SQLite 存储后端

替换原 JSON 文件存储，解决三个问题：
1. 并发写竞态（JSON 文件无锁，请求并发时会被覆盖/损坏）
2. 无法按联系人/时间索引查询
3. 多实例共享（后续可直接切 Postgres，接口不变）
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    preferences TEXT NOT NULL DEFAULT '{}',
    personality_traits TEXT NOT NULL DEFAULT '[]',
    goals TEXT NOT NULL DEFAULT '[]',
    total_consultations INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    contact_name TEXT NOT NULL,
    relationship_type TEXT NOT NULL DEFAULT '',
    current_stage TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(username, contact_name)
);

CREATE TABLE IF NOT EXISTS consultations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    contact_name TEXT NOT NULL DEFAULT '未知',
    conversation TEXT NOT NULL DEFAULT '[]',
    analysis TEXT NOT NULL DEFAULT '{}',
    strategy TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_consultations_user_time
    ON consultations(username, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_relationships_user
    ON relationships(username);
"""


class SQLiteStore:
    """线程安全的 SQLite 封装（WAL 模式，支持事务与并发读）"""

    def __init__(self, db_path: str):
        self.db_path = str(Path(db_path).resolve())
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self.db_path, timeout=30.0, check_same_thread=False
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=30000;")
            self._local.conn = conn
        return conn

    def initialize(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # ---------------- users ----------------
    def upsert_user(self, username: str, fields: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        fields = fields or {}
        now = fields.get("updated_at") or _now()
        created = fields.get("created_at") or now
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO users(username, created_at, updated_at, preferences,
                                   personality_traits, goals, total_consultations)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    preferences=excluded.preferences,
                    personality_traits=excluded.personality_traits,
                    goals=excluded.goals,
                    total_consultations=excluded.total_consultations
                """,
                (
                    username, created, now,
                    _dumps(fields.get("preferences", {})),
                    _dumps(fields.get("personality_traits", [])),
                    _dumps(fields.get("goals", [])),
                    fields.get("total_consultations", 0),
                ),
            )
        return self.get_user(username)  # type: ignore[return-value]

    def get_user(self, username: str) -> Optional[Dict[str, Any]]:
        conn = self._conn()
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        if row is None:
            return None
        return _row_to_user(row)

    def touch_user(self, username: str, incr_consultations: bool = False) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO users(username, created_at, updated_at) VALUES(?, ?, ?) "
                "ON CONFLICT(username) DO NOTHING",
                (username, _now(), _now()),
            )
            conn.execute(
                "UPDATE users SET updated_at = ?, total_consultations = total_consultations + ? WHERE username = ?",
                (_now(), 1 if incr_consultations else 0, username),
            )

    # ---------------- relationships ----------------
    def upsert_relationship(self, username: str, contact_name: str, data: Dict[str, Any]) -> None:
        now = _now()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO relationships(username, contact_name, relationship_type,
                                          current_stage, notes, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username, contact_name) DO UPDATE SET
                    relationship_type=excluded.relationship_type,
                    current_stage=excluded.current_stage,
                    notes=excluded.notes,
                    updated_at=excluded.updated_at
                """,
                (
                    username, contact_name,
                    data.get("relationship_type", ""),
                    data.get("current_stage", ""),
                    _dumps(data.get("notes", {})),
                    now, now,
                ),
            )

    def list_relationships(self, username: str) -> List[Dict[str, Any]]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM relationships WHERE username = ? ORDER BY updated_at DESC",
            (username,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------------- consultations ----------------
    def add_consultation(
        self,
        username: str,
        conversation: List[Dict[str, Any]],
        analysis: Dict[str, Any],
        strategy: Dict[str, Any],
        contact_name: str = "未知",
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO consultations(username, contact_name, conversation,
                                          analysis, strategy, created_at)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    username, contact_name,
                    _dumps(conversation),
                    _dumps(analysis),
                    _dumps(strategy),
                    _now(),
                ),
            )
            conn.execute(
                "UPDATE users SET updated_at = ?, total_consultations = total_consultations + 1 WHERE username = ?",
                (_now(), username),
            )

    def list_consultations(self, username: str, limit: int = 20) -> List[Dict[str, Any]]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM consultations WHERE username = ? ORDER BY created_at DESC LIMIT ?",
            (username, limit),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["conversation"] = _loads(d["conversation"])
            d["analysis"] = _loads(d["analysis"])
            d["strategy"] = _loads(d["strategy"])
            out.append(d)
        return out

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None


def _now() -> str:
    return datetime.now().isoformat()


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _loads(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def _row_to_user(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "username": row["username"],
        "created_at": row["created_at"],
        "last_active": row["updated_at"],
        "updated_at": row["updated_at"],
        "total_consultations": row["total_consultations"],
        "preferences": _loads(row["preferences"]),
        "personality_traits": _loads(row["personality_traits"]),
        "goals": _loads(row["goals"]),
        "relationships": [],
        "strategies": [],
    }
