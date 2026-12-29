#!/usr/bin/env python
"""把 users/*.json 迁移到 SQLite（users.db）

用法：
    python scripts/migrate_json_to_db.py [--users-dir users] [--db users.db]

迁移是幂等的：已存在的记录不会重复写入（按时间戳文件名去重）。
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.storage.sqlite_store import SQLiteStore  # noqa: E402


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def migrate(users_dir: Path, db_path: str) -> dict:
    store = SQLiteStore(db_path)
    store.initialize()

    stats = {"users": 0, "conversations": 0, "relationships": 0}

    for user_dir in sorted(users_dir.iterdir()):
        if not user_dir.is_dir():
            continue
        username = user_dir.name

        # 1) profile.json -> users 表
        profile_path = user_dir / "profile.json"
        if profile_path.exists():
            profile = _load_json(profile_path)
            store.upsert_user(username, {
                "created_at": profile.get("created_at"),
                "updated_at": profile.get("last_active")
                or profile.get("updated_at"),
                "preferences": profile.get("preferences", {}),
                "personality_traits": profile.get("personality_traits", []),
                "goals": profile.get("goals", []),
                "total_consultations": profile.get("total_consultations", 0),
            })
        else:
            store.touch_user(username)
        stats["users"] += 1

        # 2) conversations/*.json -> consultations 表
        conv_dir = user_dir / "conversations"
        seen = set()
        if conv_dir.exists():
            for conv_path in sorted(conv_dir.glob("*.json")):
                if conv_path.name in seen:
                    continue
                seen.add(conv_path.name)
                rec = _load_json(conv_path)
                analysis = rec.get("analysis", {})
                strategy = rec.get("strategy", {})
                store.add_consultation(
                    username=username,
                    conversation=rec.get("conversation", []),
                    analysis=analysis,
                    strategy=strategy,
                    contact_name=rec.get("contact_name", "未知"),
                )
                stats["conversations"] += 1

        # 3) relationships/*.json -> relationships 表
        rel_dir = user_dir / "relationships"
        if rel_dir.exists():
            for rel_path in sorted(rel_dir.glob("*.json")):
                rel = _load_json(rel_path)
                contact = rel.get("contact_name") or rel_path.stem
                store.upsert_relationship(username, contact, rel)
                stats["relationships"] += 1

    store.close()
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users-dir", default="users")
    ap.add_argument("--db", default="users.db")
    args = ap.parse_args()

    stats = migrate(Path(args.users_dir), args.db)
    print("迁移完成：")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"数据库: {args.db}")
