"""SQLiteStore 并发与一致性测试"""
import sys
import tempfile
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.storage.sqlite_store import SQLiteStore  # noqa: E402


def test_upsert_and_get_user():
    db = str(Path(tempfile.mkdtemp()) / "u.db")
    s = SQLiteStore(db); s.initialize()
    s.upsert_user("alice", {"preferences": {"风格": "直接"}})
    u = s.get_user("alice")
    assert u["preferences"]["风格"] == "直接"
    s.close()


def test_add_consultation_increments_counter():
    db = str(Path(tempfile.mkdtemp()) / "u.db")
    s = SQLiteStore(db); s.initialize()
    s.upsert_user("bob")
    for _ in range(3):
        s.add_consultation("bob", [{"sender": "对方", "content": "hi"}], {}, {})
    assert s.get_user("bob")["total_consultations"] == 3
    assert len(s.list_consultations("bob")) == 3
    s.close()


def test_concurrent_writes_not_corrupted():
    """多线程并发写 20 条咨询，总数必须精确一致（SQLite WAL 保证原子性）"""
    db = str(Path(tempfile.mkdtemp()) / "u.db")
    s = SQLiteStore(db); s.initialize()
    s.upsert_user("carol")

    N = 20
    def write(i):
        s.add_consultation("carol", [{"i": i}], {"i": i}, {"i": i})

    threads = [threading.Thread(target=write, args=(i,)) for i in range(N)]
    for t in threads: t.start()
    for t in threads: t.join()

    assert s.get_user("carol")["total_consultations"] == N
    assert len(s.list_consultations("carol", limit=100)) == N
    s.close()


if __name__ == "__main__":
    fns = [test_upsert_and_get_user, test_add_consultation_increments_counter,
           test_concurrent_writes_not_corrupted]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
