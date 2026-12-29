"""MemoryAgent 路径穿越防护回归测试

验证用户名校验能阻断一切路径穿越向量，且合法用户名正常放行。

支持两种运行方式：
  pytest tests/unit/test_memory_agent_security.py
  python tests/unit/test_memory_agent_security.py     # 环境无 pytest 时的自检
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.memory_agent import MemoryAgent  # noqa: E402

VALID = ["alice", "test_user", "user-1", "小红", "A" * 64]

INVALID = [
    "../etc", "../../etc/passwd", "/tmp/evil",
    "a/b", "a/b/c", "..", ".", "", "   ",
    "a\x00b", "a\\b", "..\\..\\etc", "a b", "x" * 65,
]


def _new_agent():
    base = Path(tempfile.mkdtemp()) / "users"
    return MemoryAgent(base_dir=str(base))


def test_valid_usernames():
    agent = _new_agent()
    for username in VALID:
        d = agent._get_user_dir(username)
        assert d.name == username, f"{username} -> {d}"


def test_blocked_usernames():
    agent = _new_agent()
    for username in INVALID:
        try:
            agent._get_user_dir(username)
        except ValueError:
            continue
        raise AssertionError(f"未拦截非法用户名: {username!r}")


def test_resolved_dir_stays_inside_base():
    agent = _new_agent()
    base = Path(agent.base_dir).resolve()
    d = agent._get_user_dir("symlink_attack")
    assert d == base or base in d.parents, d


if __name__ == "__main__":
    failures = 0
    for fn in (test_valid_usernames, test_blocked_usernames,
               test_resolved_dir_stays_inside_base):
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {fn.__name__}: {e}")
    print("\n全部通过" if not failures else f"\n{failures} 个失败")
    sys.exit(1 if failures else 0)
