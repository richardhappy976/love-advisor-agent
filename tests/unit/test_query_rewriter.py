"""QueryRewriter 单元测试（纯逻辑，无 LLM / 模型依赖）

核心覆盖：
1. 术语映射：口语 -> 专业术语（这是 11 组映射，最容易改动回归）
2. 去重：rewrite 结果不能有重复
3. 无 LLM 时行为：只规则映射 + 原查询
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.query_rewriter import QueryRewriter  # noqa: E402


def test_map_terms_single_hit():
    rw = QueryRewriter()
    mapped = rw._map_terms("对方回复慢怎么办")
    # "回复慢" -> 反感窗口/兴趣下降/窗口识别 三个替换
    assert "对方反感窗口怎么办" in mapped
    assert "对方兴趣下降怎么办" in mapped
    assert "对方窗口识别怎么办" in mapped


def test_map_terms_no_hit_returns_empty():
    rw = QueryRewriter()
    assert rw._map_terms("今天天气不错") == []


def test_map_terms_replaces_original_phrase():
    """替换后必须与原查询不同（否则无意义）"""
    rw = QueryRewriter()
    mapped = rw._map_terms("怎么约她出来")
    assert mapped, "应该命中 '怎么约' 映射"
    for q in mapped:
        assert q != "怎么约她出来"


def test_rewrite_keeps_original_first():
    rw = QueryRewriter()
    queries = rw.rewrite("冷战了怎么办")
    assert queries[0] == "冷战了怎么办", "原查询必须排第一"


def test_rewrite_dedupes():
    rw = QueryRewriter()
    queries = rw.rewrite("对方回复慢")
    assert len(queries) == len(set(queries)), f"存在重复查询: {queries}"


def test_rewrite_no_llm_no_hyd():
    """无 llm_client 时不生成多查询，HyDE 返回 None"""
    rw = QueryRewriter()
    assert rw.generate_hyde_document("x") is None
    # rewrite 只返回 原查询 + 规则映射
    q = rw.rewrite("完全没有命中的查询")
    assert q == ["完全没有命中的查询"]


def test_all_term_mapping_values_are_non_empty():
    """术语映射表不能有空值（否则生产替换会生成空查询）"""
    for colloquial, formal in QueryRewriter.TERM_MAPPING.items():
        assert colloquial and colloquial.strip(), f"映射 key 为空: {colloquial!r}"
        assert formal, f"映射 key={colloquial!r} 的 value 为空"
        for term in formal:
            assert term and term.strip(), f"映射 {colloquial!r} -> {term!r} 含空项"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
