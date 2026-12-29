"""构建前置校验 gate 集成测试

直接测 build_vectorstore 的 fail-fast 决策逻辑，不依赖模型加载：
1. 合法数据 + strict -> 不中止（has_fatal=False，允许继续构建）
2. 问题数据 + strict -> 中止（has_fatal=True）
3. 问题数据 + 默认 -> 不中止（只有 warning）

这证明校验 gate 只拦问题数据，不会误伤正常构建。
"""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import validate_parsed_dir  # noqa: E402


def _good_doc():
    return {
        "meta": {
            "document_id": "d1", "title": "标题", "source_file": "1.pdf",
            "lesson_id": "1-1", "lesson_topic": "主题",
        },
        "blocks": [{"block_type": "text", "content": "内容",
                    "section_path": ["1-1"], "page_num": 1}],
    }


def _bad_doc():
    d = _good_doc()
    d["meta"]["lesson_id"] = ""
    d["meta"]["lesson_topic"] = ""
    return d


def _make_dir(docs):
    d = Path(tempfile.mkdtemp())
    for i, doc in enumerate(docs):
        (d / f"{i}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return d


def test_legal_data_strict_does_not_block():
    """合法数据 + strict：0 fatal，允许继续构建"""
    d = _make_dir([_good_doc(), _good_doc()])
    r = validate_parsed_dir(d, strict=True)
    assert not r.has_fatal, "合法数据在 strict 下不应产生 fatal"
    assert not r.has_warnings


def test_bad_data_strict_blocks():
    """缺 lesson_id 数据 + strict：产生 fatal，构建会被中止"""
    d = _make_dir([_bad_doc()])
    r = validate_parsed_dir(d, strict=True)
    assert r.has_fatal, "缺 lesson_id 在 strict 下必须 fatal"


def test_bad_data_default_does_not_block():
    """缺 lesson_id 数据 + 默认：只有 warning，不中止"""
    d = _make_dir([_bad_doc()])
    r = validate_parsed_dir(d, strict=False)
    assert not r.has_fatal
    assert r.has_warnings


if __name__ == "__main__":
    fns = [test_legal_data_strict_does_not_block, test_bad_data_strict_blocks,
           test_bad_data_default_does_not_block]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
