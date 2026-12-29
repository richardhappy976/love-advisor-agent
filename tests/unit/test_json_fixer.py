"""json_fixer 容错解析单元测试"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.json_fixer import (  # noqa: E402
    extract_json_from_text, fix_json_string, parse_json_robust, validate_schema
)


def test_parse_plain_json():
    assert parse_json_robust('{"a": 1}') == {"a": 1}


def test_parse_markdown_fenced_json():
    text = '```json\n{"a": 1}\n```'
    assert parse_json_robust(text) == {"a": 1}


def test_parse_json_with_surrounding_text():
    text = '这里是分析结果：\n{"window_status": "反感窗口"}\n谢谢'
    assert parse_json_robust(text)["window_status"] == "反感窗口"


def test_parse_single_quotes():
    text = "{'window_status': '好感窗口'}"
    assert parse_json_robust(text)["window_status"] == "好感窗口"


def test_parse_trailing_comma():
    text = '{"a": 1, "b": 2,}'
    assert parse_json_robust(text) == {"a": 1, "b": 2}


def test_parse_garbage_returns_fallback():
    assert parse_json_robust("完全不是JSON") == {}
    assert parse_json_robust("垃圾", fallback={"x": 1}) == {"x": 1}


def test_validate_schema():
    assert validate_schema({"a": 1, "b": 2}, ["a", "b"])
    assert not validate_schema({"a": 1}, ["a", "b"])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
