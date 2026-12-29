"""数据完整性校验单元测试（纯逻辑）"""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import validate_parsed_dir, format_report  # noqa: E402


def _make_dir(files: dict) -> Path:
    """files: {filename: doc_dict}"""
    d = Path(tempfile.mkdtemp())
    for name, doc in files.items():
        (d / name).write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return d


def _good_doc(**overrides):
    doc = {
        "meta": {
            "document_id": "doc_1",
            "title": "标题",
            "source_file": "1.pdf",
            "lesson_id": "1-1",
            "lesson_topic": "主题",
        },
        "blocks": [{"block_type": "text", "content": "内容", "section_path": ["1-1"], "page_num": 1}],
    }
    doc["meta"].update(overrides.pop("meta", {}))
    doc.update(overrides)
    return doc


def test_all_valid_passes():
    d = _make_dir({"a.json": _good_doc(), "b.json": _good_doc()})
    r = validate_parsed_dir(d)
    assert r.total == 2
    assert not r.has_fatal
    assert not r.has_warnings


def test_missing_document_id_is_fatal():
    d = _make_dir({"a.json": _good_doc(meta={"document_id": ""})})
    r = validate_parsed_dir(d)
    assert r.has_fatal, "缺 document_id 必须 fatal"
    assert "document_id" in r.fatal[0][1]


def test_missing_title_is_fatal():
    d = _make_dir({"a.json": _good_doc(meta={"title": ""})})
    r = validate_parsed_dir(d)
    assert r.has_fatal


def test_missing_blocks_is_fatal():
    doc = _good_doc()
    doc.pop("blocks")
    d = _make_dir({"a.json": doc})
    r = validate_parsed_dir(d)
    assert r.has_fatal


def test_empty_content_in_block_is_fatal():
    doc = _good_doc()
    doc["blocks"][0]["content"] = ""
    d = _make_dir({"a.json": doc})
    r = validate_parsed_dir(d)
    assert r.has_fatal


def test_invalid_block_type_is_fatal():
    doc = _good_doc()
    doc["blocks"][0]["block_type"] = "image"
    d = _make_dir({"a.json": doc})
    r = validate_parsed_dir(d)
    assert r.has_fatal


def test_missing_lesson_id_is_warning_by_default():
    d = _make_dir({"a.json": _good_doc(meta={"lesson_id": "", "lesson_topic": ""})})
    r = validate_parsed_dir(d)
    assert not r.has_fatal, "默认模式下缺 lesson_id 只警告不 fatal"
    assert r.has_warnings


def test_missing_lesson_id_is_fatal_in_strict():
    d = _make_dir({"a.json": _good_doc(meta={"lesson_id": "", "lesson_topic": ""})})
    r = validate_parsed_dir(d, strict=True)
    assert r.has_fatal, "strict 模式下缺 lesson_id 应升级为 fatal"


def test_broken_json_is_fatal():
    d = Path(tempfile.mkdtemp())
    (d / "bad.json").write_text("{不是合法JSON", encoding="utf-8")
    r = validate_parsed_dir(d)
    assert r.has_fatal


def test_nonexistent_dir_is_fatal():
    r = validate_parsed_dir(Path("/nonexistent/xx"))
    assert r.has_fatal


def test_format_report_mentions_counts():
    d = _make_dir({"a.json": _good_doc(meta={"lesson_id": ""})})
    r = validate_parsed_dir(d)
    text = format_report(r)
    assert "1" in text  # 文档数
    assert "警告" in text


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
