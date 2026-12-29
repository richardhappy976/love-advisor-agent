"""LoveKnowledgeChunker 单元测试（纯逻辑，无模型依赖）

覆盖：
1. chunk_id 全局唯一（修复过 id 重复 bug，防回归）
2. 案例完整性：含"案例："标记的段落不被拦腰截断
3. 分块边界：超长段落/单段未达 min_chunk_size 的丢弃
4. 元数据溯源：lesson_id/section_path/document_id 正确
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.chunker import LoveKnowledgeChunker  # noqa: E402


def _doc(*, blocks, lesson_id="2-1", document_id="doc_2_1"):
    return {
        "meta": {
            "document_id": document_id,
            "lesson_id": lesson_id,
            "lesson_topic": "窗口识别",
            "category": "社交软件聊天",
            "source_file": "2-1.pdf",
        },
        "blocks": blocks,
    }


def _text_block(content, section_path=None, page=1):
    return {"block_type": "text", "content": content,
            "section_path": section_path or ["2-1"], "page_num": page}


def test_chunk_ids_globally_unique():
    """chunk_id 必须唯一（曾因全局 counter 缺失导致重复）"""
    chunker = LoveKnowledgeChunker(max_chunk_size=80, min_chunk_size=10)
    blocks = [
        _text_block("第一段的文本内容。" * 20),   # 超长，会被切成多块
        _text_block("第二段。" * 40),
    ]
    chunks = chunker.chunk_document(_doc(blocks=blocks))
    ids = [c.chunk_id for c in chunks]
    assert len(chunks) >= 2, f"应产生多个 chunk，实际 {len(chunks)}"
    assert len(ids) == len(set(ids)), f"chunk_id 重复: {[i for i in ids if ids.count(i)>1]}"


def test_case_marker_not_split():
    """含'案例：'的段落，即使会超大小也不被截断"""
    chunker = LoveKnowledgeChunker(max_chunk_size=50, min_chunk_size=10)
    case_para = "案例：" + "这是一段很长的案例分析内容用来测试。" * 10
    blocks = [
        _text_block("前方内容" * 20),
        _text_block(case_para),
        _text_block("后续内容" * 20),
    ]
    chunks = chunker.chunk_document(_doc(blocks=blocks))
    # 案例段落必须完整出现在某个 chunk 里
    joined = "\n".join(c.content for c in chunks)
    assert case_para in joined, "案例段落被截断了"


def test_short_section_dropped():
    """低于 min_chunk_size 的最后一块被丢弃"""
    chunker = LoveKnowledgeChunker(max_chunk_size=100, min_chunk_size=20)
    blocks = [_text_block("太短")]
    chunks = chunker.chunk_document(_doc(blocks=blocks))
    assert chunks == [], "短于 min 的块不应产出"


def test_metadata_provenance():
    """chunk 元数据正确溯源"""
    chunker = LoveKnowledgeChunker(max_chunk_size=200, min_chunk_size=10)
    blocks = [_text_block("这是一段足够长的测试文本内容。" * 5, section_path=["2-1", "第一节"])]
    chunks = chunker.chunk_document(_doc(blocks=blocks, lesson_id="2-1"))
    assert chunks, "应产出 chunk"
    c = chunks[0]
    assert c.metadata["lesson_id"] == "2-1"
    assert c.metadata["section_path"] == "2-1 > 第一节"
    assert c.metadata["document_id"] == "doc_2_1"


def test_chunk_id_uses_document_id():
    """chunk_id 用 document_id 保证跨文档唯一"""
    chunker = LoveKnowledgeChunker(max_chunk_size=200, min_chunk_size=10)
    blocks = [_text_block("内容" * 50)]
    chunks = chunker.chunk_document(_doc(blocks=blocks, document_id="doc_x"))
    assert chunks[0].chunk_id.startswith("doc_x_chunk_")


def test_empty_document_produces_no_chunk():
    chunker = LoveKnowledgeChunker()
    assert chunker.chunk_document(_doc(blocks=[])) == []


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
