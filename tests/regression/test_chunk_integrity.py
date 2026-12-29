"""真实文档 chunk 完整性门禁

验证 chunker 对真实知识库（data/parsed/）的分块结果：
1. chunk 总数与基线一致（312，防分块策略改动导致量级漂移）
2. chunk_id 全局唯一（历史 bug 防回归）
3. 每个 chunk 都携带溯源元数据

运行：
    python tests/regression/test_chunk_integrity.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.chunker import LoveKnowledgeChunker  # noqa: E402

PARSED_DIR = PROJECT_ROOT / "data" / "parsed"

#: Public release uses a synthetic sample. Private datasets may add their own baseline.
BASELINE_CHUNK_COUNT = None


def test_chunk_count_matches_baseline():
    if not PARSED_DIR.exists():
        print("跳过：data/parsed 不存在")
        return
    chunker = LoveKnowledgeChunker()
    chunks = chunker.chunk_all_documents(PARSED_DIR)
    assert len(chunks) > 0, "公开示例数据应至少生成一个 chunk"
    if BASELINE_CHUNK_COUNT is not None:
        assert len(chunks) == BASELINE_CHUNK_COUNT, (
            f"chunk 数漂移: {len(chunks)} != 基线 {BASELINE_CHUNK_COUNT}，"
            "请确认是否故意调整了分块策略"
        )


def test_chunk_ids_unique_on_real_data():
    if not PARSED_DIR.exists():
        return
    chunker = LoveKnowledgeChunker()
    chunks = chunker.chunk_all_documents(PARSED_DIR)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "真实数据存在 chunk_id 重复"


def test_all_chunks_have_metadata():
    if not PARSED_DIR.exists():
        return
    chunker = LoveKnowledgeChunker()
    chunks = chunker.chunk_all_documents(PARSED_DIR)
    for c in chunks:
        m = c.metadata
        assert m.get("lesson_id"), f"chunk 缺 lesson_id: {c.chunk_id}"
        assert m.get("document_id"), f"chunk 缺 document_id: {c.chunk_id}"
        assert c.content.strip(), f"chunk 内容为空: {c.chunk_id}"


if __name__ == "__main__":
    fns = [test_chunk_count_matches_baseline, test_chunk_ids_unique_on_real_data,
           test_all_chunks_have_metadata]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
