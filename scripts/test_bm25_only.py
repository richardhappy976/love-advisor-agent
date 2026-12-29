"""测试 BM25 检索（不需要下载大模型）"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.chunker import LoveKnowledgeChunker
from rank_bm25 import BM25Okapi
import jieba


def main():
    print("=" * 60)
    print("BM25 检索测试（无需模型下载）")
    print("=" * 60)

    # Step 1: 分块
    parsed_dir = project_root / "data" / "parsed"
    chunker = LoveKnowledgeChunker()

    print("\n加载文档...")
    chunks = chunker.chunk_all_documents(parsed_dir)
    print(f"✓ 共 {len(chunks)} 个文本块")

    # 加载恋爱术语词典
    custom_terms = [
        "窗口识别", "好感窗口", "反感窗口", "中性窗口",
        "废物测试", "服从性测试", "需求感", "高价值展示",
        "关系推进", "暧昧期", "邀约技巧",
    ]
    for term in custom_terms:
        jieba.add_word(term, freq=1000)

    # Step 2: 构建 BM25 索引
    print("\n构建 BM25 索引...")
    tokenized_corpus = []
    for chunk in chunks:
        tokens = list(jieba.cut_for_search(chunk.content))
        tokenized_corpus.append(tokens)

    bm25 = BM25Okapi(tokenized_corpus)
    print("✓ BM25 索引构建完成")

    # Step 3: 测试检索
    print("\n" + "=" * 60)
    print("检索测试")
    print("=" * 60)

    test_queries = [
        "女生回复很慢，消息也变短了",
        "约她出来被拒绝",
        "聊天总是当成好人",
        "如何判断窗口",
        "废物测试怎么应对",
    ]

    for query in test_queries:
        print(f"\n查询: {query}")
        print("-" * 60)

        # 分词
        query_tokens = list(jieba.cut_for_search(query))
        print(f"分词: {' / '.join(query_tokens)}")

        # BM25 检索
        scores = bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]

        for rank, idx in enumerate(top_indices, 1):
            if scores[idx] > 0:
                chunk = chunks[idx]
                print(f"\n[{rank}] 得分: {scores[idx]:.2f}")
                print(f"来源: {chunk.metadata['lesson_id']} - {chunk.metadata['lesson_topic']}")
                print(f"内容: {chunk.content[:150]}...")


if __name__ == "__main__":
    main()
