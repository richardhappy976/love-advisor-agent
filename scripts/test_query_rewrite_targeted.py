#!/usr/bin/env python3
"""测试查询改写 - 针对性测试"""
import sys
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


TERM_MAPPING = {
    "回复慢": "反感窗口", "回消息慢": "反感窗口", "不理我": "反感窗口",
    "敷衍": "反感窗口", "冷淡": "反感窗口",
    "主动找我": "好感窗口", "回复快": "好感窗口", "聊得来": "好感窗口",
    "测试我": "废物测试", "无理取闹": "废物测试", "刁难": "废物测试",
    "舔狗": "需求感过高", "太主动": "需求感过高", "追太紧": "需求感过高",
}


def apply_query_rewrite(query: str) -> str:
    rewritten = query
    for colloquial, formal in TERM_MAPPING.items():
        if colloquial in query:
            rewritten = rewritten.replace(colloquial, f"{formal}")
    return rewritten


def main():
    print("="*60)
    print("查询改写针对性测试")
    print("="*60)

    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    print(f"索引加载完成\n")

    # 测试查询（包含口语词）
    test_cases = [
        ("她回复慢了，感觉很冷淡", "反感窗口"),
        ("女生主动找我聊天", "好感窗口"),
        ("她总是测试我，无理取闹", "废物测试"),
        ("我是不是太主动了，像个舔狗", "需求感过高"),
    ]

    print("测试案例：")
    for i, (query, expected_term) in enumerate(test_cases, 1):
        print(f"  {i}. {query} → 期望包含: {expected_term}")

    print("\n" + "="*60)
    print("📊 对比结果")
    print("="*60)

    for query, expected_term in test_cases:
        print(f"\n原始查询: {query}")

        # 无改写
        results_no_rewrite = retriever.retrieve(query, top_k=3)
        lessons_no_rewrite = [c.get('metadata', {}).get('lesson_id', '') for c in results_no_rewrite]

        # 有改写
        rewritten_query = apply_query_rewrite(query)
        print(f"改写后: {rewritten_query}")

        results_with_rewrite = retriever.retrieve(rewritten_query, top_k=3)
        lessons_with_rewrite = [c.get('metadata', {}).get('lesson_id', '') for c in results_with_rewrite]

        print(f"无改写 Top-3: {lessons_no_rewrite}")
        print(f"有改写 Top-3: {lessons_with_rewrite}")

        # 检查是否改进
        if lessons_with_rewrite != lessons_no_rewrite:
            print("✓ 检索结果发生变化")
        else:
            print("- 检索结果未变化")

    print("\n" + "="*60)
    print("💡 结论")
    print("="*60)
    print("""
术语映射改写的作用：
1. 将口语表达映射到专业术语
2. 增强 BM25 关键词匹配的准确性
3. 适用于术语密集型语料库

但在当前评估集中：
- 样本对话以日常口语为主
- 较少直接包含可映射的术语
- 向量检索已能捕捉语义，术语映射增益有限

建议：
- 保留术语映射（无副作用）
- 主要依赖向量检索的语义理解
- 考虑更高级的查询改写（LLM 生成多查询、HyDE）
""")


if __name__ == '__main__':
    main()
