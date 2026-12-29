#!/usr/bin/env python3
"""测量 Reranker 的延迟"""
import sys
import time
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


def main():
    print("="*60)
    print("Reranker 延迟测试")
    print("="*60)

    # 加载检索器
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    print(f"索引加载完成：{len(retriever.chunks)} chunks\n")

    # 测试查询
    test_queries = [
        "对方回复变慢了，消息也变短了",
        "女生说最近很忙没时间",
        "聊天总是被当成好人",
        "约她出来玩被拒绝了",
        "她突然不回消息了"
    ]

    print("测试场景：5 个查询，每个查询检索 3 次取平均值\n")

    # 1. 测试无 Rerank 的延迟
    print("【1】无 Rerank（Hybrid RRF）")
    print("-" * 60)

    original_reranker = retriever.reranker_model
    retriever.reranker_model = None

    latencies_no_rerank = []
    for query in test_queries:
        times = []
        for _ in range(3):
            start = time.time()
            results = retriever.retrieve(query, top_k=5)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)

        avg_time = sum(times) / len(times)
        latencies_no_rerank.append(avg_time)
        print(f"  查询: {query[:30]:<30} 平均: {avg_time:.1f}ms")

    avg_no_rerank = sum(latencies_no_rerank) / len(latencies_no_rerank)
    print(f"\n平均延迟（无 Rerank）: {avg_no_rerank:.1f}ms\n")

    # 2. 测试有 Rerank 的延迟
    retriever.reranker_model = original_reranker

    print("【2】有 Rerank（Hybrid + Rerank）")
    print("-" * 60)

    latencies_with_rerank = []
    for query in test_queries:
        times = []
        for _ in range(3):
            start = time.time()
            results = retriever.retrieve(query, top_k=5)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)

        avg_time = sum(times) / len(times)
        latencies_with_rerank.append(avg_time)
        print(f"  查询: {query[:30]:<30} 平均: {avg_time:.1f}ms")

    avg_with_rerank = sum(latencies_with_rerank) / len(latencies_with_rerank)
    print(f"\n平均延迟（有 Rerank）: {avg_with_rerank:.1f}ms\n")

    # 3. 对比
    print("="*60)
    print("📊 对比结果")
    print("="*60)

    rerank_overhead = avg_with_rerank - avg_no_rerank

    print(f"\n无 Rerank（Hybrid RRF）: {avg_no_rerank:.1f}ms")
    print(f"有 Rerank（Hybrid + Rerank）: {avg_with_rerank:.1f}ms")
    print(f"Rerank 开销: {rerank_overhead:.1f}ms ({rerank_overhead/avg_no_rerank*100:.1f}%)\n")

    # 质量 vs 延迟权衡
    print("="*60)
    print("⚖️  质量 vs 延迟权衡")
    print("="*60)

    recall_gain = 0.6383 - 0.535  # Hybrid+Rerank vs Hybrid
    mrr_gain = 0.861 - 0.717

    print(f"\nRerank 带来的收益：")
    print(f"  Recall@5: +{recall_gain:.4f} (+{recall_gain/0.535*100:.1f}%)")
    print(f"  MRR: +{mrr_gain:.4f} (+{mrr_gain/0.717*100:.1f}%)")

    print(f"\nRerank 的代价：")
    print(f"  延迟增加: +{rerank_overhead:.1f}ms")
    print(f"  相对增幅: +{rerank_overhead/avg_no_rerank*100:.1f}%")

    print(f"\n性价比：")
    print(f"  每 1ms 延迟换取 Recall 提升: {recall_gain/rerank_overhead*1000:.4f}")
    print(f"  每 1ms 延迟换取 MRR 提升: {mrr_gain/rerank_overhead*1000:.4f}")

    # 保存结果
    import json
    results = {
        'no_rerank_ms': avg_no_rerank,
        'with_rerank_ms': avg_with_rerank,
        'rerank_overhead_ms': rerank_overhead,
        'rerank_overhead_percent': rerank_overhead/avg_no_rerank*100,
        'recall_gain': recall_gain,
        'mrr_gain': mrr_gain,
        'quality_metrics': {
            'no_rerank': {'recall': 0.535, 'mrr': 0.717},
            'with_rerank': {'recall': 0.6383, 'mrr': 0.861}
        }
    }

    output_file = PROJECT_ROOT / 'data' / 'evaluation' / 'rerank_latency.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 结果已保存：{output_file}")


if __name__ == '__main__':
    main()
