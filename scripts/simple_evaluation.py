#!/usr/bin/env python3
"""
简化评估脚本 - 直接评估检索性能

不依赖完整系统，只测试检索层性能
"""
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever

def generate_test_queries():
    """生成测试查询集（从 chunks 标题中提取）"""
    vectorstore_path = ROOT / "data" / "vectorstore"
    retriever = HybridRetriever(vectorstore_path=vectorstore_path, use_reranker=True)

    # 从 chunks 提取标题作为查询
    queries = []
    seen_titles = set()

    for chunk in retriever.chunks:
        # 提取章节标题
        section_path = chunk.metadata.get("section_path", "")
        if section_path:
            parts = section_path.split(" > ")
            if len(parts) >= 2:
                title = parts[-1].strip()
                if title and title not in seen_titles and len(title) >= 4:
                    seen_titles.add(title)
                    # 将这个 chunk 的 index 作为相关文档
                    query_idx = retriever.chunk_id_to_idx.get(chunk.chunk_id)
                    if query_idx is not None:
                        queries.append({
                            "query": title,
                            "relevant_chunks": [query_idx]
                        })

    print(f"从 chunks 生成了 {len(queries)} 个测试查询")
    return retriever, queries[:50]  # 取前 50 个

def calculate_metrics(results, relevant_chunks, k=5):
    """计算检索指标"""
    # Hit@k: 相关文档是否在前 k 中
    hit = any(idx in relevant_chunks for idx in results[:k])

    # MRR: 第一个相关文档的排名倒数
    mrr = 0.0
    for rank, idx in enumerate(results[:10], 1):
        if idx in relevant_chunks:
            mrr = 1.0 / rank
            break

    return {
        "hit@5": 1.0 if hit else 0.0,
        "mrr@10": mrr
    }

def evaluate_retrieval(retriever, queries):
    """评估检索性能"""
    print("\n=== 检索性能评估 ===\n")

    # 测试不同配置
    configurations = [
        ("BM25 only", lambda q: retriever._bm25_retrieve(q, top_k=20)),
        ("Dense only", lambda q: [(i, s) for i, s in retriever._dense_search(
            retriever.embedding_model.encode(q, normalize_embeddings=True), top_k=20)]),
        ("BM25 + Dense (RRF)", lambda q: [
            (retriever.chunk_id_to_idx[r["chunk_id"]], r["score"])
            for r in retriever._rrf_fusion(
                retriever._bm25_retrieve(q, 20),
                [(i, s) for i, s in retriever._dense_search(
                    retriever.embedding_model.encode(q, normalize_embeddings=True), 20)])
        ]),
        ("Full (with Rerank)", lambda q: retriever.retrieve(q, top_k=5))
    ]

    all_results = {}

    for config_name, retrieve_fn in configurations:
        print(f"\n配置: {config_name}")
        metrics_sum = defaultdict(float)
        times = []

        for query_data in queries:
            query = query_data["query"]
            relevant = query_data["relevant_chunks"]

            # 计时
            t0 = time.perf_counter()
            results = retrieve_fn(query)
            elapsed = (time.perf_counter() - t0) * 1000
            times.append(elapsed)

            # 提取 chunk indices
            if isinstance(results[0], tuple):
                result_indices = [idx for idx, _ in results]
            else:
                result_indices = [
                    retriever.chunk_id_to_idx.get(r.get("chunk_id", ""), -1)
                    for r in results
                ]

            # 计算指标
            metrics = calculate_metrics(result_indices, relevant)
            for k, v in metrics.items():
                metrics_sum[k] += v

        # 平均
        n = len(queries)
        avg_metrics = {k: v / n for k, v in metrics_sum.items()}
        avg_time = sum(times) / len(times)

        all_results[config_name] = {
            "metrics": avg_metrics,
            "avg_time_ms": avg_time
        }

        print(f"  Hit@5:  {avg_metrics['hit@5']:.3f}")
        print(f"  MRR@10: {avg_metrics['mrr@10']:.3f}")
        print(f"  平均耗时: {avg_time:.1f}ms")

    return all_results

def main():
    print("=" * 70)
    print("恋爱军师 - 检索性能评估")
    print("=" * 70)

    # 生成测试查询
    print("\n[1/2] 生成测试查询...")
    retriever, queries = generate_test_queries()

    # 评估检索性能
    print(f"\n[2/2] 评估检索性能（{len(queries)} 个查询）...")
    results = evaluate_retrieval(retriever, queries)

    # 保存结果
    output_dir = ROOT / "data" / "benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "retrieval_eval_results.json"

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "num_queries": len(queries),
            "num_chunks": len(retriever.chunks),
            "results": results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 70}")
    print("评估完成")
    print(f"{'=' * 70}")
    print(f"结果已保存到: {output_file}")

    # 打印对比
    print(f"\n{'=' * 70}")
    print("性能对比总结")
    print(f"{'=' * 70}")
    print(f"{'配置':<25} {'Hit@5':<10} {'MRR@10':<10} {'耗时(ms)':<10}")
    print("-" * 70)
    for config_name, data in results.items():
        metrics = data["metrics"]
        time_ms = data["avg_time_ms"]
        print(f"{config_name:<25} {metrics['hit@5']:<10.3f} {metrics['mrr@10']:<10.3f} {time_ms:<10.1f}")

if __name__ == "__main__":
    main()
