#!/usr/bin/env python3
"""
快速性能测试 - 获取关键指标的简单测试

不依赖完整的系统，只测试核心组件
"""
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def test_retrieval_basic():
    """测试基本检索性能"""
    print("=== 检索性能测试 ===\n")

    from src.retrieval.hybrid_retriever import HybridRetriever
    import pickle

    # 初始化
    print("初始化 HybridRetriever...")
    t0 = time.perf_counter()
    vectorstore_path = ROOT / "data" / "vectorstore"
    retriever = HybridRetriever(vectorstore_path=vectorstore_path, use_reranker=True)

    # 加载 chunks 和索引
    print("加载 chunks...")
    chunks_file = ROOT / "data" / "chunks" / "all_chunks.pkl"
    with open(chunks_file, 'rb') as f:
        chunks = pickle.load(f)

    # 加载 BM25 索引
    print("加载 BM25 索引...")
    bm25_file = ROOT / "data" / "vectorstore" / "bm25_index.pkl"
    with open(bm25_file, 'rb') as f:
        bm25_data = pickle.load(f)
        retriever.chunks = bm25_data['chunks']
        retriever.bm25_index = bm25_data['bm25_index']

    # 加载 Faiss 索引
    print("加载 Faiss 索引...")
    retriever.load_dense_index()

    init_time = time.perf_counter() - t0
    print(f"✓ 初始化耗时: {init_time*1000:.1f}ms\n")

    # 测试单次查询
    query = "女生回复很慢，消息也变短了，怎么办？"

    print(f"查询: {query}")
    print(f"Chunk 总数: {len(retriever.chunks)}\n")

    # 预热
    _ = retriever.retrieve(query, top_k=5)

    # 测试 5 次取平均
    times = []
    for i in range(5):
        t0 = time.perf_counter()
        results = retriever.retrieve(query, top_k=5)
        elapsed = (time.perf_counter() - t0) * 1000
        times.append(elapsed)

    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)

    print(f"单次检索耗时（5 次测试）:")
    print(f"  平均: {avg_time:.1f}ms")
    print(f"  最小: {min_time:.1f}ms")
    print(f"  最大: {max_time:.1f}ms")
    print(f"  返回结果数: {len(results)}\n")

    # 检查优化开关
    print(f"优化状态:")
    print(f"  - 使用 Reranker: {retriever.use_reranker}")
    print(f"  - Smart Rerank: {retriever.smart_rerank}")
    print(f"  - Faiss 索引: {retriever.faiss_index is not None}")

    # 统计信息
    if hasattr(retriever, 'stats'):
        print(f"\n检索统计:")
        for key, value in retriever.stats.items():
            print(f"  - {key}: {value}")

    return {
        "init_time_ms": init_time * 1000,
        "avg_retrieve_ms": avg_time,
        "min_retrieve_ms": min_time,
        "max_retrieve_ms": max_time,
        "num_chunks": len(retriever.chunks),
        "faiss_enabled": retriever.faiss_index is not None,
    }


def test_encoding_speed():
    """测试编码速度"""
    print("\n\n=== 编码速度测试 ===\n")

    from src.retrieval.hybrid_retriever import HybridRetriever
    import numpy as np
    import pickle

    vectorstore_path = ROOT / "data" / "vectorstore"
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    # 加载 BM25 索引（确保模型已初始化）
    bm25_file = ROOT / "data" / "vectorstore" / "bm25_index.pkl"
    with open(bm25_file, 'rb') as f:
        bm25_data = pickle.load(f)
        retriever.chunks = bm25_data['chunks']
        retriever.bm25_index = bm25_data['bm25_index']

    queries = [
        "女生回复很慢怎么办",
        "她越来越冷淡了",
        "要不要主动表白",
    ]

    # 测试逐条编码
    print("逐条编码（3 个查询）:")
    times_loop = []
    for _ in range(10):
        t0 = time.perf_counter()
        for q in queries:
            _ = retriever.embedding_model.encode(q, normalize_embeddings=True)
        elapsed = (time.perf_counter() - t0) * 1000
        times_loop.append(elapsed)

    avg_loop = sum(times_loop) / len(times_loop)
    print(f"  平均耗时: {avg_loop:.1f}ms\n")

    # 测试批量编码
    print("批量编码（3 个查询）:")
    times_batch = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = retriever.embedding_model.encode(queries, normalize_embeddings=True)
        elapsed = (time.perf_counter() - t0) * 1000
        times_batch.append(elapsed)

    avg_batch = sum(times_batch) / len(times_batch)
    print(f"  平均耗时: {avg_batch:.1f}ms\n")

    speedup = avg_loop / avg_batch
    print(f"批量加速比: {speedup:.2f}x")

    return {
        "loop_encoding_ms": avg_loop,
        "batch_encoding_ms": avg_batch,
        "speedup": speedup,
    }


def test_bm25_vs_dense():
    """对比 BM25 和稠密检索速度"""
    print("\n\n=== BM25 vs 稠密检索速度对比 ===\n")

    from src.retrieval.hybrid_retriever import HybridRetriever
    import pickle

    vectorstore_path = ROOT / "data" / "vectorstore"
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    # 加载 BM25 索引和 chunks
    bm25_file = ROOT / "data" / "vectorstore" / "bm25_index.pkl"
    with open(bm25_file, 'rb') as f:
        bm25_data = pickle.load(f)
        retriever.chunks = bm25_data['chunks']
        retriever.bm25_index = bm25_data['bm25_index']

    # 加载 Faiss 索引
    retriever.load_dense_index()

    query = "女生回复很慢"

    # 预热
    _ = retriever._bm25_retrieve(query, top_k=20)
    emb = retriever.embedding_model.encode(query, normalize_embeddings=True)

    # 测试 BM25
    print("BM25 稀疏检索（top 20）:")
    times_bm25 = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = retriever._bm25_retrieve(query, top_k=20)
        elapsed = (time.perf_counter() - t0) * 1000
        times_bm25.append(elapsed)

    avg_bm25 = sum(times_bm25) / len(times_bm25)
    print(f"  平均耗时: {avg_bm25:.2f}ms\n")

    # 测试稠密检索（Chroma 或 Faiss）
    if retriever.faiss_index is not None:
        print("Faiss 稠密检索（top 20）:")
        times_dense = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = retriever._faiss_search(emb, top_k=20)
            elapsed = (time.perf_counter() - t0) * 1000
            times_dense.append(elapsed)
        method = "Faiss"
    else:
        print("Chroma 稠密检索（top 20）:")
        times_dense = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = retriever._chroma_search(emb, top_k=20)
            elapsed = (time.perf_counter() - t0) * 1000
            times_dense.append(elapsed)
        method = "Chroma"

    avg_dense = sum(times_dense) / len(times_dense)
    print(f"  平均耗时: {avg_dense:.2f}ms\n")

    print(f"速度对比: BM25 {avg_bm25:.2f}ms vs {method} {avg_dense:.2f}ms")

    return {
        "bm25_ms": avg_bm25,
        f"{method.lower()}_ms": avg_dense,
        "method": method,
    }


def main():
    print("=" * 70)
    print("Love Advisor 快速性能测试")
    print("=" * 70 + "\n")

    results = {}

    try:
        results["retrieval"] = test_retrieval_basic()
    except Exception as e:
        print(f"检索测试失败: {e}")
        import traceback
        traceback.print_exc()

    try:
        results["encoding"] = test_encoding_speed()
    except Exception as e:
        print(f"编码测试失败: {e}")
        import traceback
        traceback.print_exc()

    try:
        results["bm25_vs_dense"] = test_bm25_vs_dense()
    except Exception as e:
        print(f"BM25 vs 稠密检索测试失败: {e}")
        import traceback
        traceback.print_exc()

    # 保存结果
    import json
    output_dir = ROOT / "data" / "benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "quick_perf_results.json"

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"结果已保存到: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
