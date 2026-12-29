#!/usr/bin/env python3
"""
快速伪标注 - 基于检索分数生成伪标签
用于快速测试评估框架，不依赖 LLM
"""
import json
import sys
from pathlib import Path
from typing import List, Dict
from datetime import datetime
import pickle

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.hybrid_retriever import HybridRetriever

EXISTING_SAMPLES_PATH = project_root / "data/evaluation/auto_annotations.json"
OUTPUT_PATH = project_root / "data/evaluation/pseudo_annotated_100.json"
VECTORSTORE_PATH = project_root / "data/vectorstore"


def load_existing_samples() -> List[str]:
    """加载已有的样本问题"""
    with open(EXISTING_SAMPLES_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    seen_queries = set()
    queries = []
    for anno in data['annotations']:
        query = anno['query']
        if query not in seen_queries:
            seen_queries.add(query)
            queries.append(query)

    print(f"✓ 加载已有样本 {len(queries)} 条")
    return queries


def pseudo_annotate(retriever: HybridRetriever, queries: List[str], top_k: int = 20) -> List[Dict]:
    """伪标注：基于检索分数判定相关性"""
    annotations = []

    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] 标注: {query[:50]}...")

        # 召回 top-k
        results = retriever.retrieve(query, top_k=top_k)

        # 基于检索分数生成伪标签
        # 规则：RRF 分数 > 0.02 为相关 (score >= 2)
        chunk_annotations = []
        relevant_chunks = []

        for rank, result in enumerate(results, 1):
            # 伪标签：检索分数越高，相关性越高
            retrieval_score = result['score']
            if retrieval_score > 0.025:
                relevance_score = 3  # 高相关
            elif retrieval_score > 0.015:
                relevance_score = 2  # 相关
            elif retrieval_score > 0.008:
                relevance_score = 1  # 弱相关
            else:
                relevance_score = 0  # 不相关

            chunk_annotations.append({
                "chunk_id": result['chunk_id'],
                "lesson_id": result['metadata'].get('lesson_id', ''),
                "lesson_topic": result['metadata'].get('lesson_topic', ''),
                "retrieval_rank": rank,
                "retrieval_score": retrieval_score,
                "relevance_score": relevance_score,
                "relevance_reason": "pseudo_label_based_on_retrieval_score"
            })

            if relevance_score >= 2:
                relevant_chunks.append(result['chunk_id'])

        annotations.append({
            "sample_id": f"sample_{i:03d}",
            "query": query,
            "source": "existing",
            "retrieved_chunks": chunk_annotations,
            "relevant_chunks": relevant_chunks,
            "annotated_at": datetime.now().isoformat()
        })

    return annotations


def save_annotations(annotations: List[Dict], output_path: Path):
    """保存标注结果"""
    output_data = {
        "total": len(annotations),
        "method": "pseudo_label",
        "description": "基于检索分数的伪标签（RRF > 0.02 为相关）",
        "created_at": datetime.now().isoformat(),
        "annotations": annotations
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 标注完成！保存路径: {output_path}")

    # 统计
    total_retrieved = sum(len(a['retrieved_chunks']) for a in annotations)
    total_relevant = sum(len(a['relevant_chunks']) for a in annotations)

    print(f"\n📊 标注统计：")
    print(f"   样本总数: {len(annotations)}")
    print(f"   召回 chunks: {total_retrieved}")
    print(f"   相关 chunks (score>=2): {total_relevant}")
    print(f"   平均相关率: {total_relevant/total_retrieved*100:.1f}%")


def main():
    # 初始化检索器
    print("加载检索索引...")
    retriever = HybridRetriever(
        vectorstore_path=VECTORSTORE_PATH,
        use_reranker=False,  # 原始召回
        use_faiss=True,
    )

    chunks_file = project_root / "data/chunks/all_chunks.pkl"
    with open(chunks_file, 'rb') as f:
        chunks = pickle.load(f)

    retriever.build_index(chunks)
    print(f"✓ 索引构建完成，共 {len(chunks)} 个 chunks\n")

    # 加载样本
    queries = load_existing_samples()

    # 伪标注
    annotations = pseudo_annotate(retriever, queries, top_k=20)

    # 保存
    save_annotations(annotations, OUTPUT_PATH)


if __name__ == "__main__":
    main()
