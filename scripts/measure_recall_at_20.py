#!/usr/bin/env python3
"""测量 Recall@20（精排上限）"""
import json
import sys
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


def main():
    print("="*60)
    print("Recall@20 测试（精排上限）")
    print("="*60)

    # 加载检索器
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    print(f"索引加载完成\n")

    # 加载标注
    anno_file = PROJECT_ROOT / 'data' / 'evaluation' / 'auto_annotations.json'
    with open(anno_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        auto_annotations = {a['sample_id']: a['relevant_lessons'] for a in data['annotations']}

    # 加载样本
    dataset_path = PROJECT_ROOT / 'data' / 'evaluation' / 'evaluation_dataset.jsonl'
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    samples = [s for s in samples if s['id'] in auto_annotations]

    print(f"评估样本数: {len(samples)}\n")

    # 测试不同 top_k
    for top_k in [5, 10, 20]:
        print(f"{'='*60}")
        print(f"Top-{top_k}")
        print(f"{'='*60}")

        recall_scores = []
        hit_counts = []

        for sample in samples:
            conversation = sample['conversation']
            query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

            # 检索
            retrieved_chunks = retriever.retrieve(query, top_k=top_k)
            retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]
            retrieved_lessons = [l for l in retrieved_lessons if l]

            relevant_lessons = auto_annotations[sample['id']]

            # 计算指标
            hits = sum(1 for l in retrieved_lessons[:top_k] if l in relevant_lessons)
            recall = hits / len(relevant_lessons) if relevant_lessons else 0

            recall_scores.append(recall)
            hit_counts.append(hits)

        # 汇总
        avg_recall = sum(recall_scores) / len(recall_scores)
        avg_hits = sum(hit_counts) / len(hit_counts)
        hit_rate = sum(1 for h in hit_counts if h > 0) / len(hit_counts)

        print(f"Recall@{top_k}: {avg_recall:.4f}")
        print(f"Hit@{top_k}: {hit_rate:.4f} ({hit_rate*100:.1f}%)")
        print(f"平均命中数: {avg_hits:.2f}\n")

    print("="*60)
    print("💡 分析")
    print("="*60)
    print("""
Recall@20 的意义：
- 表示 Reranker 的候选池质量
- 决定候选裁剪的空间
- 如果 Recall@20 远高于 Recall@5，说明排序是关键
- 如果 Recall@20 接近 Recall@5，说明召回是瓶颈

候选裁剪建议：
- 如果 Recall@20 > 0.70，可以尝试 20→10
- 如果 Recall@10 接近 Recall@20，可以直接裁剪到 10
""")


if __name__ == '__main__':
    main()
