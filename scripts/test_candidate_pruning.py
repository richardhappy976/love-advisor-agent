#!/usr/bin/env python3
"""候选裁剪实验：20→10→5"""
import json
import sys
import pickle
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


def calculate_metrics(retrieved_lessons, relevant_lessons, k=5):
    if not relevant_lessons:
        return {'recall': 0, 'mrr': 0}

    hits = sum(1 for l in retrieved_lessons[:k] if l in relevant_lessons)
    recall = hits / len(relevant_lessons)

    mrr = 0
    for rank, l in enumerate(retrieved_lessons, start=1):
        if l in relevant_lessons:
            mrr = 1.0 / rank
            break

    return {'recall': recall, 'mrr': mrr}


def main():
    print("="*60)
    print("候选裁剪实验（20→10→5）")
    print("="*60)

    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    anno_file = PROJECT_ROOT / 'data' / 'evaluation' / 'auto_annotations.json'
    with open(anno_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        auto_annotations = {a['sample_id']: a['relevant_lessons'] for a in data['annotations']}

    dataset_path = PROJECT_ROOT / 'data' / 'evaluation' / 'evaluation_dataset.jsonl'
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    samples = [s for s in samples if s['id'] in auto_annotations][:10]  # 前 10 个样本快速测试

    print(f"测试样本数: {len(samples)}\n")

    # 测试不同 rerank_candidates
    for candidates in [20, 10, 5]:
        print(f"{'='*60}")
        print(f"Rerank Candidates: {candidates}")
        print(f"{'='*60}")

        # 临时修改参数（需要重新初始化）
        retriever.rerank_candidates = candidates

        recall_scores = []
        mrr_scores = []
        latencies = []

        for sample in samples:
            conversation = sample['conversation']
            query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

            start = time.time()
            retrieved_chunks = retriever.retrieve(query, top_k=5)
            latency = (time.time() - start) * 1000

            retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]
            retrieved_lessons = [l for l in retrieved_lessons if l]

            relevant_lessons = auto_annotations[sample['id']]
            metrics = calculate_metrics(retrieved_lessons, relevant_lessons, k=5)

            recall_scores.append(metrics['recall'])
            mrr_scores.append(metrics['mrr'])
            latencies.append(latency)

        avg_recall = sum(recall_scores) / len(recall_scores)
        avg_mrr = sum(mrr_scores) / len(mrr_scores)
        avg_latency = sum(latencies) / len(latencies)

        print(f"Recall@5: {avg_recall:.4f}")
        print(f"MRR: {avg_mrr:.4f}")
        print(f"平均延迟: {avg_latency:.1f}ms\n")

    print("="*60)
    print("💡 结论")
    print("="*60)
    print("比较 20→10 的质量损失和延迟收益")


if __name__ == '__main__':
    main()
