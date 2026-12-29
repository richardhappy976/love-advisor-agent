#!/usr/bin/env python3
"""检索策略消融实验 (快速版本 - 复用检索器)"""
import json
import sys
import pickle
import math
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


def calculate_metrics(retrieved_lessons, relevant_lessons, k=5):
    """计算评估指标"""
    if not relevant_lessons:
        return {'recall': 0, 'mrr': 0, 'ndcg': 0, 'hits': 0}

    retrieved_top_k = retrieved_lessons[:k]
    hits = sum(1 for l in retrieved_top_k if l in relevant_lessons)
    recall = hits / len(relevant_lessons)

    mrr = 0
    for rank, l in enumerate(retrieved_lessons, start=1):
        if l in relevant_lessons:
            mrr = 1.0 / rank
            break

    dcg = sum((1 if retrieved_lessons[i-1] in relevant_lessons else 0) / math.log2(i+1)
              for i in range(1, min(len(retrieved_lessons), k)+1))
    ideal_count = min(len(relevant_lessons), k)
    idcg = sum(1.0 / math.log2(i+2) for i in range(ideal_count))
    ndcg = dcg / idcg if idcg > 0 else 0

    return {'recall': recall, 'mrr': mrr, 'ndcg': ndcg, 'hits': hits}


def main():
    print("="*60)
    print("检索策略消融实验 (快速版)")
    print("="*60)

    # 加载检索器（一次性）
    print("\n加载检索器...")
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    print(f"索引加载完成：{len(retriever.chunks)} chunks")

    # 加载数据集
    dataset_path = PROJECT_ROOT / 'data' / 'evaluation' / 'evaluation_dataset.jsonl'
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    # 加载自动标注
    anno_file = PROJECT_ROOT / 'data' / 'evaluation' / 'auto_annotations.json'
    with open(anno_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        auto_annotations = {a['sample_id']: a['relevant_lessons'] for a in data['annotations']}

    samples = [s for s in samples if s['id'] in auto_annotations]
    print(f"评估样本数: {len(samples)}\n")

    # 定义实验
    experiments = [
        ('BM25 Only', 'bm25'),
        ('Vector Only', 'vector'),
        ('Hybrid (RRF)', 'hybrid'),
        ('Hybrid + Rerank', 'hybrid_rerank'),
    ]

    all_results = []

    for exp_name, strategy in experiments:
        print(f"\n{'='*60}")
        print(f"实验: {exp_name}")
        print(f"{'='*60}")

        results = {'recall': [], 'mrr': [], 'ndcg': []}

        for i, sample in enumerate(samples, 1):
            sample_id = sample['id']
            conversation = sample['conversation']
            query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

            # 根据策略检索
            try:
                if strategy == 'bm25':
                    bm25_results = retriever._bm25_retrieve(query, top_k=5)
                    retrieved_lessons = [retriever.chunks[idx].metadata.get('lesson_id', '')
                                        for idx, _ in bm25_results[:5]]

                elif strategy == 'vector':
                    query_emb = retriever._encode_queries([query])
                    if query_emb is not None:
                        dense_results = retriever._dense_search(query_emb[0], top_k=5)
                        retrieved_lessons = [retriever.chunks[idx].metadata.get('lesson_id', '')
                                            for idx, _ in dense_results[:5]]
                    else:
                        retrieved_lessons = []

                elif strategy == 'hybrid':
                    # 混合但不 rerank（需要临时关闭 reranker）
                    original_reranker = retriever.reranker_model
                    retriever.reranker_model = None
                    retrieved_chunks = retriever.retrieve(query, top_k=5)
                    retriever.reranker_model = original_reranker
                    retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]

                else:  # hybrid_rerank
                    retrieved_chunks = retriever.retrieve(query, top_k=5)
                    retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]

                retrieved_lessons = [l for l in retrieved_lessons if l]

            except Exception as e:
                print(f"  [{i}] {sample_id} 失败: {e}")
                continue

            relevant_lessons = auto_annotations[sample_id]
            metrics = calculate_metrics(retrieved_lessons, relevant_lessons, k=5)

            results['recall'].append(metrics['recall'])
            results['mrr'].append(metrics['mrr'])
            results['ndcg'].append(metrics['ndcg'])

            if i % 10 == 0 or i == len(samples):
                avg_r = sum(results['recall']) / len(results['recall'])
                avg_m = sum(results['mrr']) / len(results['mrr'])
                print(f"  [{i}/{len(samples)}] Recall={avg_r:.3f}, MRR={avg_m:.3f}")

        # 汇总
        avg_metrics = {
            'recall_at_5': sum(results['recall']) / len(results['recall']),
            'mrr': sum(results['mrr']) / len(results['mrr']),
            'ndcg_at_5': sum(results['ndcg']) / len(results['ndcg']),
        }

        print(f"\n✓ {exp_name}: Recall@5={avg_metrics['recall_at_5']:.4f}, MRR={avg_metrics['mrr']:.4f}, nDCG@5={avg_metrics['ndcg_at_5']:.4f}")

        all_results.append({
            'experiment': exp_name,
            'strategy': strategy,
            'metrics': avg_metrics,
            'sample_count': len(results['recall'])
        })

    # 保存结果
    output_file = PROJECT_ROOT / 'data' / 'evaluation' / 'ablation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total_experiments': len(all_results),
            'sample_count': len(samples),
            'results': all_results,
            'timestamp': datetime.now().isoformat()
        }, f, ensure_ascii=False, indent=2)

    # 对比报告
    print(f"\n{'='*60}")
    print("📊 消融实验结果对比")
    print(f"{'='*60}\n")

    print(f"{'实验':<20} {'Recall@5':<12} {'MRR':<12} {'nDCG@5':<12}")
    print("-" * 56)

    for result in all_results:
        name = result['experiment']
        m = result['metrics']
        print(f"{name:<20} {m['recall_at_5']:<12.4f} {m['mrr']:<12.4f} {m['ndcg_at_5']:<12.4f}")

    # 计算相对提升
    baseline = all_results[0]  # BM25 作为 baseline
    print(f"\n{'='*60}")
    print("📈 相对 BM25 的提升")
    print(f"{'='*60}\n")

    for result in all_results[1:]:
        name = result['experiment']
        recall_lift = (result['metrics']['recall_at_5'] - baseline['metrics']['recall_at_5']) / baseline['metrics']['recall_at_5'] * 100
        mrr_lift = (result['metrics']['mrr'] - baseline['metrics']['mrr']) / baseline['metrics']['mrr'] * 100
        print(f"{name:<20} Recall: {recall_lift:+.1f}%,  MRR: {mrr_lift:+.1f}%")

    print(f"\n✅ 结果已保存: {output_file}")


if __name__ == '__main__':
    main()
