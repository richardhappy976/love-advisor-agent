#!/usr/bin/env python3
"""检索策略消融实验"""
import json
import sys
import pickle
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


def run_single_experiment(exp_name, config_override, samples, auto_annotations):
    """运行单个实验配置"""
    print(f"\n{'='*60}")
    print(f"实验: {exp_name}")
    print(f"{'='*60}")
    print(f"配置: {config_override}\n")

    # 创建检索器
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    # 加载索引
    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    top_k = config_override.get('top_k', 5)

    # 评估
    results = []
    recalls, mrrs, ndcgs = [], [], []

    for i, sample in enumerate(samples, 1):
        sample_id = sample['id']

        if sample_id not in auto_annotations:
            continue

        conversation = sample['conversation']
        query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

        # 根据配置调整检索策略
        strategy = config_override.get('strategy', 'hybrid')

        try:
            if strategy == 'bm25_only':
                # 纯 BM25
                bm25_results = retriever._bm25_retrieve(query, top_k=top_k)
                retrieved_chunks = []
                for chunk_idx, score in bm25_results[:top_k]:
                    chunk = retriever.chunks[chunk_idx]
                    retrieved_chunks.append({
                        'metadata': chunk.metadata,
                        'score': score
                    })

            elif strategy == 'vector_only':
                # 纯向量检索
                query_emb = retriever._encode_queries([query])
                if query_emb is not None:
                    dense_results = retriever._dense_search(query_emb[0], top_k=top_k)
                    retrieved_chunks = []
                    for chunk_idx, score in dense_results[:top_k]:
                        chunk = retriever.chunks[chunk_idx]
                        retrieved_chunks.append({
                            'metadata': chunk.metadata,
                            'score': score
                        })
                else:
                    retrieved_chunks = []

            else:  # hybrid
                retrieved_chunks = retriever.retrieve(query, top_k=top_k)

        except Exception as e:
            print(f"  [{i}/{len(samples)}] {sample_id} ✗ 失败: {e}")
            continue

        # 计算指标
        retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]
        retrieved_lessons = [l for l in retrieved_lessons if l]
        relevant_lessons = auto_annotations[sample_id]

        hits = sum(1 for l in retrieved_lessons[:top_k] if l in relevant_lessons)
        recall = hits / len(relevant_lessons) if relevant_lessons else 0

        mrr = 0
        for rank, l in enumerate(retrieved_lessons, start=1):
            if l in relevant_lessons:
                mrr = 1.0 / rank
                break

        # nDCG
        import math
        dcg = sum((1 if retrieved_lessons[i-1] in relevant_lessons else 0) / math.log2(i+1)
                  for i in range(1, min(len(retrieved_lessons), top_k)+1))
        ideal_count = min(len(relevant_lessons), top_k)
        idcg = sum(1.0 / math.log2(i+2) for i in range(ideal_count))
        ndcg = dcg / idcg if idcg > 0 else 0

        recalls.append(recall)
        mrrs.append(mrr)
        ndcgs.append(ndcg)

        if i % 10 == 0 or i == len(samples):
            print(f"  [{i}/{len(samples)}] 进度: Recall={sum(recalls)/len(recalls):.3f}, MRR={sum(mrrs)/len(mrrs):.3f}")

    # 汇总
    avg_metrics = {
        'recall_at_k': sum(recalls) / len(recalls) if recalls else 0,
        'mrr': sum(mrrs) / len(mrrs) if mrrs else 0,
        'ndcg_at_k': sum(ndcgs) / len(ndcgs) if ndcgs else 0,
    }

    print(f"\n✓ 完成: Recall@{top_k}={avg_metrics['recall_at_k']:.4f}, MRR={avg_metrics['mrr']:.4f}, nDCG@{top_k}={avg_metrics['ndcg_at_k']:.4f}")

    return {
        'experiment': exp_name,
        'config': config_override,
        'sample_count': len(recalls),
        'metrics': avg_metrics,
        'timestamp': datetime.now().isoformat()
    }


def main():
    """运行消融实验"""
    print("="*60)
    print("检索策略消融实验")
    print("="*60)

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

    # 过滤只保留有标注的样本
    samples = [s for s in samples if s['id'] in auto_annotations]
    print(f"\n评估样本数: {len(samples)}\n")

    # 定义 5 种实验配置
    experiments = [
        {
            'name': 'bm25_only',
            'description': '仅 BM25',
            'config': {'strategy': 'bm25_only', 'top_k': 5}
        },
        {
            'name': 'vector_only',
            'description': '仅向量检索',
            'config': {'strategy': 'vector_only', 'top_k': 5}
        },
        {
            'name': 'hybrid_rrf',
            'description': '混合检索（BM25 + Vector + RRF）',
            'config': {'strategy': 'hybrid', 'top_k': 5, 'use_rerank': False}
        },
        {
            'name': 'hybrid_rerank',
            'description': '完整流程（Hybrid + Rerank）',
            'config': {'strategy': 'hybrid', 'top_k': 5, 'use_rerank': True}
        },
        {
            'name': 'hybrid_top10',
            'description': '混合检索 Top-10',
            'config': {'strategy': 'hybrid', 'top_k': 10, 'use_rerank': True}
        },
    ]

    # 运行所有实验
    all_results = []
    for exp in experiments:
        result = run_single_experiment(
            exp_name=exp['name'],
            config_override=exp['config'],
            samples=samples,
            auto_annotations=auto_annotations
        )
        result['description'] = exp['description']
        all_results.append(result)

    # 保存结果
    output_file = PROJECT_ROOT / 'data' / 'evaluation' / 'ablation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total_experiments': len(all_results),
            'sample_count': len(samples),
            'results': all_results,
            'timestamp': datetime.now().isoformat()
        }, f, ensure_ascii=False, indent=2)

    # 生成对比报告
    print(f"\n{'='*60}")
    print("📊 消融实验结果对比")
    print(f"{'='*60}\n")

    print(f"{'实验':<20} {'Recall@5':<12} {'MRR':<12} {'nDCG@5':<12}")
    print("-" * 60)

    for result in all_results:
        name = result['experiment']
        metrics = result['metrics']
        print(f"{name:<20} {metrics['recall_at_k']:<12.4f} {metrics['mrr']:<12.4f} {metrics['ndcg_at_k']:<12.4f}")

    # 找到最佳配置
    best_recall = max(all_results, key=lambda x: x['metrics']['recall_at_k'])
    best_mrr = max(all_results, key=lambda x: x['metrics']['mrr'])
    best_ndcg = max(all_results, key=lambda x: x['metrics']['ndcg_at_k'])

    print("\n" + "="*60)
    print("🏆 最佳配置")
    print("="*60)
    print(f"最高 Recall@5: {best_recall['experiment']} ({best_recall['metrics']['recall_at_k']:.4f})")
    print(f"最高 MRR: {best_mrr['experiment']} ({best_mrr['metrics']['mrr']:.4f})")
    print(f"最高 nDCG@5: {best_ndcg['experiment']} ({best_ndcg['metrics']['ndcg_at_k']:.4f})")

    print(f"\n✅ 结果已保存: {output_file}")


if __name__ == '__main__':
    main()
