#!/usr/bin/env python3
"""检索质量评估脚本 (使用自动标注)"""
import json
import sys
import pickle
import math
from pathlib import Path
from typing import List, Dict

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


class RetrievalEvaluator:
    def __init__(self, retrieval_config: Dict):
        self.config = retrieval_config
        vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
        self.retriever = HybridRetriever(vectorstore_path=vectorstore_path)
        self._load_index()
        self.auto_annotations = self._load_auto_annotations()

    def _load_index(self):
        bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
        print("加载索引...")
        with open(bm25_file, 'rb') as f:
            data = pickle.load(f)
            self.retriever.bm25_index = data['bm25_index']
            self.retriever.chunks = data['chunks']
        print(f"索引加载完成：{len(self.retriever.chunks)} chunks")

    def _load_auto_annotations(self):
        anno_file = PROJECT_ROOT / 'data' / 'evaluation' / 'auto_annotations.json'
        if anno_file.exists():
            with open(anno_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                annos = {a['sample_id']: a['relevant_lessons'] for a in data['annotations']}
                print(f"已加载 {len(annos)} 个自动标注\n")
                return annos
        return {}

    def evaluate_sample(self, sample: Dict) -> Dict:
        sample_id = sample['id']

        # 只评估有标注的样本
        if sample_id not in self.auto_annotations:
            return {'sample_id': sample_id, 'success': False, 'skip': True}

        conversation = sample['conversation']
        query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

        try:
            retrieved_chunks = self.retriever.retrieve(query, top_k=self.config.get('top_k', 5))
        except Exception as e:
            return {'sample_id': sample_id, 'success': False, 'error': str(e)}

        retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]
        retrieved_lessons = [l for l in retrieved_lessons if l]  # 过滤空值

        relevant_lessons = self.auto_annotations[sample_id]
        metrics = self._calculate_metrics(retrieved_lessons, relevant_lessons, k=self.config.get('top_k', 5))

        return {
            'sample_id': sample_id,
            'success': True,
            'retrieved_lessons': retrieved_lessons,
            'relevant_lessons': relevant_lessons,
            **metrics
        }

    def _calculate_metrics(self, retrieved: List[str], relevant: List[str], k: int) -> Dict:
        if not relevant:
            return {'recall_at_k': 0.0, 'mrr': 0.0, 'ndcg_at_k': 0.0, 'hit_at_k': 0}

        retrieved_top_k = retrieved[:k]
        hits = sum(1 for doc_id in retrieved_top_k if doc_id in relevant)
        recall_at_k = hits / len(relevant)

        mrr = 0.0
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                mrr = 1.0 / rank
                break

        dcg = 0.0
        for rank, doc_id in enumerate(retrieved_top_k, start=1):
            relevance = 1 if doc_id in relevant else 0
            dcg += relevance / math.log2(rank + 1)

        ideal_relevant_count = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_relevant_count))
        ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

        return {
            'recall_at_k': recall_at_k,
            'mrr': mrr,
            'ndcg_at_k': ndcg_at_k,
            'hit_at_k': hits
        }

    def evaluate_dataset(self, dataset_path: Path) -> Dict:
        print(f"加载数据集：{dataset_path}")

        samples = []
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                samples.append(json.loads(line))

        # 只评估有标注的样本
        samples = [s for s in samples if s['id'] in self.auto_annotations]

        print(f"样本数：{len(samples)}")
        print(f"检索配置：{self.config}\n")

        results = []
        for i, sample in enumerate(samples, 1):
            print(f"[{i}/{len(samples)}] {sample['id']}...", end=" ")
            result = self.evaluate_sample(sample)
            results.append(result)

            if result['success']:
                print(f"✓ Recall={result['recall_at_k']:.2f}, MRR={result['mrr']:.2f}")
            else:
                print(f"✗")

        successful_results = [r for r in results if r['success']]

        if not successful_results:
            return {'success': False}

        avg_metrics = {
            'recall_at_k': sum(r['recall_at_k'] for r in successful_results) / len(successful_results),
            'mrr': sum(r['mrr'] for r in successful_results) / len(successful_results),
            'ndcg_at_k': sum(r['ndcg_at_k'] for r in successful_results) / len(successful_results),
            'avg_hit_at_k': sum(r['hit_at_k'] for r in successful_results) / len(successful_results)
        }

        return {
            'success': True,
            'config': self.config,
            'total_samples': len(samples),
            'successful_samples': len(successful_results),
            'failed_samples': len(results) - len(successful_results),
            'metrics': avg_metrics,
            'detailed_results': results
        }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='data/evaluation/evaluation_dataset.jsonl')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', default='data/evaluation/retrieval_quality.json')
    args = parser.parse_args()

    config = {'strategy': 'hybrid', 'use_rerank': True, 'top_k': args.top_k}
    evaluator = RetrievalEvaluator(config)

    dataset_path = PROJECT_ROOT / args.dataset
    summary = evaluator.evaluate_dataset(dataset_path)

    if summary['success']:
        print("\n" + "="*60)
        print("📊 评估结果")
        print("="*60)
        print(f"总样本数：{summary['total_samples']}")
        print(f"成功：{summary['successful_samples']}, 失败：{summary['failed_samples']}\n")
        metrics = summary['metrics']
        print(f"Recall@{config['top_k']}: {metrics['recall_at_k']:.4f}")
        print(f"MRR: {metrics['mrr']:.4f}")
        print(f"nDCG@{config['top_k']}: {metrics['ndcg_at_k']:.4f}")
        print(f"平均命中数: {metrics['avg_hit_at_k']:.2f}\n")

        output_path = PROJECT_ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"✅ 结果已保存：{output_path}")


if __name__ == '__main__':
    main()
