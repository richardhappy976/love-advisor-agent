#!/usr/bin/env python3
"""
基于 100 条标注样本评估检索质量
计算 Hit@5, Recall@20, MRR, NDCG
"""
import json
import sys
from pathlib import Path
from typing import List, Dict
import numpy as np

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.hybrid_retriever import HybridRetriever

ANNOTATION_PATH = project_root / "data/evaluation/pseudo_annotated_100.json"
VECTORSTORE_PATH = project_root / "data/vectorstore"


class RetrievalEvaluator:
    def __init__(self, annotation_path: Path):
        self.annotations = self.load_annotations(annotation_path)
        self.retriever = None

    def load_annotations(self, path: Path) -> List[Dict]:
        """加载标注数据"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data['annotations']

    def init_retriever(self, use_reranker: bool = True, use_faiss: bool = True):
        """初始化检索器"""
        self.retriever = HybridRetriever(
            vectorstore_path=VECTORSTORE_PATH,
            use_reranker=use_reranker,
            use_faiss=use_faiss,
        )

        print("加载检索索引...")
        import pickle
        chunks_file = project_root / "data/chunks/all_chunks.pkl"
        with open(chunks_file, 'rb') as f:
            chunks = pickle.load(f)
        self.retriever.build_index(chunks)
        print(f"✓ 索引构建完成，共 {len(chunks)} 个 chunks")

    def calculate_hit_at_k(self, retrieved_ids: List[str], relevant_ids: List[str], k: int) -> int:
        """Hit@k：前 k 个结果中至少命中一个相关文档"""
        top_k = retrieved_ids[:k]
        return 1 if any(rid in relevant_ids for rid in top_k) else 0

    def calculate_recall_at_k(self, retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
        """Recall@k：前 k 个结果中召回的相关文档比例"""
        if not relevant_ids:
            return 0.0
        top_k = retrieved_ids[:k]
        hits = sum(1 for rid in top_k if rid in relevant_ids)
        return hits / len(relevant_ids)

    def calculate_mrr(self, retrieved_ids: List[str], relevant_ids: List[str]) -> float:
        """MRR：第一个相关文档的倒数排名"""
        for rank, rid in enumerate(retrieved_ids, 1):
            if rid in relevant_ids:
                return 1.0 / rank
        return 0.0

    def calculate_ndcg_at_k(self, retrieved_ids: List[str], relevance_scores: Dict[str, int], k: int) -> float:
        """NDCG@k：考虑相关性分数的排序质量"""
        # DCG
        dcg = 0.0
        for rank, rid in enumerate(retrieved_ids[:k], 1):
            rel = relevance_scores.get(rid, 0)
            dcg += (2 ** rel - 1) / np.log2(rank + 1)

        # IDCG（理想排序）
        ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]
        idcg = sum((2 ** rel - 1) / np.log2(rank + 1) for rank, rel in enumerate(ideal_scores, 1))

        return dcg / idcg if idcg > 0 else 0.0

    def evaluate_sample(self, annotation: Dict, top_k: int = 20) -> Dict:
        """评估单个样本"""
        query = annotation['query']
        relevant_chunk_ids = annotation['relevant_chunks']  # score >= 2

        # 构建 relevance_scores 字典（chunk_id -> score）
        relevance_scores = {}
        for chunk_anno in annotation['retrieved_chunks']:
            relevance_scores[chunk_anno['chunk_id']] = chunk_anno['relevance_score']

        # 检索
        results = self.retriever.retrieve(query, top_k=top_k)
        retrieved_ids = [r['chunk_id'] for r in results]

        # 计算指标
        metrics = {
            "hit@5": self.calculate_hit_at_k(retrieved_ids, relevant_chunk_ids, k=5),
            "recall@5": self.calculate_recall_at_k(retrieved_ids, relevant_chunk_ids, k=5),
            "recall@10": self.calculate_recall_at_k(retrieved_ids, relevant_chunk_ids, k=10),
            "recall@20": self.calculate_recall_at_k(retrieved_ids, relevant_chunk_ids, k=20),
            "mrr": self.calculate_mrr(retrieved_ids, relevant_chunk_ids),
            "ndcg@5": self.calculate_ndcg_at_k(retrieved_ids, relevance_scores, k=5),
            "ndcg@10": self.calculate_ndcg_at_k(retrieved_ids, relevance_scores, k=10),
        }

        return metrics

    def evaluate_all(self, top_k: int = 20) -> Dict:
        """评估所有样本"""
        all_metrics = []

        print(f"\n开始评估 {len(self.annotations)} 条样本...\n")

        for i, annotation in enumerate(self.annotations, 1):
            if not annotation['relevant_chunks']:
                print(f"[{i}/{len(self.annotations)}] 跳过（无相关文档）")
                continue

            metrics = self.evaluate_sample(annotation, top_k=top_k)
            all_metrics.append(metrics)

            if i % 10 == 0:
                print(f"[{i}/{len(self.annotations)}] 已评估")

        # 汇总统计
        avg_metrics = {}
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics]
            avg_metrics[key] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "median": np.median(values),
            }

        return avg_metrics

    def print_results(self, metrics: Dict, config_name: str = "默认配置"):
        """打印评估结果"""
        print(f"\n{'='*60}")
        print(f"📊 检索质量评估结果 - {config_name}")
        print(f"{'='*60}\n")

        # 核心指标
        print("核心指标：")
        for metric_name in ["hit@5", "recall@5", "recall@10", "recall@20", "mrr"]:
            stats = metrics[metric_name]
            print(f"  {metric_name:12s}: {stats['mean']:.3f} ± {stats['std']:.3f} (median: {stats['median']:.3f})")

        print("\n排序质量：")
        for metric_name in ["ndcg@5", "ndcg@10"]:
            stats = metrics[metric_name]
            print(f"  {metric_name:12s}: {stats['mean']:.3f} ± {stats['std']:.3f}")

    def save_results(self, metrics: Dict, output_path: Path, config: Dict):
        """保存评估结果"""
        result = {
            "config": config,
            "metrics": metrics,
            "evaluated_at": str(Path(__file__).parent.parent / "scripts")
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 结果已保存: {output_path}")


def main():
    """主流程"""
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(description="评估检索质量")
    parser.add_argument(
        "--annotation-file",
        type=str,
        default=str(ANNOTATION_PATH),
        help="标注文件路径"
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="禁用 Reranker"
    )
    parser.add_argument(
        "--no-faiss",
        action="store_true",
        help="禁用 Faiss"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件路径"
    )

    args = parser.parse_args()

    # 配置
    config = {
        "use_reranker": not args.no_rerank,
        "use_faiss": not args.no_faiss,
        "annotation_file": args.annotation_file,
        "evaluated_at": datetime.now().isoformat()
    }

    config_name = []
    if config['use_reranker']:
        config_name.append("Rerank")
    if config['use_faiss']:
        config_name.append("Faiss")
    config_name = "+".join(config_name) if config_name else "Baseline"

    # 评估
    evaluator = RetrievalEvaluator(Path(args.annotation_file))
    evaluator.init_retriever(
        use_reranker=config['use_reranker'],
        use_faiss=config['use_faiss']
    )

    metrics = evaluator.evaluate_all(top_k=20)
    evaluator.print_results(metrics, config_name=config_name)

    # 保存结果
    if args.output:
        evaluator.save_results(metrics, Path(args.output), config)


if __name__ == "__main__":
    main()
