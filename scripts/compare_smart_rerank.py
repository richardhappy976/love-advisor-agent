#!/usr/bin/env python3
"""条件精排（Smart Rerank）对比实验
对比 smart_rerank=True/False 的 MRR 和 Rerank 调用率
"""
import json
import sys
import pickle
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


def run_experiment(smart_rerank: bool, samples, auto_annotations):
    """运行单个实验配置"""
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(
        vectorstore_path=vectorstore_path,
        smart_rerank=smart_rerank,
        use_reranker=True
    )

    # 加载索引
    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
