#!/usr/bin/env python3
"""测试查询改写（术语映射）的影响"""
import sys
import pickle
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


# 术语映射表
TERM_MAPPING = {
    # 口语 -> 专业术语
    "回复慢": "反感窗口",
    "回消息慢": "反感窗口",
    "不理我": "反感窗口",
    "敷衍": "反感窗口",
    "冷淡": "反感窗口",

    "主动找我": "好感窗口",
    "回复快": "好感窗口",
    "聊得来": "好感窗口",

    "测试我": "废物测试",
    "无理取闹": "废物测试",
    "刁难": "废物测试",

    "舔狗": "需求感过高",
    "太主动": "需求感过高",
    "追太紧": "需求感过高",

    "高冷": "高价值展示",
    "不在乎": "低需求感",
}


def apply_query_rewrite(query: str) -> str:
    """应用术语映射"""
    rewritten = query
    for colloquial, formal in TERM_MAPPING.items():
        if colloquial in query:
            rewritten = rewritten.replace(colloquial, f"{colloquial}({formal})")
    return rewritten


def calculate_metrics(retrieved_lessons, relevant_lessons, k=5):
    """计算评估指标"""
    if not relevant_lessons:
        return {'recall': 0, 'mrr': 0, 'hits': 0}

    retrieved_top_k = retrieved_lessons[:k]
    hits = sum(1 for l in retrieved_top_k if l in relevant_lessons)
    recall = hits / len(relevant_lessons)

    mrr = 0
    for rank, l in enumerate(retrieved_lessons, start=1):
        if l in relevant_lessons:
            mrr = 1.0 / rank
            break

    return {'recall': recall, 'mrr': mrr, 'hits': hits}


def main():
    print("="*60)
    print("查询改写（术语映射）影响测试")
    print("="*60)

    # 加载检索器
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    print(f"索引加载完成：{len(retriever.chunks)} chunks\n")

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

    # 实验 1: 无查询改写
    print("【实验 1】无查询改写")
    print("-" * 60)

    results_no_rewrite = {'recall': [], 'mrr': []}

    for sample in samples:
        conversation = sample['conversation']
        query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

        retrieved_chunks = retriever.retrieve(query, top_k=5)
        retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]
        retrieved_lessons = [l for l in retrieved_lessons if l]

        relevant_lessons = auto_annotations[sample['id']]
        metrics = calculate_metrics(retrieved_lessons, relevant_lessons, k=5)

        results_no_rewrite['recall'].append(metrics['recall'])
        results_no_rewrite['mrr'].append(metrics['mrr'])

    avg_recall_no_rewrite = sum(results_no_rewrite['recall']) / len(results_no_rewrite['recall'])
    avg_mrr_no_rewrite = sum(results_no_rewrite['mrr']) / len(results_no_rewrite['mrr'])

    print(f"Recall@5: {avg_recall_no_rewrite:.4f}")
    print(f"MRR: {avg_mrr_no_rewrite:.4f}\n")

    # 实验 2: 有查询改写（术语映射）
    print("【实验 2】有查询改写（术语映射）")
    print("-" * 60)

    results_with_rewrite = {'recall': [], 'mrr': []}
    rewrite_count = 0

    for sample in samples:
        conversation = sample['conversation']
        query = " ".join([f"{m['sender']}：{m['content']}" for m in conversation])

        # 应用术语映射
        rewritten_query = apply_query_rewrite(query)
        if rewritten_query != query:
            rewrite_count += 1

        retrieved_chunks = retriever.retrieve(rewritten_query, top_k=5)
        retrieved_lessons = [c.get('metadata', {}).get('lesson_id', '') for c in retrieved_chunks]
        retrieved_lessons = [l for l in retrieved_lessons if l]

        relevant_lessons = auto_annotations[sample['id']]
        metrics = calculate_metrics(retrieved_lessons, relevant_lessons, k=5)

        results_with_rewrite['recall'].append(metrics['recall'])
        results_with_rewrite['mrr'].append(metrics['mrr'])

    avg_recall_with_rewrite = sum(results_with_rewrite['recall']) / len(results_with_rewrite['recall'])
    avg_mrr_with_rewrite = sum(results_with_rewrite['mrr']) / len(results_with_rewrite['mrr'])

    print(f"Recall@5: {avg_recall_with_rewrite:.4f}")
    print(f"MRR: {avg_mrr_with_rewrite:.4f}")
    print(f"触发改写: {rewrite_count}/{len(samples)} ({rewrite_count/len(samples)*100:.1f}%)\n")

    # 对比
    print("="*60)
    print("📊 对比结果")
    print("="*60)

    recall_diff = avg_recall_with_rewrite - avg_recall_no_rewrite
    mrr_diff = avg_mrr_with_rewrite - avg_mrr_no_rewrite

    print(f"\n无改写: Recall@5={avg_recall_no_rewrite:.4f}, MRR={avg_mrr_no_rewrite:.4f}")
    print(f"有改写: Recall@5={avg_recall_with_rewrite:.4f}, MRR={avg_mrr_with_rewrite:.4f}")
    print(f"改进: Recall {recall_diff:+.4f} ({recall_diff/avg_recall_no_rewrite*100:+.1f}%), MRR {mrr_diff:+.4f} ({mrr_diff/avg_mrr_no_rewrite*100:+.1f}%)")

    # 保存结果
    results = {
        'no_rewrite': {
            'recall_at_5': avg_recall_no_rewrite,
            'mrr': avg_mrr_no_rewrite
        },
        'with_rewrite': {
            'recall_at_5': avg_recall_with_rewrite,
            'mrr': avg_mrr_with_rewrite,
            'trigger_rate': rewrite_count / len(samples)
        },
        'improvement': {
            'recall_diff': recall_diff,
            'mrr_diff': mrr_diff,
            'recall_pct': recall_diff/avg_recall_no_rewrite*100 if avg_recall_no_rewrite > 0 else 0,
            'mrr_pct': mrr_diff/avg_mrr_no_rewrite*100 if avg_mrr_no_rewrite > 0 else 0
        }
    }

    output_file = PROJECT_ROOT / 'data' / 'evaluation' / 'query_rewrite_impact.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 结果已保存：{output_file}")

    # 分析
    if recall_diff > 0.01:
        print(f"\n💡 查询改写有正向作用（+{recall_diff:.4f} Recall）")
    elif recall_diff < -0.01:
        print(f"\n⚠️  查询改写有负面影响（{recall_diff:.4f} Recall）")
    else:
        print(f"\n➡️  查询改写影响不明显（{recall_diff:.4f} Recall）")


if __name__ == '__main__':
    main()
