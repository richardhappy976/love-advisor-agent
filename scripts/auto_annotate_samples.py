#!/usr/bin/env python3
"""自动标注评估样本的相关文档"""
import json
import sys
import pickle
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever


def load_retriever():
    """加载检索器"""
    vectorstore_path = str(PROJECT_ROOT / 'data' / 'vectorstore')
    retriever = HybridRetriever(vectorstore_path=vectorstore_path)

    # 加载索引
    bm25_file = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
    with open(bm25_file, 'rb') as f:
        data = pickle.load(f)
        retriever.bm25_index = data['bm25_index']
        retriever.chunks = data['chunks']

    return retriever


def build_rich_query(sample):
    """构造丰富的查询（对话 + 关键洞察）"""
    conversation = sample['conversation']
    ground_truth = sample['ground_truth']

    # 对话内容
    conv_text = " ".join([f"{msg['sender']}：{msg['content']}" for msg in conversation])

    # 添加窗口状态和关键洞察
    window_state = ground_truth.get('window_state', '')
    insights = ground_truth.get('key_insights', [])

    # 组合查询
    query_parts = [conv_text]
    if window_state:
        query_parts.append(f"窗口状态：{window_state}")
    if insights:
        query_parts.extend(insights[:2])  # 取前两个洞察

    return " ".join(query_parts)


def auto_annotate_sample(sample, retriever):
    """自动标注单个样本"""
    sample_id = sample['id']

    # 构造查询
    query = build_rich_query(sample)

    # 检索 top 10
    results = retriever.retrieve(query, top_k=10)

    # 提取 lesson_id 并统计
    lesson_ids = []
    for r in results:
        lid = r.get('metadata', {}).get('lesson_id', '')
        if lid and lid not in ['misc-36ji', 'misc-chat', 'misc-opening', 'misc-other']:
            lesson_ids.append(lid)

    # 取 top 5 最频繁的（去重）
    counter = Counter(lesson_ids)
    top_lessons = [lid for lid, _ in counter.most_common(5)]

    return {
        'sample_id': sample_id,
        'query': query[:100] + '...',
        'relevant_lessons': top_lessons,
        'retrieved_lessons': lesson_ids[:10],
        'confidence': 'auto'
    }


def auto_annotate_dataset(sample_limit=30):
    """自动标注数据集"""
    print("加载检索器...")
    retriever = load_retriever()

    print(f"索引已加载：{len(retriever.chunks)} chunks\n")

    # 加载数据集
    dataset_path = PROJECT_ROOT / 'data' / 'evaluation' / 'evaluation_dataset.jsonl'
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    # 选择多样化的样本（覆盖不同场景）
    print("选择多样化样本...")
    selected_samples = []
    scenario_counts = {}

    for sample in samples:
        main_scenario = sample['scenario'].split('-')[0]
        count = scenario_counts.get(main_scenario, 0)

        if count < 4:  # 每个主场景最多 4 个
            selected_samples.append(sample)
            scenario_counts[main_scenario] = count + 1

        if len(selected_samples) >= sample_limit:
            break

    print(f"已选择 {len(selected_samples)} 个样本")
    print(f"场景分布: {dict(scenario_counts)}\n")

    # 自动标注
    annotations = []
    for i, sample in enumerate(selected_samples, 1):
        print(f"[{i}/{len(selected_samples)}] 标注样本 {sample['id']}...", end=" ")

        annotation = auto_annotate_sample(sample, retriever)
        annotations.append(annotation)

        print(f"✓ 相关文档: {len(annotation['relevant_lessons'])} 个")

    # 保存标注结果
    output_path = PROJECT_ROOT / 'data' / 'evaluation' / 'auto_annotations.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'total': len(annotations),
            'method': 'auto',
            'description': '基于混合检索 top 10 结果自动标注',
            'annotations': annotations
        }, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 标注完成！保存到: {output_path}")

    # 统计
    print("\n📊 标注统计:")
    total_relevant = sum(len(a['relevant_lessons']) for a in annotations)
    print(f"  平均相关文档数: {total_relevant / len(annotations):.1f}")

    all_lessons = []
    for a in annotations:
        all_lessons.extend(a['relevant_lessons'])

    print(f"  涉及不同 lesson_id: {len(set(all_lessons))}")
    print(f"  最常见的相关文档:")
    for lid, count in Counter(all_lessons).most_common(10):
        print(f"    {lid}: {count}")

    return annotations


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=30, help='标注样本数')
    args = parser.parse_args()

    auto_annotate_dataset(args.limit)
