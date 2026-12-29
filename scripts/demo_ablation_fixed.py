#!/usr/bin/env python3
"""消融实验演示（Mock 模式）- 简化版"""

import asyncio
import json
import random
import sys
from pathlib import Path
from datetime import datetime
from copy import deepcopy

import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def calculate_text_similarity(text1: str, text2: str) -> float:
    """简单字符级相似度"""
    if not text1 or not text2:
        return 0.0
    tokens1, tokens2 = set(text1), set(text2)
    if not tokens1 or not tokens2:
        return 0.0
    overlap = len(tokens1 & tokens2)
    precision = overlap / len(tokens1)
    recall = overlap / len(tokens2)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def generate_mock_prediction(sample, config):
    """生成 Mock 预测"""
    gt = sample['ground_truth']
    top_k = config['rag'].get('top_k', 5)
    base_acc = min(0.7 + (top_k - 3) * 0.05, 0.95)
    
    random.seed(hash(sample['id'] + str(top_k)))
    
    return {
        'sample_id': sample['id'],
        'success': True,
        'window_state': gt['window_state'] if random.random() < base_acc else '冷淡期',
        'relationship_stage': gt['relationship_stage'] if random.random() < base_acc + 0.1 else '初识',
        'key_insights': gt['key_insights'][:2] + [f"补充{random.randint(1,5)}"] if random.random() < base_acc else ["洞察A", "洞察B"],
        'strategies': {k: v[:int(len(v)*0.7)]+"..." if random.random() < base_acc else f"策略{random.randint(1,10)}" for k,v in gt['strategies'].items()}
    }


def calculate_metrics(samples, predictions):
    """计算指标"""
    n_window = n_stage = sum_insight = sum_strategy = 0
    
    for s, p in zip(samples, predictions):
        if not p.get('success'):
            continue
        gt = s['ground_truth']
        n_window += (p['window_state'] == gt['window_state'])
        n_stage += (p['relationship_stage'] == gt['relationship_stage'])
        sum_insight += calculate_text_similarity(' '.join(p['key_insights']), ' '.join(gt['key_insights']))
        sum_strategy += sum(calculate_text_similarity(p['strategies'][t], gt['strategies'][t]) for t in ['conservative','balanced','aggressive']) / 3
    
    n = len([p for p in predictions if p.get('success')])
    if n == 0:
        return {}
    
    return {
        'window_state_accuracy': n_window / n,
        'relationship_stage_accuracy': n_stage / n,
        'avg_insight_similarity': sum_insight / n,
        'avg_strategy_similarity': sum_strategy / n
    }


async def run_mock_experiment(name, config, output_dir):
    """运行 Mock 实验"""
    print(f"实验: {name}")
    
    # 加载样本
    with open(config['dataset']['path'], 'r') as f:
        samples = [json.loads(line) for line in f]
    
    if config['dataset'].get('sample_limit'):
        samples = samples[:config['dataset']['sample_limit']]
    
    # 生成预测
    predictions = [generate_mock_prediction(s, config) for s in samples]
    
    # 计算指标
    metrics = calculate_metrics(samples, predictions)
    
    # 保存
    exp_dir = output_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    with open(exp_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    return {
        'experiment': name,
        'status': 'success',
        'metrics': metrics,
        'sample_count': len(samples)
    }


def merge_configs(base, override):
    """合并配置"""
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_configs(result[k], v)
        else:
            result[k] = v
    return result


async def main():
    suite_path = Path('configs/ablation/quick_demo.yaml')
    base_path = Path('configs/ablation/base_config.yaml')
    output_dir = Path('data/ablation_demo')
    
    with open(base_path) as f:
        base_config = yaml.safe_load(f)
    with open(suite_path) as f:
        suite = yaml.safe_load(f)
    
    suite_name = suite_path.stem
    suite_dir = output_dir / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    for exp in suite['experiments']:
        config = merge_configs(base_config, exp['config'])
        result = await run_mock_experiment(exp['name'], config, suite_dir)
        results.append(result)
    
    # 保存汇总
    with open(suite_dir / 'summary.json', 'w') as f:
        json.dump({
            'suite': suite_name,
            'results': results,
            'timestamp': datetime.now().isoformat()
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 完成！结果: {suite_dir}")
    
    # 生成报告
    print("\n分析报告:")
    for r in results:
        m = r['metrics']
        print(f"\n{r['experiment']}:")
        print(f"  窗口准确率: {m['window_state_accuracy']*100:.1f}%")
        print(f"  阶段准确率: {m['relationship_stage_accuracy']*100:.1f}%")
        print(f"  洞察相似度: {m['avg_insight_similarity']*100:.1f}%")
        print(f"  策略相似度: {m['avg_strategy_similarity']*100:.1f}%")


if __name__ == '__main__':
    asyncio.run(main())
