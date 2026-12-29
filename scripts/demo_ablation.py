#!/usr/bin/env python3
"""
消融实验演示（Mock 模式）

使用 Mock 数据快速验证消融实验框架功能，无需实际调用 LLM。
"""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from copy import deepcopy
import random

import yaml

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_base_config(config_path: Path) -> Dict:
    """加载基础配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_experiment_suite(suite_path: Path) -> Dict:
    """加载实验套件配置"""
    with open(suite_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def merge_configs(base: Dict, override: Dict) -> Dict:
    """深度合并配置"""
    result = deepcopy(base)

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value

    return result


def generate_mock_prediction(sample: Dict, config: Dict) -> Dict:
    """生成 Mock 预测（模拟不同配置产生不同结果）"""
    ground_truth = sample['ground_truth']

    # 根据配置生成不同的准确率
    # 模拟：top_k 越大，准确率越高（到一定程度）
    top_k = config['rag'].get('top_k', 5)
    base_accuracy = min(0.7 + (top_k - 3) * 0.05, 0.95)

    # 添加随机性
    random.seed(hash(sample['id'] + str(top_k)))

    # 窗口状态
    if random.random() < base_accuracy:
        window_status = ground_truth['window_status'].copy()
    else:
        window_status = {
            'state': random.choice(['无响应', '礼貌性回复', '有互动意愿', '持续互动']),
            'confidence': random.uniform(0.6, 0.9)
        }

    # 关系阶段
    if random.random() < base_accuracy + 0.1:
        relationship_stage = ground_truth['relationship_stage']
    else:
        relationship_stage = random.choice(['初识阶段', '升温期', '暧昧期', '恋爱期'])

    # 洞察（部分匹配）
    gt_insights = ground_truth['key_insights']
    if random.random() < base_accuracy:
        key_insights = gt_insights[:2] + [f"补充洞察{random.randint(1, 10)}"]
    else:
        key_insights = [f"随机洞察{i}" for i in range(3)]

    # 策略（相似度受配置影响）
    strategies = {}
    for strategy_type in ['conservative', 'balanced', 'aggressive']:
        gt_strategy = ground_truth['strategies'][strategy_type]
        if random.random() < base_accuracy:
            # 高相似度：保留大部分词
            strategies[strategy_type] = gt_strategy[:int(len(gt_strategy) * 0.7)] + f"... [变体{random.randint(1, 5)}]"
        else:
            # 低相似度：完全不同
            strategies[strategy_type] = f"随机策略建议 {random.randint(1, 100)}"

    return {
        'sample_id': sample['id'],
        'success': True,
        'window_status': window_status,
        'relationship_stage': relationship_stage,
        'key_insights': key_insights,
        'strategies': strategies,
        'metadata': {
            'config': {'top_k': top_k},
            'timestamp': datetime.now().isoformat()
        }
    }


async def run_mock_experiment(
    exp_name: str,
    config: Dict,
    output_dir: Path
) -> Dict:
    """运行 Mock 实验"""
    logger.info(f"开始 Mock 实验: {exp_name}")
    start_time = datetime.now()

    try:
        # 加载数据集
        dataset_path = Path(config['dataset']['path'])
        samples = []
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                samples.append(json.loads(line))

        # 限制样本数
        if config['dataset'].get('sample_limit'):
            samples = samples[:config['dataset']['sample_limit']]

        logger.info(f"加载 {len(samples)} 条样本")

        # 生成 Mock 预测
        predictions = []
        for sample in samples:
            pred = generate_mock_prediction(sample, config)
            predictions.append(pred)

        # 计算指标（模拟）
        from demo_evaluation import calculate_metrics
        metrics = calculate_metrics(samples, predictions)

        # 保存结果
        exp_output_dir = output_dir / exp_name
        exp_output_dir.mkdir(parents=True, exist_ok=True)

        if config['output']['save_predictions']:
            pred_path = exp_output_dir / 'predictions.json'
            with open(pred_path, 'w', encoding='utf-8') as f:
                json.dump(predictions, f, ensure_ascii=False, indent=2)

        if config['output']['save_metrics']:
            metrics_path = exp_output_dir / 'metrics.json'
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)

        # 记录运行时间
        elapsed = (datetime.now() - start_time).total_seconds()

        result = {
            'experiment': exp_name,
            'status': 'success',
            'metrics': metrics,
            'elapsed_seconds': elapsed,
            'sample_count': len(samples),
            'timestamp': datetime.now().isoformat()
        }

        logger.info(f"实验完成: {exp_name} (耗时 {elapsed:.1f}s)")
        return result

    except Exception as e:
        logger.error(f"实验失败: {exp_name} - {e}", exc_info=True)
        return {
            'experiment': exp_name,
            'status': 'failed',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }


async def run_mock_suite(
    suite_path: Path,
    base_config_path: Path,
    output_dir: Path
) -> List[Dict]:
    """运行 Mock 实验套件"""
    base_config = load_base_config(base_config_path)
    suite = load_experiment_suite(suite_path)

    suite_name = suite_path.stem
    logger.info(f"开始运行 Mock 实验套件: {suite_name}")
    logger.info(f"包含 {len(suite['experiments'])} 个实验")

    # 创建输出目录
    suite_output_dir = output_dir / suite_name
    suite_output_dir.mkdir(parents=True, exist_ok=True)

    # 运行实验
    results = []
    for exp in suite['experiments']:
        exp_config = merge_configs(base_config, exp['config'])
        exp_config['experiment']['name'] = exp['name']
        exp_config['experiment']['description'] = exp['description']

        result = await run_mock_experiment(
            exp_name=exp['name'],
            config=exp_config,
            output_dir=suite_output_dir
        )
        results.append(result)

    # 保存汇总结果
    summary_path = suite_output_dir / 'summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            'suite': suite_name,
            'total_experiments': len(results),
            'successful': sum(1 for r in results if r['status'] == 'success'),
            'failed': sum(1 for r in results if r['status'] == 'failed'),
            'results': results,
            'timestamp': datetime.now().isoformat()
        }, f, ensure_ascii=False, indent=2)

    logger.info(f"实验套件完成: {suite_name}")
    logger.info(f"成功: {sum(1 for r in results if r['status'] == 'success')}/{len(results)}")

    return results


async def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='运行消融实验 Mock 演示')
    parser.add_argument(
        'suite',
        type=str,
        nargs='?',
        default='quick_demo.yaml',
        help='实验套件配置文件'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/ablation_demo',
        help='结果输出目录'
    )

    args = parser.parse_args()

    # 路径处理
    suite_path = Path(args.suite)
    if not suite_path.exists():
        suite_path = Path('configs/ablation') / args.suite

    if not suite_path.exists():
        logger.error(f"找不到实验套件配置: {args.suite}")
        return

    base_config_path = Path('configs/ablation/base_config.yaml')
    if not base_config_path.exists():
        logger.error(f"找不到基础配置: {base_config_path}")
        return

    output_dir = Path(args.output_dir)

    # 运行 Mock 实验
    await run_mock_suite(
        suite_path=suite_path,
        base_config_path=base_config_path,
        output_dir=output_dir
    )

    # 自动生成分析报告
    logger.info("生成分析报告...")
    from analyze_ablation import generate_markdown_report, load_experiment_results

    suite_name = suite_path.stem
    suite_output_dir = output_dir / suite_name

    try:
        results = load_experiment_results(suite_output_dir)
        report_path = suite_output_dir / f'{suite_name}_analysis.md'
        generate_markdown_report(suite_name, results, report_path)
    except Exception as e:
        logger.error(f"生成报告失败: {e}")


if __name__ == '__main__':
    asyncio.run(main())
