#!/usr/bin/env python3
"""
消融实验编排脚本

加载实验配置，批量运行评估，收集结果。
"""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
from copy import deepcopy

import yaml

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_base_config(config_path: Path) -> Dict[str, Any]:
    """加载基础配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_experiment_suite(suite_path: Path) -> Dict[str, Any]:
    """加载实验套件配置"""
    with open(suite_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """深度合并配置"""
    result = deepcopy(base)

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value

    return result


async def run_single_experiment(
    exp_name: str,
    config: Dict[str, Any],
    output_dir: Path
) -> Dict[str, Any]:
    """运行单个实验"""
    logger.info(f"开始实验: {exp_name}")
    start_time = datetime.now()

    try:
        # 导入评估器（动态导入避免启动时检查）
        from evaluate_system import SystemEvaluator

        # 创建评估器
        evaluator = SystemEvaluator(
            bonsai_url=config['llm']['api_url']
        )

        # 配置 RAG（如果启用）
        if config['rag']['enabled']:
            # TODO: 根据配置调整 RAG 参数
            # 需要修改 SystemEvaluator 支持配置注入
            pass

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

        # 运行评估
        predictions = []
        for i, sample in enumerate(samples, 1):
            logger.info(f"处理样本 {i}/{len(samples)}: {sample['id']}")
            pred = await evaluator.evaluate_single_sample(sample)
            predictions.append(pred)

        # 计算指标
        metrics = evaluator.calculate_metrics(samples, predictions)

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


async def run_experiment_suite(
    suite_path: Path,
    base_config_path: Path,
    output_dir: Path,
    parallel: bool = False
) -> List[Dict[str, Any]]:
    """运行实验套件"""
    # 加载配置
    base_config = load_base_config(base_config_path)
    suite = load_experiment_suite(suite_path)

    suite_name = suite_path.stem
    logger.info(f"开始运行实验套件: {suite_name}")
    logger.info(f"包含 {len(suite['experiments'])} 个实验")

    # 创建输出目录
    suite_output_dir = output_dir / suite_name
    suite_output_dir.mkdir(parents=True, exist_ok=True)

    # 运行实验
    results = []

    if parallel:
        # 并行运行（可能导致资源竞争）
        tasks = []
        for exp in suite['experiments']:
            exp_config = merge_configs(base_config, exp['config'])
            exp_config['experiment']['name'] = exp['name']
            exp_config['experiment']['description'] = exp['description']

            task = run_single_experiment(
                exp_name=exp['name'],
                config=exp_config,
                output_dir=suite_output_dir
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks)
    else:
        # 串行运行（推荐）
        for exp in suite['experiments']:
            exp_config = merge_configs(base_config, exp['config'])
            exp_config['experiment']['name'] = exp['name']
            exp_config['experiment']['description'] = exp['description']

            result = await run_single_experiment(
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

    parser = argparse.ArgumentParser(description='运行消融实验')
    parser.add_argument(
        'suite',
        type=str,
        help='实验套件配置文件（如 retrieval_ablation.yaml）'
    )
    parser.add_argument(
        '--base-config',
        type=str,
        default='configs/ablation/base_config.yaml',
        help='基础配置文件路径'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/ablation',
        help='结果输出目录'
    )
    parser.add_argument(
        '--parallel',
        action='store_true',
        help='并行运行实验（可能导致资源竞争）'
    )

    args = parser.parse_args()

    # 路径处理
    suite_path = Path(args.suite)
    if not suite_path.exists():
        # 尝试在 configs/ablation 目录查找
        suite_path = Path('configs/ablation') / args.suite

    if not suite_path.exists():
        logger.error(f"找不到实验套件配置: {args.suite}")
        return

    base_config_path = Path(args.base_config)
    if not base_config_path.exists():
        logger.error(f"找不到基础配置: {args.base_config}")
        return

    output_dir = Path(args.output_dir)

    # 运行实验
    await run_experiment_suite(
        suite_path=suite_path,
        base_config_path=base_config_path,
        output_dir=output_dir,
        parallel=args.parallel
    )


if __name__ == '__main__':
    asyncio.run(main())

