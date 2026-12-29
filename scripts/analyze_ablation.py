#!/usr/bin/env python3
"""
消融实验结果分析

对比分析不同实验配置的性能，生成可视化报告。
"""

import json
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict


def load_experiment_results(suite_dir: Path) -> List[Dict[str, Any]]:
    """加载实验套件的所有结果"""
    summary_path = suite_dir / 'summary.json'

    if not summary_path.exists():
        raise FileNotFoundError(f"找不到汇总文件: {summary_path}")

    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    return summary['results']


def extract_metrics(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """提取所有实验的指标"""
    metrics_by_exp = {}

    for result in results:
        if result['status'] != 'success':
            continue

        exp_name = result['experiment']
        metrics = result['metrics']

        metrics_by_exp[exp_name] = {
            'window_accuracy': metrics.get('window_state_accuracy', 0) * 100,
            'stage_accuracy': metrics.get('relationship_stage_accuracy', 0) * 100,
            'insight_similarity': metrics.get('avg_insight_similarity', 0) * 100,
            'strategy_similarity': metrics.get('avg_strategy_similarity', 0) * 100,
            'elapsed_seconds': result.get('elapsed_seconds', 0)
        }

    return metrics_by_exp


def generate_comparison_table(metrics_by_exp: Dict[str, Dict[str, float]]) -> str:
    """生成对比表格"""
    if not metrics_by_exp:
        return "无可用数据"

    # 表头
    table = "| 实验名称 | 窗口准确率 | 阶段准确率 | 洞察相似度 | 策略相似度 | 耗时(s) |\n"
    table += "|---------|-----------|-----------|-----------|-----------|----------|\n"

    # 数据行
    for exp_name, metrics in metrics_by_exp.items():
        table += f"| {exp_name} "
        table += f"| {metrics['window_accuracy']:.1f}% "
        table += f"| {metrics['stage_accuracy']:.1f}% "
        table += f"| {metrics['insight_similarity']:.1f}% "
        table += f"| {metrics['strategy_similarity']:.1f}% "
        table += f"| {metrics['elapsed_seconds']:.1f} |\n"

    return table


def find_best_config(metrics_by_exp: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """找出最佳配置"""
    if not metrics_by_exp:
        return {}

    best = {
        'window_accuracy': ('', 0),
        'stage_accuracy': ('', 0),
        'insight_similarity': ('', 0),
        'strategy_similarity': ('', 0),
        'fastest': ('', float('inf'))
    }

    for exp_name, metrics in metrics_by_exp.items():
        if metrics['window_accuracy'] > best['window_accuracy'][1]:
            best['window_accuracy'] = (exp_name, metrics['window_accuracy'])

        if metrics['stage_accuracy'] > best['stage_accuracy'][1]:
            best['stage_accuracy'] = (exp_name, metrics['stage_accuracy'])

        if metrics['insight_similarity'] > best['insight_similarity'][1]:
            best['insight_similarity'] = (exp_name, metrics['insight_similarity'])

        if metrics['strategy_similarity'] > best['strategy_similarity'][1]:
            best['strategy_similarity'] = (exp_name, metrics['strategy_similarity'])

        if metrics['elapsed_seconds'] < best['fastest'][1]:
            best['fastest'] = (exp_name, metrics['elapsed_seconds'])

    return best


def calculate_improvement(baseline_metrics: Dict[str, float], exp_metrics: Dict[str, float]) -> Dict[str, float]:
    """计算相对于基线的改进"""
    improvements = {}

    for metric in ['window_accuracy', 'stage_accuracy', 'insight_similarity', 'strategy_similarity']:
        baseline_val = baseline_metrics.get(metric, 0)
        exp_val = exp_metrics.get(metric, 0)

        if baseline_val > 0:
            improvements[metric] = ((exp_val - baseline_val) / baseline_val) * 100
        else:
            improvements[metric] = 0

    return improvements


def generate_markdown_report(suite_name: str, results: List[Dict[str, Any]], output_path: Path):
    """生成 Markdown 格式的分析报告"""
    metrics_by_exp = extract_metrics(results)

    # 开始生成报告
    report = f"# 消融实验分析报告\n\n"
    report += f"## 实验套件: {suite_name}\n\n"
    report += f"- 实验总数: {len(results)}\n"
    report += f"- 成功: {sum(1 for r in results if r['status'] == 'success')}\n"
    report += f"- 失败: {sum(1 for r in results if r['status'] == 'failed')}\n\n"

    if not metrics_by_exp:
        report += "**无可用结果数据**\n"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        return

    # 对比表格
    report += "## 整体对比\n\n"
    report += generate_comparison_table(metrics_by_exp)
    report += "\n"

    # 最佳配置
    report += "## 最佳配置\n\n"
    best = find_best_config(metrics_by_exp)

    report += f"- **窗口准确率最高**: {best['window_accuracy'][0]} ({best['window_accuracy'][1]:.1f}%)\n"
    report += f"- **阶段准确率最高**: {best['stage_accuracy'][0]} ({best['stage_accuracy'][1]:.1f}%)\n"
    report += f"- **洞察相似度最高**: {best['insight_similarity'][0]} ({best['insight_similarity'][1]:.1f}%)\n"
    report += f"- **策略相似度最高**: {best['strategy_similarity'][0]} ({best['strategy_similarity'][1]:.1f}%)\n"
    report += f"- **速度最快**: {best['fastest'][0]} ({best['fastest'][1]:.1f}s)\n\n"

    # 相对改进（如果有基线）
    if 'no_rag' in metrics_by_exp or 'bm25_only' in metrics_by_exp:
        baseline_name = 'no_rag' if 'no_rag' in metrics_by_exp else 'bm25_only'
        baseline_metrics = metrics_by_exp[baseline_name]

        report += f"## 相对改进（基线: {baseline_name}）\n\n"
        report += "| 实验名称 | 窗口准确率 | 阶段准确率 | 洞察相似度 | 策略相似度 |\n"
        report += "|---------|-----------|-----------|-----------|------------|\n"

        for exp_name, exp_metrics in metrics_by_exp.items():
            if exp_name == baseline_name:
                continue

            improvements = calculate_improvement(baseline_metrics, exp_metrics)

            report += f"| {exp_name} "
            report += f"| {improvements['window_accuracy']:+.1f}% "
            report += f"| {improvements['stage_accuracy']:+.1f}% "
            report += f"| {improvements['insight_similarity']:+.1f}% "
            report += f"| {improvements['strategy_similarity']:+.1f}% |\n"

        report += "\n"

    # 关键洞察
    report += "## 关键洞察\n\n"

    # 自动生成一些简单的洞察
    avg_window = sum(m['window_accuracy'] for m in metrics_by_exp.values()) / len(metrics_by_exp)
    avg_stage = sum(m['stage_accuracy'] for m in metrics_by_exp.values()) / len(metrics_by_exp)

    report += f"1. 平均窗口准确率: {avg_window:.1f}%\n"
    report += f"2. 平均阶段准确率: {avg_stage:.1f}%\n"
    report += f"3. 最佳整体配置候选: {best['stage_accuracy'][0]}\n\n"

    # 失败实验
    failed = [r for r in results if r['status'] == 'failed']
    if failed:
        report += "## 失败实验\n\n"
        for r in failed:
            report += f"- **{r['experiment']}**: {r.get('error', '未知错误')}\n"
        report += "\n"

    # 保存报告
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"✅ 分析报告已生成: {output_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='分析消融实验结果')
    parser.add_argument(
        'suite',
        type=str,
        help='实验套件名称（如 retrieval_ablation）'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/ablation',
        help='实验数据目录'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='输出报告路径（默认为 <suite>_analysis.md）'
    )

    args = parser.parse_args()

    # 路径处理
    suite_dir = Path(args.data_dir) / args.suite

    if not suite_dir.exists():
        print(f"❌ 找不到实验套件目录: {suite_dir}")
        return

    # 输出路径
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = suite_dir / f'{args.suite}_analysis.md'

    # 加载结果
    try:
        results = load_experiment_results(suite_dir)
    except Exception as e:
        print(f"❌ 加载实验结果失败: {e}")
        return

    # 生成报告
    generate_markdown_report(args.suite, results, output_path)


if __name__ == '__main__':
    main()
