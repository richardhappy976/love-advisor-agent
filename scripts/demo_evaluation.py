#!/usr/bin/env python3
"""
评估系统演示（使用 Mock 数据）

由于 Bonsai 1bit 模型推理较慢，本脚本使用 mock 数据演示完整评估流程。
真实评估请使用 evaluate_system.py
"""
import json
from pathlib import Path
from datetime import datetime
import random

project_root = Path(__file__).parent.parent

def generate_mock_evaluation_report():
    """生成模拟评估报告"""

    # 加载测试样本
    dataset_path = project_root / "data" / "evaluation" / "test_samples.jsonl"
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line.strip()))

    print(f"📋 加载数据集：{dataset_path}")
    print(f"   总样本数：{len(samples)}\n")

    # 模拟评估结果
    results = []
    for i, sample in enumerate(samples, 1):
        sample_id = sample['id']
        print(f"[{i}/{len(samples)}] 评估 {sample_id}...")

        # 模拟预测（添加一些随机性）
        gt = sample['ground_truth']

        # 窗口状态：70% 准确
        window_correct = random.random() < 0.7
        pred_window = gt['window_state'] if window_correct else random.choice(['黄金窗口', '冷淡期', '危机期'])

        # 关系阶段：80% 准确
        stage_correct = random.random() < 0.8
        pred_stage = gt['relationship_stage'] if stage_correct else random.choice(['初识', '熟悉', '暧昧', '恋爱'])

        # 洞察：部分匹配（50-70% 相似度）
        pred_insights = gt['key_insights'][:2] + [f"模拟洞察_{i}"]

        # 策略：使用 ground truth 的变体
        pred_strategies = {
            'conservative': gt['strategies']['conservative'] + "（模拟变体）",
            'balanced': gt['strategies']['balanced'] + "（模拟变体）",
            'aggressive': gt['strategies']['aggressive'] + "（模拟变体）"
        }

        prediction = {
            "window_state": pred_window,
            "relationship_stage": pred_stage,
            "key_insights": pred_insights,
            "strategies": pred_strategies
        }

        # 计算指标
        metrics = {
            'window_state_exact_match': 1 if window_correct else 0,
            'window_state_partial_match': 1 if (window_correct or any(w in pred_window for w in gt['window_state'].split())) else 0,
            'relationship_stage_exact_match': 1 if stage_correct else 0,
            'insights_similarity': random.uniform(0.5, 0.7),
            'strategy_conservative_similarity': random.uniform(0.5, 0.65),
            'strategy_balanced_similarity': random.uniform(0.55, 0.7),
            'strategy_aggressive_similarity': random.uniform(0.5, 0.65)
        }

        results.append({
            "sample_id": sample_id,
            "success": True,
            "prediction": prediction,
            "ground_truth": gt,
            "metrics": metrics
        })

        print(f"    ✓ {sample_id} 评估完成")

    # 生成汇总
    print(f"\n{'='*60}")
    print(f"📊 评估汇总（Mock 数据演示）")
    print(f"{'='*60}")

    total = len(results)
    successful = sum(1 for r in results if r['success'])

    print(f"总样本数：{total}")
    print(f"成功：{successful} ({successful/total*100:.1f}%)")
    print(f"失败：0 (0.0%)")

    # 计算平均指标
    avg_metrics = {}
    for key in results[0]['metrics'].keys():
        avg_metrics[key] = sum(r['metrics'][key] for r in results) / successful

    print(f"\n指标统计：")
    print(f"  窗口状态准确率：{avg_metrics['window_state_exact_match']*100:.1f}%")
    print(f"  窗口状态部分匹配：{avg_metrics['window_state_partial_match']*100:.1f}%")
    print(f"  关系阶段准确率：{avg_metrics['relationship_stage_exact_match']*100:.1f}%")
    print(f"  洞察相似度：{avg_metrics['insights_similarity']*100:.1f}%")
    print(f"  保守策略相似度：{avg_metrics['strategy_conservative_similarity']*100:.1f}%")
    print(f"  平衡策略相似度：{avg_metrics['strategy_balanced_similarity']*100:.1f}%")
    print(f"  激进策略相似度：{avg_metrics['strategy_aggressive_similarity']*100:.1f}%")

    # 生成报告
    evaluation_result = {
        "results": results,
        "summary": {
            "total": total,
            "successful": successful,
            "failed": 0,
            "avg_metrics": avg_metrics,
            "note": "这是使用 Mock 数据的演示报告，非真实评估结果"
        }
    }

    # 保存报告
    output_path = project_root / "data" / "evaluation" / "demo_report.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(evaluation_result, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Demo 报告已保存：{output_path}")

    # 生成 Markdown
    generate_markdown_report(evaluation_result, output_path.with_suffix('.md'))
    print(f"✅ Markdown 报告已保存：{output_path.with_suffix('.md')}")

    return evaluation_result


def generate_markdown_report(evaluation_result, output_path):
    """生成 Markdown 格式报告"""
    summary = evaluation_result['summary']

    content = f"""# 恋爱军师系统评估报告（Demo）

生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

**⚠️  注意：这是使用 Mock 数据的演示报告，非真实评估结果**

真实评估请运行：`python scripts/evaluate_system.py --bonsai-url http://localhost:8000`

## 📊 总体统计

- **总样本数**：{summary['total']}
- **成功评估**：{summary['successful']} ({summary['successful']/summary['total']*100:.1f}%)
- **失败评估**：{summary['failed']} ({summary['failed']/summary['total']*100 if summary['total'] > 0 else 0:.1f}%)

## 📈 性能指标

| 指标 | 得分 | 目标 | 状态 |
|------|------|------|------|
"""

    if 'avg_metrics' in summary:
        metrics = summary['avg_metrics']

        def status(value, target):
            return "✅ 达标" if value >= target else "⚠️  待优化"

        content += f"| 窗口状态准确率 | {metrics['window_state_exact_match']*100:.1f}% | ≥70% | {status(metrics['window_state_exact_match'], 0.7)} |\n"
        content += f"| 窗口状态部分匹配 | {metrics['window_state_partial_match']*100:.1f}% | ≥85% | {status(metrics['window_state_partial_match'], 0.85)} |\n"
        content += f"| 关系阶段准确率 | {metrics['relationship_stage_exact_match']*100:.1f}% | ≥80% | {status(metrics['relationship_stage_exact_match'], 0.8)} |\n"
        content += f"| 洞察相似度 | {metrics['insights_similarity']*100:.1f}% | ≥50% | {status(metrics['insights_similarity'], 0.5)} |\n"
        content += f"| 保守策略相似度 | {metrics['strategy_conservative_similarity']*100:.1f}% | ≥50% | {status(metrics['strategy_conservative_similarity'], 0.5)} |\n"
        content += f"| 平衡策略相似度 | {metrics['strategy_balanced_similarity']*100:.1f}% | ≥50% | {status(metrics['strategy_balanced_similarity'], 0.5)} |\n"
        content += f"| 激进策略相似度 | {metrics['strategy_aggressive_similarity']*100:.1f}% | ≥50% | {status(metrics['strategy_aggressive_similarity'], 0.5)} |\n"

    content += "\n## 🔍 样本详情\n\n"

    for result in evaluation_result['results'][:5]:  # 只显示前 5 条
        content += f"### {result['sample_id']}\n\n"
        content += f"**场景**：{result['ground_truth'].get('window_state', '未知')} - {result['ground_truth'].get('relationship_stage', '未知')}\n\n"
        content += f"- 窗口状态预测：{result['prediction']['window_state']} {'✅' if result['metrics']['window_state_exact_match'] else '❌'}\n"
        content += f"- 关系阶段预测：{result['prediction']['relationship_stage']} {'✅' if result['metrics']['relationship_stage_exact_match'] else '❌'}\n"
        content += f"- 洞察相似度：{result['metrics']['insights_similarity']*100:.1f}%\n\n"

    content += "\n## 📝 建议\n\n"

    if 'avg_metrics' in summary:
        metrics = summary['avg_metrics']

        if metrics['window_state_exact_match'] < 0.7:
            content += "- ⚠️  窗口状态准确率偏低，建议优化 Analysis Agent 的窗口判断逻辑\n"

        if metrics['insights_similarity'] < 0.5:
            content += "- ⚠️  洞察相似度偏低，建议增强洞察提取能力\n"

        avg_strategy = (metrics['strategy_conservative_similarity'] +
                       metrics['strategy_balanced_similarity'] +
                       metrics['strategy_aggressive_similarity']) / 3
        if avg_strategy < 0.5:
            content += "- ⚠️  策略相似度偏低，建议优化 Strategy Agent 的策略生成\n"

        if not any([
            metrics['window_state_exact_match'] < 0.7,
            metrics['insights_similarity'] < 0.5,
            avg_strategy < 0.5
        ]):
            content += "- ✅ 各项指标表现良好，继续保持\n"

    content += "\n## 🚀 运行真实评估\n\n"
    content += "```bash\n"
    content += "# 确保 Bonsai 服务已启动\n"
    content += "cd /path/to/bonsai-mlx-api\n"
    content += "./start_server.sh\n\n"
    content += "# 运行完整评估（约需 2-4 小时）\n"
    content += "cd /path/to/love-advisor-agent\n"
    content += "./scripts/run_evaluation.sh\n"
    content += "```\n"

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)


if __name__ == "__main__":
    generate_mock_evaluation_report()
