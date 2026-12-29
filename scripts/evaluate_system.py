#!/usr/bin/env python3
"""
系统离线评估脚本

加载评估数据集，批量运行系统，对比预测与标注，生成评估报告。
"""
import asyncio
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
from collections import defaultdict

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agents.analysis_agent import AnalysisAgent, AnalysisAgentInput
from src.agents.strategy_agent import StrategyAgent, StrategyAgentInput
from src.models.message import Message
from src.llm.bonsai_client import BonsaiClient


class SystemEvaluator:
    def __init__(self, bonsai_url: str = "http://localhost:3000"):
        self.analysis_agent = AnalysisAgent(llm_api_url=bonsai_url)
        self.strategy_agent = StrategyAgent(llm_api_url=bonsai_url)
        self.client = BonsaiClient(base_url=bonsai_url)

    async def evaluate_single_sample(self, sample: Dict) -> Dict:
        """评估单个样本"""
        sample_id = sample['id']

        # 1. 转换对话为 Message 对象
        messages = []
        for msg in sample['conversation']:
            # timestamp 转 datetime
            timestamp = datetime.fromisoformat(msg['timestamp']) if isinstance(msg['timestamp'], str) else msg['timestamp']
            messages.append(Message(
                sender=msg['sender'],
                content=msg['content'],
                time=timestamp
            ))

        # 2. 运行 Analysis Agent
        analysis_input = AnalysisAgentInput(conversation=messages)
        try:
            analysis_output = await self.analysis_agent.execute(analysis_input)
            analysis_success = True
        except Exception as e:
            print(f"  ✗ {sample_id} Analysis Agent 失败：{e}")
            return {
                "sample_id": sample_id,
                "success": False,
                "error": str(e),
                "stage": "analysis"
            }

        # 3. 运行 Strategy Agent
        # 构造 analysis_result 字典
        analysis_dict = {
            "window_status": analysis_output.window_status,
            "relationship_stage": analysis_output.relationship_stage,
            "emotion_analysis": analysis_output.emotion_analysis,
            "key_signals": analysis_output.key_signals
        }

        strategy_input = StrategyAgentInput(
            analysis_result=analysis_dict,
            conversation=messages
        )
        try:
            strategy_output = await self.strategy_agent.execute(strategy_input)
            strategy_success = True
        except Exception as e:
            print(f"  ✗ {sample_id} Strategy Agent 失败：{e}")
            return {
                "sample_id": sample_id,
                "success": False,
                "error": str(e),
                "stage": "strategy"
            }

        # 4. 提取预测结果
        # 从 AnalysisAgentOutput 提取
        window_state_str = str(analysis_output.window_status) if hasattr(analysis_output.window_status, '__str__') else "未知"

        prediction = {
            "window_state": window_state_str,
            "relationship_stage": analysis_output.relationship_stage,
            "key_insights": analysis_output.key_signals,
            "strategies": {}
        }

        # 从 StrategyAgentOutput 提取策略
        # strategies 是 List[StrategyVersion]，需要转换
        if strategy_output.strategies:
            for strategy_version in strategy_output.strategies:
                # 组合 core_strategy 和 specific_actions 为完整策略
                strategy_text = strategy_version.core_strategy
                if strategy_version.specific_actions:
                    strategy_text += "\\n具体行动：" + "、".join(strategy_version.specific_actions)

                # StrategyVersion 有 version_name
                version_name = strategy_version.version_name.lower()
                if "conservative" in version_name or "保守" in version_name:
                    prediction["strategies"]["conservative"] = strategy_text
                elif "balanced" in version_name or "平衡" in version_name:
                    prediction["strategies"]["balanced"] = strategy_text
                elif "aggressive" in version_name or "激进" in version_name or "进取" in version_name:
                    prediction["strategies"]["aggressive"] = strategy_text

        # 如果策略缺失，填充空字符串
        for key in ["conservative", "balanced", "aggressive"]:
            if key not in prediction["strategies"]:
                prediction["strategies"][key] = ""

        # 5. 对比 ground truth
        ground_truth = sample['ground_truth']
        metrics = self._calculate_metrics(prediction, ground_truth)

        return {
            "sample_id": sample_id,
            "success": True,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "metrics": metrics
        }

    def _calculate_metrics(self, prediction: Dict, ground_truth: Dict) -> Dict:
        """计算评估指标"""
        metrics = {}

        # 1. 窗口状态准确率（完全匹配）
        metrics['window_state_exact_match'] = int(
            prediction['window_state'] == ground_truth['window_state']
        )

        # 2. 窗口状态部分匹配（包含关键词）
        pred_ws = prediction['window_state']
        gt_ws = ground_truth['window_state']
        metrics['window_state_partial_match'] = int(
            any(word in pred_ws for word in gt_ws.split()) or
            any(word in gt_ws for word in pred_ws.split())
        )

        # 3. 关系阶段准确率
        metrics['relationship_stage_exact_match'] = int(
            prediction['relationship_stage'] == ground_truth['relationship_stage']
        )

        # 4. 关键洞察相似度（ROUGE-like）
        pred_insights = ' '.join(prediction['key_insights'])
        gt_insights = ' '.join(ground_truth['key_insights'])
        metrics['insights_similarity'] = self._calculate_text_similarity(
            pred_insights, gt_insights
        )

        # 5. 策略相似度（三档分别计算）
        for strategy_type in ['conservative', 'balanced', 'aggressive']:
            pred_strategy = prediction['strategies'].get(strategy_type, '')
            gt_strategy = ground_truth['strategies'].get(strategy_type, '')
            metrics[f'strategy_{strategy_type}_similarity'] = self._calculate_text_similarity(
                pred_strategy, gt_strategy
            )

        return metrics

    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度（简单版 ROUGE-1 F1）"""
        if not text1 or not text2:
            return 0.0

        # 分词（简单按字符）
        tokens1 = set(text1)
        tokens2 = set(text2)

        if not tokens1 or not tokens2:
            return 0.0

        # 计算重叠
        overlap = len(tokens1 & tokens2)

        # 精确率和召回率
        precision = overlap / len(tokens1) if tokens1 else 0
        recall = overlap / len(tokens2) if tokens2 else 0

        # F1
        if precision + recall == 0:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall)

        return f1

    def calculate_metrics(self, samples: List[Dict], predictions: List[Dict]) -> Dict:
        """批量计算指标（用于消融实验）"""
        if len(samples) != len(predictions):
            raise ValueError(f"样本数({len(samples)})与预测数({len(predictions)})不匹配")

        # 计算每个样本的指标
        all_metrics = []
        for sample, pred in zip(samples, predictions):
            if pred.get('success'):
                metrics = self._calculate_metrics(pred, sample['ground_truth'])
                all_metrics.append(metrics)

        if not all_metrics:
            return {
                'total_samples': len(samples),
                'successful_samples': 0,
                'window_state_accuracy': 0.0,
                'relationship_stage_accuracy': 0.0,
                'avg_insight_similarity': 0.0,
                'avg_strategy_similarity': 0.0
            }

        # 汇总平均指标
        n = len(all_metrics)
        return {
            'total_samples': len(samples),
            'successful_samples': n,
            'window_state_accuracy': sum(m['window_state_exact_match'] for m in all_metrics) / n,
            'window_state_partial': sum(m['window_state_partial_match'] for m in all_metrics) / n,
            'relationship_stage_accuracy': sum(m['relationship_stage_exact_match'] for m in all_metrics) / n,
            'avg_insight_similarity': sum(m['insights_similarity'] for m in all_metrics) / n,
            'avg_strategy_similarity': sum(
                (m['strategy_conservative_similarity'] +
                 m['strategy_balanced_similarity'] +
                 m['strategy_aggressive_similarity']) / 3
                for m in all_metrics
            ) / n
        }

    async def evaluate_dataset(self, dataset_path: Path) -> Dict:
        """评估整个数据集"""
        print(f"📋 加载数据集：{dataset_path}")

        # 加载样本
        samples = []
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                samples.append(json.loads(line.strip()))

        print(f"   总样本数：{len(samples)}\n")

        # 批量评估
        results = []
        for i, sample in enumerate(samples, 1):
            print(f"[{i}/{len(samples)}] 评估 {sample['id']}...")
            result = await self.evaluate_single_sample(sample)
            results.append(result)

            # 避免过快请求
            await asyncio.sleep(0.5)

        # 汇总统计
        summary = self._generate_summary(results)

        return {
            "results": results,
            "summary": summary
        }

    def _generate_summary(self, results: List[Dict]) -> Dict:
        """生成汇总统计"""
        total = len(results)
        successful = sum(1 for r in results if r['success'])
        failed = total - successful

        print(f"\n{'='*60}")
        print(f"📊 评估汇总")
        print(f"{'='*60}")
        print(f"总样本数：{total}")
        print(f"成功：{successful} ({successful/total*100:.1f}%)")
        print(f"失败：{failed} ({failed/total*100:.1f}%)")

        if successful == 0:
            print("\n⚠️  没有成功的样本，无法计算指标")
            return {"total": total, "successful": 0, "failed": failed}

        # 计算平均指标
        metrics_sum = defaultdict(float)
        for result in results:
            if result['success']:
                for key, value in result['metrics'].items():
                    metrics_sum[key] += value

        avg_metrics = {
            key: value / successful
            for key, value in metrics_sum.items()
        }

        print(f"\n指标统计：")
        print(f"  窗口状态准确率：{avg_metrics['window_state_exact_match']*100:.1f}%")
        print(f"  窗口状态部分匹配：{avg_metrics['window_state_partial_match']*100:.1f}%")
        print(f"  关系阶段准确率：{avg_metrics['relationship_stage_exact_match']*100:.1f}%")
        print(f"  洞察相似度：{avg_metrics['insights_similarity']*100:.1f}%")
        print(f"  保守策略相似度：{avg_metrics['strategy_conservative_similarity']*100:.1f}%")
        print(f"  平衡策略相似度：{avg_metrics['strategy_balanced_similarity']*100:.1f}%")
        print(f"  激进策略相似度：{avg_metrics['strategy_aggressive_similarity']*100:.1f}%")

        # 场景分组统计
        scenario_metrics = defaultdict(lambda: defaultdict(list))
        for result in results:
            if result['success']:
                # 从 result 中获取 scenario（需要从原始 sample 获取）
                for key, value in result['metrics'].items():
                    scenario_metrics['all'][key].append(value)

        return {
            "total": total,
            "successful": successful,
            "failed": failed,
            "avg_metrics": avg_metrics,
            "scenario_metrics": dict(scenario_metrics)
        }

    def save_report(self, evaluation_result: Dict, output_path: Path):
        """保存评估报告"""
        # 保存完整结果
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_result, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 评估报告已保存：{output_path}")

        # 生成人类可读的报告
        markdown_path = output_path.with_suffix('.md')
        self._generate_markdown_report(evaluation_result, markdown_path)
        print(f"✅ Markdown 报告已保存：{markdown_path}")

    def _generate_markdown_report(self, evaluation_result: Dict, output_path: Path):
        """生成 Markdown 格式报告"""
        summary = evaluation_result['summary']

        content = f"""# 恋爱军师系统评估报告

生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 📊 总体统计

- **总样本数**：{summary['total']}
- **成功评估**：{summary['successful']} ({summary['successful']/summary['total']*100:.1f}%)
- **失败评估**：{summary['failed']} ({summary['failed']/summary['total']*100:.1f}%)

## 📈 性能指标

| 指标 | 得分 |
|------|------|
"""

        if 'avg_metrics' in summary:
            metrics = summary['avg_metrics']
            content += f"| 窗口状态准确率 | {metrics['window_state_exact_match']*100:.1f}% |\n"
            content += f"| 窗口状态部分匹配 | {metrics['window_state_partial_match']*100:.1f}% |\n"
            content += f"| 关系阶段准确率 | {metrics['relationship_stage_exact_match']*100:.1f}% |\n"
            content += f"| 洞察相似度 | {metrics['insights_similarity']*100:.1f}% |\n"
            content += f"| 保守策略相似度 | {metrics['strategy_conservative_similarity']*100:.1f}% |\n"
            content += f"| 平衡策略相似度 | {metrics['strategy_balanced_similarity']*100:.1f}% |\n"
            content += f"| 激进策略相似度 | {metrics['strategy_aggressive_similarity']*100:.1f}% |\n"

        content += "\n## 🔍 失败样本\n\n"

        failed_samples = [r for r in evaluation_result['results'] if not r['success']]
        if failed_samples:
            for result in failed_samples:
                content += f"- **{result['sample_id']}**: {result['stage']} 阶段失败\n"
                content += f"  - 错误：{result['error']}\n"
        else:
            content += "无失败样本\n"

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

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)


async def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="系统离线评估")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/evaluation/dataset.jsonl",
        help="评估数据集路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/evaluation/evaluation_report.json",
        help="评估报告输出路径"
    )
    parser.add_argument(
        "--bonsai-url",
        type=str,
        default="http://localhost:3000",
        help="Bonsai API 地址"
    )

    args = parser.parse_args()

    dataset_path = project_root / args.dataset
    output_path = project_root / args.output

    if not dataset_path.exists():
        print(f"❌ 数据集不存在：{dataset_path}")
        print(f"请先运行 generate_evaluation_samples.py 生成数据集")
        sys.exit(1)

    # 运行评估
    evaluator = SystemEvaluator(bonsai_url=args.bonsai_url)
    evaluation_result = await evaluator.evaluate_dataset(dataset_path)

    # 保存报告
    evaluator.save_report(evaluation_result, output_path)


if __name__ == "__main__":
    asyncio.run(main())
