#!/usr/bin/env python3
"""
生成评估样本数据集

使用 LLM 生成符合场景分布的对话样本，用于离线评估。
"""
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict
import random

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.llm.bonsai_client import BonsaiClient


class EvaluationSampleGenerator:
    def __init__(self, bonsai_url: str = "http://localhost:3000"):
        self.client = BonsaiClient(base_url=bonsai_url)
        self.scenarios_config = self._load_scenarios()

    def _load_scenarios(self) -> Dict:
        """加载场景配置"""
        config_path = project_root / "data" / "evaluation" / "scenarios.json"
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    async def generate_sample(self, scenario: Dict, sample_id: str) -> Dict:
        """生成单个评估样本"""
        category = scenario['name']
        description = scenario['description']
        examples = scenario.get('examples', [])

        # 构造生成 prompt
        prompt = self._build_generation_prompt(category, description, examples)

        # 调用 LLM 生成
        response = await self.client.generate(prompt)

        # 解析返回的 JSON
        try:
            sample_data = json.loads(response)
        except json.JSONDecodeError:
            # 尝试提取 JSON（LLM 可能包装了额外文本）
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                sample_data = json.loads(json_match.group())
            else:
                raise ValueError(f"无法解析 LLM 返回的 JSON: {response}")

        # 补充元数据
        sample = {
            "id": sample_id,
            "scenario": category,
            **sample_data,
            "metadata": {
                "annotator": "LLM生成",
                "created_at": datetime.now().strftime("%Y-%m-%d"),
                "difficulty": self._estimate_difficulty(sample_data),
                "tags": self._extract_tags(category, sample_data)
            }
        }

        return sample

    def _build_generation_prompt(self, category: str, description: str, examples: List[str]) -> str:
        """构造生成 prompt"""
        examples_text = ""
        if examples:
            examples_text = f"\n典型回复示例：{', '.join(examples)}"

        prompt = f"""你是恋爱咨询专家。请根据以下场景生成一个真实的恋爱聊天对话样本。

场景类型：{category}
场景描述：{description}{examples_text}

要求：
1. 生成 2-5 轮对话（每轮包括"我"和"对方"各一条消息）
2. 对话要符合场景特征，体现真实的恋爱互动
3. 时间戳使用近期日期，回复延迟要符合场景（冷淡=长延迟，积极=短延迟）
4. 提供专业的窗口状态分析、关系阶段判断、关键洞察和三档策略

输出格式（严格 JSON）：
{{
  "user_profile": {{
    "username": "小明",
    "age": 25,
    "description": "简短性格描述"
  }},
  "conversation": [
    {{
      "sender": "我",
      "content": "消息内容",
      "timestamp": "2024-01-20T14:30:00"
    }},
    {{
      "sender": "对方",
      "content": "回复内容",
      "timestamp": "2024-01-20T16:45:00"
    }}
  ],
  "ground_truth": {{
    "window_state": "冷淡期",
    "relationship_stage": "初识",
    "key_insights": [
      "洞察点1",
      "洞察点2",
      "洞察点3"
    ],
    "strategies": {{
      "conservative": "保守策略内容",
      "balanced": "平衡策略内容",
      "aggressive": "激进策略内容"
    }},
    "recommended_strategy": "balanced"
  }}
}}

只返回 JSON，不要额外说明。"""

        return prompt

    def _estimate_difficulty(self, sample_data: Dict) -> str:
        """估计样本难度"""
        conversation_len = len(sample_data.get('conversation', []))
        insights_len = len(sample_data.get('ground_truth', {}).get('key_insights', []))

        if conversation_len <= 2 and insights_len <= 2:
            return "easy"
        elif conversation_len >= 6 or insights_len >= 4:
            return "hard"
        else:
            return "medium"

    def _extract_tags(self, category: str, sample_data: Dict) -> List[str]:
        """提取标签"""
        tags = []

        # 从 category 提取主标签
        if '-' in category:
            main_tag = category.split('-')[0]
            tags.append(main_tag)

        # 根据对话长度添加标签
        conv_len = len(sample_data.get('conversation', []))
        if conv_len <= 2:
            tags.append("短对话")
        elif conv_len >= 6:
            tags.append("长对话")

        # 根据情绪添加标签
        ground_truth = sample_data.get('ground_truth', {})
        window_state = ground_truth.get('window_state', '')
        if '冷' in window_state or '危机' in window_state:
            tags.append("负面情绪")
        elif '黄金' in window_state or '甜蜜' in window_state:
            tags.append("正面情绪")

        return tags

    async def generate_dataset(self, output_path: Path, max_samples: int = 80):
        """生成完整数据集"""
        print(f"开始生成评估数据集，目标样本数：{max_samples}")

        samples = []
        sample_counter = 1

        # 遍历所有场景
        for scenario_group in self.scenarios_config['scenarios']:
            category_name = scenario_group['category']
            print(f"\n处理类别：{category_name}")

            for subcategory in scenario_group['subcategories']:
                target_count = subcategory['target_count']
                subcat_name = subcategory['name']

                print(f"  生成场景：{subcat_name}（目标数量：{target_count}）")

                for i in range(target_count):
                    sample_id = f"eval_{sample_counter:03d}"

                    try:
                        sample = await self.generate_sample(subcategory, sample_id)
                        samples.append(sample)
                        print(f"    ✓ {sample_id} 生成成功")
                        sample_counter += 1

                        # 避免过快请求
                        await asyncio.sleep(0.5)

                    except Exception as e:
                        print(f"    ✗ {sample_id} 生成失败：{e}")
                        continue

                    # 达到最大数量就停止
                    if len(samples) >= max_samples:
                        break

                if len(samples) >= max_samples:
                    break

            if len(samples) >= max_samples:
                break

        # 保存为 JSONL 格式
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')

        print(f"\n✅ 数据集生成完成！")
        print(f"   总样本数：{len(samples)}")
        print(f"   保存路径：{output_path}")

        # 生成统计报告
        self._print_statistics(samples)

        return samples

    def _print_statistics(self, samples: List[Dict]):
        """打印统计信息"""
        print("\n📊 数据集统计：")

        # 场景分布
        scenario_counts = {}
        for sample in samples:
            scenario = sample['scenario'].split('-')[0]
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1

        print("\n场景分布：")
        for scenario, count in sorted(scenario_counts.items()):
            print(f"  {scenario}: {count}")

        # 难度分布
        difficulty_counts = {"easy": 0, "medium": 0, "hard": 0}
        for sample in samples:
            difficulty = sample['metadata']['difficulty']
            difficulty_counts[difficulty] += 1

        print("\n难度分布：")
        for diff, count in difficulty_counts.items():
            print(f"  {diff}: {count}")

        # 对话长度统计
        conv_lengths = [len(sample['conversation']) for sample in samples]
        avg_length = sum(conv_lengths) / len(conv_lengths) if conv_lengths else 0
        print(f"\n平均对话轮数：{avg_length:.1f}")


async def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="生成评估样本数据集")
    parser.add_argument(
        "--output",
        type=str,
        default="data/evaluation/dataset.jsonl",
        help="输出文件路径"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=80,
        help="最大样本数量"
    )
    parser.add_argument(
        "--bonsai-url",
        type=str,
        default="http://localhost:3000",
        help="Bonsai API 地址"
    )

    args = parser.parse_args()

    output_path = project_root / args.output

    # 生成数据集
    generator = EvaluationSampleGenerator(bonsai_url=args.bonsai_url)
    await generator.generate_dataset(output_path, max_samples=args.max_samples)


if __name__ == "__main__":
    asyncio.run(main())

