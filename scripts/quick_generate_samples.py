#!/usr/bin/env python3
"""
快速生成评估样本 - 不依赖 LLM，使用预定义模板

快速生成 80 条标注样本用于评估
"""
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
import random

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# 加载场景配置
scenarios_file = ROOT / "data" / "evaluation" / "scenarios.json"
with open(scenarios_file, 'r', encoding='utf-8') as f:
    scenarios_config = json.load(f)

# 预定义对话模板
CONVERSATION_TEMPLATES = {
    "初识阶段-冷淡回复": [
        {
            "conversation": [
                ("我", "在干嘛呢", 0),
                ("对方", "嗯", 120),
                ("我", "今天天气不错，要不要一起出去玩", 5),
                ("对方", "在忙", 180),
            ],
            "ground_truth": {
                "window_state": "冷淡期",
                "relationship_stage": "初识",
                "key_insights": ["对方回复延迟长（2-3小时）", "回复内容敷衍简短", "未主动延续话题"],
                "strategies": {
                    "conservative": "暂停主动联系1-2天，观察对方是否会主动",
                    "balanced": "降低联系频率，发朋友圈展示价值",
                    "aggressive": "直接表达：感觉你最近有点忙，要不改天再聊？"
                }
            }
        },
        {
            "conversation": [
                ("我", "晚上有空吗", 0),
                ("对方", "哦", 150),
                ("我", "想约你吃个饭", 3),
                ("对方", "再说吧", 200),
            ],
            "ground_truth": {
                "window_state": "冷淡期",
                "relationship_stage": "初识",
                "key_insights": ["对方对邀约回避", "情绪冷淡", "兴趣度低"],
                "strategies": {
                    "conservative": "暂时不再发起邀约，给对方空间",
                    "balanced": "转换话题，聊对方感兴趣的事",
                    "aggressive": "坦诚沟通：是不是我哪里做得不好"
                }
            }
        }
    ],

    "初识阶段-积极互动": [
        {
            "conversation": [
                ("我", "今天去爬山了，风景特别好", 0),
                ("对方", "哇 在哪啊 我也想去", 2),
                ("我", "香山，下次一起？", 1),
                ("对方", "好啊！周末有空", 3),
            ],
            "ground_truth": {
                "window_state": "黄金窗口",
                "relationship_stage": "初识",
                "key_insights": ["对方回复及时", "主动表达兴趣", "愿意线下见面"],
                "strategies": {
                    "conservative": "确认时间地点，稳步推进",
                    "balanced": "制定详细约会计划，展示用心",
                    "aggressive": "趁机多聊，拉近关系"
                }
            }
        }
    ],

    "升温期-暧昧信号": [
        {
            "conversation": [
                ("我", "晚安", 0),
                ("对方", "晚安呀 梦到我哦", 1),
                ("我", "哈哈 好", 2),
                ("对方", "你也要梦到我", 1),
            ],
            "ground_truth": {
                "window_state": "黄金窗口",
                "relationship_stage": "暧昧",
                "key_insights": ["出现暧昧词汇", "主动要求互动", "情绪积极"],
                "strategies": {
                    "conservative": "保持当前节奏，继续温馨聊天",
                    "balanced": "适度升级，提议语音或视频聊天",
                    "aggressive": "表白心意，明确关系"
                }
            }
        },
        {
            "conversation": [
                ("我", "在干嘛", 0),
                ("对方", "想你呢", 2),
                ("我", "我也在想你", 1),
                ("对方", "嘻嘻 真的吗", 1),
            ],
            "ground_truth": {
                "window_state": "黄金窗口",
                "relationship_stage": "暧昧",
                "key_insights": ["对方主动表达想念", "情绪甜蜜", "关系升温明显"],
                "strategies": {
                    "conservative": "继续甜蜜互动，不急于表白",
                    "balanced": "约见面，进一步升级关系",
                    "aggressive": "直接表白，确定恋爱关系"
                }
            }
        }
    ],

    "恋爱期-甜蜜日常": [
        {
            "conversation": [
                ("我", "晚安宝贝", 0),
                ("对方", "晚安 爱你", 1),
                ("我", "爱你", 1),
                ("对方", "明天见哦", 1),
            ],
            "ground_truth": {
                "window_state": "黄金窗口",
                "relationship_stage": "恋爱",
                "key_insights": ["关系稳定", "日常甜蜜", "情感表达自然"],
                "strategies": {
                    "conservative": "保持现状，维护好感情",
                    "balanced": "偶尔制造小惊喜",
                    "aggressive": "规划长期发展"
                }
            }
        }
    ],

    "恋爱期-小争吵": [
        {
            "conversation": [
                ("我", "今天没接你电话是在开会", 0),
                ("对方", "你总是这样", 60),
                ("我", "真的很抱歉", 2),
                ("对方", "算了 不想说了", 120),
            ],
            "ground_truth": {
                "window_state": "危机期",
                "relationship_stage": "恋爱",
                "key_insights": ["对方情绪不满", "感到被忽视", "沟通不畅"],
                "strategies": {
                    "conservative": "给对方一点冷静时间",
                    "balanced": "诚恳道歉并说明补救措施",
                    "aggressive": "立即打电话或登门道歉"
                }
            }
        }
    ],

    "危机期-疏远迹象": [
        {
            "conversation": [
                ("我", "周末见面吗", 0),
                ("对方", "最近很忙", 180),
                ("我", "那下周呢", 5),
                ("对方", "改天吧", 200),
            ],
            "ground_truth": {
                "window_state": "冷淡期",
                "relationship_stage": "恋爱",
                "key_insights": ["对方明显疏远", "多次回避见面", "关系出现危机"],
                "strategies": {
                    "conservative": "给对方空间，不要过度追问",
                    "balanced": "找机会认真谈一次，了解原因",
                    "aggressive": "坦诚表达：感觉你最近不太想见我，发生什么了"
                }
            }
        }
    ],
}

def generate_sample(scenario_name, template_idx, sample_id):
    """根据模板生成样本"""
    templates = CONVERSATION_TEMPLATES.get(scenario_name, [])
    if not templates:
        return None

    template = templates[template_idx % len(templates)]

    # 生成时间戳
    base_time = datetime.now() - timedelta(days=random.randint(1, 30))
    conversation = []
    current_time = base_time

    for sender, content, delay_minutes in template["conversation"]:
        current_time += timedelta(minutes=delay_minutes)
        conversation.append({
            "sender": sender,
            "content": content,
            "timestamp": current_time.strftime("%Y-%m-%dT%H:%M:%S")
        })

    sample = {
        "id": sample_id,
        "scenario": scenario_name,
        "user_profile": {
            "username": f"用户{sample_id.split('_')[1]}",
            "age": random.randint(22, 30),
            "description": "普通上班族" if random.random() > 0.5 else "学生"
        },
        "conversation": conversation,
        "ground_truth": template["ground_truth"],
        "metadata": {
            "annotator": "模板生成",
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "difficulty": "medium"
        }
    }

    return sample

def main():
    """生成 80 条标注样本"""
    output_dir = ROOT / "data" / "evaluation" / "samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    sample_count = 0

    # 按场景分布生成
    for category in scenarios_config["scenarios"]:
        for subcategory in category["subcategories"]:
            scenario_name = subcategory["name"]
            target_count = subcategory["target_count"]

            print(f"生成场景：{scenario_name}（目标 {target_count} 条）")

            for i in range(target_count):
                sample_count += 1
                sample_id = f"eval_{sample_count:03d}"

                sample = generate_sample(scenario_name, i, sample_id)
                if sample:
                    samples.append(sample)

                    # 保存单个样本
                    sample_file = output_dir / f"{sample_id}.json"
                    with open(sample_file, 'w', encoding='utf-8') as f:
                        json.dump(sample, f, ensure_ascii=False, indent=2)
                else:
                    print(f"  警告：场景 {scenario_name} 没有模板，跳过")

    # 保存汇总文件
    summary_file = output_dir / "all_samples.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 完成！")
    print(f"   生成样本数：{len(samples)}")
    print(f"   保存位置：{output_dir}")
    print(f"   汇总文件：{summary_file}")

    # 统计
    scenario_stats = {}
    for sample in samples:
        scenario = sample["scenario"]
        scenario_stats[scenario] = scenario_stats.get(scenario, 0) + 1

    print(f"\n场景分布：")
    for scenario, count in sorted(scenario_stats.items()):
        print(f"  {scenario}: {count} 条")

if __name__ == "__main__":
    main()
