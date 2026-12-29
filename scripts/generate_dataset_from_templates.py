#!/usr/bin/env python3
"""
基于模板生成评估数据集（无需 LLM）
"""
import json
import random
from pathlib import Path
from datetime import datetime, timedelta

# 项目路径
PROJECT_ROOT = Path(__file__).parent.parent
TEMPLATES_PATH = PROJECT_ROOT / "data" / "evaluation" / "sample_templates.json"
SCENARIOS_PATH = PROJECT_ROOT / "data" / "evaluation" / "scenarios.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_dataset.jsonl"

# 用户档案模板
USER_PROFILES = [
    {"username": "小明", "age": 25, "description": "理工男，不善表达"},
    {"username": "小李", "age": 28, "description": "外企白领，有恋爱经验"},
    {"username": "小王", "age": 26, "description": "设计师，敏感细腻"},
    {"username": "小张", "age": 24, "description": "学生，第一次恋爱"},
    {"username": "小赵", "age": 27, "description": "创业者，情商较高"},
    {"username": "小刘", "age": 29, "description": "医生，工作忙碌"},
    {"username": "小陈", "age": 23, "description": "销售，社交能力强"},
    {"username": "小周", "age": 30, "description": "公务员，稳重成熟"},
]


def load_templates():
    """加载模板"""
    with open(TEMPLATES_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)['templates']


def load_scenarios():
    """加载场景配置"""
    with open(SCENARIOS_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def generate_timestamp(base_time, offset_minutes):
    """生成时间戳"""
    return (base_time + timedelta(minutes=offset_minutes)).isoformat()


def expand_conversation_variants(template_conv, base_time):
    """从模板生成对话的多个变体"""
    variants = []

    # 基础变体
    conv = []
    current_time = base_time
    for sender, content, delay in template_conv:
        current_time += timedelta(minutes=delay)
        conv.append({
            "sender": sender,
            "content": content,
            "timestamp": current_time.isoformat()
        })
    variants.append(conv)

    return variants


def create_sample_from_template(template, variant_idx, sample_id, scenario_name):
    """从模板创建样本"""
    variant = template['variants'][variant_idx % len(template['variants'])]

    # 随机选择用户档案
    user_profile = random.choice(USER_PROFILES)

    # 生成时间戳（最近30天内随机）
    days_ago = random.randint(1, 30)
    base_time = datetime.now() - timedelta(days=days_ago)
    base_time = base_time.replace(hour=random.randint(9, 21), minute=random.randint(0, 59))

    # 生成对话
    conversation = []
    current_time = base_time
    for sender, content, delay in variant['conversation']:
        current_time += timedelta(minutes=delay)
        conversation.append({
            "sender": sender,
            "content": content,
            "timestamp": current_time.isoformat()
        })

    # 复制 ground_truth
    ground_truth = variant['ground_truth'].copy()
    if 'recommended_strategy' not in ground_truth:
        ground_truth['recommended_strategy'] = 'balanced'

    # 估计难度
    conv_len = len(conversation)
    if conv_len <= 2:
        difficulty = "easy"
    elif conv_len >= 6:
        difficulty = "hard"
    else:
        difficulty = "medium"

    # 提取标签
    tags = []
    if '-' in scenario_name:
        tags.append(scenario_name.split('-')[0])
    if conv_len <= 3:
        tags.append("短对话")
    elif conv_len >= 6:
        tags.append("长对话")
    if ground_truth['window_state'] in ['冷淡期', '危机期']:
        tags.append("负面情绪")
    elif ground_truth['window_state'] == '黄金窗口':
        tags.append("正面情绪")

    sample = {
        "id": sample_id,
        "scenario": scenario_name,
        "user_profile": user_profile,
        "conversation": conversation,
        "ground_truth": ground_truth,
        "metadata": {
            "annotator": "模板生成",
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "difficulty": difficulty,
            "tags": tags
        }
    }

    return sample


def generate_dataset():
    """生成完整数据集"""
    print("开始生成评估数据集...")

    templates = load_templates()
    scenarios_config = load_scenarios()

    # 建立模板查找表
    template_map = {t['scenario']: t for t in templates}

    samples = []
    sample_counter = 1

    # 遍历所有场景
    for scenario_group in scenarios_config['scenarios']:
        category_name = scenario_group['category']
        print(f"\n处理类别：{category_name}")

        for subcategory in scenario_group['subcategories']:
            target_count = subcategory['target_count']
            subcat_name = subcategory['name']

            print(f"  生成场景：{subcat_name}（目标：{target_count}）", end="")

            # 查找对应模板
            if subcat_name in template_map:
                template = template_map[subcat_name]
                variant_count = len(template['variants'])

                for i in range(target_count):
                    sample_id = f"eval_{sample_counter:03d}"
                    sample = create_sample_from_template(template, i, sample_id, subcat_name)
                    samples.append(sample)
                    sample_counter += 1

                print(f" ✓ 生成 {target_count} 条（基于 {variant_count} 个模板变体）")
            else:
                # 没有模板，使用通用模板
                print(f" ⚠ 无模板，使用通用变体")
                for i in range(target_count):
                    sample_id = f"eval_{sample_counter:03d}"
                    sample = create_generic_sample(sample_id, subcat_name, subcategory)
                    samples.append(sample)
                    sample_counter += 1

    # 保存
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"\n✅ 数据集生成完成！")
    print(f"   总样本数：{len(samples)}")
    print(f"   保存路径：{OUTPUT_PATH}")

    # 统计
    print_statistics(samples)

    return samples


def create_generic_sample(sample_id, scenario_name, subcategory):
    """创建通用样本（无模板时）"""
    description = subcategory['description']
    examples = subcategory.get('examples', [])

    user_profile = random.choice(USER_PROFILES)

    # 简单对话
    days_ago = random.randint(1, 30)
    base_time = datetime.now() - timedelta(days=days_ago)
    base_time = base_time.replace(hour=random.randint(9, 21), minute=random.randint(0, 59))

    conversation = [
        {"sender": "我", "content": "在吗", "timestamp": base_time.isoformat()},
        {"sender": "对方", "content": examples[0] if examples else "嗯",
         "timestamp": (base_time + timedelta(minutes=60)).isoformat()}
    ]

    # 基于场景名推断
    if '冷淡' in scenario_name or '疏远' in scenario_name:
        window_state = "冷淡期"
        strategies = {
            "conservative": "暂时降低联系频率",
            "balanced": "尝试转换话题或展示价值",
            "aggressive": "直接询问是否有问题"
        }
    elif '暧昧' in scenario_name or '积极' in scenario_name:
        window_state = "黄金窗口"
        strategies = {
            "conservative": "保持当前节奏",
            "balanced": "适度升级互动",
            "aggressive": "表明心意"
        }
    else:
        window_state = "平稳期"
        strategies = {
            "conservative": "观察维持现状",
            "balanced": "正常互动",
            "aggressive": "主动推进关系"
        }

    # 判断阶段
    if '初识' in scenario_name:
        stage = "初识"
    elif '升温' in scenario_name or '暧昧' in scenario_name:
        stage = "熟悉"
    elif '恋爱' in scenario_name:
        stage = "恋爱"
    else:
        stage = "初识"

    sample = {
        "id": sample_id,
        "scenario": scenario_name,
        "user_profile": user_profile,
        "conversation": conversation,
        "ground_truth": {
            "window_state": window_state,
            "relationship_stage": stage,
            "key_insights": [f"场景特征：{description}"],
            "strategies": strategies,
            "recommended_strategy": "balanced"
        },
        "metadata": {
            "annotator": "通用模板",
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "difficulty": "medium",
            "tags": [scenario_name.split('-')[0] if '-' in scenario_name else scenario_name]
        }
    }

    return sample


def print_statistics(samples):
    """打印统计"""
    print("\n📊 数据集统计：")

    # 场景分布
    scenario_counts = {}
    for sample in samples:
        main_scenario = sample['scenario'].split('-')[0]
        scenario_counts[main_scenario] = scenario_counts.get(main_scenario, 0) + 1

    print("\n场景分布：")
    for scenario in sorted(scenario_counts.keys()):
        count = scenario_counts[scenario]
        print(f"  {scenario}: {count}")

    # 难度分布
    diff_counts = {"easy": 0, "medium": 0, "hard": 0}
    for sample in samples:
        diff = sample['metadata']['difficulty']
        diff_counts[diff] = diff_counts.get(diff, 0) + 1

    print("\n难度分布：")
    for diff, count in diff_counts.items():
        print(f"  {diff}: {count}")

    # 窗口状态分布
    window_counts = {}
    for sample in samples:
        window = sample['ground_truth']['window_state']
        window_counts[window] = window_counts.get(window, 0) + 1

    print("\n窗口状态分布：")
    for window, count in window_counts.items():
        print(f"  {window}: {count}")


if __name__ == '__main__':
    generate_dataset()

