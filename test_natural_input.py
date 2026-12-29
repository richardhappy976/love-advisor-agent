#!/usr/bin/env python
"""测试自然描述输入功能"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.ui.app import parse_conversation_text
from src.models.message import Message
from datetime import datetime

# 测试用例
test_cases = [
    {
        "name": "标准对话格式",
        "input": "对方: 在吗\n本人: 在",
        "expect_parse": True
    },
    {
        "name": "自然描述（无冒号）",
        "input": "对方三天没回我消息了",
        "expect_parse": False
    },
    {
        "name": "自然描述（复杂）",
        "input": "最近对方回复越来越慢，而且都是敷衍的表情，不知道是不是对我没兴趣了",
        "expect_parse": False
    },
    {
        "name": "混合（部分可解析）",
        "input": "对方: 晚安\n然后就不理我了",
        "expect_parse": True  # 至少能解析出一条
    }
]

print("🧪 测试自然描述输入处理\n")

for case in test_cases:
    print(f"测试: {case['name']}")
    print(f"输入: {case['input']}")

    messages = parse_conversation_text(case['input'])

    if messages:
        print(f"✅ 解析出 {len(messages)} 条消息:")
        for msg in messages:
            print(f"   {msg.sender}: {msg.content}")
    else:
        print(f"⚠️  无法解析为对话 → 将作为自然描述处理")
        print(f"   处理方式: 添加到 user_desc，创建占位对话")

    print("-" * 60)

print("\n💡 总结:")
print("- 能解析为对话格式的，按对话处理")
print("- 无法解析的，作为自然描述添加到 user_desc")
print("- 两种方式都能触发分析")
