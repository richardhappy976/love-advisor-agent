#!/usr/bin/env python
"""测试新 UI 的解析功能"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.ui.app import parse_conversation_text

# 测试各种格式
test_cases = [
    # 标准格式
    "对方: 在吗\n本人: 在",
    # 中文冒号
    "对方：在吗\n本人：在",
    # 不同称呼
    "她: 今天天气不错\n我: 是啊",
    # 混合格式
    "对方: 在吗\n本人：在的\n她: 吃饭了吗\n我：还没",
]

print("🧪 测试对话解析功能\n")
for i, test in enumerate(test_cases, 1):
    print(f"测试 {i}:")
    print(f"输入:\n{test}\n")
    messages = parse_conversation_text(test)
    print(f"解析结果: {len(messages)} 条消息")
    for msg in messages:
        print(f"  - {msg.sender}: {msg.content}")
    print("-" * 50)

print("\n✅ 解析功能测试完成")
