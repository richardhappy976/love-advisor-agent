#!/usr/bin/env python
"""简单测试 UI 代码语法"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("测试导入...")
try:
    from src.ui.app import parse_conversation_text, format_analysis_result
    print("✅ 模块导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

print("\n测试对话解析...")
test_text = """对方: 在吗
本人: 在
对方: 最近怎么样"""

messages = parse_conversation_text(test_text)
print(f"✅ 解析到 {len(messages)} 条消息")
for msg in messages:
    print(f"  - {msg.sender}: {msg.content}")

print("\n✅ 所有测试通过")
