#!/usr/bin/env python
"""测试 Vision Agent"""

import sys
import asyncio
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agents.vision_agent import VisionAgent
from src.models.agent_io import VisionAgentInput


async def test_ocr_only():
    """测试 OCR 提取（不使用 LLM）"""
    print("=" * 60)
    print("测试 1: OCR 提取（纯规则解析）")
    print("=" * 60)

    agent = VisionAgent(use_llm_assist=False)

    # 测试图片路径（需要用户提供）
    test_image = project_root / "data/test_images/wechat_sample.jpg"

    if not test_image.exists():
        print(f"⚠️  测试图片不存在: {test_image}")
        print("   请将微信截图保存为 data/test_images/wechat_sample.jpg")
        return

    input_data = VisionAgentInput(
        image_path=str(test_image),
        screenshot_time="2024-10-24"
    )

    try:
        result = await agent.execute(input_data)

        print(f"\n✅ 解析成功")
        print(f"   联系人: {result.contact_name}")
        print(f"   消息数: {len(result.conversation)}")
        print(f"   时间跨度: {result.metadata.get('time_span_seconds', 0)} 秒")

        print(f"\n📝 对话内容:")
        for i, msg in enumerate(result.conversation, 1):
            print(f"   {i}. [{msg.sender}] {msg.time}")
            print(f"      {msg.content}")
            if msg.reply_delay_seconds:
                print(f"      (回复延迟: {msg.reply_delay_seconds}秒)")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


async def test_with_llm():
    """测试 LLM 辅助解析"""
    print("\n" + "=" * 60)
    print("测试 2: LLM 辅助解析")
    print("=" * 60)

    agent = VisionAgent(use_llm_assist=True)

    test_image = project_root / "data/test_images/wechat_sample.jpg"

    if not test_image.exists():
        print(f"⚠️  测试图片不存在: {test_image}")
        return

    input_data = VisionAgentInput(
        image_path=str(test_image),
        screenshot_time="2024-10-24"
    )

    try:
        result = await agent.execute(input_data)

        print(f"\n✅ LLM 解析成功")
        print(f"   联系人: {result.contact_name}")
        print(f"   消息数: {len(result.conversation)}")

        print(f"\n📝 对话内容:")
        for i, msg in enumerate(result.conversation, 1):
            print(f"   {i}. [{msg.sender}] {msg.content}")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


async def test_ocr_extractor():
    """测试 OCR 提取器（单独）"""
    print("\n" + "=" * 60)
    print("测试 3: OCR 提取器")
    print("=" * 60)

    from src.vision.ocr_extractor import OCRExtractor

    test_image = project_root / "data/test_images/wechat_sample.jpg"

    if not test_image.exists():
        print(f"⚠️  测试图片不存在: {test_image}")
        return

    try:
        extractor = OCRExtractor()

        print("提取文字...")
        text = extractor.extract_text_only(str(test_image))

        print(f"\n✅ OCR 提取成功")
        print(f"\n提取的文字:\n{'-' * 40}")
        print(text)
        print('-' * 40)

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


async def main():
    """运行所有测试"""
    print("🧪 Vision Agent 测试\n")

    # 测试 3: OCR 提取器
    await test_ocr_extractor()

    # 测试 1: 纯规则解析
    await test_ocr_only()

    # 测试 2: LLM 辅助（需要 Bonsai 运行）
    print("\n💡 提示: 测试 LLM 辅助需要启动 Bonsai 服务")
    user_input = input("是否测试 LLM 辅助? (y/n): ")
    if user_input.lower() == 'y':
        await test_with_llm()

    print("\n✅ 所有测试完成")


if __name__ == "__main__":
    asyncio.run(main())
