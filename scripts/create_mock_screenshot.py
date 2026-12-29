#!/usr/bin/env python
"""创建模拟微信截图（用于测试）

使用 Pillow 生成带文字的图片，模拟微信聊天截图
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def create_mock_wechat_screenshot(output_path: str):
    """创建模拟微信截图"""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("❌ 需要安装 Pillow: pip install Pillow")
        return

    # 创建白色背景
    width, height = 800, 1200
    image = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(image)

    # 尝试使用系统字体
    try:
        # Mac 中文字体
        font_large = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 32)
        font_small = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 24)
    except:
        print("⚠️  未找到中文字体，使用默认字体")
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # 模拟对话内容
    messages = [
        {"sender": "张三", "time": "14:23", "content": "在吗", "is_self": False},
        {"sender": "我", "time": "17:05", "content": "在", "is_self": True},
        {"sender": "张三", "time": "17:06", "content": "最近怎么样", "is_self": False},
        {"sender": "我", "time": "17:08", "content": "还行，挺忙的", "is_self": True},
        {"sender": "张三", "time": "17:10", "content": "有空出来玩吗", "is_self": False},
    ]

    y_offset = 50

    for msg in messages:
        # 绘制发送者和时间
        if msg['is_self']:
            # 右侧（本人）
            header = f"{msg['sender']}  {msg['time']}"
            bbox = draw.textbbox((0, 0), header, font=font_small)
            text_width = bbox[2] - bbox[0]
            x = width - text_width - 50
            draw.text((x, y_offset), header, fill='gray', font=font_small)
        else:
            # 左侧（对方）
            header = f"{msg['sender']}  {msg['time']}"
            draw.text((50, y_offset), header, fill='gray', font=font_small)

        y_offset += 40

        # 绘制消息内容
        if msg['is_self']:
            # 右侧气泡
            bbox = draw.textbbox((0, 0), msg['content'], font=font_large)
            text_width = bbox[2] - bbox[0]
            x = width - text_width - 70
            # 绘制气泡背景
            draw.rectangle(
                [x - 20, y_offset - 10, x + text_width + 20, y_offset + 50],
                fill='lightgreen'
            )
            draw.text((x, y_offset), msg['content'], fill='black', font=font_large)
        else:
            # 左侧气泡
            x = 70
            bbox = draw.textbbox((0, 0), msg['content'], font=font_large)
            text_width = bbox[2] - bbox[0]
            # 绘制气泡背景
            draw.rectangle(
                [x - 20, y_offset - 10, x + text_width + 20, y_offset + 50],
                fill='lightgray'
            )
            draw.text((x, y_offset), msg['content'], fill='black', font=font_large)

        y_offset += 80

    # 保存图片
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_file)

    print(f"✅ 模拟截图已创建: {output_file}")
    print(f"   尺寸: {width}x{height}")
    print(f"   消息数: {len(messages)}")


if __name__ == "__main__":
    output = project_root / "data/test_images/wechat_sample.jpg"
    create_mock_wechat_screenshot(str(output))
