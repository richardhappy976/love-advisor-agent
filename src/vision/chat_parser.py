"""微信聊天记录解析器

从 OCR 提取的文本中解析出结构化对话
"""

import re
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class WeChatParser:
    """微信聊天记录解析器"""

    def __init__(self):
        # 时间格式正则: 14:23, 上午10:30, 昨天 15:20
        self.time_pattern = re.compile(
            r'(?:昨天\s*|今天\s*)?(?:上午|下午|凌晨)?\s*(\d{1,2}:\d{2})'
        )

        # 常见的"我"的表示
        self.self_identifiers = ['我', 'Me', '自己']

    def parse_from_ocr_text(self, ocr_text: str) -> List[Dict[str, Any]]:
        """从 OCR 文本解析对话

        Args:
            ocr_text: OCR 提取的原始文本

        Returns:
            解析后的对话列表
        """
        lines = ocr_text.strip().split('\n')
        messages = []

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # 跳过空行
            if not line:
                i += 1
                continue

            # 检查是否是时间行
            time_match = self.time_pattern.search(line)

            if time_match:
                time_str = time_match.group(1)

                # 提取发送者（时间前的部分）
                sender_part = line[:time_match.start()].strip()

                # 判断是"本人"还是"对方"
                if any(ident in sender_part for ident in self.self_identifiers):
                    sender = "本人"
                    contact_name = None
                else:
                    sender = "对方"
                    contact_name = sender_part if sender_part else None

                # 获取消息内容（下一行）
                content = ""
                if i + 1 < len(lines):
                    content = lines[i + 1].strip()
                    i += 2  # 跳过内容行
                else:
                    i += 1

                if content:
                    messages.append({
                        'sender': sender,
                        'time': time_str,
                        'content': content,
                        'contact_name': contact_name
                    })
            else:
                i += 1

        logger.info(f"解析到 {len(messages)} 条消息")
        return messages

    def parse_from_layout(
        self,
        layout_info: List[dict],
        image_width: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """基于布局信息解析对话（更精确）

        Args:
            layout_info: OCR 提取的布局信息
            image_width: 图片宽度（用于判断左右位置）

        Returns:
            解析后的对话列表
        """
        if not layout_info:
            return []

        # 按 Y 坐标排序（从上到下）
        sorted_items = sorted(layout_info, key=lambda x: x.get('center_y', 0))

        messages = []
        i = 0

        while i < len(sorted_items):
            item = sorted_items[i]
            text = item['text']

            # 检查是否包含时间
            time_match = self.time_pattern.search(text)

            if time_match:
                time_str = time_match.group(1)

                # 判断左右位置（如果有图片宽度信息）
                is_right = False
                if image_width and 'center_x' in item:
                    is_right = item['center_x'] > image_width * 0.6

                # 提取发送者
                sender_part = text[:time_match.start()].strip()

                if is_right or any(ident in sender_part for ident in self.self_identifiers):
                    sender = "本人"
                    contact_name = None
                else:
                    sender = "对方"
                    contact_name = sender_part if sender_part else None

                # 获取消息内容（下一个文本块）
                content = ""
                if i + 1 < len(sorted_items):
                    next_item = sorted_items[i + 1]
                    # 检查下一项是否是内容（Y 坐标接近）
                    y_diff = abs(next_item.get('center_y', 0) - item.get('center_y', 0))
                    if y_diff < 100:  # 阈值：100 像素内认为是同一消息
                        content = next_item['text']
                        i += 2
                    else:
                        i += 1
                else:
                    i += 1

                if content:
                    messages.append({
                        'sender': sender,
                        'time': time_str,
                        'content': content,
                        'contact_name': contact_name
                    })
            else:
                i += 1

        logger.info(f"基于布局解析到 {len(messages)} 条消息")
        return messages

    def parse_with_llm_assist(
        self,
        ocr_text: str,
        llm_client,
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """使用 LLM 辅助解析（更智能）

        Args:
            ocr_text: OCR 提取的文本
            llm_client: LLM 客户端（BonsaiClient）
            system_prompt: 自定义系统提示词

        Returns:
            解析后的对话列表
        """
        if system_prompt is None:
            system_prompt = """你是微信聊天记录解析器。
请从 OCR 提取的文本中识别对话内容，并输出为 JSON 格式。

规则：
- 识别发送者（"本人"或"对方"）和时间
- "我"、"Me" 表示本人
- 左侧昵称表示对方
- 每条消息包含: sender, time, content

输出格式：
```json
[
  {"sender": "对方", "time": "14:23", "content": "在吗"},
  {"sender": "本人", "time": "17:05", "content": "在"}
]
```"""

        prompt = f"""OCR 提取的文本：
```
{ocr_text}
```

请解析为 JSON 数组。"""

        import asyncio
        import json

        try:
            # 调用 LLM
            result = asyncio.run(llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=0.3
            ))

            # 提取 JSON
            json_match = re.search(r'```json\s*(.*?)\s*```', result, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # 尝试直接解析
                json_str = result.strip()

            messages = json.loads(json_str)
            logger.info(f"LLM 解析到 {len(messages)} 条消息")
            return messages

        except Exception as e:
            logger.error(f"LLM 辅助解析失败: {e}")
            # 降级到规则解析
            return self.parse_from_ocr_text(ocr_text)

    def add_timestamps(
        self,
        messages: List[Dict[str, Any]],
        base_date: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """为消息添加完整时间戳

        Args:
            messages: 解析后的消息（只有 HH:MM）
            base_date: 基准日期（YYYY-MM-DD）

        Returns:
            添加完整时间戳的消息
        """
        if not messages:
            return []

        # 使用当前日期或指定日期
        if base_date:
            base_dt = datetime.fromisoformat(base_date)
        else:
            base_dt = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

        for i, msg in enumerate(messages):
            time_str = msg.get('time', '00:00')

            try:
                hour, minute = map(int, time_str.split(':'))
                msg_dt = base_dt.replace(hour=hour, minute=minute)

                # 计算回复延迟（如果不是第一条消息）
                if i > 0:
                    prev_msg = messages[i - 1]
                    if 'timestamp' in prev_msg:
                        prev_dt = datetime.fromisoformat(prev_msg['timestamp'])
                        delay_seconds = int((msg_dt - prev_dt).total_seconds())
                        msg['reply_delay_seconds'] = delay_seconds

                msg['timestamp'] = msg_dt.isoformat()

            except Exception as e:
                logger.warning(f"解析时间失败 '{time_str}': {e}")
                msg['timestamp'] = base_dt.isoformat()

        return messages
