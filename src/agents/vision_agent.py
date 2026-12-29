"""Vision Agent - 视觉理解系统"""

import json
import logging
from typing import List, Dict, Any
from pathlib import Path
from datetime import datetime

from ..models.agent_io import VisionAgentInput, VisionAgentOutput
from ..models.message import Message
from ..llm.agent_timing import stage_timer
from ..vision.ocr_extractor import OCRExtractor
from ..vision.chat_parser import WeChatParser
from ..llm.bonsai_client import BonsaiClient

logger = logging.getLogger(__name__)


class VisionAgent:
    """截图识别 Agent

    处理微信聊天截图，提取结构化对话
    """

    def __init__(
        self,
        bonsai_api_url: str = "http://127.0.0.1:8080",
        use_llm_assist: bool = True,
        llm_client=None,
    ):
        self.bonsai_api_url = bonsai_api_url
        self.use_llm_assist = use_llm_assist
        self._injected_client = llm_client

        # 初始化组件
        self.ocr_extractor = OCRExtractor(lang='ch', use_gpu=False)
        self.chat_parser = WeChatParser()

        if use_llm_assist:
            self.llm_client = self._injected_client or BonsaiClient(base_url=bonsai_api_url)
        else:
            self.llm_client = None

    async def execute(self, input_data: VisionAgentInput) -> VisionAgentOutput:
        """执行截图识别"""
        async with stage_timer("vision"):
            return await self._execute_impl(input_data)

    async def _execute_impl(self, input_data: VisionAgentInput) -> VisionAgentOutput:
        # 读取图片
        image_path = Path(input_data.image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在: {image_path}")

        logger.info(f"处理截图: {image_path}")

        # 1. OCR 提取文本
        logger.info("步骤 1/3: OCR 文本提取...")
        layout_info = self.ocr_extractor.extract_with_layout(str(image_path))
        ocr_text = '\n'.join([item['text'] for item in layout_info])

        logger.info(f"提取文本:\n{ocr_text[:200]}...")

        # 2. 解析对话
        logger.info("步骤 2/3: 解析对话结构...")

        if self.use_llm_assist and self.llm_client:
            # 使用 LLM 辅助解析（更智能）
            parsed_messages = self.chat_parser.parse_with_llm_assist(
                ocr_text=ocr_text,
                llm_client=self.llm_client
            )
        else:
            # 使用规则解析
            parsed_messages = self.chat_parser.parse_from_ocr_text(ocr_text)

        # 3. 添加时间戳
        logger.info("步骤 3/3: 添加时间戳...")
        parsed_messages = self.chat_parser.add_timestamps(
            parsed_messages,
            base_date=input_data.screenshot_time
        )

        # 转换为 Message 对象
        messages = []
        contact_name = "未知"

        for msg_data in parsed_messages:
            try:
                messages.append(Message(
                    sender=msg_data['sender'],
                    time=msg_data.get('timestamp', datetime.now().isoformat()),
                    content=msg_data['content'],
                    message_type='text',
                    reply_delay_seconds=msg_data.get('reply_delay_seconds')
                ))

                # 提取联系人名称（第一个对方消息）
                if msg_data['sender'] == '对方' and msg_data.get('contact_name'):
                    contact_name = msg_data['contact_name']

            except Exception as e:
                logger.warning(f"转换消息失败: {e}, 数据: {msg_data}")

        # 计算元数据
        metadata = self._calculate_metadata(messages, layout_info)

        screenshot_time = input_data.screenshot_time or datetime.now().isoformat()

        logger.info(f"解析完成: {len(messages)} 条消息, 联系人: {contact_name}")

        return VisionAgentOutput(
            contact_name=contact_name,
            screenshot_time=screenshot_time,
            conversation=messages,
            metadata=metadata
        )

    def _calculate_metadata(
        self,
        messages: List[Message],
        layout_info: List[dict]
    ) -> Dict[str, Any]:
        """计算对话元数据"""
        if not messages:
            return {'ocr_text_count': len(layout_info)}

        first_msg = messages[0]
        last_msg = messages[-1]

        # 解析时间
        try:
            first_time = datetime.fromisoformat(first_msg.time)
            last_time = datetime.fromisoformat(last_msg.time)
            time_span = int((last_time - first_time).total_seconds())
        except:
            time_span = 0

        return {
            'total_messages': len(messages),
            'time_span_seconds': time_span,
            'first_speaker': first_msg.sender,
            'last_speaker': last_msg.sender,
            'first_message_time': first_msg.time,
            'last_message_time': last_msg.time,
            'ocr_text_count': len(layout_info),
        }
