"""Analysis Agent - 情境分析系统"""

import json
import logging
import time
from typing import List, Dict, Any, Optional
from datetime import datetime

from ..models.agent_io import AnalysisAgentInput, AnalysisAgentOutput
from ..models.message import Message
from ..llm.bonsai_client import BonsaiClient
from ..llm.prompts import ANALYSIS_SYSTEM_PROMPT, ANALYSIS_PROMPT
from ..utils.json_fixer import parse_json_robust, validate_schema
from ..llm.agent_timing import stage_timer, record_llm

logger = logging.getLogger(__name__)


class AnalysisAgent:
    """情境分析 Agent

    分析对话窗口、关系阶段、情绪触发点
    """

    def __init__(self, llm_api_url: str = "http://127.0.0.1:8080", llm_client=None):
        self.llm_api_url = llm_api_url
        # 允许注入 Fake client 做单元测试；默认构造真实 BonsaiClient
        self.llm_client = llm_client or BonsaiClient(base_url=llm_api_url)

    async def execute(self, input_data: AnalysisAgentInput) -> AnalysisAgentOutput:
        """执行情境分析"""
        async with stage_timer("analysis"):
            return await self._execute_impl(input_data)

    async def _execute_impl(self, input_data: AnalysisAgentInput) -> AnalysisAgentOutput:
        try:
            # 准备对话文本
            conversation_text = self._format_conversation(input_data.conversation)

            # 准备历史上下文
            historical_context = self._format_historical_context(input_data.user_memory)

            # 用户补充说明
            user_description = input_data.user_description or "无"

            # 构造 prompt
            prompt = ANALYSIS_PROMPT.format(
                conversation_text=conversation_text,
                user_description=user_description,
                historical_context=historical_context
            )

            # 调用 LLM（增加重复惩罚，防止文本退化）
            logger.info("调用 LLM 进行情境分析...")
            llm_start = time.perf_counter()
            try:
                response = await self.llm_client.generate(
                    prompt=prompt,
                    system_prompt=ANALYSIS_SYSTEM_PROMPT,
                    max_tokens=2048,
                    temperature=0.3,  # 分析任务需要更确定的输出
                    top_k=40,
                    repetition_penalty=1.15  # 较强的重复惩罚
                )
                record_llm("analysis", (time.perf_counter() - llm_start) * 1000, True)
            except Exception:
                record_llm("analysis", (time.perf_counter() - llm_start) * 1000, False)
                raise

            # 解析 JSON 响应
            analysis_result = self._parse_analysis_response(response)

            # 解析失败或缺少必需字段时，同样的降级链路（保证结果稳定 + 标记 fallback）
            if not analysis_result:
                logger.warning("分析结果无效，走规则降级")
                return self._get_fallback_analysis(input_data)

            # 转换为输出格式
            return AnalysisAgentOutput(
                window_status=analysis_result.get("window_status", {}),
                relationship_stage=analysis_result.get("relationship_stage", "未知"),
                emotion_analysis={
                    "emotional_triggers": analysis_result.get("emotional_triggers", []),
                    "relationship_confidence": analysis_result.get("relationship_confidence", 0.5)
                },
                key_signals=analysis_result.get("key_insights", []),
                metadata={
                    "analyzed_at": datetime.now().isoformat(),
                    "message_count": len(input_data.conversation),
                }
            )

        except Exception as e:
            logger.error(f"Analysis Agent 执行失败: {e}")
            # 返回默认分析结果
            return self._get_fallback_analysis(input_data)

    def _format_conversation(self, conversation: List[Message]) -> str:
        """格式化对话记录为文本"""
        lines = []
        for msg in conversation:
            time_str = msg.time.strftime("%Y-%m-%d %H:%M:%S")

            # 计算回复延迟
            delay_info = ""
            if msg.reply_delay_seconds:
                hours = msg.reply_delay_seconds // 3600
                minutes = (msg.reply_delay_seconds % 3600) // 60
                if hours > 0:
                    delay_info = f"（延迟 {hours}小时{minutes}分钟）"
                elif minutes > 0:
                    delay_info = f"（延迟 {minutes}分钟）"

            lines.append(f"[{time_str}] {msg.sender}: {msg.content} {delay_info}")

        return "\n".join(lines)

    def _format_historical_context(self, user_memory: Optional[Dict]) -> str:
        """格式化历史上下文"""
        if not user_memory:
            return "无历史记忆"

        # 提取关键信息
        context_parts = []

        if "relationship_stage" in user_memory:
            context_parts.append(f"历史关系阶段: {user_memory['relationship_stage']}")

        if "last_window_status" in user_memory:
            context_parts.append(f"上次窗口状态: {user_memory['last_window_status']}")

        if "key_events" in user_memory:
            context_parts.append(f"关键事件: {', '.join(user_memory['key_events'][:3])}")

        return "\n".join(context_parts) if context_parts else "无历史记忆"

    def _parse_analysis_response(self, response: str) -> Dict[str, Any]:
        """解析 LLM 响应（使用鲁棒 JSON 解析器）"""
        try:
            # 使用鲁棒的 JSON 解析
            result = parse_json_robust(response, fallback={})

            # 验证必需字段
            required_keys = ["window_status", "relationship_stage"]
            if not validate_schema(result, required_keys):
                logger.warning(f"JSON 缺少必需字段: {required_keys}")
                # 返回空字典，触发降级逻辑
                return {}

            return result

        except Exception as e:
            logger.error(f"JSON 解析异常: {e}\n响应内容: {response[:500]}")
            return {}

    def _get_fallback_analysis(self, input_data: AnalysisAgentInput) -> AnalysisAgentOutput:
        """LLM 失败时的默认分析"""
        # 基于简单规则的分析
        conversation = input_data.conversation

        # 计算平均回复延迟
        delays = [msg.reply_delay_seconds for msg in conversation if msg.reply_delay_seconds]
        avg_delay = sum(delays) / len(delays) if delays else 0

        # 计算平均消息长度
        lengths = [len(msg.content) for msg in conversation]
        avg_length = sum(lengths) / len(lengths) if lengths else 0

        # 简单窗口判断
        window_type = "中性窗口"
        if avg_delay < 300:  # < 5 分钟
            window_type = "好感窗口"
        elif avg_delay > 3600:  # > 1 小时
            window_type = "反感窗口"

        return AnalysisAgentOutput(
            window_status={
                "type": window_type,
                "confidence": 0.5,
                "indicators": {
                    "avg_reply_delay_seconds": int(avg_delay),
                    "avg_msg_length": int(avg_length),
                    "emoji_usage": 0,
                    "topic_engagement_level": 2
                }
            },
            relationship_stage="初识期",
            emotion_analysis={
                "emotional_triggers": [],
                "relationship_confidence": 0.5
            },
            key_signals=[
                f"平均回复延迟: {int(avg_delay)}秒",
                f"平均消息长度: {int(avg_length)}字"
            ],
            metadata={
                "analyzed_at": datetime.now().isoformat(),
                "message_count": len(conversation),
                "fallback": True
            }
        )

