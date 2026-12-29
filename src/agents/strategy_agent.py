"""Strategy Agent - 策略生成系统"""

import json
import logging
import time
from typing import List, Dict, Any, Optional, AsyncIterator, Union
from datetime import datetime, timedelta

from ..models.agent_io import (
    StrategyAgentInput,
    StrategyAgentOutput,
    StrategyVersion
)
from ..llm.bonsai_client import BonsaiClient
from ..llm.prompts import STRATEGY_SYSTEM_PROMPT, STRATEGY_PROMPT
from ..utils.json_fixer import parse_json_robust, validate_schema
from ..llm.agent_timing import stage_timer, record_llm

logger = logging.getLogger(__name__)


class StrategyAgent:
    """策略规划 Agent

    生成多版本策略，设计 A/B 测试方案
    """

    def __init__(self, llm_api_url: str = "http://127.0.0.1:8080", llm_client=None):
        self.llm_api_url = llm_api_url
        self.llm_client = llm_client or BonsaiClient(base_url=llm_api_url)

    def _build_prompt(self, input_data: StrategyAgentInput) -> str:
        """构造策略生成 prompt"""
        return STRATEGY_PROMPT.format(
            analysis_result=self._format_analysis_result(input_data.analysis_result),
            user_memory=self._format_user_memory(input_data.user_memory),
            research_knowledge=self._format_research_knowledge(input_data.research_results)
        )

    def _build_output(self, response: str) -> StrategyAgentOutput:
        """解析 LLM 响应为输出结构"""
        strategy_result = self._parse_strategy_response(response)
        strategies = self._convert_strategies(strategy_result.get("strategies", []))

        return StrategyAgentOutput(
            strategies=strategies,
            recommended_version=strategy_result.get("recommended", ""),
            ab_test_plan=strategy_result.get("ab_test_plan", {}),
            metadata={
                "generated_at": datetime.now().isoformat(),
                "strategy_count": len(strategies),
            }
        )

    async def execute(self, input_data: StrategyAgentInput) -> StrategyAgentOutput:
        """执行策略生成"""
        async with stage_timer("strategy"):
            try:
                # 调用 LLM（增加重复惩罚）
                logger.info("调用 LLM 生成策略...")
                llm_start = time.perf_counter()
                try:
                    response = await self.llm_client.generate(
                        prompt=self._build_prompt(input_data),
                        system_prompt=STRATEGY_SYSTEM_PROMPT,
                        max_tokens=3072,
                        temperature=0.7,  # 策略生成需要一定创造性
                        top_k=40,
                        repetition_penalty=1.1
                    )
                    record_llm("strategy", (time.perf_counter() - llm_start) * 1000, True)
                except Exception:
                    record_llm("strategy", (time.perf_counter() - llm_start) * 1000, False)
                    raise
                return self._build_output(response)

            except Exception as e:
                logger.error(f"Strategy Agent 执行失败: {e}")
                # 返回默认策略
                return self._get_fallback_strategies(input_data)

    async def execute_stream(
        self, input_data: StrategyAgentInput
    ) -> AsyncIterator[Union[str, StrategyAgentOutput]]:
        """流式策略生成：先逐段 yield 文本，最后 yield 解析后的 StrategyAgentOutput

        3 个版本策略在同一次生成中输出：本地单卡推理服务串行执行请求，
        拆成 3 次并发调用只会重复 prefill，不会更快
        """
        pieces = []
        llm_start = time.perf_counter()
        try:
            logger.info("调用 LLM 流式生成策略...")
            async for piece in self.llm_client.generate_stream(
                prompt=self._build_prompt(input_data),
                system_prompt=STRATEGY_SYSTEM_PROMPT,
                max_tokens=3072,
                temperature=0.7,
                top_p=0.9,
            ):
                pieces.append(piece)
                yield piece
            record_llm("strategy_stream", (time.perf_counter() - llm_start) * 1000, True)
            yield self._build_output("".join(pieces))

        except Exception as e:
            record_llm("strategy_stream", (time.perf_counter() - llm_start) * 1000, False)
            logger.error(f"Strategy Agent 流式执行失败: {e}")
            yield self._get_fallback_strategies(input_data)

    def _format_analysis_result(self, analysis_result: Dict[str, Any]) -> str:
        """格式化分析结果"""
        lines = []

        if "window_status" in analysis_result:
            ws = analysis_result["window_status"]
            lines.append(f"窗口状态: {ws.get('type', '未知')} (置信度: {ws.get('confidence', 0):.2f})")

            if "indicators" in ws:
                ind = ws["indicators"]
                lines.append(f"  - 平均回复延迟: {ind.get('avg_reply_delay_seconds', 0)}秒")
                lines.append(f"  - 平均消息长度: {ind.get('avg_msg_length', 0)}字")

        if "relationship_stage" in analysis_result:
            lines.append(f"关系阶段: {analysis_result['relationship_stage']}")

        if "key_signals" in analysis_result:
            lines.append("\n关键信号:")
            for signal in analysis_result["key_signals"][:5]:
                lines.append(f"  - {signal}")

        return "\n".join(lines)

    def _format_user_memory(self, user_memory: Optional[Dict]) -> str:
        """格式化用户记忆"""
        if not user_memory:
            return "无历史记忆"

        lines = []
        if "past_strategies" in user_memory:
            lines.append("历史策略:")
            for strategy in user_memory["past_strategies"][:3]:
                lines.append(f"  - {strategy}")

        return "\n".join(lines) if lines else "无历史记忆"

    def _format_research_knowledge(self, research_results: Optional[Dict]) -> str:
        """格式化检索知识"""
        if not research_results:
            return "无检索结果"

        lines = []

        # RAG 结果
        if "rag_results" in research_results:
            lines.append("恋爱知识库:")
            for result in research_results["rag_results"][:3]:
                lines.append(f"\n来源: {result.get('source', '未知')}")
                lines.append(f"内容: {result.get('content', '')[:200]}...")

        # 相似案例
        if "relevant_cases" in research_results:
            lines.append("\n\n相似案例:")
            for case in research_results["relevant_cases"][:2]:
                lines.append(f"  - {case.get('case_title', '未知案例')}")
                lines.append(f"    策略: {case.get('strategy_used', '')}")
                lines.append(f"    结果: {case.get('outcome', '')}")

        return "\n".join(lines) if lines else "无检索结果"

    def _parse_strategy_response(self, response: str) -> Dict[str, Any]:
        """解析策略响应（使用鲁棒 JSON 解析器）"""
        try:
            # 使用鲁棒的 JSON 解析
            result = parse_json_robust(response, fallback={})

            # 验证必需字段
            required_keys = ["strategies"]
            if not validate_schema(result, required_keys):
                logger.warning(f"JSON 缺少必需字段: {required_keys}")
                return {}

            return result

        except Exception as e:
            logger.error(f"JSON 解析异常: {e}")
            return {}

    def _convert_strategies(self, strategies_data: List[Dict]) -> List[StrategyVersion]:
        """转换策略数据格式"""
        result = []

        for strategy in strategies_data:
            result.append(StrategyVersion(
                version_name=strategy.get("version", "未命名"),
                core_strategy=strategy.get("approach", ""),
                specific_actions=strategy.get("specific_actions", []),
                expected_outcome=strategy.get("expected_outcome", ""),
                risk_level=strategy.get("risk_level", "中"),
                rationale=strategy.get("goal", ""),
                timeline=strategy.get("timeline", ""),
                success_criteria=strategy.get("success_criteria", ""),
                confidence=strategy.get("confidence", 0.5)
            ))

        return result

    def _get_fallback_strategies(self, input_data: StrategyAgentInput) -> StrategyAgentOutput:
        """LLM 失败时的默认策略"""

        # 基于分析结果提供基础策略
        window_type = "中性窗口"
        if input_data.analysis_result and "window_status" in input_data.analysis_result:
            window_type = input_data.analysis_result["window_status"].get("type", "中性窗口")

        strategies = []

        if "反感" in window_type:
            strategies.append(StrategyVersion(
                version_name="A - 保守型",
                core_strategy="降低联系频率，等待对方主动",
                specific_actions=[
                    "立即停止主动发消息",
                    "48小时内不主动联系",
                    "观察对方是否主动发起对话"
                ],
                expected_outcome="关系冷却但不破裂，降低需求感",
                risk_level="低",
                rationale="当前处于反感窗口，需要降低存在感"
            ))

            strategies.append(StrategyVersion(
                version_name="B - 平衡型 ⭐推荐",
                core_strategy="价值展示 + 轻量互动",
                specific_actions=[
                    "发布1-2条高质量朋友圈（运动/社交/成长）",
                    "若对方点赞或评论，12小时后用轻松话题开场",
                    "不主动发消息，保持神秘感"
                ],
                expected_outcome="窗口从反感转为中性",
                risk_level="中",
                rationale="通过社交价值重新吸引注意力"
            ))

        else:
            strategies.append(StrategyVersion(
                version_name="A - 平衡型 ⭐推荐",
                core_strategy="保持当前节奏，适度推进",
                specific_actions=[
                    "保持正常聊天频率",
                    "分享有趣话题，增加互动深度",
                    "寻找合适时机邀约线下见面"
                ],
                expected_outcome="关系稳步推进",
                risk_level="低",
                rationale="当前窗口良好，保持节奏即可"
            ))

        return StrategyAgentOutput(
            strategies=strategies,
            recommended_version=strategies[1].version_name if len(strategies) > 1 else strategies[0].version_name,
            metadata={
                "generated_at": datetime.now().isoformat(),
                "strategy_count": len(strategies),
                "fallback": True
            }
        )

