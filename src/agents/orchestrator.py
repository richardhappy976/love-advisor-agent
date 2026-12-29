"""Orchestrator Agent - 主控系统"""

import asyncio
from dataclasses import asdict
from typing import Dict, Any, Optional
from datetime import datetime

from .memory_agent import MemoryAgent
from .vision_agent import VisionAgent
from .analysis_agent import AnalysisAgent
from .research_agent import ResearchAgent
from .strategy_agent import StrategyAgent

from ..models.agent_io import (
    MemoryAgentInput,
    VisionAgentInput,
    AnalysisAgentInput,
    ResearchAgentInput,
    StrategyAgentInput,
)


class Orchestrator:
    """主控 Agent

    负责：
    - 任务分解与路由
    - Sub-Agent 调度（并行/串行）
    - 结果整合与决策
    """

    def __init__(self):
        self.memory_agent = MemoryAgent()
        self.vision_agent = VisionAgent()
        self.analysis_agent = AnalysisAgent()
        self.research_agent = ResearchAgent()
        self.strategy_agent = StrategyAgent()

    async def process_request(
        self,
        username: str,
        request: Dict[str, Any]
    ) -> Dict[str, Any]:
        """处理用户请求的完整流程

        流程：
        1. 识别输入类型（截图/文字）
        2. 并行加载记忆 + 处理输入
        3. 分析情境
        4. 并行检索知识
        5. 生成策略
        6. 更新记忆
        """

        start_time = datetime.now()

        # Step 1: 识别输入类型
        input_type = request.get("type", "text")  # "screenshot" / "text"

        # Step 2: 并行任务 - 加载记忆 + 处理输入
        memory_task = self.memory_agent.execute(
            MemoryAgentInput(username=username, operation="load")
        )

        if input_type == "screenshot":
            vision_task = self.vision_agent.execute(
                VisionAgentInput(
                    image_path=request["image_path"],
                    screenshot_time=request.get("screenshot_time")
                )
            )
            memory_result, vision_result = await asyncio.gather(memory_task, vision_task)
            conversation = vision_result.conversation
            contact_name = vision_result.contact_name
        else:
            memory_result = await memory_task
            conversation = None
            contact_name = request.get("contact_name", "未知")

        # Step 3: 分析情境
        analysis_result = await self.analysis_agent.execute(
            AnalysisAgentInput(
                conversation=conversation or [],
                contact_name=contact_name,
                user_memory=memory_result.data
            )
        )

        # Step 4: 并行检索知识
        research_query = f"{analysis_result.window_status} {analysis_result.relationship_stage}"
        research_result = await self.research_agent.execute(
            ResearchAgentInput(
                query=research_query,
                analysis_context=analysis_result,
                max_results=5
            )
        )

        # Step 5: 生成策略
        strategy_result = await self.strategy_agent.execute(
            StrategyAgentInput(
                analysis=analysis_result,
                research=research_result,
                conversation=conversation or [],
                user_preferences=(memory_result.data or {}).get("profile", {}).get("preferences")
            )
        )

        # Step 6: 更新记忆
        # Memory Agent 入参契约为纯 dict，dataclass 需在此边界转换
        await self.memory_agent.execute(
            MemoryAgentInput(
                username=username,
                operation="update",
                data={
                    "conversation": [m.to_dict() for m in (conversation or [])],
                    "contact_name": contact_name,
                    "analysis": asdict(analysis_result),
                    "strategy": asdict(strategy_result),
                }
            )
        )

        # 计算耗时
        elapsed = (datetime.now() - start_time).total_seconds()

        # 整合返回结果
        return {
            "analysis": {
                "window_status": analysis_result.window_status,
                "relationship_stage": analysis_result.relationship_stage,
                "emotion_analysis": analysis_result.emotion_analysis,
                "key_signals": analysis_result.key_signals,
            },
            "strategies": [
                {
                    "version": s.version_name,
                    "core_strategy": s.core_strategy,
                    "actions": s.specific_actions,
                    "outcome": s.expected_outcome,
                    "risk": s.risk_level,
                    "rationale": s.rationale,
                }
                for s in strategy_result.strategies
            ],
            "recommended": strategy_result.recommended_version,
            "knowledge": {
                "rag_results": research_result.rag_results[:3],
                "web_results": research_result.web_results[:3],
            },
            "metadata": {
                "elapsed_seconds": elapsed,
                "processed_at": datetime.now().isoformat(),
            }
        }
