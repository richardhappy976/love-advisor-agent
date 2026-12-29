"""端到端测试：完整咨询流程

测试：用户输入 → Vision/Analysis → Research → Strategy → 输出结果
"""

import sys
import asyncio
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agents.orchestrator import Orchestrator
from src.models.message import Message


async def test_text_consultation():
    """测试文本咨询流程"""
    print("=" * 60)
    print("测试场景：文字描述咨询")
    print("=" * 60)

    # 初始化 Orchestrator
    orchestrator = Orchestrator()

    # 模拟用户输入
    request = {
        "username": "test_user",
        "input_type": "text",
        "description": """
认识两周，微信聊天。
一开始她回复很快，消息也挺长的，还会主动分享生活。
但最近三天，她回复变慢了，从几分钟变成几个小时。
消息也变短了，经常就回"嗯"、"哦"这种。
我约她周末出来玩，她说"再看吧"。
不知道怎么办了。
""",
        # 模拟对话记录
        "conversation": [
            Message(
                sender="本人",
                time=datetime(2024, 10, 20, 14, 23),
                content="周末有空吗？一起去看电影？",
                message_type="text"
            ),
            Message(
                sender="对方",
                time=datetime(2024, 10, 20, 18, 15),
                content="再看吧",
                message_type="text",
                reply_delay_seconds=14520  # 4小时
            ),
            Message(
                sender="本人",
                time=datetime(2024, 10, 20, 18, 20),
                content="好呀，那我先定票",
                message_type="text",
                reply_delay_seconds=300
            ),
            Message(
                sender="对方",
                time=datetime(2024, 10, 21, 10, 30),
                content="嗯",
                message_type="text",
                reply_delay_seconds=58200  # 16小时
            ),
        ]
    }

    # 执行咨询
    print("\n开始处理请求...")
    result = await orchestrator.process_user_request(request)

    # 显示结果
    print("\n" + "=" * 60)
    print("分析结果")
    print("=" * 60)

    if "analysis" in result:
        analysis = result["analysis"]
        print(f"\n窗口状态: {analysis.window_status}")
        print(f"关系阶段: {analysis.relationship_stage}")
        print(f"\n关键信号:")
        for signal in analysis.key_signals:
            print(f"  - {signal}")

    print("\n" + "=" * 60)
    print("策略建议")
    print("=" * 60)

    if "strategies" in result:
        strategies_output = result["strategies"]

        print(f"\n推荐策略: {strategies_output.recommended_version}")
        print(f"\n共生成 {len(strategies_output.strategies)} 个策略版本：\n")

        for strategy in strategies_output.strategies:
            print(f"【{strategy.version_name}】")
            print(f"核心策略: {strategy.core_strategy}")
            print(f"风险等级: {strategy.risk_level}")
            print(f"\n具体行动:")
            for i, action in enumerate(strategy.specific_actions, 1):
                print(f"  {i}. {action}")
            print(f"\n预期结果: {strategy.expected_outcome}")
            print(f"理由: {strategy.rationale}")
            print("\n" + "-" * 60 + "\n")

    print("=" * 60)
    print("测试完成")
    print("=" * 60)


async def test_simple_flow():
    """简化测试：只测试关键链路"""
    print("=" * 60)
    print("简化测试：关键链路验证")
    print("=" * 60)

    from src.agents.analysis_agent import AnalysisAgent
    from src.agents.strategy_agent import StrategyAgent
    from src.agents.research_agent import ResearchAgent
    from src.models.agent_io import (
        AnalysisAgentInput,
        StrategyAgentInput,
        ResearchAgentInput
    )

    # 模拟对话
    conversation = [
        Message(
            sender="对方",
            time=datetime(2024, 10, 20, 14, 23),
            content="在吗",
            message_type="text"
        ),
        Message(
            sender="本人",
            time=datetime(2024, 10, 20, 17, 5),
            content="在的",
            message_type="text",
            reply_delay_seconds=10920
        ),
        Message(
            sender="对方",
            time=datetime(2024, 10, 20, 17, 6),
            content="哦",
            message_type="text",
            reply_delay_seconds=60
        ),
    ]

    # Step 1: Analysis
    print("\n[1/3] 情境分析...")
    analysis_agent = AnalysisAgent()
    analysis_input = AnalysisAgentInput(
        conversation=conversation,
        user_description="认识两周，最近回复变慢了"
    )
    analysis_result = await analysis_agent.execute(analysis_input)

    print(f"  ✓ 窗口状态: {analysis_result.window_status.get('type', '未知')}")
    print(f"  ✓ 关系阶段: {analysis_result.relationship_stage}")

    # Step 2: Research
    print("\n[2/3] 知识检索...")
    research_agent = ResearchAgent()
    research_input = ResearchAgentInput(
        query="女生回复变慢 消息变短",
        max_results=3
    )
    research_result = await research_agent.execute(research_input)

    print(f"  ✓ RAG 结果: {len(research_result.rag_results)} 条")
    print(f"  ✓ 网络搜索: {len(research_result.web_results)} 条")

    # Step 3: Strategy
    print("\n[3/3] 策略生成...")
    strategy_agent = StrategyAgent()
    strategy_input = StrategyAgentInput(
        analysis_result=analysis_result.__dict__,
        research_results=research_result.__dict__
    )
    strategy_result = await strategy_agent.execute(strategy_input)

    print(f"  ✓ 生成策略: {len(strategy_result.strategies)} 个版本")
    print(f"  ✓ 推荐策略: {strategy_result.recommended_version}")

    print("\n" + "=" * 60)
    print("详细策略输出")
    print("=" * 60)

    for strategy in strategy_result.strategies:
        print(f"\n【{strategy.version_name}】")
        print(f"核心策略: {strategy.core_strategy}")
        print(f"具体行动:")
        for action in strategy.specific_actions:
            print(f"  - {action}")
        print(f"风险等级: {strategy.risk_level}")
        print(f"预期结果: {strategy.expected_outcome}")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


async def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="端到端测试")
    parser.add_argument(
        "--mode",
        choices=["simple", "full"],
        default="simple",
        help="测试模式（simple: 简化测试, full: 完整测试）"
    )

    args = parser.parse_args()

    if args.mode == "simple":
        await test_simple_flow()
    else:
        await test_text_consultation()


if __name__ == "__main__":
    asyncio.run(main())
