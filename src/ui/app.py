"""Gradio Web UI - 恋爱军师智能咨询系统"""

import gradio as gr
import asyncio
import time
import logging
from typing import List, Tuple, Any
from datetime import datetime
import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.agents.analysis_agent import AnalysisAgent
from src.agents.strategy_agent import StrategyAgent
from src.agents.research_agent import ResearchAgent
from src.agents.memory_agent import MemoryAgent
from src.agents.vision_agent import VisionAgent
from src.models.agent_io import AnalysisAgentInput, StrategyAgentInput, ResearchAgentInput, VisionAgentInput
from src.models.message import Message
from src.monitoring.health import health_checker
from src.monitoring.logger import log_agent_execution
from src.utils.model_loader import start_background_warmup
from src.utils.opt_config import get_opt_config

logger = logging.getLogger(__name__)

# 初始化 Agents
analysis_agent = AnalysisAgent()
strategy_agent = StrategyAgent()
research_agent = ResearchAgent()
memory_agent = MemoryAgent()
vision_agent = VisionAgent(use_llm_assist=True)

# 后台预热检索模型（OCR 按配置决定），首个请求不再承担冷启动
_warmups = [research_agent.warmup]
if get_opt_config().get("agent", {}).get("warmup_ocr", False):
    _warmups.append(vision_agent.ocr_extractor._init_ocr)
start_background_warmup(*_warmups)


def parse_conversation_text(text: str) -> List[Message]:
    """解析对话文本，支持多种格式"""
    messages = []
    lines = text.strip().split('\n')

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 尝试解析格式：对方: xxx 或 本人: xxx
        if ':' in line or '：' in line:
            # 支持中英文冒号
            separator = ':' if ':' in line else '：'
            parts = line.split(separator, 1)

            if len(parts) == 2:
                sender, content = parts[0].strip(), parts[1].strip()

                # 识别发送者（支持多种写法）
                if sender in ['对方', '她', '他', 'TA', '女方', '男方']:
                    messages.append(Message(sender='对方', content=content, time=datetime.now().isoformat()))
                elif sender in ['本人', '我', '自己']:
                    messages.append(Message(sender='本人', content=content, time=datetime.now().isoformat()))
                else:
                    # 假设第一个人是对方
                    messages.append(Message(sender='对方', content=content, time=datetime.now().isoformat()))

    return messages


def format_analysis_result(analysis_output: Any) -> str:
    """格式化分析结果"""
    window_emoji = {"开窗": "✅", "半开窗": "⚠️", "反感窗口": "❌"}
    md = f"## 📊 窗口状态分析\n\n### {window_emoji.get(analysis_output.window_status, '❓')} {analysis_output.window_status}\n\n"
    md += f"**关系阶段**: {analysis_output.relationship_stage}\n\n### 🔍 关键洞察\n\n"
    for i, insight in enumerate(analysis_output.key_signals, 1):
        md += f"{i}. {insight}\n"
    if analysis_output.emotion_analysis:
        md += "\n### 💭 情绪分析\n\n"
        for key, value in analysis_output.emotion_analysis.items():
            md += f"- **{key}**: {value}\n"
    return md


def format_strategy_result(strategy_output: Any) -> str:
    """格式化策略结果"""
    md = "## 🎯 推荐策略\n\n"
    for strat in strategy_output.strategies:
        icon = "⭐" if strat.recommended else ""
        md += f"### {strat.name} {icon}\n\n**核心策略**: {strat.core_strategy}\n\n**具体行动**:\n"
        for i, action in enumerate(strat.action_steps, 1):
            md += f"{i}. {action}\n"
        md += f"\n- **风险等级**: {strat.risk_level}\n- **置信度**: {strat.confidence}\n"
        if hasattr(strat, 'success_criteria') and strat.success_criteria:
            md += f"- **成功标准**: {strat.success_criteria}\n"
        if hasattr(strat, 'timeline') and strat.timeline:
            md += f"- **时间线**: {strat.timeline}\n"
        md += "\n---\n\n"
    return md


async def consult_with_auto_detection(username: str, text_input: str, image_input, user_desc: str) -> Tuple[str, str, str]:
    """智能识别输入类型并进行咨询"""
    start_time = time.time()

    try:
        # 优先处理图片输入
        if image_input is not None:
            logger.info(f"检测到图片输入: {username}")
            vision_input = VisionAgentInput(
                image_path=image_input.name if hasattr(image_input, 'name') else image_input,
                screenshot_time=datetime.now().strftime("%Y-%m-%d")
            )
            vision_output = await vision_agent.execute(vision_input)
            messages = vision_output.conversation
            contact_name = vision_output.contact_name

            if not messages:
                health_checker.record_request(success=False)
                return "❌ 未能从截图中识别到对话内容", "", ""

        # 文字输入处理
        elif text_input and text_input.strip():
            logger.info(f"检测到文字输入: {username}")
            messages = parse_conversation_text(text_input)
            contact_name = "对方"

            # 如果无法解析出对话，将整段文字作为用户描述
            if not messages:
                logger.info(f"无法解析为对话格式，作为自然描述处理: {username}")
                # 合并到 user_desc
                if user_desc:
                    user_desc = f"{user_desc}\n\n{text_input}"
                else:
                    user_desc = text_input
                # 创建一条标记消息，表明这是基于描述的分析
                messages = [Message(
                    sender="系统",
                    content="用户未提供具体对话，以下分析基于情况描述",
                    time=datetime.now().isoformat()
                )]

        else:
            health_checker.record_request(success=False)
            return "❌ 请输入对话内容或上传截图", "", ""

        # 统一处理流程
        user_memory = memory_agent.load_user_memory(username)

        # Analysis Agent
        analysis_start = time.time()
        analysis_input = AnalysisAgentInput(
            conversation=messages, contact_name=contact_name,
            user_description=user_desc if user_desc else None, user_memory=user_memory
        )
        analysis_output = await analysis_agent.execute(analysis_input)
        log_agent_execution("analysis", (time.time() - analysis_start) * 1000, True, username)
        analysis_md = format_analysis_result(analysis_output)

        # Research Agent
        research_start = time.time()
        research_input = ResearchAgentInput(
            query=f"窗口状态: {analysis_output.window_status}, 阶段: {analysis_output.relationship_stage}",
            analysis_context=analysis_output, max_results=5
        )
        research_output = await research_agent.execute(research_input)
        log_agent_execution("research", (time.time() - research_start) * 1000, True, username)

        # Strategy Agent
        strategy_start = time.time()
        strategy_input = StrategyAgentInput(
            analysis_result=analysis_output, research_result=research_output, user_memory=user_memory
        )
        strategy_output = await strategy_agent.execute(strategy_input)
        log_agent_execution("strategy", (time.time() - strategy_start) * 1000, True, username)
        strategy_md = format_strategy_result(strategy_output)

        memory_agent.save_consultation(username=username, messages=messages,
                                      analysis=analysis_output, strategies=strategy_output)

        knowledge_md = "## 📚 知识来源\n\n"
        for i, doc in enumerate(research_output.rag_results[:5], 1):
            knowledge_md += f"**{i}. {doc.get('section_path', 'N/A')}**\n\n{doc.get('content', '')[:200]}...\n\n"
            knowledge_md += f"*相关度: {doc.get('score', 0):.3f}*\n\n---\n\n"

        health_checker.record_request(success=True)
        logger.info(f"咨询完成: {username}, 耗时: {(time.time() - start_time)*1000:.0f}ms")
        return analysis_md, strategy_md, knowledge_md

    except Exception as e:
        import traceback
        health_checker.record_request(success=False)
        logger.error(f"咨询失败: {username}, 错误: {str(e)}", exc_info=True)
        return f"❌ 错误: {str(e)}\n\n```\n{traceback.format_exc()}\n```", "", ""


def consult(username: str, text_input: str, image_input, user_desc: str) -> Tuple[str, str, str]:
    """恋爱咨询主函数（同步入口）"""
    return asyncio.run(consult_with_auto_detection(username, text_input, image_input, user_desc))


def search_knowledge(query: str, max_results: int = 5) -> str:
    """搜索知识库"""
    return asyncio.run(search_knowledge_async(query, max_results))


async def search_knowledge_async(query: str, max_results: int = 5) -> str:
    """搜索知识库异步实现"""
    try:
        research_output = await research_agent.execute(ResearchAgentInput(query=query, max_results=max_results))
        md = f"## 🔍 搜索结果: \"{query}\"\n\n检索到 {len(research_output.rag_results)} 条知识\n\n---\n\n"
        for i, doc in enumerate(research_output.rag_results, 1):
            md += f"### {i}. {doc.get('section_path', 'N/A')}\n\n{doc.get('content', '')}\n\n"
            md += f"**相关度**: {doc.get('score', 0):.3f}\n\n---\n\n"
        return md
    except Exception as e:
        import traceback
        return f"❌ 错误: {str(e)}\n\n```\n{traceback.format_exc()}\n```"


# 构建界面
with gr.Blocks(title="恋爱军师") as demo:
    gr.Markdown("# 💘 恋爱军师 - AI 恋爱咨询系统")
    gr.Markdown("上传截图或输入对话，AI 帮你分析窗口状态和推荐策略")

    with gr.Tabs():
        # 主咨询界面
        with gr.Tab("💬 智能咨询"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📝 输入信息")
                    username_input = gr.Textbox(
                        label="用户名",
                        placeholder="输入用户名",
                        value="demo_user"
                    )

                    text_input = gr.Textbox(
                        label="情况描述 / 对话内容（可选）",
                        placeholder="方式1: 直接描述情况，如「对方三天没回我消息了」\n方式2: 粘贴对话，如「对方: 在吗\n本人: 在」",
                        lines=8
                    )

                    image_input = gr.Image(
                        label="或上传截图（可选）",
                        type="filepath",
                        sources=["upload", "clipboard"]
                    )

                    user_desc_input = gr.Textbox(
                        label="补充说明（可选）",
                        placeholder="例如：认识两周，最近回复变慢了",
                        lines=2
                    )

                    consult_btn = gr.Button("🚀 开始分析", variant="primary", size="lg")

                    gr.Markdown("---\n💡 **使用提示**\n- **自由描述**：直接说明情况（如「对方三天没回我」）\n- **粘贴对话**：支持对话格式（如「对方: xxx\\n本人: xxx」）\n- **上传截图**：微信聊天截图自动识别 OCR\n- 格式自由，系统智能解析")

                with gr.Column(scale=2):
                    gr.Markdown("### 📊 分析结果")
                    analysis_output = gr.Markdown(label="窗口分析")
                    strategy_output = gr.Markdown(label="推荐策略")
                    knowledge_output = gr.Markdown(label="知识来源")

            # 示例
            gr.Markdown("### 📋 快速示例")
            gr.Examples(
                examples=[
                    ["demo1", "对方已经三天没回我消息了，之前聊得挺好的", None, ""],
                    ["demo2", "最近对方回复越来越慢，而且都是敷衍的表情", None, "认识两周"],
                    ["demo3", "对方突然开始频繁找我聊天，每天早晚都发消息", None, ""],
                    ["demo4", "对方: 在吗\n本人: 在\n对方: 最近忙什么呢\n本人: 工作啊", None, "认识一周"],
                    ["demo5", "对方: 晚安\n本人: 晚安呀\n对方: 😊", None, "暧昧期"]
                ],
                inputs=[username_input, text_input, image_input, user_desc_input]
            )

            consult_btn.click(
                fn=consult,
                inputs=[username_input, text_input, image_input, user_desc_input],
                outputs=[analysis_output, strategy_output, knowledge_output]
            )

        # 知识库搜索
        with gr.Tab("📚 知识库"):
            with gr.Row():
                with gr.Column(scale=1):
                    search_query = gr.Textbox(
                        label="搜索内容",
                        placeholder="如何判断对方是否喜欢我",
                        lines=3
                    )
                    search_max_results = gr.Slider(
                        minimum=1, maximum=10, value=5, step=1,
                        label="结果数量"
                    )
                    search_btn = gr.Button("🔍 搜索", variant="primary")
                with gr.Column(scale=2):
                    search_output = gr.Markdown(label="搜索结果")

            gr.Examples(
                examples=[["反感窗口如何处理", 5], ["如何提升吸引力", 3]],
                inputs=[search_query, search_max_results]
            )
            search_btn.click(
                fn=search_knowledge,
                inputs=[search_query, search_max_results],
                outputs=search_output
            )

    gr.Markdown("---\n⚡ 首次使用需要加载模型，约 10-30 秒")


if __name__ == "__main__":
    demo.launch(server_name=os.getenv("UI_HOST", "127.0.0.1"), server_port=int(os.getenv("UI_PORT", "7860")), share=False, theme=gr.themes.Soft())
