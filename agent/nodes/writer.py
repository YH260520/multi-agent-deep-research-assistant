"""Writer 节点：整合研究素材生成结构化报告。

DESIGN.md 3.1 节：
- 整合虚拟文件系统中的所有研究素材，生成结构化报告
- 每个结论必须标注来源（引用编号 + URL）
- 输出 Markdown 格式，包含摘要/正文/参考文献
- 若某结论复用/更新了历史研究，需注明"（此结论基于 YYYY-MM-DD 历史研究更新）"
- 若 Critic 指出局限性，需在报告中注明
- approved=False -> 携带 feedback 打回 Writer 重新生成
"""

import logging
import re

from agent.deep_agent_config import get_llm
from prompt.writer import WRITER_SYSTEM_PROMPT, build_writer_user_prompt

logger = logging.getLogger(__name__)


async def writer_node(state: dict) -> dict:
    """Writer 节点：整合所有研究笔记生成结构化报告。

    1. 读取所有 research_notes
    2. 读取 critic_feedback（含可能的局限性说明）
    3. 若 HITL 被拒绝，读取 hitl_feedback 作为修改指导
    4. 使用 LLM 生成结构化 Markdown 报告
    5. 确保每个结论有引用编号，参考文献有完整 URL
    """
    research_topic = state["research_topic"]
    research_notes = state.get("research_notes", [])
    critic_feedback = state.get("critic_feedback")
    hitl_feedback = state.get("hitl_feedback")

    # 判断是否为 HITL 打回后的重新生成
    is_revision = hitl_feedback is not None and hitl_feedback != ""

    logger.info(
        "Writer: %s，基于 %d 条研究笔记",
        "重新生成报告（含 HITL 反馈）" if is_revision else "开始撰写报告",
        len(research_notes),
    )

    if not research_notes:
        logger.warning("Writer: 没有研究笔记可整合")
        return {"draft_report": "错误：没有研究笔记可供撰写报告。"}

    # 构建 prompt
    llm = get_llm()
    user_prompt = build_writer_user_prompt(
        research_topic, research_notes, critic_feedback
    )

    # 若有 HITL 反馈，追加修改指导
    if is_revision:
        user_prompt += (
            f"\n\n{'='*40}\n"
            f"人工审核反馈（请根据此反馈修改报告）：\n"
            f"{'='*40}\n"
            f"{hitl_feedback}\n\n"
            f"请根据以上反馈重新生成报告，确保修改意见得到充分体现。"
        )

    messages = [
        {"role": "system", "content": WRITER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    logger.info("Writer: 调用 LLM 生成报告...")
    response = await llm.ainvoke(messages)
    report = response.content if hasattr(response, "content") else str(response)

    logger.info("Writer: 报告生成完成，长度 %d 字符", len(report))

    # 验证引用溯源
    citations = re.findall(r"\[\d+\]", report)
    urls = re.findall(r"https?://[^\s\)]+", report)

    logger.info(
        "Writer: 报告包含 %d 个引用编号，%d 个 URL",
        len(citations),
        len(urls),
    )

    # 清除 HITL 反馈标记，避免循环
    return {"draft_report": report, "hitl_feedback": None, "hitl_status": "pending"}
