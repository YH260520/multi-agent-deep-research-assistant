"""Summarizer 节点：将最终报告压缩为 200 字以内摘要。

DESIGN.md 3.1 节：
- 用 LLM 将 final_report 压缩为 200 字以内摘要
- 聚焦核心结论，不含引用细节
- 供 MemoryWriter 使用（topic + summary 拼接后向量化）
"""

import logging

from agent.deep_agent_config import get_llm

logger = logging.getLogger(__name__)

SUMMARIZER_PROMPT = """\
你是一个研究摘要生成专家。请将以下研究报告压缩为 200 字以内的摘要。

要求：
1. 聚焦核心结论，不含引用编号和细节
2. 保留关键数据点（如价格范围、性能对比）
3. 若报告中注明了信息局限性，摘要中需体现
4. 输出纯文本，不加 Markdown 格式
"""


async def summarizer_node(state: dict) -> dict:
    """Summarizer 节点：将最终报告压缩为摘要。"""
    final_report = state.get("final_report")

    if not final_report:
        logger.warning("Summarizer: 没有最终报告可摘要")
        return {"research_summary": ""}

    logger.info("Summarizer: 开始生成摘要（报告长度 %d 字符）", len(final_report))

    llm = get_llm()
    messages = [
        {"role": "system", "content": SUMMARIZER_PROMPT},
        {"role": "user", "content": f"研究报告：\n\n{final_report}"},
    ]

    response = await llm.ainvoke(messages)
    summary = response.content if hasattr(response, "content") else str(response)

    # 确保摘要不超过 200 字
    if len(summary) > 200:
        summary = summary[:197] + "..."

    logger.info("Summarizer: 摘要生成完成，长度 %d 字符", len(summary))
    logger.info("Summarizer: 摘要内容: %s", summary)

    return {"research_summary": summary}
