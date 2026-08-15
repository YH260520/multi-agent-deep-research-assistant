"""Researcher 子智能体：检索->提取->写入虚拟文件系统+来源记录。

DESIGN.md 3.1 节：
- task_type=NEW：完整检索流程
- task_type=VERIFY_EXISTING：检索时携带历史结论作为参照
- 调用 Tavily 检索 -> 提取关键信息 -> 写入虚拟文件系统
- 每条信息必须附带来源 URL
"""

import logging
import re
from typing import Any

from agent.deep_agent_config import get_llm
from memory.schema import ResearchNote, TaskType, TodoItem, TodoStatus

logger = logging.getLogger(__name__)


def _create_researcher_agent(
    task_description: str,
    task_index: int,
    historical_conclusion: str | None = None,
) -> Any:
    """创建 Researcher DeepAgent 实例。

    配置 Tavily 检索工具 + 虚拟文件系统。
    """
    from deepagents import create_deep_agent

    from prompt.researcher import (
        RESEARCHER_SYSTEM_PROMPT,
        format_verify_context,
    )
    from tools.web_search import internet_search

    verify_ctx = format_verify_context(historical_conclusion)
    system_prompt = RESEARCHER_SYSTEM_PROMPT.format(verify_context=verify_ctx)

    agent = create_deep_agent(
        model=get_llm(),
        tools=[internet_search],
        system_prompt=system_prompt,
    )
    return agent


def _extract_research_notes(
    result: dict[str, Any], task_index: int
) -> ResearchNote:
    """从 DeepAgent 结果中提取研究笔记和来源 URL。

    DeepAgent 使用 StateBackend，文件存储在 state["files"] 中。
    """
    files = result.get("files", {})
    content_parts: list[str] = []
    sources: list[str] = []

    # 提取文件内容
    for file_path, file_content in files.items():
        if "research/task" in file_path:
            # DeepAgent 文件内容可能是 str 或 dict（含 content/metadata）
            if isinstance(file_content, dict):
                text = file_content.get("content", "")
            else:
                text = str(file_content)
            content_parts.append(text)
            # 从文件内容中提取 URL 作为来源
            urls = re.findall(r"https?://[^\s\)]+", text)
            sources.extend(urls)

    # 也从消息中提取工具调用返回的 URL
    for msg in result.get("messages", []):
        if hasattr(msg, "content") and isinstance(msg.content, str):
            urls = re.findall(r"https?://[^\s\)]+", msg.content)
            sources.extend(urls)

    # 去重
    sources = list(dict.fromkeys(sources))

    content = "\n\n".join(content_parts) if content_parts else ""
    if not content:
        # 如果没有提取到文件内容，从消息中提取最后一条 AI 消息
        for msg in reversed(result.get("messages", [])):
            if hasattr(msg, "content") and msg.content:
                content = str(msg.content)
                break

    return ResearchNote(
        task_index=task_index,
        content=content,
        sources=sources,
    )


async def research_single_task(
    todo: TodoItem, task_index: int
) -> ResearchNote:
    """执行单个研究子任务（供 Supervisor 并行调用）。

    每个 Researcher 子智能体在隔离的上下文中运行：
    1. 创建独立的 DeepAgent 实例
    2. 调用 Tavily 检索
    3. 提取关键信息写入虚拟文件系统
    4. 返回研究笔记（含来源 URL）

    Args:
        todo: 子任务条目
        task_index: 任务在 todo_list 中的索引

    Returns:
        ResearchNote 研究笔记
    """
    logger.info(
        "Researcher-%d: 开始处理 [%s] %s",
        task_index + 1,
        todo.task_type.value,
        todo.content[:80],
    )

    # VERIFY_EXISTING 类型任务携带历史结论
    historical_conclusion = None
    if todo.task_type == TaskType.VERIFY_EXISTING:
        historical_conclusion = todo.content

    agent = _create_researcher_agent(
        task_description=todo.content,
        task_index=task_index + 1,
        historical_conclusion=historical_conclusion,
    )

    from prompt.researcher import build_researcher_user_prompt

    user_prompt = build_researcher_user_prompt(todo.content, task_index + 1)

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": user_prompt}]},
    )

    note = _extract_research_notes(result, task_index)
    logger.info(
        "Researcher-%d: 完成，提取 %d 个来源 URL",
        task_index + 1,
        len(note.sources),
    )
    return note
