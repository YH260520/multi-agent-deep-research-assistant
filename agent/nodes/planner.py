"""Planner 节点：使用 DeepAgents write_todos 生成子任务清单。

DESIGN.md 3.1 节：
- 使用 DeepAgents 内置 write_todos 生成子任务清单
- prompt 中包含 prior_research_context
- 输出的 todo_list 中每项带 task_type 字段：NEW / VERIFY_EXISTING
"""

import logging
import re
from typing import Any

from agent.deep_agent_config import create_planner_agent
from memory.schema import TaskType, TodoItem, TodoStatus
from prompt.planner import (
    build_planner_user_prompt,
    format_prior_research_context,
)

logger = logging.getLogger(__name__)


def _parse_task_type(content: str) -> tuple[TaskType, str]:
    """从任务描述中解析 task_type 标记。

    Planner prompt 指示 LLM 将每个任务格式化为 `[NEW] 描述` 或 `[VERIFY_EXISTING] 描述`。
    """
    match = re.match(
        r"^\s*\[(NEW|VERIFY_EXISTING)\]\s*(.*)", content, re.DOTALL
    )
    if match:
        return TaskType(match.group(1)), match.group(2).strip()
    # 未匹配到标记时默认为 NEW
    return TaskType.NEW, content.strip()


def _extract_todos_from_agent_result(result: dict[str, Any]) -> list[dict]:
    """从 DeepAgent 执行结果中提取 todos 列表。

    DeepAgents 的 TodoListMiddleware 将 todos 存储在 state 中。
    兼容不同版本可能使用的 key（todos / todo_list）。
    """
    for key in ("todos", "todo_list"):
        todos = result.get(key)
        if todos:
            return todos
    return []


def _parse_todos_to_items(raw_todos: list[dict]) -> list[TodoItem]:
    """将原始 todo 字典列表解析为 TodoItem 对象。"""
    items: list[TodoItem] = []
    for todo in raw_todos:
        # 兼容 DeepAgents 不同版本的 todo 结构
        content = (
            todo.get("content")
            or todo.get("description")
            or todo.get("task")
            or str(todo)
        )
        task_type, description = _parse_task_type(content)
        items.append(
            TodoItem(
                content=description,
                task_type=task_type,
                status=TodoStatus.PENDING,
            )
        )
    return items


async def planner_node(state: dict) -> dict:
    """Planner 节点：生成子任务清单。

    1. 从 state 中读取 research_topic 和 prior_research_context
    2. 构建 prompt（注入历史记忆上下文到 system_prompt）
    3. 调用 DeepAgent（内置 write_todos 工具）
    4. 从 agent 输出中提取 todos
    5. 解析为 TodoItem 列表（带 task_type）
    """
    research_topic = state["research_topic"]
    prior_research_context = state.get("prior_research_context", [])

    logger.info("Planner: 开始规划研究主题 '%s'", research_topic)

    # 格式化历史记忆上下文
    prior_context_str = format_prior_research_context(prior_research_context)

    # 创建 DeepAgent（system_prompt 中注入历史记忆上下文）
    agent = create_planner_agent(prior_context_str)

    # 构建用户消息
    user_message = build_planner_user_prompt(research_topic)

    logger.info("Planner: 调用 DeepAgent (write_todos)...")
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": user_message}]},
    )

    # 提取并解析 todos
    raw_todos = _extract_todos_from_agent_result(result)
    todo_items = _parse_todos_to_items(raw_todos)

    new_count = sum(1 for t in todo_items if t.task_type == TaskType.NEW)
    verify_count = sum(
        1 for t in todo_items if t.task_type == TaskType.VERIFY_EXISTING
    )
    logger.info(
        "Planner: 生成 %d 个子任务 (NEW=%d, VERIFY_EXISTING=%d)",
        len(todo_items), new_count, verify_count,
    )
    for i, item in enumerate(todo_items):
        logger.info(
            "  任务 %d: [%s] %s", i + 1, item.task_type.value, item.content
        )

    return {"todo_list": todo_items}
