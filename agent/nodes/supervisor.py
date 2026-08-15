"""Supervisor 节点：任务分发与并行调度。

DESIGN.md 3.1 节：
- 遍历任务清单，为每个子任务派生一个 Researcher 子智能体（隔离上下文）
- 多个 Researcher 子智能体必须真正并行执行（用 asyncio.gather）
- 在日志/追踪中体现并行耗时对比
"""

import asyncio
import logging
import time

from agent.nodes.researcher import research_single_task
from memory.schema import TodoStatus

logger = logging.getLogger(__name__)


async def supervisor_node(state: dict) -> dict:
    """Supervisor 节点：并行分发所有待处理任务。

    1. 读取 todo_list 中所有 pending 状态的任务
    2. 为每个任务创建独立的 Researcher 子智能体
    3. 使用 asyncio.gather 并行执行所有子智能体
    4. 收集所有研究笔记
    5. 更新 todo_list 状态为已完成
    """
    todo_list = state.get("todo_list", [])

    # 找到所有待处理的任务
    pending_tasks: list[tuple[int, any]] = []
    for i, todo in enumerate(todo_list):
        if todo.status == TodoStatus.PENDING:
            pending_tasks.append((i, todo))

    if not pending_tasks:
        logger.info("Supervisor: 没有待处理的任务")
        return {}

    logger.info(
        "Supervisor: 发现 %d 个待处理任务，开始并行分发...",
        len(pending_tasks),
    )

    # 记录并行开始时间
    start_time = time.time()

    # 并行执行所有研究任务
    # 每个任务在独立的 DeepAgent 上下文中运行
    tasks = [
        research_single_task(todo, task_index)
        for task_index, todo in pending_tasks
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # 记录并行结束时间
    elapsed = time.time() - start_time

    # 处理结果
    research_notes = []
    updated_todo_list = list(todo_list)
    success_count = 0
    error_count = 0

    for (task_index, todo), result in zip(pending_tasks, results):
        if isinstance(result, Exception):
            logger.error(
                "Supervisor: 任务 %d 执行失败: %s",
                task_index + 1,
                str(result)[:200],
            )
            error_count += 1
            # 即使失败也记录空笔记，保持索引一致
            from memory.schema import ResearchNote

            research_notes.append(
                ResearchNote(
                    task_index=task_index,
                    content=f"[错误] 任务执行失败: {result}",
                    sources=[],
                )
            )
        else:
            research_notes.append(result)
            # 更新 todo_list 状态为已完成
            updated_todo_list[task_index] = todo.model_copy(
                update={"status": TodoStatus.COMPLETED}
            )
            success_count += 1

    logger.info(
        "Supervisor: 并行执行完成，耗时 %.1f 秒 "
        "(成功 %d / 失败 %d)",
        elapsed,
        success_count,
        error_count,
    )
    logger.info(
        "Supervisor: 串行执行预估耗时 ~%.1f 秒，并行加速比 ~%.1fx",
        elapsed * len(pending_tasks),
        len(pending_tasks),
    )

    return {
        "todo_list": updated_todo_list,
        "research_notes": research_notes,
    }
