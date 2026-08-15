"""Critic 节点：审校与反思循环。

DESIGN.md 3.1 节：
- 读取所有子任务产出 -> 检查事实矛盾、信息缺口、引用完整性
- 结构化输出 {sufficient: bool, gaps: list[str]}
- sufficient=False -> 打回 Supervisor，针对 gaps 生成补充检索任务
- 限制最多循环 2 次防止死循环
- 超过上限后即使信息不完整也进入下一阶段，并在报告中注明"信息局限性"
"""

import logging

from agent.deep_agent_config import get_llm
from config import MAX_CRITIC_ITERATIONS
from memory.schema import CriticFeedback, TaskType, TodoItem, TodoStatus
from prompt.critic import CRITIC_SYSTEM_PROMPT, build_critic_user_prompt

logger = logging.getLogger(__name__)


async def critic_node(state: dict) -> dict:
    """Critic 节点：审校研究成果并决定是否需要补充检索。

    1. 读取所有 research_notes
    2. 使用 LLM 结构化输出判断信息是否充分
    3. 如果不充分且未超过循环上限，生成补充检索任务
    4. 如果不充分但已超过循环上限，记录局限性并放行
    """
    research_topic = state["research_topic"]
    research_notes = state.get("research_notes", [])
    iteration_count = state.get("iteration_count", 0)

    logger.info(
        "Critic: 开始审校 %d 条研究笔记（第 %d 轮循环）",
        len(research_notes),
        iteration_count + 1,
    )

    if not research_notes:
        logger.warning("Critic: 没有研究笔记可供审校")
        return {
            "critic_feedback": CriticFeedback(
                sufficient=False, gaps=["没有任何研究笔记产出"]
            ),
            "iteration_count": iteration_count + 1,
        }

    # 构建 prompt 并调用 LLM 获取结构化审校结果
    llm = get_llm()
    structured_llm = llm.with_structured_output(CriticFeedback)

    user_prompt = build_critic_user_prompt(research_topic, research_notes)
    messages = [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    feedback = await structured_llm.ainvoke(messages)

    logger.info(
        "Critic: 审校结果 sufficient=%s, gaps=%s",
        feedback.sufficient,
        feedback.gaps if feedback.gaps else "无",
    )

    # 判断是否需要打回
    if feedback.sufficient:
        logger.info("Critic: 信息充分，放行进入下一阶段")
        return {
            "critic_feedback": feedback,
            "iteration_count": iteration_count + 1,
        }

    # 不充分 - 检查是否超过循环上限
    if iteration_count + 1 >= MAX_CRITIC_ITERATIONS:
        logger.warning(
            "Critic: 信息不充分但已达到循环上限 (%d/%d)，"
            "放行并在报告中注明局限性",
            iteration_count + 1,
            MAX_CRITIC_ITERATIONS,
        )
        # 在 gaps 中注明局限性
        feedback.gaps.insert(
            0,
            f"[信息局限性] 已达到审校循环上限 ({MAX_CRITIC_ITERATIONS} 次)，"
            "以下缺口未补充:",
        )
        return {
            "critic_feedback": feedback,
            "iteration_count": iteration_count + 1,
        }

    # 不充分且未超过上限 - 生成补充检索任务
    logger.info(
        "Critic: 信息不充分，生成 %d 个补充检索任务打回 Supervisor",
        len(feedback.gaps),
    )

    # 获取当前 todo_list 并追加补充任务
    todo_list = list(state.get("todo_list", []))
    for gap in feedback.gaps:
        todo_list.append(
            TodoItem(
                content=f"[补充检索] {gap}",
                task_type=TaskType.NEW,
                status=TodoStatus.PENDING,
            )
        )

    return {
        "critic_feedback": feedback,
        "iteration_count": iteration_count + 1,
        "todo_list": todo_list,
    }


def critic_router(state: dict) -> str:
    """条件边路由：根据 Critic 审校结果决定下一步。

    - sufficient=True 或达到循环上限 -> "writer"（进入报告写作）
    - sufficient=False 且未达上限 -> "supervisor"（打回重新检索）
    """
    feedback = state.get("critic_feedback")
    iteration_count = state.get("iteration_count", 0)

    if feedback is None:
        return "writer"

    if feedback.sufficient:
        return "writer"

    if iteration_count >= MAX_CRITIC_ITERATIONS:
        return "writer"

    return "supervisor"
