"""LangGraph State 定义（基于 Pydantic 结构化模型）。

DESIGN.md 3.4 节要求的状态字段集合。
"""

from typing import Annotated, Optional

from langgraph.graph import add_messages
from typing_extensions import TypedDict

from memory.schema import CriticFeedback, PriorResearchItem, ResearchNote, TodoItem


class ResearchState(TypedDict):
    """深度研究系统全局状态（LangGraph State）"""

    # --- 输入 ---
    research_topic: str
    """原始研究主题"""

    # --- 记忆相关 ---
    prior_research_context: list[PriorResearchItem]
    """从历史记忆中检索到的先验知识（无匹配时为空列表）"""

    # --- 规划 ---
    todo_list: list[TodoItem]
    """子任务清单，每项带 task_type（NEW / VERIFY_EXISTING）及执行状态"""

    # --- 检索产出 ---
    research_notes: list[ResearchNote]
    """每个子任务的检索产出 + 来源列表"""

    # --- 审校 ---
    critic_feedback: Optional[CriticFeedback]
    """审校结果（sufficient / gaps）"""
    iteration_count: int
    """Critic 循环计数，防止无限循环（上限 2）"""

    # --- 报告 ---
    draft_report: Optional[str]
    """报告草稿"""
    final_report: Optional[str]
    """报告终稿"""

    # --- 记忆沉淀 ---
    research_summary: Optional[str]
    """Summarizer 节点产出的摘要（≤200字），供 MemoryWriter 使用"""

    # --- HITL ---
    hitl_status: str
    """中断状态标记：pending / approved / rejected"""
    hitl_feedback: Optional[str]
    """HITL 拒绝时人工提供的修改意见，供 Writer 重新生成参考"""

    # --- DeepAgents 消息流（write_todos 等工具调用产生的消息） ---
    messages: Annotated[list, add_messages]
    """LangGraph 消息累加器"""
