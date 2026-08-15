"""主图定义：LangGraph StateGraph 构建深度研究主流程。

Stage 9 完整链路：
  research_topic -> MemoryRetriever -> Planner -> Supervisor(并行) -> Critic
    sufficient=True  -> Writer -> HITL -> (条件边)
      approved=True   -> Summarizer -> MemoryWriter -> END
      approved=False  -> Writer (携带 feedback 重新生成)
    sufficient=False -> Supervisor (补充检索，最多循环2次)
"""

import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.nodes.critic import critic_node, critic_router
from agent.nodes.hitl import hitl_node, hitl_router
from agent.nodes.memory_retriever import memory_retriever_node
from agent.nodes.memory_writer import memory_writer_node
from agent.nodes.planner import planner_node
from agent.nodes.summarizer import summarizer_node
from agent.nodes.supervisor import supervisor_node
from agent.nodes.writer import writer_node
from agent.state import ResearchState

logger = logging.getLogger(__name__)


def build_graph():
    """构建并编译 LangGraph 研究主流程图。

    Stage 9 完整版本：
    MemoryRetriever -> Planner -> Supervisor -> Critic -> Writer -> HITL
      -> Summarizer -> MemoryWriter -> END
    """
    graph = StateGraph(ResearchState)

    # --- 添加节点 ---
    graph.add_node("memory_retriever", memory_retriever_node)
    graph.add_node("planner", planner_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)
    graph.add_node("hitl", hitl_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("memory_writer", memory_writer_node)

    # --- 添加边 ---
    graph.set_entry_point("memory_retriever")
    graph.add_edge("memory_retriever", "planner")
    graph.add_edge("planner", "supervisor")
    graph.add_edge("supervisor", "critic")

    # 条件边：Critic 审校后决定放行还是打回
    graph.add_conditional_edges(
        "critic",
        critic_router,
        {
            "supervisor": "supervisor",
            "writer": "writer",
        },
    )

    # Writer 完成后进入 HITL 审核
    graph.add_edge("writer", "hitl")

    # 条件边：HITL 审核后决定批准还是打回
    graph.add_conditional_edges(
        "hitl",
        hitl_router,
        {
            "writer": "writer",  # 拒绝 -> 重新生成
            "summarizer": "summarizer",  # 批准 -> 摘要生成
        },
    )

    # Summarizer -> MemoryWriter -> END
    graph.add_edge("summarizer", "memory_writer")
    graph.add_edge("memory_writer", END)

    # 使用 MemorySaver 支持 interrupt/resume
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
