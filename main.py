"""CLI 入口：快速演示深度研究系统。

Stage 7 链路：输入研究主题 -> Planner -> Supervisor(并行) -> Critic -> Writer -> HITL
  使用 astream_events 流式展示当前阶段进度
  HITL 批准 -> 输出最终报告
  HITL 拒绝 -> 携带修改意见 -> Writer 重新生成 -> HITL 再次审核

用法: python main.py "研究主题"
"""

import asyncio
import logging
import sys
import uuid

from langgraph.types import Command

from agent.graph import build_graph


def setup_logging():
    """配置日志格式。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)-20s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )


# 节点名称到中文阶段描述的映射
STAGE_NAMES = {
    "memory_retriever": "检索历史记忆中（从 Chroma 检索相关历史研究）",
    "planner": "规划中（生成子任务清单）",
    "supervisor": "并行检索中（多 Researcher 子智能体并行）",
    "critic": "审校中（检查信息完整性）",
    "writer": "写作中（整合研究素材生成报告）",
    "hitl": "等待人工审核（HITL 检查点）",
    "summarizer": "摘要生成中（压缩报告为 200 字摘要）",
    "memory_writer": "记忆持久化中（写入 PostgreSQL + Chroma）",
}


def print_stage(stage: str):
    """打印当前阶段进度。"""
    desc = STAGE_NAMES.get(stage, stage)
    print(f"\n{'='*60}")
    print(f"  >> 当前阶段: {desc}")
    print(f"{'='*60}\n")


async def stream_graph(initial_state: dict, config: dict) -> dict:
    """使用 astream_events 流式运行图，展示阶段进度。

    监听 on_chain_start 事件来检测节点切换，
    并打印当前阶段进度提示。
    """
    app = build_graph()
    result = {}

    # 使用 astream_events 获取实时事件流
    async for event in app.astream_events(
        initial_state, config=config, version="v2"
    ):
        event_type = event.get("event", "")
        name = event.get("name", "")

        # 检测节点开始事件
        if event_type == "on_chain_start" and name in STAGE_NAMES:
            print_stage(name)

    # 获取最终状态
    result = await app.aget_state(config)
    return result.values if result else {}


async def run_research(topic: str) -> dict:
    """运行研究主流程（含 HITL 交互循环 + 流式展示）。

    Args:
        topic: 研究主题

    Returns:
        最终状态字典
    """
    app = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "research_topic": topic,
        "prior_research_context": [],
        "todo_list": [],
        "research_notes": [],
        "critic_feedback": None,
        "iteration_count": 0,
        "draft_report": None,
        "final_report": None,
        "research_summary": None,
        "hitl_status": "pending",
        "hitl_feedback": None,
        "messages": [],
    }

    print(f"\n{'='*60}")
    print(f"研究主题: {topic}")
    print(f"{'='*60}\n")

    # 第一次调用 - 使用 astream_events 流式展示进度
    print("[启动] 开始深度研究流程...\n")

    # 使用 astream 流式获取状态更新
    last_state = {}
    async for chunk in app.astream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_output in chunk.items():
            if node_name in STAGE_NAMES:
                print_stage(node_name)
            last_state.update(node_output if isinstance(node_output, dict) else {})

    result = last_state

    # 处理 HITL 交互循环
    while True:
        hitl_status = result.get("hitl_status", "pending")

        if hitl_status == "approved":
            print(f"\n{'='*60}")
            print("HITL: 报告已批准!")
            print(f"{'='*60}")
            break

        if hitl_status != "pending" and hitl_status != "rejected":
            break

        draft_report = result.get("draft_report")

        if draft_report:
            print(f"\n{'='*60}")
            print("报告草稿待审核（HITL 检查点）:")
            print(f"{'='*60}")
            print(draft_report)

            print(f"\n{'='*60}")
            print("请选择操作:")
            print("  1. 批准报告 (approved)")
            print("  2. 拒绝并要求修改 (rejected)")
            choice = input("请输入 1 或 2: ").strip()

            if choice == "1":
                print("\n正在批准报告...")
                result = await app.ainvoke(
                    Command(resume={"approved": True, "feedback": ""}),
                    config=config,
                )
            else:
                feedback = input("请输入修改意见: ").strip()
                if not feedback:
                    feedback = "请完善报告内容。"
                print(f"\n正在携带反馈重新生成报告...")
                print_stage("writer")
                result = await app.ainvoke(
                    Command(resume={"approved": False, "feedback": feedback}),
                    config=config,
                )
        else:
            break

    return result


def main():
    setup_logging()

    # 从命令行参数或交互式输入获取研究主题
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    else:
        topic = input("请输入研究主题: ").strip()
        if not topic:
            print("错误：研究主题不能为空")
            sys.exit(1)

    result = asyncio.run(run_research(topic))

    # 打印最终结果摘要
    todo_list = result.get("todo_list", [])
    print(f"\n{'='*60}")
    print(f"执行摘要:")
    print(f"{'='*60}")
    print(f"  子任务总数: {len(todo_list)}")
    completed = sum(1 for t in todo_list if t.status.value == "completed")
    print(f"  已完成: {completed}")
    print(f"  Critic 循环: {result.get('iteration_count', 0)} 轮")

    research_notes = result.get("research_notes", [])
    total_sources = sum(len(n.sources) for n in research_notes)
    print(f"  研究笔记: {len(research_notes)} 条")
    print(f"  来源 URL 总计: {total_sources} 个")
    print(f"  HITL 状态: {result.get('hitl_status', 'unknown')}")

    final_report = result.get("final_report")
    if final_report:
        print(f"\n{'='*60}")
        print("最终报告（已批准）:")
        print(f"{'='*60}")
        print(final_report)
    elif result.get("draft_report"):
        print(f"\n{'='*60}")
        print("报告草稿:")
        print(f"{'='*60}")
        print(result.get("draft_report"))
    print()


if __name__ == "__main__":
    main()
