"""HITL 检查点节点：使用 LangGraph interrupt() 机制暂停等待人工审核。

DESIGN.md 3.1 节：
- 报告定稿前暂停，展示报告草稿 + 关键结论列表
- 等待人工批准或要求修改
- resume 时通过 Command(resume={"approved": bool, "feedback": str}) 注入决策
- approved=False -> 携带 feedback 打回 Writer 重新生成
"""

import logging

from langgraph.types import interrupt

logger = logging.getLogger(__name__)


def hitl_node(state: dict) -> dict:
    """HITL 检查点节点：暂停执行等待人工审核报告草稿。

    使用 LangGraph interrupt() 机制暂停图执行，
    将报告草稿展示给调用方，等待人工决策。
    resume 后根据决策结果更新状态。
    """
    draft_report = state.get("draft_report", "")

    if not draft_report:
        logger.warning("HITL: 没有报告草稿可供审核")
        return {"hitl_status": "approved", "final_report": ""}

    logger.info("HITL: 暂停等待人工审核报告草稿...")

    # 使用 interrupt 暂停执行，将报告草稿传递给调用方
    # 调用方通过 Command(resume={"approved": bool, "feedback": str}) 恢复执行
    user_decision = interrupt(
        {
            "draft_report": draft_report,
            "message": "请审核以上报告草稿。回复 approved=true 批准，或 approved=false 并提供修改意见。",
        }
    )

    # --- 以下代码在 resume 后执行 ---
    approved = user_decision.get("approved", False)
    feedback = user_decision.get("feedback", "")

    if approved:
        logger.info("HITL: 报告已批准")
        return {
            "hitl_status": "approved",
            "final_report": draft_report,
            "hitl_feedback": None,
        }
    else:
        logger.info("HITL: 报告被拒绝，反馈: %s", feedback[:100])
        return {
            "hitl_status": "rejected",
            "hitl_feedback": feedback,
        }


def hitl_router(state: dict) -> str:
    """条件边路由：根据 HITL 审核结果决定下一步。

    - approved -> "summarizer"（进入摘要生成和记忆写入）
    - rejected -> "writer"（携带 feedback 重新生成）
    """
    hitl_status = state.get("hitl_status", "pending")

    if hitl_status == "approved":
        return "summarizer"
    elif hitl_status == "rejected":
        return "writer"
    else:
        return "summarizer"
