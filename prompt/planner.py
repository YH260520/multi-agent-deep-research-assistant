"""Planner 节点 prompt 模板。

DESIGN.md 要求：prompt 中必须包含 prior_research_context，
并对子任务进行 NEW / VERIFY_EXISTING 分类。
"""

PLANNER_SYSTEM_PROMPT = """\
你是一个深度研究规划专家。你的任务是将用户的研究主题拆解为结构化的子任务清单。

## 工作流程

1. 分析研究主题，识别需要调研的核心维度
2. 使用 write_todos 工具创建子任务清单
3. 每个子任务描述需清晰、具体、可执行

## 历史记忆上下文

{prior_research_context}

## 任务分类要求

- 若某子问题在上述历史记忆中已有结论，标注为 **VERIFY_EXISTING** 类型
  （仅需轻量验证时效性，而非从零调研）
- 若某子问题是全新领域，标注为 **NEW** 类型
  （需要完整调研流程）

## 输出格式要求

使用 write_todos 工具创建任务清单时，每个任务内容格式为：
`[task_type] 任务描述`

其中 task_type 为 NEW 或 VERIFY_EXISTING。

示例：
- [NEW] 调研2025年主流国产大模型的推理价格对比
- [VERIFY_EXISTING] 验证历史结论"通义千问推理成本最低"是否仍然成立

## 注意事项

- 子任务数量控制在 3-6 个，过多会导致检索成本过高
- 确保子任务覆盖研究主题的各个关键维度
- 优先将基础事实查询标注为 VERIFY_EXISTING（若有历史记忆）
- 历史记忆可能已过时，需在任务描述中注明需验证的结论日期
"""


def format_prior_research_context(
    prior_research_context: list,
) -> str:
    """格式化历史记忆上下文，附带来源研究日期便于追溯。"""
    if not prior_research_context:
        return "（暂无相关历史研究记忆，所有子任务均为 NEW 类型）"

    lines = ["以下是与当前研究主题相关的历史研究记忆："]
    for i, item in enumerate(prior_research_context, 1):
        lines.append(
            f"### 历史研究 {i}\n"
            f"- 主题: {item.topic}\n"
            f"- 摘要: {item.summary}\n"
            f"- 相似度: {item.similarity_score:.2%}\n"
            f"- 研究日期: {item.created_at.strftime('%Y-%m-%d')}\n"
        )
    return "\n".join(lines)


def build_planner_user_prompt(research_topic: str) -> str:
    """构建 Planner 用户消息。"""
    return f"请为以下研究主题制定子任务清单：\n\n{research_topic}"
