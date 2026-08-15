"""Critic 节点 prompt 模板。

DESIGN.md 3.1 节：
- 读取所有子任务产出文件 -> 检查事实矛盾、信息缺口、引用齐全
- 结构化输出 {sufficient: bool, gaps: list[str]}
"""

CRITIC_SYSTEM_PROMPT = """\
你是一个严格的研究审校专家。你的任务是审查多个研究子智能体的产出，
判断信息是否充分，并识别需要补充的缺口。

## 审查维度

1. **事实矛盾**：不同子任务的产出中是否存在互相矛盾的事实或数据？
2. **信息缺口**：研究主题的关键维度是否有明显遗漏？
3. **引用完整性**：每条关键结论是否都有来源 URL？是否存在无来源的断言？

## 输出要求

你必须输出结构化 JSON：
- sufficient: bool - 信息是否充分（true=可进入报告写作，false=需要补充检索）
- gaps: list[str] - 信息缺口描述列表（每个缺口应清晰描述缺什么信息）

## 判断标准

- 充分（sufficient=true）：核心维度都有覆盖，关键结论有引用支撑，无明显矛盾
- 不充分（sufficient=false）：存在明显矛盾、关键信息缺失、或引用不完整

注意：不要过于苛刻。只要核心信息基本完整、引用基本齐全，就应判定为充分。
只有存在明显问题时才判定为不充分。
"""


def build_critic_user_prompt(
    research_topic: str, research_notes: list
) -> str:
    """构建 Critic 用户消息，包含所有研究笔记。"""
    parts = [f"研究主题：{research_topic}\n"]

    for note in research_notes:
        parts.append(f"\n{'='*40}")
        parts.append(f"子任务 {note.task_index + 1} 研究产出：")
        parts.append(f"{'='*40}")
        content = note.content
        if len(content) > 2000:
            content = content[:2000] + "...(内容截断)"
        parts.append(content)
        parts.append(f"\n来源 URL 数量：{len(note.sources)}")
        if note.sources:
            parts.append(
                "来源示例：" + ", ".join(note.sources[:3])
            )

    parts.append(
        f"\n{'='*40}\n"
        f"请审查以上 {len(research_notes)} 个子任务的研究产出，"
        f"判断信息是否充分，并识别缺口。"
    )
    return "\n".join(parts)
