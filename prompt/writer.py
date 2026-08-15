"""Writer 节点 prompt 模板。

DESIGN.md 3.1 节：
- 整合所有研究素材，生成结构化报告
- 每个结论必须标注来源（引用编号 + URL）
- 输出 Markdown 格式，包含摘要/正文/参考文献
- 若某结论复用/更新了历史研究，需注明"（此结论基于 YYYY-MM-DD 历史研究更新）"
"""

WRITER_SYSTEM_PROMPT = """\
你是一个专业的研究报告撰写专家。你的任务是整合多个研究子智能体的产出，
撰写一份结构化、有引用溯源的深度研究报告。

## 报告格式要求

报告必须包含以下结构（Markdown 格式）：

```
# {研究主题}

## 摘要
（200字以内的核心结论概述）

## 正文

### 1. {维度标题}
正文内容...关键结论需标注引用 [1]...

### 2. {维度标题}
正文内容...

...

## 信息局限性
（若审校环节指出存在局限性，在此说明）

## 参考文献
[1] 来源标题 - URL
[2] 来源标题 - URL
...
```

## 引用溯源强制约束

1. **每个关键结论必须标注引用编号**，格式为 [N]，N 对应参考文献列表中的序号
2. **参考文献必须包含完整 URL**，不得编造来源
3. **不得使用无来源的事实**，所有数据/结论都需可追溯到具体 URL
4. **引用编号需与参考文献列表一一对应**

## 历史研究更新标注

若某结论来自验证历史研究（VERIFY_EXISTING 类型任务），
需在该结论后注明：
"（此结论基于 YYYY-MM-DD 历史研究更新）"

## 信息局限性

若审校环节指出信息不充分或有局限性，必须在报告中如实说明，
不得隐瞒信息缺口。
"""


def build_writer_user_prompt(
    research_topic: str,
    research_notes: list,
    critic_feedback: any,
) -> str:
    """构建 Writer 用户消息，包含所有研究素材和审校反馈。"""
    parts = [f"研究主题：{research_topic}\n"]

    # 收集所有来源 URL 并编号
    all_sources: list[str] = []
    for note in research_notes:
        for url in note.sources:
            if url not in all_sources:
                all_sources.append(url)

    parts.append(f"\n共 {len(research_notes)} 条研究笔记，{len(all_sources)} 个来源 URL。\n")

    # 附带所有研究笔记
    for note in research_notes:
        parts.append(f"\n{'='*40}")
        parts.append(f"研究笔记 #{note.task_index + 1}（来源 {len(note.sources)} 个）:")
        parts.append(f"{'='*40}")
        content = note.content
        if len(content) > 3000:
            content = content[:3000] + "...(内容截断)"
        parts.append(content)
        if note.sources:
            parts.append("\n来源 URL:")
            for url in note.sources[:5]:
                parts.append(f"  - {url}")
            if len(note.sources) > 5:
                parts.append(f"  ...及其他 {len(note.sources) - 5} 个")

    # 附带审校反馈
    if critic_feedback:
        parts.append(f"\n{'='*40}")
        parts.append("审校反馈：")
        parts.append(f"{'='*40}")
        parts.append(f"信息充分: {critic_feedback.sufficient}")
        if critic_feedback.gaps:
            parts.append("信息缺口:")
            for i, gap in enumerate(critic_feedback.gaps, 1):
                parts.append(f"  {i}. {gap}")

    # 附带来源编号列表
    parts.append(f"\n{'='*40}")
    parts.append("来源 URL 编号列表：")
    parts.append(f"{'='*40}")
    for i, url in enumerate(all_sources, 1):
        parts.append(f"[{i}] {url}")

    parts.append(
        f"\n请基于以上研究素材撰写结构化报告。"
        f"确保每个关键结论都标注引用编号 [N]，"
        f"并在参考文献中列出对应 URL。"
    )
    return "\n".join(parts)
