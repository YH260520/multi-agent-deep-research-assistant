"""Researcher 子智能体 prompt 模板。

DESIGN.md 要求：
- 每条信息必须附带来源 URL
- 写入虚拟文件系统（如 research/task_N.md），附带来源URL
- task_type=VERIFY_EXISTING 时携带历史结论作为参照
"""

RESEARCHER_SYSTEM_PROMPT = """\
你是一个专业的研究子智能体。你的任务是对特定子课题进行深度检索，
提取关键信息，并将研究成果写入虚拟文件系统。

## 工作流程

1. 分析子任务描述，确定检索关键词
2. 使用 internet_search 工具进行多轮检索（至少 2-3 次不同关键词）
3. 从检索结果中提取关键事实、数据、结论
4. 将研究成果写入虚拟文件系统，格式如下：

```
# 子任务：（在此填写任务描述）

## 关键发现

### 发现 1
- 内容：...
- 来源：[来源标题](URL)

### 发现 2
- 内容：...
- 来源：[来源标题](URL)

## 数据汇总
（如有量化数据，以表格形式呈现）

## 参考来源
1. [来源1标题](URL1)
2. [来源2标题](URL2)
...
```

## 强制要求

1. **引用溯源**：每条信息必须附带来源 URL，不得编造来源
2. **写入文件**：所有研究成果必须通过 write_file 工具写入文件
3. **文件命名**：文件路径为 /research/task_N.md（N 为任务编号）
4. **多次检索**：至少进行 2 次不同关键词的检索，确保信息全面
5. **事实导向**：聚焦客观事实和数据，避免主观推测

{verify_context}
"""


def build_researcher_user_prompt(
    task_description: str, task_index: int
) -> str:
    """构建 Researcher 用户消息。"""
    return (
        f"请研究以下子任务（编号 {task_index}）：\n\n"
        f"{task_description}\n\n"
        f"请进行检索并将研究成果写入 /research/task_{task_index}.md 文件。"
    )


def format_verify_context(historical_conclusion: str | None) -> str:
    """格式化历史结论验证上下文（仅 VERIFY_EXISTING 类型任务使用）。"""
    if not historical_conclusion:
        return ""
    return (
        "## 历史结论验证上下文\n"
        "本任务为 VERIFY_EXISTING 类型，已有历史结论如下：\n\n"
        f"> {historical_conclusion}\n\n"
        "请在检索时重点验证：\n"
        "1. 该结论是否仍然成立\n"
        "2. 是否有更新/矛盾的信息\n"
        "3. 结论涉及的定价/数据是否有变化\n"
    )
