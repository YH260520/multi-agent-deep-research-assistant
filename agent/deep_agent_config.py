"""DeepAgents 初始化与子智能体配置。

复用 DeepAgents 内置的 write_todos 规划工具、虚拟文件系统、子智能体生成机制。
LLM 通过 LangChain OpenAI 兼容接口调用（预留 base_url/api_key，方便接入 Qwen）。
"""

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


@lru_cache
def get_llm() -> ChatOpenAI:
    """获取 OpenAI 兼容 LLM 实例（支持 Qwen / DeepSeek 等）。

    通过环境变量配置 base_url / api_key / model。
    """
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "qwen-plus"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.3,
    )


def create_planner_agent(prior_context_str: str = "") -> Any:
    """创建 Planner 使用的 DeepAgent 实例。

    复用 DeepAgents 内置 write_todos 工具进行任务规划。
    prior_context_str 为格式化后的历史记忆上下文文本，
    会注入到 system_prompt 中供 LLM 参考。

    Note: DeepAgents 0.7.x 默认不包含 TodoListMiddleware，
    需要显式通过 middleware 参数添加，才能获得 write_todos 工具。
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    from prompt.planner import PLANNER_SYSTEM_PROMPT

    system_prompt = PLANNER_SYSTEM_PROMPT.format(
        prior_research_context=prior_context_str
    )

    agent = create_deep_agent(
        model=get_llm(),
        system_prompt=system_prompt,
        middleware=[TodoListMiddleware()],
    )
    return agent
